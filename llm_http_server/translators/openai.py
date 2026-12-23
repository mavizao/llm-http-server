"""Translator of the OpenAI API.

Responsibilities:
- `POST /v1/chat/completions`: validate the body, translate `messages` and the parameters into a contract request, and
  answer a `chat.completion` or a stream of `chat.completion.chunk` ended by `data: [DONE]`.
- `POST /v1/completions`: legacy completions. An engine with `Capabilities.raw_prompt` takes the `prompt`, text or token
  ids, without the chat template, and reports `logprobs` up to `Capabilities.max_logprobs`.
- `GET /v1/models`: the models of the switch controller, the active one first.
- `GET /health`: short state of the engine.
- Errors always as `{"error": {"message", "type", "param", "code"}}`.

Messages: `system` and `developer` before the conversation form the system prompt. Later ones keep their chronological
position, so the prefix before them does not change between turns. Consecutive `user` messages are merged, and so are
consecutive `assistant` ones; `tool` and late `system` messages never are.

Media, in `user` and `tool` messages, always inline: `image_url` and `input_image` (images), `video_url` and `video`
(video), `file` and `input_file` (PDF). A PDF with a text layer becomes text in any engine; the rest needs the type in
`Capabilities.media`.

Tools:
- `tools` becomes `tools` (`strict` is accepted and ignored) and is validated even with `tool_choice: "none"`, which
  then drops it. `required` and a named function force the call, which turns thinking off: combining them with
  `enable_thinking: true` or with an effort is a 400.
- `parallel_tool_calls: false` becomes `single_call`: only the first call leaves and the finish reason is still
  `tool_calls`.
- In a stream each call takes two chunks of `delta.tool_calls`: the first with `index`, `id`, `type` and the name, the
  second with the arguments.

Thinking leaves in `reasoning_content`, never in `content` (in legacy completions, in `choices[0].reasoning_content`).

Sampling: an omitted field takes the default of the engine for the thinking mode of the request. A parameter the engine
does not support is validated and ignored. `max_tokens` above the engine limit is reduced by the engine, not refused.

Refusals: the request goes through `Engine.check_request` before the response is opened, so a refusal is a JSON 400 even
with `stream: true`. One that only comes after the start is an error block in the stream, without `[DONE]`. During a model
switch the answer is 503 `model_switch_in_progress`.

`user` and unknown fields are accepted and ignored. The `model` of the answer is the active one, whatever name was asked.
The metrics of the engine leave in the last chunk of a chat stream with `stream_options.include_usage`, under the extension
key of the brand; `timings` leaves in every answer that carries `usage`.

@package llm_http_server.translators.openai
@llmdoc Streams go through `core.keepalive.GenerationStream`: waiting in the queue or a long prefill does not leave
        the connection silent.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator

from ..contract import (REFUSAL_INVALID_CONTENT, REFUSAL_CONTEXT_EXCEEDED, REFUSAL_MEDIA_EXCEEDED, REFUSAL_ENGINE,
                        REFUSAL_VISION_MISSING, MediaError, ServerStopping, ModelSwitchInProgress, Engine,
                        Request, InvalidRequest, thinking_active, resolve_prompt_tokens)
from ..core.keepalive import GenerationStream
from ..tools import template_tool, prepare_tools, serialize_arguments, validate_history
from . import EngineDefaultsError, InvalidParameter, open_generation, read_sampling
from .media import (AUDIO_REFUSAL, URL_REFUSAL, MediaReader, Piece, MediaRefusal, check_mime, decode_base64,
                    is_data_uri, is_blocked_url, join_parts, read_data_uri, file_name, join_contents)

MAX_STOPS = 4
"""Most sequences accepted in `stop`, as in the OpenAI API."""

MAX_TEMPERATURE = 2.0

CALL_ID_PREFIX = "call_"
"""Prefix of the emitted `tool_calls` ids; the engine generates the rest."""

OPENAI_EFFORTS = {"minimal": ("low",), "low": ("low",), "medium": ("medium", "high"), "high": ("high", "xhigh"),
                  "xhigh": ("xhigh", "max"), "max": ("max", "xhigh")}
"""`reasoning_effort` to the efforts of the chat template, best first: the request takes the first one the engine has. The
templates know three efforts, `low`, `medium` and `xhigh` or `low`, `high` and `max`. `none` turns thinking off."""

TEMPLATE_KWARGS_KEYS = ("enable_thinking", "reasoning_effort")
"""Keys accepted in `chat_template_kwargs`, with the raw values of the template."""

_END_REASON = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_call": "tool_calls"}
_REFUSAL_CODE = {REFUSAL_CONTEXT_EXCEEDED: "context_length_exceeded", REFUSAL_ENGINE: "engine_refused_request",
                 REFUSAL_VISION_MISSING: "unsupported_content", REFUSAL_MEDIA_EXCEEDED: "invalid_value",
                 REFUSAL_INVALID_CONTENT: "invalid_value"}
_ACCEPTED_ROLES = ("system", "developer", "user", "assistant", "tool")
_MEDIA_PARTS = ("image_url", "input_image", "image", "video_url", "video", "file", "input_file")


class OpenAIError(Exception):
    """Error answered in the format of the OpenAI API."""

    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", code: str | None = None,
                 parameter: str | None = None) -> None:
        """Store the fields of the error.

        @param status HTTP status.
        @param message English message.
        @param kind Field `type`.
        @param code Field `code`, or None.
        @param parameter Field `param`, or None.
        """
        super().__init__(message)
        self.status = status
        self.message = message
        self.kind = kind
        self.code = code
        self.parameter = parameter

    def body(self) -> dict:
        """Build the JSON body, used in the JSON answer and in the error block of a stream.

        @return `{"error": {"message", "type", "param", "code"}}`.
        """
        return {"error": {"message": self.message, "type": self.kind, "param": self.parameter, "code": self.code}}


def _engine_error(message: str) -> OpenAIError:
    """Build the error of an engine failure.

    @param message English message.
    @return 500 `engine_error`.
    """
    return OpenAIError(500, message, kind="server_error", code="engine_error")


def _refusal_error(event: dict, parameter: str | None = None) -> OpenAIError:
    """Translate a refusal of the engine, before or during the generation.

    @param event `error` event with `invalid_request`.
    @param parameter Path of the refused part, when known.
    @return 400 with the code of the refusal, or 500 for an unknown one.
    """
    message = event.get("message", "no message")
    code = _REFUSAL_CODE.get(event.get("refusal"))
    if code is None:
        return _engine_error(f"The engine refused the request with an unknown reason `{event.get('refusal')}`: {message}")
    return OpenAIError(400, f"Request refused by the engine: {message}", code=code, parameter=parameter)


def _error_response(error: OpenAIError) -> dict:
    """Build the route response of an error.

    @param error Error.
    @return Response in the format of the core.
    """
    return {"status": error.status, "headers": {}, "json": error.body()}


def _sse_block(data: Any) -> str:
    """Format a complete SSE block. The OpenAI API uses only `data:` lines.

    @param data JSON value, or the literal string `[DONE]`.
    @return Block ended by an empty line.
    """
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"data: {text}\n\n"


def _read_body(context: dict) -> tuple[dict, str]:
    """Read the body and check the requested model.

    @param context Route context.
    @return Body and id of the active model.
    @throws OpenAIError 400 when the body is not an object or `model` is not a string; 404 `model_not_found` when the
            switch controller refuses the model (with a null `param`, like the official API).
    """
    body = context.get("body")
    if not isinstance(body, dict):
        raise OpenAIError(400, "The request body must be a JSON object.", code="invalid_body")
    state = context["engine"].model_metadata()
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise OpenAIError(400, "`model` must be a string.", code="invalid_type", parameter="model")
    refusal = context["switch"].refuse_model(model, state) if model is not None else None
    if refusal is not None:
        raise OpenAIError(404, refusal, code="model_not_found")
    return body, state["model"]


def _ler_pdf(part: dict, reader: MediaReader) -> Piece:
    """Read a `file` or `input_file` part, with the fields in it or inside `file`.

    @param part Content part.
    @param reader Media of the request.
    @return Text of the PDF, or a `media` part when it is scanned.
    @throws MediaRefusal, MediaError or InvalidRequest.
    """
    file = part["file"] if isinstance(part.get("file"), dict) else part
    data = file.get("file_data")
    if file.get("file_url") is not None or file.get("url") is not None or is_blocked_url(data):
        raise MediaRefusal(f"{URL_REFUSAL} in `file_data`")
    name = file_name(file.get("filename"))
    if not isinstance(data, str) or not data.strip():
        raise MediaRefusal(f"`{part['type']}` requires inline base64 `file_data`")
    if is_data_uri(data):
        mime, raw = read_data_uri(data, "pdf")
    else:
        mime = check_mime(file.get("mime_type") or file.get("media_type") or "application/pdf", "pdf")
        raw = decode_base64(data)
    return reader.pdf(mime, raw, name, "PDF")


def _read_media_part(part: dict, reader: MediaReader) -> Piece:
    """Read an image, video or file part.

    @param part Content part, with `type` in _MEDIA_PARTS.
    @param reader Media of the request.
    @return `media` part, or the text of a PDF.
    @throws MediaRefusal, MediaError or InvalidRequest.
    """
    kind = part["type"]
    if kind in ("file", "input_file"):
        return _ler_pdf(part, reader)
    if kind == "image":
        raise MediaRefusal("use `image_url` or `input_image` for images")
    if kind in ("video_url", "video"):
        origin = part["video_url"] if part.get("video_url") is not None else part.get("video")
        return reader.data_uri(origin.get("url") if isinstance(origin, dict) else origin, "video")
    origin = part.get("image_url")
    if kind == "input_image" and origin is None:
        data = part.get("b64_json")
        if data is None:
            raise MediaRefusal("`input_image` requires `image_url` or `b64_json`")
        if not (is_data_uri(data) or is_blocked_url(data)):
            return reader.to_base64(data, part.get("mime_type") or part.get("media_type") or "image/png", "image")
        origin = data
    return reader.data_uri(origin.get("url") if isinstance(origin, dict) else origin, "image")


def _translate_media_part(part: dict, path: str, reader: MediaReader) -> Piece:
    """Read a media part, turning its refusals into errors of the API.

    @param part Content part.
    @param path Path of the part, for the message.
    @param reader Media of the request.
    @return `media` part, or the text of a PDF.
    @throws OpenAIError 400 for a refusal, 500 when the engine fails to prepare the item.
    """
    try:
        return _read_media_part(part, reader)
    except MediaRefusal as refusal:
        raise OpenAIError(400, f"`{path}`: {refusal}.", parameter=path,
                          code="unsupported_content" if refusal.unsupported else "invalid_value") from refusal
    except MediaError as error:
        code = "invalid_image" if "image" in part["type"] else "invalid_value"
        raise OpenAIError(400, f"`{path}`: {error}.", code=code, parameter=path) from error
    except InvalidRequest as refusal:
        raise _refusal_error(refusal.event(), path) from refusal
    except Exception as error:
        raise _engine_error(f"Engine failure while preparing media: {type(error).__name__}: {error}") from error


def _read_content(content: Any, parameter: str, accept_null: bool = False,
                  reader: MediaReader | None = None) -> str | list[dict]:
    """Translate the `content` of a message.

    @param content String or list of parts.
    @param parameter Path of the field, for the message.
    @param accept_null True when null counts as empty text (assistant with `tool_calls`).
    @param reader Media of the request, or None in the roles that do not accept media.
    @return Text, or the ordered list of parts when there is media. Texts are joined without a separator.
    @throws OpenAIError 400 for an invalid or unsupported part.
    """
    if content is None and accept_null:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise OpenAIError(400, f"`{parameter}` must be a string or a list of content parts.", code="invalid_type",
                          parameter=parameter)
    pieces: list[Piece] = []
    for index, part in enumerate(content):
        path = f"{parameter}[{index}]"
        if not isinstance(part, dict):
            raise OpenAIError(400, f"`{path}` must be an object with `type`.", code="invalid_type",
                              parameter=path)
        kind = part.get("type")
        if kind in ("text", "refusal"):
            if not isinstance(part.get(kind), str):
                raise OpenAIError(400, f"`{path}` must carry its text as a string.", code="invalid_type",
                                  parameter=path)
            pieces.append(part[kind])
        elif kind in _MEDIA_PARTS:
            if reader is None:
                raise OpenAIError(400, f"`{path}`: `{kind}` parts are only accepted in user and tool messages.",
                                  code="unsupported_content", parameter=path)
            pieces.append(_translate_media_part(part, path, reader))
        elif kind in ("input_audio", "audio"):
            raise OpenAIError(400, f"`{path}`: {AUDIO_REFUSAL}.", code="unsupported_content", parameter=path)
        else:
            raise OpenAIError(400, f"`{path}`: unknown part type `{kind}`.", code="invalid_value",
                              parameter=path)
    return join_parts(pieces, "")


def _structured_calls(calls: Any, parameter: str) -> list[dict]:
    """Translate the `tool_calls` of an assistant message.

    @param calls Value of `tool_calls`.
    @param parameter Path of the field, for the message.
    @return `[{"id", "name", "arguments": dict}]`. Absent or empty `arguments` count as an empty object.
    @throws OpenAIError 400 for a malformed call, or arguments that are not the JSON of an object.
    @llmdoc `validate_history` checks ids and names later.
    """
    if not isinstance(calls, list):
        raise OpenAIError(400, f"`{parameter}` must be a list.", code="invalid_type", parameter=parameter)
    output = []
    for index, call in enumerate(calls):
        path = f"{parameter}[{index}]"
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise OpenAIError(400, f"`{path}` must be an object with `function`.", code="invalid_type",
                              parameter=path)
        arguments = call["function"].get("arguments")
        try:
            arguments = {} if arguments is None or arguments == "" else json.loads(arguments)
        except (TypeError, ValueError, RecursionError):
            arguments = None
        if not isinstance(arguments, dict):
            raise OpenAIError(400, f"`{path}.function.arguments` must be a JSON string of an object.",
                              code="invalid_value", parameter=f"{path}.function.arguments")
        output.append({"id": call.get("id"), "name": call["function"].get("name"), "arguments": arguments})
    return output


def _translate_messages(messages: Any, reader: MediaReader) -> tuple[str, list[dict]]:
    """Translate `messages`.

    @param messages Value of `messages`.
    @param reader Media of the request.
    @return System prompt (the initial `system` and `developer` messages, separated by an empty line) and the contract
            messages. An empty late `system` message is dropped.
    @throws OpenAIError 400 for an empty list, unknown role, invalid content, or a `tool` message without a pending call.
    """
    if not isinstance(messages, list) or not messages:
        raise OpenAIError(400, "`messages` must be a non-empty list.", code="invalid_value", parameter="messages")
    system: list[str] = []
    output: list[dict] = []
    for index, message in enumerate(messages):
        path = f"messages[{index}]"
        if not isinstance(message, dict):
            raise OpenAIError(400, f"`{path}` must be an object.", code="invalid_type", parameter=path)
        role = message.get("role")
        if role not in _ACCEPTED_ROLES:
            raise OpenAIError(400, f"Invalid `{path}.role`: `{role}`. Accepted: {', '.join(_ACCEPTED_ROLES)}.",
                              code="invalid_value", parameter=f"{path}.role")
        content = _read_content(message.get("content"), f"{path}.content", accept_null=role == "assistant",
                                reader=reader if role in ("user", "tool") else None)
        if role in ("system", "developer"):
            if not output:
                system.append(content)
            elif content.strip():
                output.append({"role": "system", "content": content})
            continue
        converted_message = {"role": role, "content": content}
        if role == "assistant" and message.get("tool_calls"):
            converted_message["tool_calls"] = _structured_calls(message["tool_calls"], f"{path}.tool_calls")
        elif role == "tool":
            converted_message["tool_call_id"] = message.get("tool_call_id")
        previous = output[-1] if output else None
        if previous is not None and role != "tool" and previous["role"] == role:
            previous["content"] = join_contents(previous["content"], content, "\n\n")
            if converted_message.get("tool_calls"):
                previous["tool_calls"] = previous.get("tool_calls", []) + converted_message["tool_calls"]
        else:
            output.append(converted_message)
    if not output:
        raise OpenAIError(400, "`messages` needs at least one `user`, `assistant` or `tool` message.",
                          code="invalid_value", parameter="messages")
    try:
        validate_history(output)
    except ValueError as error:
        raise OpenAIError(400, f"`messages`: {error}", code="invalid_value", parameter="messages") from error
    return "\n\n".join(system), output


def _read_positive_integer(body: dict, name: str) -> int | None:
    """Read an optional positive integer.

    @param body Request body.
    @param name Parameter.
    @return Value, or None when absent or null.
    @throws OpenAIError 400 for anything else.
    """
    value = body.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OpenAIError(400, f"`{name}` must be an integer greater than zero.", code="invalid_value", parameter=name)
    return value


def _read_parameters(body: dict, engine: Engine, thinking: bool) -> dict[str, Any]:
    """Validate the parameters shared by both generation routes.

    @param body Request body.
    @param engine Engine of the route.
    @param thinking True when the request starts with thinking on.
    @return Request fields: sampling, `stop` and, when the client gives a limit, `max_tokens`
            (`max_completion_tokens` wins).
    @throws OpenAIError 400 for an invalid value, 500 when the engine cannot give its sampling defaults.
    """
    if _read_positive_integer(body, "n") not in (None, 1):
        raise OpenAIError(400, "`n` must be 1: the server generates a single choice per request.",
                          code="invalid_value", parameter="n")
    max_tokens = _read_positive_integer(body, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = _read_positive_integer(body, "max_tokens")
    try:
        fields = read_sampling(body, engine, thinking, MAX_TEMPERATURE)
    except InvalidParameter as error:
        raise OpenAIError(400, f"`{error.parameter}` {error.rule}.", parameter=error.parameter,
                          code="invalid_type" if error.type_error else "invalid_value") from error
    except EngineDefaultsError as error:
        raise _engine_error(f"Invalid sampling configuration of the engine: {error}") from error
    if max_tokens is not None:
        fields["max_tokens"] = max_tokens
    stop = body.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(item, str) and item for item in stop):
        raise OpenAIError(400, "`stop` must be a string or a list of non-empty strings.", code="invalid_value",
                          parameter="stop")
    if len(stop) > MAX_STOPS:
        raise OpenAIError(400, f"`stop` accepts at most {MAX_STOPS} sequences.", code="invalid_value",
                          parameter="stop")
    fields["stop"] = stop
    return fields


def _read_stream(body: dict) -> tuple[bool, bool]:
    """Read `stream` and `stream_options.include_usage`.

    @param body Request body.
    @return Whether to stream and whether the stream ends with a usage chunk.
    @throws OpenAIError 400 for a wrong type.
    """
    stream = body.get("stream")
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise OpenAIError(400, "`stream` must be a boolean.", code="invalid_type", parameter="stream")
    options = body.get("stream_options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise OpenAIError(400, "`stream_options` must be an object.", code="invalid_type", parameter="stream_options")
    include_usage = options.get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise OpenAIError(400, "`stream_options.include_usage` must be a boolean.", code="invalid_type",
                          parameter="stream_options.include_usage")
    return stream, include_usage


def _translate_tools(body: dict) -> dict[str, Any]:
    """Translate `tools`, `tool_choice` and `parallel_tool_calls`.

    @param body Request body.
    @return `tools`, `tool_choice` and `single_call`, each only when it applies. Empty without tools or
            with `tool_choice: "none"`.
    @throws OpenAIError 400 for malformed tools or choice, or a forced choice of a tool that is not in the list.
    """
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise OpenAIError(400, "`tools` must be a list.", code="invalid_type", parameter="tools")
    list_ = []
    for index, tool in enumerate(tools or []):
        if (not isinstance(tool, dict) or tool.get("type") != "function"
            or not isinstance(tool.get("function"), dict)):
            path = f"tools[{index}]"
            raise OpenAIError(400, f"`{path}` must be `{{\"type\": \"function\", \"function\": {{\"name\": ...}}}}`.",
                              code="invalid_value", parameter=path)
        function = tool["function"]
        list_.append(template_tool(function.get("name"), function.get("description"), function.get("parameters")))
    raw_choice = body.get("tool_choice")
    if raw_choice is None or raw_choice in ("auto", "none"):
        choice = None
    elif raw_choice == "required":
        choice = {"type": "required"}
    elif (isinstance(raw_choice, dict) and raw_choice.get("type") == "function"
          and isinstance(raw_choice.get("function"), dict)):
        choice = {"type": "specific", "name": raw_choice["function"].get("name")}
    else:
        raise OpenAIError(400, "`tool_choice` accepts `none`, `auto`, `required` or "
                          "`{\"type\": \"function\", \"function\": {\"name\": ...}}`.",
                          code="invalid_value", parameter="tool_choice")
    parallel = body.get("parallel_tool_calls")
    if parallel is not None and not isinstance(parallel, bool):
        raise OpenAIError(400, "`parallel_tool_calls` must be a boolean.", code="invalid_type",
                          parameter="parallel_tool_calls")
    fields: dict[str, Any] = {}
    if list_:
        fields["tools"] = list_
    try:
        prepare_tools(fields)
    except ValueError as error:
        raise OpenAIError(400, f"`tools`: {error}", code="invalid_value", parameter="tools") from error
    if raw_choice == "none":
        return {}
    if list_ and parallel is False:
        fields["single_call"] = True
    if choice is not None:
        fields["tool_choice"] = choice
        try:
            prepare_tools(fields)
        except ValueError as error:
            raise OpenAIError(400, f"`tool_choice`: {error}", code="invalid_value", parameter="tool_choice") from error
    return fields


def _thinking_options(body: dict, engine_efforts: tuple[str, ...]) -> dict[str, Any]:
    """Read the thinking options of a chat request.

    @param body Request body.
    @param engine_efforts Efforts of the engine (`Capabilities.thinking_efforts`).
    @return `enable_thinking` and `reasoning_effort` as the template takes them, only the ones given.
    @throws OpenAIError 400 for a wrong type, an effort the engine does not have, an unknown key in
            `chat_template_kwargs`, different values for the same option, or an effort with thinking off.
    @llmdoc Two sources: the body, in the vocabulary of the OpenAI API, and `chat_template_kwargs`, with the raw values of
            the template (null counts as absent). An option given in both must agree.
    """
    from_body: dict[str, str | None] = {"none": None}
    for name, candidates in OPENAI_EFFORTS.items():
        effort = next((candidate for candidate in candidates if candidate in engine_efforts), None)
        if effort is not None:
            from_body[name] = effort
    sources = [("", body, from_body)]
    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            raise OpenAIError(400, "`chat_template_kwargs` must be an object.", code="invalid_type",
                              parameter="chat_template_kwargs")
        unknown_ones = sorted(set(kwargs) - set(TEMPLATE_KWARGS_KEYS))
        if unknown_ones:
            raise OpenAIError(400, "`chat_template_kwargs` only accepts " + ", ".join(TEMPLATE_KWARGS_KEYS) + ".",
                              code="invalid_value", parameter="chat_template_kwargs." + unknown_ones[0])
        sources.append(("chat_template_kwargs.", kwargs, {effort: effort for effort in engine_efforts}))
    options: dict[str, Any] = {}
    for prefix, source, efforts in sources:
        partial_text: dict[str, Any] = {}
        if "enable_thinking" in source:
            if not isinstance(source["enable_thinking"], bool):
                raise OpenAIError(400, f"`{prefix}enable_thinking` must be a boolean.", code="invalid_type",
                                  parameter=prefix + "enable_thinking")
            partial_text["enable_thinking"] = source["enable_thinking"]
        if "reasoning_effort" in source:
            effort = source["reasoning_effort"]
            if not isinstance(effort, str) or effort not in efforts:
                raise OpenAIError(400, f"`{prefix}reasoning_effort` accepts " + ", ".join(efforts) + ".",
                                  code="invalid_value", parameter=prefix + "reasoning_effort")
            if efforts[effort] is None:
                if partial_text.get("enable_thinking") is True:
                    raise OpenAIError(400, f"`{prefix}reasoning_effort` `none` contradicts `enable_thinking` true.",
                                      code="invalid_value", parameter=prefix + "reasoning_effort")
                partial_text["enable_thinking"] = False
            else:
                partial_text["reasoning_effort"] = efforts[effort]
        for key, value in partial_text.items():
            if options.get(key, value) != value:
                raise OpenAIError(400, f"`{prefix}{key}` differs from the value given in the body.",
                                  code="invalid_value", parameter=prefix + key)
            options[key] = value
    if options.get("enable_thinking") is False and "reasoning_effort" in options:
        raise OpenAIError(400, "`reasoning_effort` does not apply when `enable_thinking` is false.",
                          code="invalid_value", parameter="reasoning_effort")
    return options


def _check_in_engine(engine: Engine, request: Request) -> None:
    """Check the request in the engine before the response is opened.

    @param engine Engine of the route.
    @param request Complete request.
    @throws OpenAIError 400 for a refusal or a malformed request; 503 `model_switch_in_progress` during a switch; 500 for
            any other failure.
    """
    try:
        engine.check_request(request)
    except InvalidRequest as refusal:
        raise _refusal_error(refusal.event()) from refusal
    except ModelSwitchInProgress as switch:
        raise _blocked_error(str(switch), isinstance(switch, ServerStopping)) from switch
    except ValueError as error:
        raise OpenAIError(400, f"Invalid request: {error}", code="invalid_value") from error
    except Exception as error:
        raise _engine_error(f"Engine failure: {error}") from error


def _blocked_error(message: str, stopping: bool) -> OpenAIError:
    """Build the 503 of a generation blocked by a model switch or by the stop of the server.

    @param message English message.
    @param stopping True when the server is stopping.
    @return Error.
    """
    return OpenAIError(503, message, kind="server_error",
                       code="server_shutting_down" if stopping else "model_switch_in_progress")


class _Generation:
    """Consumes the events of a generation and keeps what the answer needs."""

    def __init__(self, context: dict, request: Request, stream: bool) -> None:
        """Take the place of the generation in the queue. The engine is only called in `events`.

        @param context Route context.
        @param request Checked request.
        @param stream True for a stream.
        @throws OpenAIError 503 when it is blocked by a switch or by the stop of the server.
        """
        try:
            self.origin = open_generation(context["engine"], request,
                                          None if stream else context.get("client_disconnected"))
        except ModelSwitchInProgress as error:
            raise _blocked_error(str(error), isinstance(error, ServerStopping)) from error
        self.prompt_tokens = 0
        self.reused = 0
        self.output_tokens = 0
        self.metrics: dict[str, Any] = {}
        self.reason: str | None = None
        self._start = 0.0
        self._first_delta: float | None = None
        self._end = 0.0

    def events(self) -> Iterator[dict]:
        """Iterate over the `thinking`, `text`, `tool_call` and `logprobs` events.

        @return Events in the order of the engine; at the end `reason` holds the `finish_reason`.
        @throws OpenAIError 400 for a refusal after the start, 503 for a model switch, 500 for any other failure or a
                generation without `end`.
        """
        try:
            self._start = time.monotonic()
            for event in self.origin:
                kind = event.get("type")
                if kind == "start":
                    self.prompt_tokens = int(event.get("prompt_tokens", 0))
                    self.reused = int(event.get("reused_tokens", 0))
                elif kind in ("thinking", "text", "tool_call", "logprobs"):
                    if self._first_delta is None:
                        self._first_delta = time.monotonic()
                    yield event
                elif kind == "end":
                    self._finish(event)
                    return
                elif kind == "error":
                    message = event.get("message", "no message")
                    if event.get("invalid_request") is True:
                        raise _refusal_error(event)
                    if event.get("model_switch") is True:
                        raise _blocked_error(message, event.get("closing") is True)
                    raise _engine_error(f"Engine error: {message}")
        except OpenAIError:
            raise
        except Exception as error:
            raise _engine_error(f"Engine failure: {error}") from error
        finally:
            self.origin.close()  # the slot is free before the end of the answer is written
        raise _engine_error("The engine ended the generation without the end event.")

    def _finish(self, event: dict) -> None:
        """Keep the result of the `end` event.

        @param event `end` event. `real_engine` adds the setup time to the metrics, and the real cache reuse replaces the
               estimate of `start`.
        @throws OpenAIError 500 for an unknown reason.
        """
        self._end = time.monotonic()
        reason = event.get("reason")
        if reason not in _END_REASON:
            raise _engine_error(f"The engine finished with an unknown reason `{reason}`.")
        self.reason = _END_REASON[reason]
        self.output_tokens = int(event.get("output_tokens", 0))
        self.prompt_tokens, self.reused = resolve_prompt_tokens(self.prompt_tokens, self.reused, event)
        self.metrics = dict(event.get("metrics") or {})
        detail = event.get("real_engine") or {}
        self.metrics.update({name: detail[name] for name in ("setup_ms", "ttft_with_setup_ms") if name in detail})

    def usage(self) -> dict:
        """Build the `usage` object.

        @return Prompt, output and total tokens, with the cached ones in `prompt_tokens_details`.
        """
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.output_tokens,
                "total_tokens": self.prompt_tokens + self.output_tokens,
                "prompt_tokens_details": {"cached_tokens": self.reused}}

    def timings(self) -> dict:
        """Build the `timings` object, compatible with the one of llama.cpp.

        @return `prompt_n`, `cache_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
                `predicted_per_second` and `ttft_ms`.
        @llmdoc Uses the metrics of the engine, which leave out queue and setup; the clock of the server only fills what
                the engine does not report.
        """
        metrics = self.metrics
        new_items = max(0, self.prompt_tokens - self.reused)
        ttft_ms = metrics.get("ttft_ms")
        if ttft_ms is None and self._first_delta is not None:
            ttft_ms = (self._first_delta - self._start) * 1000.0
        prompt_ms = ttft_ms if ttft_ms is not None else 0.0
        prefill = metrics.get("prefill_tok_s")
        if prefill is None and new_items > 0 and prompt_ms > 0:
            prefill = new_items / (prompt_ms / 1000.0)
        decode = metrics.get("decode_tok_s")
        if decode and self.output_tokens > 0:
            output_ms = self.output_tokens / decode * 1000.0
        else:
            duration_ms = metrics.get("duration_ms")
            if duration_ms is None:
                duration_ms = (self._end - self._start) * 1000.0
            output_ms = max(0.0, duration_ms - prompt_ms)
            if decode is None and self.output_tokens > 0 and output_ms > 0:
                decode = self.output_tokens / (output_ms / 1000.0)
        return {
            "prompt_n": new_items,
            "cache_n": self.reused,
            "prompt_ms": round(prompt_ms, 2),
            "predicted_n": self.output_tokens,
            "predicted_ms": round(output_ms, 2),
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "prompt_per_second": round(prefill, 2) if prefill is not None else None,
            "predicted_per_second": round(decode, 2) if decode is not None else None,
        }


def _arguments_or_error(event: dict) -> str:
    """Serialize the arguments of a `tool_call` event.

    @param event `tool_call` event.
    @return JSON string.
    @throws OpenAIError 500 for a non-finite number, which is not valid JSON.
    """
    try:
        return serialize_arguments(event["arguments"])
    except ValueError as error:
        raise _engine_error(f"The arguments of the `{event['name']}` call are not valid JSON: {error}") from error


def _openai_call(event: dict) -> dict:
    """Translate a `tool_call` event into an item of `tool_calls`.

    @param event `tool_call` event.
    @return `{"id", "type": "function", "function": {"name", "arguments"}}`.
    @throws OpenAIError 500, as in `_arguments_or_error`.
    """
    return {"id": CALL_ID_PREFIX + event["id"], "type": "function",
            "function": {"name": event["name"], "arguments": _arguments_or_error(event)}}


def _join(events: list[dict], kind: str) -> str:
    """Concatenate the deltas of one type.

    @param events Events of a generation.
    @param kind `text` or `thinking`.
    @return Concatenated text.
    """
    return "".join(event["delta"] for event in events if event["type"] == kind)


def _chat_stream(generation: _Generation, identifier: str, created: int, include_usage: bool, model: str,
                 extension_key: str) -> Iterator[str]:
    """Produce the SSE blocks of a chat stream.

    @param generation Prepared generation.
    @param identifier Response id.
    @param created Creation time (Unix seconds).
    @param include_usage True to end with a usage chunk and put `usage: null` in the others.
    @param model Active model.
    @param extension_key Key of the metrics extension.
    @return Role, `reasoning_content`, `content` and `tool_calls` deltas in order, finish reason, usage and `[DONE]`. An
            error becomes an error block and ends the stream without `[DONE]`.
    """
    base = {"id": identifier, "object": "chat.completion.chunk", "created": created, "model": model}

    def chunk(delta: dict, reason: str | None = None) -> str:
        """Build a chunk with a single choice.

        @param delta Value of `choices[0].delta`.
        @param reason `finish_reason`, or None before the end.
        @return SSE block.
        """
        body = {**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}]}
        if include_usage:
            body["usage"] = None
        return _sse_block(body)

    yield chunk({"role": "assistant", "content": ""})
    try:
        index = 0
        for event in generation.events():
            if event["type"] == "tool_call":
                call = _openai_call(event)
                arguments = call["function"]["arguments"]
                call["function"] = {**call["function"], "arguments": ""}
                yield chunk({"tool_calls": [{"index": index, **call}]})
                yield chunk({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]})
                index += 1
            elif event.get("delta"):
                field = "reasoning_content" if event["type"] == "thinking" else "content"
                yield chunk({field: event["delta"]})
    except OpenAIError as error:
        yield _sse_block(error.body())
        return
    yield chunk({}, generation.reason)
    if include_usage:
        end = {**base, "choices": [], "usage": generation.usage(), "timings": generation.timings()}
        if generation.metrics:
            end[extension_key] = {"metrics": generation.metrics}
        yield _sse_block(end)
    yield _sse_block("[DONE]")


def chat_completions(context: dict) -> dict:
    """Answer `POST /v1/chat/completions`.

    @param context Route context.
    @return JSON or SSE response.
    @llmdoc Everything is validated before the response is opened, so an invalid request is a JSON 400 even with
            `stream: true`.
    """
    engine = context["engine"]
    try:
        body, model = _read_body(context)
        system, messages = _translate_messages(body.get("messages"), MediaReader(engine))
        variables = _thinking_options(body, engine.capabilities.thinking_efforts)
        tools = _translate_tools(body)
        if "tool_choice" in tools and (variables.get("enable_thinking") is True
                                       or "reasoning_effort" in variables):
            raise OpenAIError(400, "A forced `tool_choice` (`required` or a named function) turns thinking off; "
                              "do not combine it with `enable_thinking: true` or with an effort that turns thinking "
                              "on: use `reasoning_effort: \"none\"` or omit the field.",
                              code="invalid_value", parameter="tool_choice")
        identifier = f"chatcmpl-{uuid.uuid4().hex}"
        request = {"id": identifier, "model": model, "system": system, "messages": messages, **tools}
        if variables:
            request["template_variables"] = variables
        request.update(_read_parameters(body, engine, thinking_active(request, engine.capabilities)))
        stream, include_usage = _read_stream(body)
        _check_in_engine(engine, request)
        generation = _Generation(context, request, stream)
    except OpenAIError as error:
        return _error_response(error)

    created = int(time.time())
    if stream:
        return {"status": 200, "headers": {}, "sse": GenerationStream(
            _chat_stream(generation, identifier, created, include_usage, model, context["brand"].extension_key),
            generation.origin)}
    try:
        events = list(generation.events())
        calls = [_openai_call(event) for event in events if event["type"] == "tool_call"]
    except OpenAIError as error:
        return _error_response(error)
    text = _join(events, "text")
    message = {"role": "assistant", "content": None if calls and not text else text, "refusal": None}
    thinking = _join(events, "thinking")
    if thinking:
        message["reasoning_content"] = thinking
    if calls:
        message["tool_calls"] = calls
    return {"status": 200, "headers": {}, "json": {
        "id": identifier, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": generation.reason}],
        "usage": generation.usage(), "timings": generation.timings()}}


def _legacy_prompt(body: dict, engine: Engine) -> str | list[int]:
    """Read the `prompt` of the legacy completions.

    @param body Request body.
    @param engine Engine of the route.
    @return Text or token ids; a list with a single prompt is accepted.
    @throws OpenAIError 400 for an empty or malformed prompt, several prompts, token ids on an engine without
            `raw_prompt`, or an unsupported option.
    """
    prompt = body.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
        prompt = prompt[0]
    is_ids = (isinstance(prompt, list) and bool(prompt)
              and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in prompt))
    if not isinstance(prompt, str) and not is_ids:
        raise OpenAIError(400, "`prompt` must be a single prompt: a string or a list of token ids.",
                          code="invalid_value", parameter="prompt")
    if is_ids and not engine.capabilities.raw_prompt:
        raise OpenAIError(400, "This engine does not accept token ids in `prompt`; send a string.",
                          code="unsupported_value", parameter="prompt")
    if not prompt and engine.capabilities.raw_prompt:
        raise OpenAIError(400, "`prompt` must not be empty.", code="invalid_value", parameter="prompt")
    if body.get("echo"):
        raise OpenAIError(400, "`echo` is not supported.", code="unsupported_value", parameter="echo")
    if body.get("suffix"):
        raise OpenAIError(400, "`suffix` is not supported.", code="unsupported_value", parameter="suffix")
    if body.get("best_of") not in (None, 1):
        raise OpenAIError(400, "`best_of` must be 1.", code="unsupported_value", parameter="best_of")
    return prompt


def _read_logprobs(body: dict, engine: Engine) -> int | None:
    """Read how many log probabilities per token the client wants from the legacy completions.

    @param body Request body.
    @param engine Engine of the route.
    @return Alternatives per token, or None when the client asks for none.
    @throws OpenAIError 400 for a wrong type, a value out of range or an engine without them.
    @llmdoc `logprobs: N` is the form of this route. `logprobs: true` with `top_logprobs: N`, the form of the chat route, is
            also accepted, because the other local servers accept it here. An integer `logprobs` wins over `top_logprobs`.
    """
    value, parameter = body.get("logprobs"), "logprobs"
    if value is None or value is False:
        return None
    if value is True:
        value, parameter = body.get("top_logprobs"), "top_logprobs"
        if value is None:
            value = 0
    largest = engine.capabilities.max_logprobs
    if not largest:
        raise OpenAIError(400, "This engine does not report `logprobs`.", code="unsupported_value", parameter="logprobs")
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= largest:
        raise OpenAIError(400, f"`{parameter}` must be an integer between 0 and {largest}.", code="invalid_value",
                          parameter=parameter)
    return value


class _LegacyLogprobs:
    """Builds the `logprobs` objects of the legacy completions from the `logprobs` events of the engine."""

    def __init__(self) -> None:
        """Start before the first token."""
        self._offset = 0
        self._waiting: list[dict] = []

    def add(self, event: dict) -> None:
        """Keep the tokens of an event until the next answer block.

        @param event `logprobs` event.
        """
        self._waiting.extend(event["tokens"])

    def take(self) -> dict | None:
        """Build the object of the tokens waiting and forget them.

        @return `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`, or None without waiting tokens.
        @llmdoc `top_logprobs` has the generated token too, so it may have one entry more than asked. Tokens with the same
                text share one entry, the most likely, as in the other servers.
        """
        if not self._waiting:
            return None
        result: dict[str, list] = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        for item in self._waiting:
            best: dict[str, float] = {}
            for text, logprob in [*item["top"], (item["token"], item["logprob"])]:
                best[text] = max(logprob, best.get(text, logprob))
            result["tokens"].append(item["token"])
            result["token_logprobs"].append(item["logprob"])
            result["top_logprobs"].append(best)
            result["text_offset"].append(self._offset)
            self._offset += len(item["token"])
        self._waiting = []
        return result


def _legacy_stream(generation: _Generation, identifier: str, created: int, include_usage: bool, model: str) -> Iterator[str]:
    """Produce the SSE blocks of a legacy completions stream.

    @param generation Prepared generation.
    @param identifier Response id.
    @param created Creation time (Unix seconds).
    @param include_usage True to end with a usage chunk.
    @param model Active model.
    @return `text_completion` chunks and `[DONE]`; errors as in the chat stream. A thinking chunk has an empty `text`. The
            log probabilities of the tokens since the last chunk go with the next one.
    """
    base = {"id": identifier, "object": "text_completion", "created": created, "model": model}
    logprobs = _LegacyLogprobs()

    def chunk(text: str, reason: str | None = None, thinking: str = "") -> str:
        """Build a chunk with a single choice.

        @param text Text.
        @param reason `finish_reason`, or None before the end.
        @param thinking Thinking text; empty adds no field.
        @return SSE block.
        """
        choice = {"index": 0, "text": text, "logprobs": logprobs.take(), "finish_reason": reason}
        if thinking:
            choice["reasoning_content"] = thinking
        return _sse_block({**base, "choices": [choice]})

    try:
        for event in generation.events():
            if event["type"] == "logprobs":
                logprobs.add(event)
            elif event.get("delta"):
                yield (chunk("", thinking=event["delta"]) if event["type"] == "thinking"
                       else chunk(event["delta"]))
    except OpenAIError as error:
        yield _sse_block(error.body())
        return
    yield chunk("", generation.reason)
    if include_usage:
        yield _sse_block({**base, "choices": [], "usage": generation.usage(), "timings": generation.timings()})
    yield _sse_block("[DONE]")


def completions(context: dict) -> dict:
    """Answer `POST /v1/completions`.

    @param context Route context.
    @return JSON or SSE response.
    @llmdoc An engine with `raw_prompt` gets the prompt as it came, without the chat template and with the sampling
            defaults of an answer without thinking. In the others the text goes as a single `user` message, with the
            default thinking of the engine.
    """
    engine = context["engine"]
    try:
        body, model = _read_body(context)
        identifier = f"cmpl-{uuid.uuid4().hex}"
        prompt, wanted_logprobs = _legacy_prompt(body, engine), _read_logprobs(body, engine)
        if engine.capabilities.raw_prompt:
            request = {"id": identifier, "model": model, "prompt": prompt}
            thinking = False
        else:
            request = {"id": identifier, "model": model, "system": "", "messages": [{"role": "user", "content": prompt}]}
            thinking = thinking_active(request, engine.capabilities)
        request.update(_read_parameters(body, engine, thinking))
        if wanted_logprobs is not None:
            request["logprobs"] = wanted_logprobs
        stream, include_usage = _read_stream(body)
        _check_in_engine(engine, request)
        generation = _Generation(context, request, stream)
    except OpenAIError as error:
        return _error_response(error)

    created = int(time.time())
    if stream:
        return {"status": 200, "headers": {}, "sse": GenerationStream(
            _legacy_stream(generation, identifier, created, include_usage, model), generation.origin)}
    try:
        events = list(generation.events())
    except OpenAIError as error:
        return _error_response(error)
    logprobs = _LegacyLogprobs()
    for event in events:
        if event["type"] == "logprobs":
            logprobs.add(event)
    choice = {"index": 0, "text": _join(events, "text"), "logprobs": logprobs.take(), "finish_reason": generation.reason}
    thinking_text = _join(events, "thinking")
    if thinking_text:
        choice["reasoning_content"] = thinking_text
    return {"status": 200, "headers": {}, "json": {
        "id": identifier, "object": "text_completion", "created": created, "model": model, "choices": [choice],
        "usage": generation.usage(), "timings": generation.timings()}}


def models(context: dict) -> dict:
    """Answer `GET /v1/models`.

    @param context Route context.
    @return Models of the switch controller.
    @throws Exception A failure of `state()`, which the core answers with 500: listing a model as active without knowing
            the engine would be a lie.
    """
    items = context["switch"].openai_models(context["engine"].state())
    return {"status": 200, "headers": {}, "json": {
        "object": "list", "data": items}}


def health(context: dict) -> dict:
    """Answer `GET /health`.

    @param context Route context.
    @return 200 with `status`, `engine` (state) and `queue`; 503 when the engine is in error or cannot tell its
            state.
    """
    try:
        state = context["engine"].state()
    except Exception as error:
        return _error_response(OpenAIError(503, f"Engine unavailable: {error}", kind="server_error",
                                           code="engine_unavailable"))
    if state["state"] == "error":
        return _error_response(OpenAIError(503, "The engine is in an error state.", kind="server_error",
                                           code="engine_unavailable"))
    return {"status": 200, "headers": {}, "json": {
        "status": "ok", "engine": state["state"], "queue": state.get("queue")}}


def register_routes(routes: Any) -> None:
    """Register the routes of the OpenAI API.

    @param routes Router with `register(method, path, function)`.
    """
    routes.register("POST", "/v1/chat/completions", chat_completions)
    routes.register("POST", "/v1/completions", completions)
    routes.register("GET", "/v1/models", models)
    routes.register("GET", "/health", health)
