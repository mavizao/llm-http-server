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
`Capabilities.media`. The options of `Media.options` are accepted in the part, inside its `video_url` or `image_url`, and for
every item in `mm_processor_kwargs`; the ones of the part win.

Tools:
- `tools` becomes `tools` (`strict` is accepted and ignored) and is validated even with `tool_choice: "none"`, which
  then drops it. `required` and a named function force the call, which turns thinking off: combining them with
  `enable_thinking: true` or with an effort is a 400.
- `parallel_tool_calls: false` becomes `single_call`: only the first call leaves and the finish reason is still
  `tool_calls`.
- In a stream each call takes two chunks of `delta.tool_calls`: the first with `index`, `id`, `type` and the name, the
  second with the arguments.

Thinking leaves in `reasoning_content`, never in `content` (in legacy completions, in `choices[0].reasoning_content`). An
assistant message sent back with `reasoning_content` (or `reasoning`) gives that same text to an engine with
`Capabilities.thinking_history`.

Sampling: an omitted field takes the default of the engine for the thinking mode of the request. `max_tokens` above the
engine limit is reduced by the engine, not refused.

Several answers: `n`, and `best_of` in legacy completions, run one generation each, up to MAX_CHOICES, through the same queue
as any other request. The generation number I has `seed` + I and the id of the answer with `-I`. `best_of` keeps the `n`
answers with the highest log probability per token, so with `best_of` above `n` a stream only starts to write when every
generation has ended. `usage` counts the prompt once and the output of every generation, and `timings` and the metrics,
which describe a single generation, stay out.

Log probabilities: `logprobs: true` with `top_logprobs` in a chat, `logprobs: N` in legacy completions. They cover every
generated token, in order, so they include the tokens of the thinking, of the calls and of the end.

Parameters without effect: a parameter the engine does not declare is accepted, and the answer names it in the
`x-ignored-parameters` header. History support is independent of the optional HTTP extensions. Engines without
`multiple_choices` accept a single choice. Engines without history or extensions keep the legacy template keys.

Refusals: the request goes through `Engine.check_request` before the response is opened, so a refusal is a JSON 400 even
with `stream: true`. One that only comes after the start is an error block in the stream, without `[DONE]`. During a model
switch the answer is 503 `model_switch_in_progress`.

`user` and unknown fields are accepted and ignored. The `model` of the answer is the active one, whatever name was asked.
The metrics of the engine leave in the last chunk of a chat stream with `stream_options.include_usage`, under the extension
key of the brand; `timings` leaves in every answer with a single generation that carries `usage`.

@package llm_http_server.translators.openai
@llmdoc Streams go through `core.keepalive.GenerationStream`: waiting in the queue or a long prefill does not leave
        the connection silent. The functions without a leading underscore are shared with `translators.responses`.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import uuid
from typing import Any, Iterator

from ..contract import (MEDIA_OPTIONS, REFUSAL_INVALID_CONTENT, REFUSAL_CONTEXT_EXCEEDED, REFUSAL_MEDIA_EXCEEDED,
                        REFUSAL_ENGINE, REFUSAL_VISION_MISSING, Capabilities, MediaError, ServerStopping,
                        ModelSwitchInProgress, Engine, Request, InvalidRequest, thinking_active, resolve_prompt_tokens)
from ..core.keepalive import GenerationStream
from ..core.router_engine import (ModelNotLoadedError, MultiEngineRouter, release_context_leases,
                                  resolve_context_engine)
from ..recovery import EscolhaMultipla
from ..tools import (_defect, _read_json, template_tool, prepare_tools, serialize_arguments, validate_history,
                     politicas_ferramentas)
from . import (OPENAI_EFFORTS, SEED_MAX, SEED_MIN, EngineDefaultsError, InvalidParameter, ignored_headers,
               preparar_historico,
               open_generation, read_sampling, structured_output)
from .media import (AUDIO_REFUSAL, URL_REFUSAL, VIDEO_OPTIONS, MediaReader, Piece, MediaRefusal, check_mime, decode_base64,
                    is_data_uri, is_blocked_url, join_parts, pick_media_options, read_data_uri, read_media_options,
                    file_name, join_contents)

MAX_STOPS = 4
"""Most sequences accepted in `stop`, as in the OpenAI API."""

MAX_TEMPERATURE = 2.0

CALL_ID_PREFIX = "call_"
"""Prefix of the emitted `tool_calls` ids; the engine generates the rest."""

MAX_CHOICES = 16
"""Most generations of a request, in `n` or `best_of`. They all wait in the queue at once, so a larger number would let one
client hold the slots for too long."""

TEMPLATE_KWARGS_KEYS = ("enable_thinking", "reasoning_effort")
"""Keys accepted in `chat_template_kwargs`, with the raw values of the template."""
EXTENDED_KWARGS_KEYS = ("preserve_thinking", "add_vision_id")
"""Optional boolean keys, gated independently by model capabilities."""

LOWEST_LOGPROB = -9999.0
"""Written in place of the logarithm of zero, which JSON does not have, as in the OpenAI API."""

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


def engine_error(message: str) -> OpenAIError:
    """Build the error of an engine failure.

    @param message English message.
    @return 500 `engine_error`.
    """
    return OpenAIError(500, message, kind="server_error", code="engine_error")


def parameter_error(error: InvalidParameter) -> OpenAIError:
    """Write an error of a shared reader in the format of the API.

    @param error Invalid parameter.
    @return 400 that names it.
    """
    return OpenAIError(400, f"`{error.parameter}` {error.rule}.", parameter=error.parameter,
                       code="invalid_type" if error.type_error else "invalid_value")


def refusal_error(event: dict, parameter: str | None = None) -> OpenAIError:
    """Translate a refusal of the engine, before or during the generation.

    @param event `error` event with `invalid_request`.
    @param parameter Path of the refused part, when known.
    @return 400 with the code of the refusal, or 500 for an unknown one.
    """
    message = event.get("message", "no message")
    code = _REFUSAL_CODE.get(event.get("refusal"))
    if code is None:
        return engine_error(f"The engine refused the request with an unknown reason `{event.get('refusal')}`: {message}")
    return OpenAIError(400, f"Request refused by the engine: {message}", code=code, parameter=parameter)


def error_response(error: OpenAIError) -> dict:
    """Build the route response of an error.

    @param error Error.
    @return Response in the format of the core.
    """
    return {"status": error.status, "headers": {}, "json": error.body()}


def sse_block(data: Any) -> str:
    """Format a complete SSE block. The OpenAI API uses only `data:` lines.

    @param data JSON value, or the literal string `[DONE]`.
    @return Block ended by an empty line.
    """
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return f"data: {text}\n\n"


def read_body(context: dict) -> tuple[dict, str]:
    """Read the body, resolve `context["engine"]` for `model` and check the requested model.

    @param context Route context.
    @return Body and id of the resolved active model.
    @throws OpenAIError 400 when the body is not an object or `model` is not a string; 404 `model_not_found` when the
            router or switch controller refuses the model; 503 when the model is being loaded or replaced.
    """
    body = context.get("body")
    if not isinstance(body, dict):
        raise OpenAIError(400, "The request body must be a JSON object.", code="invalid_body")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise OpenAIError(400, "`model` must be a string.", code="invalid_type", parameter="model")
    try:
        engine = resolve_context_engine(context, model)
    except ModelNotLoadedError as not_loaded:
        raise OpenAIError(404, str(not_loaded), code="model_not_found") from not_loaded
    except ModelSwitchInProgress as switch_busy:
        raise _blocked_error(str(switch_busy), isinstance(switch_busy, ServerStopping)) from switch_busy
    state = engine.model_metadata()
    if (context.get('headers') or {}).get('x-exact-model') == '1':
        # The browser binds replay consent to the selected route, not a fallback or an alias.
        raiz = context['_root_engine']
        if isinstance(raiz, MultiEngineRouter):
            corresponde = raiz.loaded_queues().get(model) is engine.queue
        else:
            ativo = state.get('active_model') or {}
            corresponde = model == (ativo.get('id') or state.get('model') or state.get('model_name'))
        if not model or not corresponde:
            raise OpenAIError(409, 'The selected model changed. Refresh the model list before sending again.',
                              code='model_changed', parameter='model')
    refusal = context["switch"].refuse_model(model, state) if model is not None else None
    if refusal is not None:
        raise OpenAIError(404, refusal, code="model_not_found")
    return body, state["model"]


def _read_pdf(part: dict, reader: MediaReader) -> Piece:
    """Read a `file` or `input_file` part, with the fields in it or inside `file`.

    @param part Content part.
    @param reader Media of the request.
    @return Text of the PDF, or a `media` part when it has scanned pages.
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
    return reader.pdf(mime, raw, name, "PDF", pick_media_options(file, part))


def _read_media_part(part: dict, reader: MediaReader) -> Piece:
    """Read an image, video or file part.

    @param part Content part, with `type` in _MEDIA_PARTS.
    @param reader Media of the request.
    @return `media` part, or the text of a PDF.
    @throws MediaRefusal, MediaError or InvalidRequest.
    """
    kind = part["type"]
    if kind in ("file", "input_file"):
        return _read_pdf(part, reader)
    if kind == "image":
        raise MediaRefusal("use `image_url` or `input_image` for images")
    if kind in ("video_url", "video"):
        origin = part["video_url"] if part.get("video_url") is not None else part.get("video")
        return reader.data_uri(origin.get("url") if isinstance(origin, dict) else origin, "video",
                               pick_media_options(origin, part))
    origin = part.get("image_url")
    options = pick_media_options(origin, part)
    if kind == "input_image" and origin is None:
        data = part.get("b64_json")
        if data is None:
            raise MediaRefusal("`input_image` requires `image_url` or `b64_json`")
        if not (is_data_uri(data) or is_blocked_url(data)):
            return reader.to_base64(data, part.get("mime_type") or part.get("media_type") or "image/png", "image", options)
        origin = data
    return reader.data_uri(origin.get("url") if isinstance(origin, dict) else origin, "image", options)


def translate_media_part(part: dict, path: str, reader: MediaReader) -> Piece:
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
        raise refusal_error(refusal.event(), path) from refusal
    except ModelSwitchInProgress as switch:
        raise _blocked_error(str(switch), isinstance(switch, ServerStopping)) from switch
    except Exception as error:
        raise engine_error(f"Engine failure while preparing media: {type(error).__name__}: {error}") from error


def read_content(content: Any, parameter: str, accept_null: bool = False,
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
            pieces.append(translate_media_part(part, path, reader))
        elif kind in ("input_audio", "audio"):
            raise OpenAIError(400, f"`{path}`: {AUDIO_REFUSAL}.", code="unsupported_content", parameter=path)
        else:
            raise OpenAIError(400, f"`{path}`: unknown part type `{kind}`.", code="invalid_value",
                              parameter=path)
    return join_parts(pieces, "")


def ler_argumentos_historicos(argumentos: Any, campo: str) -> dict:
    """Read a historical call without hiding duplicate keys or rounding numbers."""
    try:
        objeto = {} if argumentos is None or argumentos == "" else _read_json(argumentos)
    except (TypeError, ValueError):
        objeto = None
    if not isinstance(objeto, dict):
        raise OpenAIError(400, f"`{campo}` must be a JSON string of an object.", code="invalid_value", parameter=campo)
    defeito = _defect(objeto)
    if defeito is not None:
        motivo = f"invalid Unicode: {defeito}" if defeito.startswith("an unpaired Unicode surrogate") else f"contains {defeito}"
        raise OpenAIError(400, f"`{campo}` {motivo}.", code="invalid_value", parameter=campo)
    return objeto


def structured_calls(calls: Any, parameter: str) -> list[dict]:
    """Translate the `tool_calls` of an assistant message.

    @param calls Value of `tool_calls`.
    @param parameter Path of the field, for the message.
    @return `[{"id", "name", "arguments": dict}]`. Absent or empty `arguments` count as an empty object.
    @throws OpenAIError 400 for a malformed call or invalid arguments.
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
        arguments = ler_argumentos_historicos(call["function"].get("arguments"), f"{path}.function.arguments")
        output.append({"id": call.get("id"), "name": call["function"].get("name"), "arguments": arguments})
    return output


def _history_thinking(message: dict, path: str, capabilities: Capabilities, ignored: list[str] | None) -> str:
    """Read the thinking of an assistant message of the history.

    @param message Assistant message.
    @param path Path of the message, for the error.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the name of the field when the engine does not take it.
    @return Text of `reasoning_content` or, without it, of `reasoning`; empty when there is none, or for an engine without
            `thinking_history`.
    @throws OpenAIError 400 for a value that is not a string.
    """
    nomes = [nome for nome in ('reasoning_content', 'reasoning') if message.get(nome) not in (None, '')]
    if not nomes:
        return ''
    if ignored is not None:
        ignorados = nomes[1:] if capabilities.thinking_history else nomes
        ignored.extend(f'messages.{nome}' for nome in ignorados)
    if not capabilities.thinking_history:
        return ''
    name = nomes[0]
    if not isinstance(message[name], str):
        raise OpenAIError(400, f"`{path}.{name}` must be a string.", code="invalid_type", parameter=f"{path}.{name}")
    return message[name]


def translate_messages(messages: Any, reader: MediaReader, ignored: list[str] | None = None) -> tuple[str, list[dict]]:
    """Translate `messages`.

    @param messages Value of `messages`.
    @param reader Media of the request.
    @param ignored List that receives the names of the fields the engine does not take.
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
        if ignored is not None:
            if message.get('name') is not None:
                ignored.append('messages.name')
            if message.get('reasoning_details'):
                ignored.append('messages.reasoning_details')
        if role not in _ACCEPTED_ROLES:
            raise OpenAIError(400, f"Invalid `{path}.role`: `{role}`. Accepted: {', '.join(_ACCEPTED_ROLES)}.",
                              code="invalid_value", parameter=f"{path}.role")
        content = read_content(message.get("content"), f"{path}.content", accept_null=role == "assistant",
                                reader=reader if role in ("user", "tool") else None)
        if role in ("system", "developer"):
            if not output:
                system.append(content)
            elif content.strip():
                output.append({"role": "system", "content": content})
            continue
        converted_message = {"role": role, "content": content}
        if role == "assistant" and message.get("tool_calls"):
            converted_message["tool_calls"] = structured_calls(message["tool_calls"], f"{path}.tool_calls")
        elif role == "tool":
            converted_message["tool_call_id"] = message.get("tool_call_id")
        thinking = _history_thinking(message, path, reader.capabilities, ignored) if role == "assistant" else ""
        if thinking:
            converted_message["thinking"] = thinking
        previous = output[-1] if output else None
        if previous is not None and role != "tool" and previous["role"] == role:
            previous["content"] = join_contents(previous["content"], content, "\n\n")
            if converted_message.get("tool_calls"):
                previous["tool_calls"] = previous.get("tool_calls", []) + converted_message["tool_calls"]
            if thinking:
                previous["thinking"] = f"{previous['thinking']}\n\n{thinking}" if "thinking" in previous else thinking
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


def read_positive_integer(body: dict, name: str) -> int | None:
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


def _read_choices(body: dict, capabilities: Capabilities) -> int:
    """Read `n`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @return Choices of the answer.
    @throws OpenAIError 400 above MAX_CHOICES, or above 1 without `multiple_choices`.
    """
    choices = read_positive_integer(body, "n") or 1
    if choices > 1 and 'multiple_choices' not in capabilities.recursos_http:
        raise OpenAIError(400, "`n` must be 1: the server generates a single choice per request.",
                          code="invalid_value", parameter="n")
    if choices > MAX_CHOICES:
        raise OpenAIError(400, f"`n` must be at most {MAX_CHOICES}.", code="invalid_value", parameter="n")
    return choices


def _limite_logprobs_completions(capabilities: Capabilities) -> int:
    """Completions may use either a raw prompt or the engine's chat tokenizer."""
    return capabilities.max_logprobs if capabilities.raw_prompt or 'chat_logprobs' in capabilities.recursos_http else 0


def _read_best_of(body: dict, capabilities: Capabilities, choices: int) -> int:
    """Read `best_of`, already checked by `_legacy_prompt` without `multiple_choices`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param choices Value of `n`.
    @return Generations to run, at least `choices`.
    @throws OpenAIError 400 below `n`, above MAX_CHOICES, or above `n` for an engine without log probabilities, which are
            what tells the best answers.
    """
    best_of = read_positive_integer(body, "best_of") if 'multiple_choices' in capabilities.recursos_http else None
    if best_of is None or best_of == choices:
        return choices
    if best_of < choices:
        raise OpenAIError(400, f"`best_of` must be greater than or equal to `n`, which is {choices}.", code="invalid_value",
                          parameter="best_of")
    if best_of > MAX_CHOICES:
        raise OpenAIError(400, f"`best_of` must be at most {MAX_CHOICES}.", code="invalid_value", parameter="best_of")
    if not _limite_logprobs_completions(capabilities):
        raise OpenAIError(400, "`best_of` greater than `n` needs an engine that reports `logprobs`, and this one does not.",
                          code="unsupported_value", parameter="best_of")
    return best_of


def read_response_format(body: dict, capabilities: Capabilities, ignored: list[str] | None = None) -> dict[str, Any] | None:
    """Read `response_format`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives `response_format` when the engine does not obey the format.
    @return `response_format` of the contract, or None, as in `structured_output`.
    @throws OpenAIError 400 for an invalid format.
    """
    name = "response_format"
    value = body.get(name)
    path = name
    if capabilities.extended and isinstance(value, dict) and value.get("type") == "json_schema":
        path = f"{name}.json_schema"
        if not isinstance(value.get("json_schema"), dict):
            raise OpenAIError(400, f"`{path}` must be an object with `name` and `schema`.", code="invalid_type",
                              parameter=path)
        value = {**value["json_schema"], "type": "json_schema"}
    unused: list[str] = []
    try:
        output = structured_output(value, path, capabilities, unused)
    except InvalidParameter as error:
        raise parameter_error(error) from error
    if unused and ignored is not None:
        ignored.append(name)
    return output


def read_media_kwargs(body: dict, capabilities: Capabilities, ignored: list[str] | None = None) -> dict[str, Any]:
    """Read `mm_processor_kwargs`, the media options of every item of the request.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names the engine has no use for.
    @return Options for `MediaReader`.
    @throws OpenAIError 400 for a wrong type, an unknown key or an invalid value.
    """
    name = "mm_processor_kwargs"
    kwargs = body.get(name)
    if kwargs is None or kwargs == {}:
        return {}
    unused = [] if ignored is None else ignored
    if 'media_options' not in capabilities.recursos_http:
        unused.append(name)
        return {}
    if not isinstance(kwargs, dict):
        raise OpenAIError(400, f"`{name}` must be an object.", code="invalid_type", parameter=name)
    unknown_ones = sorted(set(kwargs) - set(MEDIA_OPTIONS))
    if unknown_ones:
        raise OpenAIError(400, f"`{name}` only accepts {', '.join(MEDIA_OPTIONS)}.", code="invalid_value",
                          parameter=f"{name}.{unknown_ones[0]}")
    try:
        options = read_media_options(kwargs)
    except MediaRefusal as refusal:
        raise OpenAIError(400, f"`{name}`: {refusal}.", code="invalid_value", parameter=name) from refusal
    if "video" not in capabilities.media:
        unused.extend(f"{name}.{option}" for option in VIDEO_OPTIONS if option in options)
    return options


def read_parameters(body: dict, engine: Engine, thinking: bool, ignored: list[str] | None = None) -> dict[str, Any]:
    """Validate the parameters shared by the generation routes.

    @param body Request body.
    @param engine Engine of the route.
    @param thinking True when the request starts with thinking on.
    @param ignored List that receives the names of the parameters the engine does not declare.
    @return Request fields: sampling, `stop` and, when the client gives a limit, `max_tokens`
            (`max_completion_tokens` wins).
    @throws OpenAIError 400 for an invalid value, 500 when the engine cannot give its sampling defaults.
    """
    max_tokens = read_positive_integer(body, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = read_positive_integer(body, "max_tokens")
    try:
        fields = read_sampling(body, engine, thinking, MAX_TEMPERATURE, ignored)
    except InvalidParameter as error:
        raise parameter_error(error) from error
    except EngineDefaultsError as error:
        raise engine_error(f"Invalid sampling configuration of the engine: {error}") from error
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


def read_stream(body: dict) -> tuple[bool, bool]:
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


def translate_tools(body: dict) -> dict[str, Any]:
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


def thinking_options(body: dict, capabilities: Capabilities, ignored: list[str] | None = None) -> dict[str, Any]:
    """Read the thinking options and the other template variables of a chat request.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names of the variables that have no effect in this engine.
    @return `enable_thinking`, `reasoning_effort`, `preserve_thinking` and `add_vision_id` as the template takes them, only
            the ones given.
    @throws OpenAIError 400 for a wrong type, an effort the engine does not have, an unknown key in
            `chat_template_kwargs`, different values for the same option, or an effort with thinking off.
    @llmdoc Two sources: the body, in the vocabulary of the OpenAI API, and `chat_template_kwargs`, with the raw values of
            the template (null counts as absent). An option given in both must agree. The keys of EXTENDED_KWARGS_KEYS only
            come in `chat_template_kwargs`. The effort `none`, in the body, turns thinking off, and so does `off`, the name
            some templates give it, in both sources of an `extended` engine. `preserve_thinking` needs `thinking_history`
            and `add_vision_id` needs media.
    """
    engine_efforts = capabilities.thinking_efforts
    extensoes = capabilities.extended or capabilities.thinking_history or capabilities.http_features is not None
    template_keys = TEMPLATE_KWARGS_KEYS + (EXTENDED_KWARGS_KEYS if extensoes else ())
    off: dict[str, str | None] = {"off": None} if capabilities.extended else {}
    from_body: dict[str, str | None] = {"none": None, **off}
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
        unknown_ones = sorted(set(kwargs) - set(template_keys))
        if unknown_ones:
            raise OpenAIError(400, "`chat_template_kwargs` only accepts " + ", ".join(template_keys) + ".",
                              code="invalid_value", parameter="chat_template_kwargs." + unknown_ones[0])
        sources.append(("chat_template_kwargs.", kwargs, {**{effort: effort for effort in engine_efforts}, **off}))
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
                    raise OpenAIError(400, f"`{prefix}reasoning_effort` `{effort}` contradicts `enable_thinking` true.",
                                      code="invalid_value", parameter=prefix + "reasoning_effort")
                partial_text["enable_thinking"] = False
            else:
                partial_text["reasoning_effort"] = efforts[effort]
        for key, value in partial_text.items():
            if options.get(key, value) != value:
                raise OpenAIError(400, f"`{prefix}{key}` differs from the value given in the body.",
                                  code="invalid_value", parameter=prefix + key)
            options[key] = value
    if (body.get('thinking_budget') == 0 and capabilities.http_features is not None
            and 'thinking_budget' in capabilities.recursos_http):
        if options.get('enable_thinking') is True or 'reasoning_effort' in options:
            raise OpenAIError(400, '`thinking_budget: 0` conflicts with explicitly enabled thinking.',
                              code='invalid_value', parameter='thinking_budget')
        options['enable_thinking'] = False
    if options.get("enable_thinking") is False and "reasoning_effort" in options:
        raise OpenAIError(400, "`reasoning_effort` does not apply when `enable_thinking` is false.",
                          code="invalid_value", parameter="reasoning_effort")
    for name, supported in zip(EXTENDED_KWARGS_KEYS, (capabilities.thinking_history, 'add_vision_id' in capabilities.recursos_http)):
        if name not in (kwargs or {}):
            continue
        path = f"chat_template_kwargs.{name}"
        if not isinstance(kwargs[name], bool):
            raise OpenAIError(400, f"`{path}` must be a boolean.", code="invalid_type", parameter=path)
        if supported:
            options[name] = kwargs[name]
        elif ignored is not None:
            ignored.append(path)
    return options


def check_in_engine(engine: Engine, request: Request) -> None:
    """Check the request in the engine before the response is opened.

    @param engine Engine of the route.
    @param request Complete request.
    @throws OpenAIError 400 for a refusal or a malformed request; 503 `model_switch_in_progress` during a switch; 500 for
            any other failure.
    """
    try:
        engine.check_request(request)
    except InvalidRequest as refusal:
        raise refusal_error(refusal.event()) from refusal
    except ModelNotLoadedError as not_loaded:
        raise OpenAIError(404, str(not_loaded), code="model_not_found") from not_loaded
    except ModelSwitchInProgress as switch:
        raise _blocked_error(str(switch), isinstance(switch, ServerStopping)) from switch
    except ValueError as error:
        raise OpenAIError(400, f"Invalid request: {error}", code="invalid_value") from error
    except Exception as error:
        raise engine_error(f"Engine failure: {error}") from error


def _blocked_error(message: str, stopping: bool) -> OpenAIError:
    """Build the 503 of a generation blocked by a model switch or by the stop of the server.

    @param message English message.
    @param stopping True when the server is stopping.
    @return Error.
    """
    return OpenAIError(503, message, kind="server_error",
                       code="server_shutting_down" if stopping else "model_switch_in_progress")


class Generation:
    """Consumes the events of a generation and keeps what the answer needs."""

    def __init__(self, context: dict, request: Request, stream: bool) -> None:
        """Take the place of the generation in the queue. The engine is only called in `events`.

        @param context Route context.
        @param request Checked request.
        @param stream True for a stream.
        @throws OpenAIError 503 when it is blocked by a switch or by the stop of the server.
        """
        try:
            self.origin = open_generation(context['engine'], request, context.get('client_disconnected'))
        except ModelNotLoadedError as not_loaded:
            raise OpenAIError(404, str(not_loaded), code="model_not_found") from not_loaded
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
                    if event.get('reason') == 'invalid_tool_call':
                        raise OpenAIError(422, message, 'model_output_error', code='invalid_tool_call')
                    if event.get("invalid_request") is True:
                        raise refusal_error(event)
                    if event.get("model_switch") is True:
                        raise _blocked_error(message, event.get("closing") is True)
                    raise engine_error(f"Engine error: {message}")
        except OpenAIError:
            raise
        except Exception as error:
            raise engine_error(f"Engine failure: {error}") from error
        finally:
            self.origin.close()  # the slot is free before the end of the answer is written
        raise engine_error("The engine ended the generation without the end event.")

    def _finish(self, event: dict) -> None:
        """Keep the result of the `end` event.

        @param event `end` event. `real_engine` adds the setup time to the metrics, and the real cache reuse replaces the
               estimate of `start`.
        @throws OpenAIError 500 for an unknown reason.
        """
        self._end = time.monotonic()
        reason = event.get("reason")
        if reason not in _END_REASON:
            raise engine_error(f"The engine finished with an unknown reason `{reason}`.")
        self.reason = _END_REASON[reason]
        self._multiple_attempts = bool(event.get('multiple_attempts'))
        self.output_tokens = int(event.get("output_tokens", 0))
        self.visible_output_tokens = int(event.get('visible_output_tokens', self.output_tokens))
        self.prompt_tokens, self.reused = resolve_prompt_tokens(self.prompt_tokens, self.reused, event)
        self.metrics = dict(event.get("metrics") or {})
        detail = event.get("real_engine") or {}
        self.metrics.update({name: detail[name] for name in ("setup_ms", "ttft_with_setup_ms") if name in detail})

    def usage(self) -> dict:
        """Build the `usage` object.

        @return Prompt, output and total tokens, with the cached ones in `prompt_tokens_details`.
        """
        usage = {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.output_tokens,
                 "total_tokens": self.prompt_tokens + self.output_tokens,
                 "prompt_tokens_details": {"cached_tokens": self.reused}}
        medido = self.metrics.get('reasoning_tokens')
        if type(medido) is int and 0 <= medido <= self.output_tokens:
            usage['completion_tokens_details'] = {'reasoning_tokens': medido}
        return usage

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
        if self._multiple_attempts:
            # Public TTFT includes discarded generations; it is not a prefill duration.
            return {'prompt_n': new_items, 'cache_n': self.reused, 'predicted_n': self.output_tokens,
                    'ttft_ms': round(ttft_ms, 2) if ttft_ms is not None else None,
                    'prompt_ms': None, 'predicted_ms': None, 'prompt_per_second': None, 'predicted_per_second': None}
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


def _numbered_request(request: Request, index: int) -> Request:
    """Build the request of one generation out of several.

    @param request Checked request.
    @param index Number of the generation, from 0.
    @return Copy with its own id and, when the client gives a `seed`, its own seed, so the answers differ and the whole
            request can still be repeated. The first one is the request as it came.
    """
    if index == 0:
        return request
    numbered = {**request, "id": f"{request['id']}-{index}"}
    if "seed" in request:
        numbered["seed"] = (request["seed"] - SEED_MIN + index) % (SEED_MAX - SEED_MIN + 1) + SEED_MIN
    return numbered


class Choices:
    """Generations of one request, one per choice, run at the same time as far as the slots of the engine allow.

    @llmdoc Each generation has its own place in the queue, taken before the response is opened. A single one runs in the
            thread that reads the events; with more, each has a thread, because reading a generation waits for its slot.
            Has the `cancel` and `close` `core.keepalive.GenerationStream` needs.
    """

    def __init__(self, context: dict, request: Request, stream: bool, count: int = 1) -> None:
        """Take the places in the queue.

        @param context Route context.
        @param request Checked request.
        @param stream True for a stream.
        @param count Generations.
        @throws OpenAIError 503, as in `Generation`; the places already taken are given back.
        """
        self.generations: list[Generation] = []
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        try:
            for index in range(count):
                escolha = _numbered_request(request, index)
                if count > 1 and request.get('tools'):
                    escolha = EscolhaMultipla(escolha)
                self.generations.append(Generation(context, escolha, stream))
        except OpenAIError:
            self.close()
            raise

    def cancel(self) -> None:
        """Take the generations that still wait for a slot out of the queue. The others stop at their next event."""
        self._stop.set()
        for generation in self.generations:
            cancel = getattr(generation.origin, "cancel", None)
            if cancel is not None:
                cancel()

    def close(self) -> None:
        """End every generation and give the places back. Safe to call twice."""
        self.cancel()
        for thread in self._threads:
            thread.join()
        for generation in self.generations:
            generation.origin.close()

    def _run(self, index: int, deliveries: queue.SimpleQueue) -> None:
        """Read one generation in its thread.

        @param index Number of the generation.
        @param deliveries Queue that receives (index, event) and, always last, (index, error or None).
        """
        error: OpenAIError | None = None
        events = self.generations[index].events()
        try:
            for event in events:
                if self._stop.is_set():
                    break
                deliveries.put((index, event))
        except OpenAIError as failure:
            error = failure
        finally:
            events.close()
            deliveries.put((index, error))

    def events(self) -> Iterator[tuple[int, dict]]:
        """Iterate over the events of every generation, as they come.

        @return Pairs of choice and event, as in `Generation.events`. The last event of each choice is
                `{"type": "finish", "reason": finish_reason}`.
        @throws OpenAIError The first failure, which ends the other generations too.
        """
        if len(self.generations) == 1:
            generation = self.generations[0]
            for event in generation.events():
                yield 0, event
            yield 0, {"type": "finish", "reason": generation.reason}
            return
        deliveries: queue.SimpleQueue = queue.SimpleQueue()
        try:
            for index in range(len(self.generations)):
                thread = threading.Thread(target=self._run, args=(index, deliveries), name=f"choice-{index}", daemon=True)
                thread.start()
                self._threads.append(thread)
            running = len(self.generations)
            while running:
                index, item = deliveries.get()
                if self._stop.is_set():
                    return
                if isinstance(item, OpenAIError):
                    raise item
                if item is None:
                    running -= 1
                    item = {"type": "finish", "reason": self.generations[index].reason}
                yield index, item
        finally:
            self.close()

    def best(self, count: int) -> Iterator[tuple[int, dict]]:
        """Run every generation to the end and iterate over the best ones.

        @param count Choices to keep.
        @return Pairs as in `events`, one choice after the other, the highest log probability per token first.
        @throws OpenAIError As in `events`.
        """
        outputs = _by_choice(self.events(), len(self.generations))

        def score(events: list[dict]) -> float:
            """Average the log probabilities of a generation; one without a finite average comes last."""
            values = [token["logprob"] for event in events if event["type"] == "logprobs" for token in event["tokens"]]
            average = sum(values) / len(values) if values else -math.inf
            return average if math.isfinite(average) else -math.inf

        for index, events in enumerate(sorted(outputs, key=score, reverse=True)[:count]):
            for event in events:
                yield index, event

    def usage(self) -> dict:
        """Build the `usage` object.

        @return As in `Generation.usage`. As in the OpenAI API, the prompt counts once and the output is the sum of every
                generation, the ones `best` left out included.
        """
        usage = self.generations[0].usage()
        output_tokens = sum(generation.output_tokens for generation in self.generations)
        if len(self.generations) > 1 and 'completion_tokens_details' in usage:
            detalhes = [g.usage().get('completion_tokens_details') for g in self.generations]
            if all(detalhes):
                usage['completion_tokens_details'] = {'reasoning_tokens': sum(d['reasoning_tokens'] for d in detalhes)}
            else:
                usage.pop('completion_tokens_details')
        return {**usage, "completion_tokens": output_tokens, "total_tokens": usage["prompt_tokens"] + output_tokens}

    def accounting(self) -> dict:
        """Build the fields of the end of an answer.

        @return `usage` and, for a single generation, `timings`.
        """
        if len(self.generations) > 1:
            return {"usage": self.usage()}
        return {"usage": self.usage(), "timings": self.generations[0].timings()}


def _by_choice(events: Iterator[tuple[int, dict]], choices: int) -> list[list[dict]]:
    """Separate the events of each choice.

    @param events Pairs of choice and event, read to the end.
    @param choices Number of choices.
    @return Events of each choice, in order.
    """
    outputs: list[list[dict]] = [[] for _ in range(choices)]
    for index, event in events:
        outputs[index].append(event)
    return outputs


def chat_logprobs(tokens: list[dict]) -> list[dict]:
    """Translate log probabilities to the form of the chat route.

    @param tokens Items of `logprobs` events.
    @return Items of `logprobs.content`: `token`, `logprob`, `bytes` and `top_logprobs`. `bytes` is null for a token that is
            not valid UTF-8 by itself, whose bytes the engine does not report.
    """
    def entry(text: str, logprob: float) -> dict:
        """Build the fields common to a token and to an alternative."""
        return {"token": text, "logprob": max(LOWEST_LOGPROB, logprob),
                "bytes": None if "\ufffd" in text else list(text.encode("utf-8", errors="replace"))}

    return [{**entry(item['token'], item['logprob']), **({'forced': True} if item.get('forced') else {}),
             'top_logprobs': [entry(text, value) for text, value in item['top']]} for item in tokens]


def _logprobs_object(tokens: list[dict]) -> dict:
    """Build the `logprobs` object of a chat choice from the items of `logprobs` events."""
    return {"content": chat_logprobs(tokens), "refusal": None}


def arguments_or_error(event: dict) -> str:
    """Serialize the arguments of a `tool_call` event.

    @param event `tool_call` event.
    @return JSON string.
    @throws OpenAIError 500 for a non-finite number, which is not valid JSON.
    """
    try:
        return serialize_arguments(event["arguments"])
    except ValueError as error:
        raise engine_error(f"The arguments of the `{event['name']}` call are not valid JSON: {error}") from error


def openai_call(event: dict) -> dict:
    """Translate a `tool_call` event into an item of `tool_calls`.

    @param event `tool_call` event.
    @return `{"id", "type": "function", "function": {"name", "arguments"}}`.
    @throws OpenAIError 500, as in `arguments_or_error`.
    """
    return {"id": CALL_ID_PREFIX + event["id"], "type": "function",
            "function": {"name": event["name"], "arguments": arguments_or_error(event)}}


def join_deltas(events: list[dict], kind: str) -> str:
    """Concatenate the deltas of one type.

    @param events Events of a generation.
    @param kind `text` or `thinking`.
    @return Concatenated text.
    """
    return "".join(event["delta"] for event in events if event["type"] == kind)


def _chat_stream(choices: Choices, identifier: str, created: int, include_usage: bool, model: str,
                 extension_key: str, with_logprobs: bool) -> Iterator[str]:
    """Produce the SSE blocks of a chat stream.

    @param choices Prepared generations.
    @param identifier Response id.
    @param created Creation time (Unix seconds).
    @param include_usage True to end with a usage chunk and put `usage: null` in the others.
    @param model Active model.
    @param extension_key Key of the metrics extension.
    @param with_logprobs True when the client asked for log probabilities. The ones of the tokens since the last chunk of a
           choice go with its next one.
    @return Role, `reasoning_content`, `content` and `tool_calls` deltas in order and the finish reason of each choice, usage
            and `[DONE]`. The chunks of different choices come interleaved. An error becomes an error block and ends the
            stream without `[DONE]`.
    """
    base = {"id": identifier, "object": "chat.completion.chunk", "created": created, "model": model}
    total = len(choices.generations)
    waiting: list[list[dict]] = [[] for _ in range(total)]
    calls = [0] * total

    def chunk(index: int, delta: dict, reason: str | None = None) -> str:
        """Build a chunk with a single choice.

        @param index Number of the choice.
        @param delta Value of `choices[0].delta`.
        @param reason `finish_reason`, or None before the end.
        @return SSE block.
        """
        tokens, waiting[index] = waiting[index], []
        body = {**base, "choices": [{"index": index, "delta": delta, "logprobs": _logprobs_object(tokens) if tokens else None,
                                     "finish_reason": reason}]}
        if include_usage:
            body["usage"] = None
        return sse_block(body)

    for index in range(total):
        yield chunk(index, {"role": "assistant", "content": ""})
    try:
        for index, event in choices.events():
            if event["type"] == "tool_call":
                call = openai_call(event)
                arguments = call["function"]["arguments"]
                call["function"] = {**call["function"], "arguments": ""}
                yield chunk(index, {"tool_calls": [{"index": calls[index], **call}]})
                yield chunk(index, {"tool_calls": [{"index": calls[index], "function": {"arguments": arguments}}]})
                calls[index] += 1
            elif event["type"] == "logprobs":
                if with_logprobs:
                    waiting[index].extend(event["tokens"])
            elif event["type"] == "finish":
                yield chunk(index, {}, event["reason"])
            elif event.get("delta"):
                field = "reasoning_content" if event["type"] == "thinking" else "content"
                yield chunk(index, {field: event["delta"]})
    except OpenAIError as error:
        yield sse_block(error.body())
        return
    if include_usage:
        end = {**base, "choices": [], **choices.accounting()}
        if total == 1 and choices.generations[0].metrics:
            end[extension_key] = {"metrics": choices.generations[0].metrics}
        yield sse_block(end)
    yield sse_block("[DONE]")


def _read_chat_logprobs(body: dict, capabilities: Capabilities, ignored: list[str]) -> int | None:
    """Read `logprobs` and `top_logprobs` of a chat request.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names when the engine does not report log probabilities in a chat.
    @return Alternatives per token, or None when the client asks for none.
    @throws OpenAIError 400 for a wrong type, a value out of range, or `top_logprobs` without `logprobs`.
    """
    wanted, top = body.get("logprobs"), body.get("top_logprobs")
    if 'chat_logprobs' not in capabilities.recursos_http:
        ignored.extend(name for name, value in (("logprobs", wanted), ("top_logprobs", top)) if value)
        return None
    if wanted is not None and not isinstance(wanted, bool):
        raise OpenAIError(400, "`logprobs` must be a boolean.", code="invalid_type", parameter="logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= capabilities.max_logprobs):
        raise OpenAIError(400, f"`top_logprobs` must be an integer between 0 and {capabilities.max_logprobs}.",
                          code="invalid_value", parameter="top_logprobs")
    if not wanted:
        if top:
            raise OpenAIError(400, "`top_logprobs` needs `logprobs` true.", code="invalid_value", parameter="top_logprobs")
        return None
    return top or 0


def _chat_choice(index: int, events: list[dict], with_logprobs: bool) -> dict:
    """Build an item of `choices` of a complete chat answer.

    @param index Number of the choice.
    @param events Events of the choice, the `finish` one included.
    @param with_logprobs True when the client asked for log probabilities.
    @return Choice.
    @throws OpenAIError 500, as in `openai_call`.
    """
    calls = [openai_call(event) for event in events if event["type"] == "tool_call"]
    text = join_deltas(events, "text")
    message = {"role": "assistant", "content": None if calls and not text else text, "refusal": None}
    thinking = join_deltas(events, "thinking")
    if thinking:
        message["reasoning_content"] = thinking
    if calls:
        message["tool_calls"] = calls
    logprobs = None
    if with_logprobs:
        logprobs = _logprobs_object([token for event in events if event["type"] == "logprobs" for token in event["tokens"]])
    return {"index": index, "message": message, "logprobs": logprobs, "finish_reason": events[-1]["reason"]}


def chat_completions(context: dict) -> dict:
    """Answer `POST /v1/chat/completions`.

    @param context Route context.
    @return JSON or SSE response.
    @llmdoc Everything is validated before the response is opened, so an invalid request is a JSON 400 even with
            `stream: true`.
    """
    ignored: list[str] = []
    try:
        body, model = read_body(context)
        engine = context["engine"]
        capabilities = engine.capabilities
        reader = MediaReader(engine, options=read_media_kwargs(body, capabilities, ignored), ignored=ignored)
        system, messages = translate_messages(body.get("messages"), reader, ignored)
        variables = thinking_options(body, capabilities, ignored)
        preparar_historico(messages, variables, capabilities)
        tools = translate_tools(body)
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
        count = _read_choices(body, capabilities)
        request.update(read_parameters(body, engine, thinking_active(request, capabilities), ignored))
        wanted_logprobs = _read_chat_logprobs(body, capabilities, ignored)
        if wanted_logprobs is not None and request.get('tools') and any(politicas_ferramentas()):
            ignored.append('logprobs')
            if body.get('top_logprobs'):
                ignored.append('top_logprobs')
            wanted_logprobs = None
        if wanted_logprobs is not None:
            request["logprobs"] = wanted_logprobs
        response_format = read_response_format(body, capabilities, ignored)
        if response_format is not None:
            request["response_format"] = response_format
        stream, include_usage = read_stream(body)
        check_in_engine(engine, request)
        choices = Choices(context, request, stream, count)
    except OpenAIError as error:
        return error_response(error)
    finally:
        release_context_leases(context)

    created, headers = int(time.time()), ignored_headers(ignored)
    with_logprobs = wanted_logprobs is not None
    if stream:
        return {"status": 200, "headers": headers, "sse": GenerationStream(
            _chat_stream(choices, identifier, created, include_usage, model, context["brand"].extension_key, with_logprobs),
            choices)}
    try:
        items = [_chat_choice(index, events, with_logprobs)
                 for index, events in enumerate(_by_choice(choices.events(), count))]
    except OpenAIError as error:
        return error_response(error)
    return {"status": 200, "headers": headers, "json": {
        "id": identifier, "object": "chat.completion", "created": created, "model": model, "choices": items,
        **choices.accounting()}}


def _legacy_prompt(body: dict, engine: Engine) -> tuple[str | list[int], str | None]:
    """Read the `prompt` and the `suffix` of the legacy completions.

    @param body Request body.
    @param engine Engine of the route.
    @return Text or token ids, and the suffix or None. A list with a single prompt is accepted, and so is an empty text
            before a suffix.
    @throws OpenAIError 400 for an empty or malformed prompt, several prompts, token ids on an engine without
            `raw_prompt`, a suffix on an engine without `fill_in_middle` or after token ids, or an unsupported option.
    """
    suffix, fills = body.get("suffix") or None, engine.capabilities.fill_in_middle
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
    if not prompt and engine.capabilities.raw_prompt and not (suffix and fills):
        raise OpenAIError(400, "`prompt` must not be empty.", code="invalid_value", parameter="prompt")
    if body.get("echo"):
        raise OpenAIError(400, "`echo` is not supported.", code="unsupported_value", parameter="echo")
    if suffix and not fills:
        raise OpenAIError(400, "`suffix` is not supported.", code="unsupported_value", parameter="suffix")
    if suffix and not isinstance(suffix, str):
        raise OpenAIError(400, "`suffix` must be a string.", code="invalid_type", parameter="suffix")
    if suffix and is_ids:
        raise OpenAIError(400, "`suffix` needs a text `prompt`, not token ids.", code="invalid_value", parameter="suffix")
    if body.get("best_of") not in (None, 1) and 'multiple_choices' not in engine.capabilities.recursos_http:
        raise OpenAIError(400, "`best_of` must be 1.", code="unsupported_value", parameter="best_of")
    return prompt, suffix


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
    largest = _limite_logprobs_completions(engine.capabilities)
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


def _legacy_choice(index: int, events: list[dict], with_logprobs: bool) -> dict:
    """Build an item of `choices` of a complete legacy answer.

    @param index Number of the choice.
    @param events Events of the choice, the `finish` one included.
    @param with_logprobs False when only the server wanted the log probabilities, for `best_of`.
    @return Choice.
    """
    logprobs = _LegacyLogprobs()
    for event in events:
        if event["type"] == "logprobs" and with_logprobs:
            logprobs.add(event)
    choice = {"index": index, "text": join_deltas(events, "text"), "logprobs": logprobs.take(),
              "finish_reason": events[-1]["reason"]}
    thinking = join_deltas(events, "thinking")
    if thinking:
        choice["reasoning_content"] = thinking
    return choice


def _legacy_stream(choices: Choices, events: Iterator[tuple[int, dict]], count: int, identifier: str, created: int,
                   include_usage: bool, model: str, with_logprobs: bool) -> Iterator[str]:
    """Produce the SSE blocks of a legacy completions stream.

    @param choices Prepared generations.
    @param events `choices.events()`, or `choices.best(count)`.
    @param count Choices of the answer.
    @param identifier Response id.
    @param created Creation time (Unix seconds).
    @param include_usage True to end with a usage chunk.
    @param model Active model.
    @param with_logprobs As in `_legacy_choice`.
    @return `text_completion` chunks and `[DONE]`; errors as in the chat stream. A thinking chunk has an empty `text`. The
            log probabilities of the tokens since the last chunk of a choice go with its next one.
    """
    base = {"id": identifier, "object": "text_completion", "created": created, "model": model}
    logprobs = [_LegacyLogprobs() for _ in range(count)]

    def chunk(index: int, text: str, reason: str | None = None, thinking: str = "") -> str:
        """Build a chunk with a single choice.

        @param index Number of the choice.
        @param text Text.
        @param reason `finish_reason`, or None before the end.
        @param thinking Thinking text; empty adds no field.
        @return SSE block.
        """
        choice = {"index": index, "text": text, "logprobs": logprobs[index].take(), "finish_reason": reason}
        if thinking:
            choice["reasoning_content"] = thinking
        return sse_block({**base, "choices": [choice]})

    try:
        for index, event in events:
            if event["type"] == "logprobs":
                if with_logprobs:
                    logprobs[index].add(event)
            elif event["type"] == "finish":
                yield chunk(index, "", event["reason"])
            elif event.get("delta"):
                yield (chunk(index, "", thinking=event["delta"]) if event["type"] == "thinking"
                       else chunk(index, event["delta"]))
    except OpenAIError as error:
        yield sse_block(error.body())
        return
    if include_usage:
        yield sse_block({**base, "choices": [], **choices.accounting()})
    yield sse_block("[DONE]")


def completions(context: dict) -> dict:
    """Answer `POST /v1/completions`.

    @param context Route context.
    @return JSON or SSE response.
    @llmdoc An engine with `raw_prompt` gets the prompt as it came, without the chat template and with the sampling
            defaults of an answer without thinking. In the others the text goes as a single `user` message, with the
            default thinking of the engine.
    """
    ignored: list[str] = []
    try:
        body, model = read_body(context)
        engine = context["engine"]
        capabilities = engine.capabilities
        identifier = f"cmpl-{uuid.uuid4().hex}"
        (prompt, suffix), wanted_logprobs = _legacy_prompt(body, engine), _read_logprobs(body, engine)
        if capabilities.raw_prompt:
            request = {"id": identifier, "model": model, "prompt": prompt}
            if suffix:
                request["suffix"] = suffix
            thinking = False
        else:
            request = {"id": identifier, "model": model, "system": "", "messages": [{"role": "user", "content": prompt}]}
            thinking = thinking_active(request, capabilities)
        count = _read_choices(body, capabilities)
        best_of = _read_best_of(body, capabilities, count)
        request.update(read_parameters(body, engine, thinking, ignored))
        # A raw prompt has no template-managed reasoning channel. Keep legacy engine semantics.
        if capabilities.raw_prompt and capabilities.http_features is not None and 'thinking_budget' in request:
            request.pop('thinking_budget')
            ignored.append('thinking_budget')
        if wanted_logprobs is not None:
            request["logprobs"] = wanted_logprobs
        elif best_of > count:
            request["logprobs"] = 0
        response_format = read_response_format(body, capabilities, ignored)
        if response_format is not None:
            request["response_format"] = response_format
        stream, include_usage = read_stream(body)
        check_in_engine(engine, request)
        choices = Choices(context, request, stream, best_of)
    except OpenAIError as error:
        return error_response(error)
    finally:
        release_context_leases(context)

    created, headers = int(time.time()), ignored_headers(ignored)
    with_logprobs = wanted_logprobs is not None
    pairs = choices.best(count) if best_of > count else choices.events()
    if stream:
        return {"status": 200, "headers": headers, "sse": GenerationStream(
            _legacy_stream(choices, pairs, count, identifier, created, include_usage, model, with_logprobs), choices)}
    try:
        items = [_legacy_choice(index, events, with_logprobs) for index, events in enumerate(_by_choice(pairs, count))]
    except OpenAIError as error:
        return error_response(error)
    return {"status": 200, "headers": headers, "json": {
        "id": identifier, "object": "text_completion", "created": created, "model": model, "choices": items,
        **choices.accounting()}}


def models(context: dict) -> dict:
    """Answer `GET /v1/models`.

    @param context Route context.
    @return Models of the switch controller, marking all co-resident loaded models with `active: true, loaded: true`.
    @throws Exception A failure of `state()`, which the core answers with 500: listing a model as active without knowing
            the engine would be a lie.
    """
    state = context["engine"].state()
    items = context["switch"].openai_models(state)
    if state.get("multi_engine") is True and isinstance(state.get("loaded_models"), list):
        loaded_ids = [m for m in state["loaded_models"] if isinstance(m, str) and m]
        loaded_lower = {m.lower(): m for m in loaded_ids}
        seen_lower: set[str] = set()
        enriched: list[dict[str, Any]] = []
        for item in items:
            copy_item = dict(item)
            item_id = str(copy_item.get("id") or "")
            if item_id.lower() in loaded_lower:
                copy_item["active"] = True
                copy_item["loaded"] = True
                seen_lower.add(item_id.lower())
            else:
                copy_item.setdefault("loaded", False)
            enriched.append(copy_item)
        for mid in loaded_ids:
            if mid.lower() not in seen_lower:
                enriched.append({"id": mid, "object": "model", "created": 0, "owned_by": "local",
                                 "active": True, "loaded": True})
        items = enriched
    return {"status": 200, "headers": {}, "json": {
        "object": "list", "data": items}}


def _can_expose_health_models(context: dict) -> bool:
    """Say whether `/health` may publish loaded model names and per-model state details.

    @param context Route context.
    @return True when the server requires no token, or when the request carries valid authentication.
    """
    policy = context.get("policy")
    token_required = bool(getattr(policy, "token", None))
    if "authenticated" in context:
        return not token_required or bool(context["authenticated"])
    if not token_required:
        return True
    headers = context.get("headers") or {}
    return bool(
        policy.headers_match(
            headers.get("authorization") or headers.get("Authorization"),
            headers.get("x-api-key") or headers.get("X-API-Key"),
        )
    )


def health(context: dict) -> dict:
    """Answer `GET /health`.

    @param context Route context.
    @return 200 with `status`, `engine` (state) and `queue` (plus per-model health on `MultiEngineRouter` when no token
            is configured or the caller is authenticated); 503 when an engine is in error or cannot tell its state.
    """
    expose_models = _can_expose_health_models(context)
    try:
        state = context["engine"].state()
    except Exception as error:
        mensagem = f"Engine unavailable: {error}" if expose_models else "Engine unavailable."
        return error_response(OpenAIError(503, mensagem, kind="server_error", code="engine_unavailable"))
    if state.get("multi_engine") is True and isinstance(state.get("models_state"), dict):
        per_model: dict[str, dict[str, Any]] = {}
        for mid, m_state in state["models_state"].items():
            is_err = m_state.get("state") == "error"
            per_model[mid] = {
                "status": "error" if is_err else "ok",
                "engine": m_state.get("state"),
                "queue": m_state.get("queue", 0),
                "in_flight": m_state.get("in_flight", 0),
            }
        unhealthy = [mid for mid, info in per_model.items() if info["status"] == "error"]
        if unhealthy or state["state"] == "error":
            if not expose_models:
                err_body = OpenAIError(
                    503, "The engine is in an error state.", kind="server_error", code="engine_unavailable"
                ).body()
                return {
                    "status": 503,
                    "headers": {},
                    "json": {**err_body, "status": "error", "engine": "error", "queue": state.get("queue", 0)},
                }
            msg = (f"Models in an error state: {', '.join(unhealthy)}."
                   if unhealthy else "The engine router is in an error state (no loaded models).")
            err_body = OpenAIError(503, msg, kind="server_error", code="engine_unavailable").body()
            return {"status": 503, "headers": {}, "json": {
                **err_body, "status": "error", "engine": "error", "queue": state.get("queue", 0),
                "loaded_models": list(per_model.keys()), "models": per_model}}
        if not expose_models:
            return {"status": 200, "headers": {}, "json": {
                "status": "ok", "engine": state["state"], "queue": state.get("queue", 0)}}
        return {"status": 200, "headers": {}, "json": {
            "status": "ok", "engine": state["state"], "queue": state.get("queue", 0),
            "loaded_models": list(per_model.keys()), "models": per_model}}
    if state["state"] == "error":
        return error_response(OpenAIError(503, "The engine is in an error state.", kind="server_error",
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
