"""Translator of the OpenAI Responses API.

Responsibilities:
- `POST /v1/responses`: translate `input` and the parameters into a contract request, and answer a `response` object or the
  stream of its official events, numbered by `sequence_number`.

It shares the readers and the generation of `translators.openai`; only what the Responses API writes in another way is here.

Input: `instructions` and the `system` and `developer` messages before the conversation form the system prompt; later ones
keep their position. The items of one assistant turn (`reasoning`, `message` and `function_call`) become a single assistant
message, and each `function_call_output` a `tool` message. Content follows the limits of the chat route: images and files
always inline. A `reasoning` item gives its `reasoning_text`; one without any text is skipped, and one with only
`encrypted_content` is refused, because no server but the one that wrote it can read it.

State: nothing is stored. `store` is accepted and answered as `false`; `previous_response_id`, `conversation`, `prompt`,
`item_reference`, uploaded files and `background: true` are a 400, and so is any tool that is not a function. The names the
chat route uses for a field that moved (`messages`, `response_format`, `max_tokens`...) are a 400 that says the new name.

Answered as they are applied, not as they were asked: `strict` of a tool and `truncation` (a request that does not fit is
refused, never cut), `store`, `text.format`, and `reasoning.summary` (the thinking itself leaves in the `content` of the
`reasoning` item, so there is no summary of it). `x-ignored-parameters` names what had no effect, as in the chat route.

Output: a `reasoning` item, a `message` item and `function_call` items, in the order of the generation. A generation cut by
`max_output_tokens` ends as `incomplete`. A failure after the start of a stream is a `response.failed` event. As in the
official API, the last event ends the stream: there is no `[DONE]`.

Fields the Responses API does not have (`stop`, `top_k`, `min_p`, `seed`, `chat_template_kwargs`...) are read as in the chat
route, and `timings` leaves with `usage`. Log probabilities cover the tokens of the answer text only, because that is where
the format puts them.

@package llm_http_server.translators.responses
@llmdoc The complete answer and the stream come from the same `_ResponseBuilder`, so they cannot differ.
"""

from __future__ import annotations

import math
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from ..contract import Capabilities, Engine, thinking_active
from ..core.keepalive import GenerationStream
from ..core.router_engine import release_context_leases
from ..reasoning import MISTRAL_THINKING_END, THINKING_END
from ..tools import CALL_CLOSING, politicas_ferramentas, validate_history
from . import InvalidParameter, ignored_headers, preparar_historico, structured_output
from .anthropic import sse_block
from .media import MediaReader, join_contents
from .openai import (Generation, OpenAIError, chat_logprobs, check_in_engine, error_response,
                     ler_argumentos_historicos, openai_call, parameter_error, read_body, read_content, read_media_kwargs,
                     read_parameters, read_positive_integer, read_stream, thinking_options, translate_tools)

MOVED_FIELDS = {"messages": "input", "response_format": "text.format", "max_tokens": "max_output_tokens",
                "max_completion_tokens": "max_output_tokens", "reasoning_effort": "reasoning.effort"}
"""Fields of the chat route and their names here."""

STATELESS_REFUSAL = "this server does not store responses or conversations; send the whole history in `input`"
UNSUPPORTED_FIELDS = {"previous_response_id": STATELESS_REFUSAL, "conversation": STATELESS_REFUSAL,
                      "prompt": "this server has no stored prompts; send the text in `instructions` and `input`",
                      "context_management": "this server does not compact the context",
                      "moderation": "this server does not run moderation"}

INCLUDE_LOGPROBS = "message.output_text.logprobs"
INCLUDE_VALUES = (INCLUDE_LOGPROBS, "reasoning.encrypted_content", "message.input_image.image_url",
                  "file_search_call.results", "web_search_call.results", "web_search_call.action.sources",
                  "computer_call_output.output.image_url", "code_interpreter_call.outputs")
"""Values of `include`. Only the first one changes the answer; the others are about data this server never has."""

MAX_TOP_LOGPROBS = 20
MAX_METADATA_PAIRS = 16
MAX_METADATA_KEY = 64
MAX_METADATA_VALUE = 512

_ITEM_ROLES = ("system", "developer", "user", "assistant")
_TEXT_PARTS = ("input_text", "output_text")


def _invalid(parameter: str, rule: str, code: str = "invalid_value") -> OpenAIError:
    """Build the 400 of a field.

    @param parameter Path of the field.
    @param rule What is wrong, completing the sentence that starts with the path.
    @param code Field `code`.
    @return Error.
    """
    return OpenAIError(400, f"`{parameter}` {rule}.", code=code, parameter=parameter)


@contextmanager
def _renamed(names: dict[str, str]) -> Iterator[None]:
    """Give the errors of the shared readers the field names of this route.

    @param names Field of the chat route to field of this one, the most specific first.
    @return Context manager.
    @throws OpenAIError The same error, with the new name in the message and in `param`.
    """
    try:
        yield
    except OpenAIError as error:
        for old, new in names.items():
            if error.parameter is not None and f"{error.parameter}.".startswith(f"{old}."):
                raise OpenAIError(error.status, error.message.replace(f"`{old}", f"`{new}"), error.kind, error.code,
                                  new + error.parameter[len(old):]) from error
        raise


def _object(body: dict, name: str) -> dict:
    """Read an optional object.

    @param body Request body.
    @param name Field.
    @return Value, or an empty object when absent or null.
    @throws OpenAIError 400 for anything else.
    """
    value = body.get(name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _invalid(name, "must be an object", "invalid_type")
    return value


def _refuse_unsupported(body: dict) -> None:
    """Refuse what this server cannot do, before anything else is read.

    @param body Request body.
    @throws OpenAIError 400 for a field of the chat route, a stored object, `background: true` or a `store` that is not a
            boolean.
    """
    for old, new in MOVED_FIELDS.items():
        if body.get(old) is not None:
            raise OpenAIError(400, f"Unsupported parameter: `{old}`. In the Responses API, use `{new}`.",
                              code="unsupported_parameter", parameter=old)
    for name, reason in UNSUPPORTED_FIELDS.items():
        if body.get(name) not in (None, []):
            raise OpenAIError(400, f"`{name}` is not supported: {reason}.", code="unsupported_parameter", parameter=name)
    for name in ("background", "store"):
        if body.get(name) is not None and not isinstance(body[name], bool):
            raise _invalid(name, "must be a boolean", "invalid_type")
    if body.get("background"):
        raise OpenAIError(400, "`background` must be false: this server does not store responses to be read later.",
                          code="unsupported_value", parameter="background")


def _read_metadata(body: dict) -> dict[str, str]:
    """Read `metadata`, with the limits of the official API.

    @param body Request body.
    @return Pairs, empty when absent.
    @throws OpenAIError 400 for too many pairs, a long key, or a value that is not a short string.
    """
    metadata = _object(body, "metadata")
    if (len(metadata) > MAX_METADATA_PAIRS
        or any(len(key) > MAX_METADATA_KEY or not isinstance(value, str) or len(value) > MAX_METADATA_VALUE
               for key, value in metadata.items())):
        raise _invalid("metadata", f"accepts at most {MAX_METADATA_PAIRS} pairs, with keys of up to {MAX_METADATA_KEY} "
                       f"characters and string values of up to {MAX_METADATA_VALUE}")
    return metadata


def _read_item_content(content: Any, path: str, reader: MediaReader | None) -> str | list[dict]:
    """Translate the content of a message or the output of a function.

    @param content String or list of parts.
    @param path Path of the field.
    @param reader Media of the request, or None in the roles that do not accept media.
    @return Text, or the ordered list of parts when there is media.
    @throws OpenAIError 400 for an invalid or unsupported part.
    """
    if isinstance(content, list):
        parts = []
        for index, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in _TEXT_PARTS:
                part = {"type": "text", "text": part.get("text")}
            elif isinstance(part, dict) and part.get("file_id") is not None:
                raise OpenAIError(400, f"`{path}[{index}]`: `file_id` is not supported: this server has no uploaded files; "
                                  "send the data inline.", code="unsupported_content", parameter=f"{path}[{index}]")
            parts.append(part)
        content = parts
    return read_content(content, path, reader=reader)


def _read_reasoning_item(item: dict, path: str) -> str:
    """Read the thinking of a `reasoning` item of the history.

    @param item Item.
    @param path Path of the item.
    @return Text, empty for an item without `content`.
    @throws OpenAIError 400 for malformed content, or an item whose thinking is only in `encrypted_content`.
    """
    content = item.get('content')
    if content is None:
        content = []
    if not isinstance(content, list) or not all(
            isinstance(part, dict) and part.get("type") == "reasoning_text" and isinstance(part.get("text"), str)
            for part in content):
        raise _invalid(f"{path}.content", "must be a list of `reasoning_text` parts", "invalid_type")
    texto = ''.join(part['text'] for part in content)
    if item.get('encrypted_content') and not texto.strip():
        raise OpenAIError(400, f"`{path}.encrypted_content` cannot be read by this server; send the thinking as "
                          "`reasoning_text` in `content`, or drop the item.", code="unsupported_content",
                          parameter=f"{path}.encrypted_content")
    return texto


def _translate_input(body: dict, reader: MediaReader, ignored: list[str]) -> tuple[str, list[dict]]:
    """Translate `instructions` and `input`.

    @param body Request body.
    @param reader Media of the request.
    @param ignored List that receives `input.reasoning` when the engine does not take the thinking of the history.
    @return System prompt and contract messages.
    @throws OpenAIError 400 for an empty input, an invalid or unsupported item, or a function output without its call.
    """
    instructions, items = body.get("instructions"), body.get("input")
    if instructions is not None and not isinstance(instructions, str):
        raise _invalid("instructions", "must be a string", "invalid_type")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list) or not items:
        raise _invalid("input", "must be a string or a non-empty list of items")
    system = [instructions] if instructions else []
    output: list[dict] = []

    def add(role: str, content: str | list[dict]) -> dict:
        """Add content to the last message when it has the same role, or to a new message.

        @param role Contract role, `user` or `assistant`.
        @param content Contract content.
        @return The message.
        """
        if output and output[-1]["role"] == role:
            message = output[-1]
            if content:
                message["content"] = (join_contents(message["content"], content, "\n\n") if message["content"]
                                      else content)
        else:
            message = {"role": role, "content": content}
            output.append(message)
        return message

    for index, item in enumerate(items):
        path = f"input[{index}]"
        if not isinstance(item, dict):
            raise _invalid(path, "must be an object", "invalid_type")
        kind = item.get("type") or "message"
        if kind == "message":
            role = item.get("role")
            if role not in _ITEM_ROLES:
                raise _invalid(f"{path}.role", f"must be one of {', '.join(_ITEM_ROLES)}")
            content = _read_item_content(item.get("content"), f"{path}.content", reader if role == "user" else None)
            if role in ("user", "assistant"):
                add(role, content)
            elif not output:
                system.append(content)
            elif content.strip():
                output.append({"role": "system", "content": content})
        elif kind == "reasoning":
            thinking = _read_reasoning_item(item, path)
            if item.get('summary'):
                ignored.append('input.reasoning.summary')
            if item.get('encrypted_content'):
                ignored.append('input.reasoning.encrypted_content')
            if thinking and not reader.capabilities.thinking_history:
                ignored.append("input.reasoning")
            elif thinking:
                message = add("assistant", "")
                message["thinking"] = "\n\n".join(filter(None, (message.get("thinking"), thinking)))
        elif kind == "function_call":
            argumentos = ler_argumentos_historicos(item.get("arguments"), f"{path}.arguments")
            message = add("assistant", "")
            message.setdefault("tool_calls", []).append({"id": item.get("call_id"), "name": item.get("name"),
                                                         "arguments": argumentos})
        elif kind == "function_call_output":
            output.append({"role": "tool", "tool_call_id": item.get("call_id"),
                           "content": _read_item_content(item.get("output"), f"{path}.output", reader)})
        elif kind == "item_reference":
            raise OpenAIError(400, f"`{path}`: `item_reference` is not supported: {STATELESS_REFUSAL}.",
                              code="unsupported_value", parameter=path)
        else:
            raise OpenAIError(400, f"`{path}`: items of type `{kind}` are not supported; accepted: message, reasoning, "
                              "function_call, function_call_output.", code="unsupported_value", parameter=path)
    if not output:
        raise _invalid("input", "needs at least one user or assistant message, or a function output")
    try:
        validate_history(output)
    except ValueError as error:
        raise OpenAIError(400, f"`input`: {error}", code="invalid_value", parameter="input") from error
    return "\n\n".join(system), output


def _read_tools(body: dict) -> tuple[dict[str, Any], list[dict]]:
    """Translate `tools`, `tool_choice` and `parallel_tool_calls`.

    @param body Request body.
    @return Contract fields, as in the chat route, and the tools as the answer shows them.
    @throws OpenAIError 400 for a tool that is not a function, a deferred or asynchronous one, or an invalid choice.
    @llmdoc `allowed_tools` leaves only the allowed tools in the request, with its `mode` as the choice.
    """
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise _invalid("tools", "must be a list", "invalid_type")
    nested, shown = [], []
    for index, tool in enumerate(tools or []):
        path = f"tools[{index}]"
        if not isinstance(tool, dict):
            raise _invalid(path, "must be an object", "invalid_type")
        if tool.get("type") != "function":
            raise OpenAIError(400, f"`{path}`: tools of type `{tool.get('type')}` are not supported; this server only accepts "
                              "`function` tools, run by the client.", code="unsupported_value", parameter=f"{path}.type")
        if isinstance(tool.get("function"), dict):
            raise _invalid(path, "must have `name`, `description` and `parameters` in the tool itself, not in `function`")
        for name in ("async", "defer_loading"):
            if tool.get(name):
                raise _invalid(f"{path}.{name}", "is not supported", "unsupported_value")
        function = {name: tool.get(name) for name in ("name", "description", "parameters")}
        nested.append({"type": "function", "function": function})
        shown.append({"type": "function", **function, "strict": False})
    choice = body.get("tool_choice")
    kind = choice.get("type") if isinstance(choice, dict) else None
    if kind == "function":
        choice = {"type": "function", "function": {"name": choice.get("name")}}
    elif kind == "allowed_tools":
        allowed = choice.get("tools")
        # Validate the full list before filtering, including functions not selected for this turn.
        translate_tools({"tools": nested})
        names = {tool["function"]["name"] for tool in nested}
        if (choice.get("mode") not in ("auto", "required") or not isinstance(allowed, list) or not allowed
            or not all(isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("name"), str)
                       and tool["name"] in names for tool in allowed)):
            raise _invalid("tool_choice", "of type `allowed_tools` needs `mode` (`auto` or `required`) and `tools`, a "
                           "non-empty list of functions that are in the tool list")
        allowed_names = {tool["name"] for tool in allowed}
        nested = [tool for tool in nested if tool["function"]["name"] in allowed_names]
        choice = choice["mode"]
    elif choice not in (None, "auto", "none", "required"):
        raise _invalid("tool_choice", "accepts `none`, `auto`, `required`, `{\"type\": \"function\", \"name\": ...}` or "
                       "`{\"type\": \"allowed_tools\", ...}`")
    fields = translate_tools({"tools": nested, "tool_choice": choice,
                              "parallel_tool_calls": body.get("parallel_tool_calls")})
    if kind == "allowed_tools":
        fields["restrict_tools"] = True
    return fields, shown


class _ResponseBuilder:
    """Builds the `response` object of a generation and the events that lead to it."""

    def __init__(self, response: dict, generation: Generation) -> None:
        """Start without output.

        @param response Response in progress, with everything that is known before the generation.
        @param generation Prepared generation.
        """
        self.response = response
        self._generation = generation
        self._sequence = 0
        self._item: dict | None = None
        self._pieces: list[str] = []
        self._written = {"reasoning": 0, "message": 0}
        self._tokens: list[dict] = []
        self._call_refused = False

    def _event(self, kind: str, **fields: Any) -> dict:
        """Number an event.

        @param kind Value of `type`.
        @param fields Other fields.
        @return Event. It points to live objects: write it before asking for the next one.
        """
        event = {"type": kind, **fields, "sequence_number": self._sequence}
        self._sequence += 1
        return event

    def _place(self) -> dict[str, Any]:
        """Locate the only content part of the open item.

        @return `item_id`, `output_index` and `content_index`.
        """
        return {"item_id": self._item["id"], "output_index": len(self.response["output"]) - 1, "content_index": 0}

    def _add_item(self, item: dict) -> dict:
        """Add an item to the output.

        @param item Item in progress.
        @return `response.output_item.added` event.
        """
        self.response["output"].append(item)
        return self._event("response.output_item.added", output_index=len(self.response["output"]) - 1, item=item)

    def _finish_item(self, item: dict, status: str) -> dict:
        """End the last item of the output.

        @param item Item.
        @param status `completed` or `incomplete`.
        @return `response.output_item.done` event.
        """
        item["status"] = status
        return self._event("response.output_item.done", output_index=len(self.response["output"]) - 1, item=item)

    def _open(self, kind: str) -> Iterator[dict]:
        """Open a `reasoning` or `message` item, with its only part.

        @param kind Type of the item.
        @return Events.
        """
        if kind == "reasoning":
            self._item = {"id": f"rs_{uuid.uuid4().hex}", "type": kind, "status": "in_progress", "summary": [],
                          "content": []}
            part = {"type": "reasoning_text", "text": ""}
        else:
            self._item = {"id": f"msg_{uuid.uuid4().hex}", "type": kind, "status": "in_progress", "role": "assistant",
                          "content": []}
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        self._pieces = []
        yield self._add_item(self._item)
        self._item["content"].append(part)
        yield self._event("response.content_part.added", **self._place(), part=part)

    def _close(self, status: str = "completed") -> Iterator[dict]:
        """Close the open item, if there is one.

        @param status `completed` or `incomplete`.
        @return Events.
        """
        if self._item is None:
            return
        part = self._item["content"][0]
        part["text"] = "".join(self._pieces)
        if self._item["type"] == "reasoning":
            yield self._event("response.reasoning_text.done", **self._place(), text=part["text"])
        else:
            yield self._event("response.output_text.done", **self._place(), text=part["text"], logprobs=part["logprobs"])
        yield self._event("response.content_part.done", **self._place(), part=part)
        yield self._finish_item(self._item, status)
        self._item = None

    def _delta(self, event: dict) -> Iterator[dict]:
        """Translate a `thinking` or `text` event.

        @param event Event with a non-empty `delta`.
        @return Events.
        """
        kind = "reasoning" if event["type"] == "thinking" else "message"
        if self._item is None or self._item["type"] != kind:
            yield from self._close()
            yield from self._open(kind)
        self._pieces.append(event["delta"])
        self._written[kind] += len(event["delta"])
        if kind == "reasoning":
            self._tokens = self._after(THINKING_END, MISTRAL_THINKING_END) or []
            yield self._event("response.reasoning_text.delta", **self._place(), delta=event["delta"])
        else:
            if event.get("synthetic"):
                self._tokens.clear()
            logprobs = self._take_logprobs(event["delta"], first=len(self._pieces) == 1)
            self._item["content"][0]["logprobs"].extend(logprobs)
            yield self._event("response.output_text.delta", **self._place(), delta=event["delta"], logprobs=logprobs)

    def _after(self, *marks: str) -> list[dict] | None:
        """Find the waiting tokens that follow the last mark, which may be one token or several.

        @param marks Texts that end the thinking or a call.
        @return Tokens, or None when there is no mark.
        """
        text = "".join(token["token"] for token in self._tokens)
        end = max((text.rfind(mark) + len(mark) for mark in marks if mark in text), default=None)
        if end is None:
            return None
        start = 0
        for index, token in enumerate(self._tokens):
            if start >= end:
                return self._tokens[index:]
            start += len(token["token"])
        return []

    def _take_logprobs(self, delta: str, first: bool) -> list[dict]:
        """Take the log probabilities of the tokens that came since the last piece of the answer.

        @param delta Text about to leave.
        @param first True for the first piece of an item, which may come after the tokens of the thinking or of a call.
        @return Items of `logprobs`.
        @llmdoc The tokens of the thinking and of a call leave the list with their own events. For a first piece, the ones up to the
                mark that ends the thinking and the white space the split dropped still have to go. The text is not searched for:
                a character divided between tokens is not in the text of any of them. `bytes` is a mandatory list in this API, so
                a token whose bytes are not known has an empty one.
        """
        if first:
            after = self._after(THINKING_END, MISTRAL_THINKING_END)
            self._tokens = self._tokens if after is None else after
            while self._tokens and self._tokens[0]["token"].isspace() and not delta[0].isspace():
                self._tokens.pop(0)
        tokens, self._tokens = self._tokens, []
        output = chat_logprobs(tokens)
        for item in output:
            for entry in (item, *item["top_logprobs"]):
                entry["bytes"] = entry["bytes"] or []
        return output

    def _call(self, event: dict) -> Iterator[dict]:
        """Translate a `tool_call` event, which has the whole call.

        @param event Event.
        @return Events, with the arguments in a single delta.
        @throws OpenAIError 500 for arguments that are not valid JSON.
        """
        # Engines can supply structured events directly without using the shared text parser.
        selected_choice = self.response.get("tool_choice")
        if isinstance(selected_choice, dict) and selected_choice.get("type") == "allowed_tools":
            if not any(tool["name"] == event["name"] for tool in selected_choice["tools"]):
                self._call_refused = True
                self._tokens.clear()
                return
        call = openai_call(event)
        arguments = call["function"]["arguments"]
        self._tokens = self._after(CALL_CLOSING) or []
        yield from self._close()
        item = {"id": f"fc_{uuid.uuid4().hex}", "type": "function_call", "status": "in_progress", "call_id": call["id"],
                "name": event["name"], "arguments": ""}
        yield self._add_item(item)
        place = {"item_id": item["id"], "output_index": len(self.response["output"]) - 1}
        yield self._event("response.function_call_arguments.delta", **place, delta=arguments)
        item["arguments"] = arguments
        self._written["message"] += len(arguments)
        yield self._event("response.function_call_arguments.done", **place, arguments=arguments)
        yield self._finish_item(item, "completed")

    def _usage(self) -> dict:
        """Build the `usage` object.

        @return Input, output and total tokens.
        @llmdoc Prefer the engine's token count. Only estimate from characters if it is missing.
        """
        usage = self._generation.usage()
        output_tokens, thinking = usage["completion_tokens"], self._written["reasoning"]
        details: dict[str, Any] = usage.get('completion_tokens_details', {"reasoning_tokens": 0})
        if thinking and 'completion_tokens_details' not in usage:
            details = {"reasoning_tokens": round(self._generation.visible_output_tokens * thinking / sum(self._written.values())),
                       "estimated": True}
        return {"input_tokens": usage["prompt_tokens"],
                "input_tokens_details": {"cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
                                         "cache_write_tokens": 0},
                "output_tokens": output_tokens, "output_tokens_details": details, "total_tokens": usage["total_tokens"]}

    def events(self) -> Iterator[dict]:
        """Run the generation.

        @return The events of the response, in the official order, up to `response.completed` or `response.incomplete`.
        @throws OpenAIError As in `Generation.events`.
        """
        yield self._event("response.created", response=self.response)
        yield self._event("response.in_progress", response=self.response)
        for event in self._generation.events():
            if event["type"] == "logprobs":
                for token in event['tokens']:
                    if token.get('channel_start') or token.get('forced'):
                        self._tokens.clear()
                    else:
                        self._tokens.append(token)
            elif event["type"] == "tool_call":
                yield from self._call(event)
            elif event.get("delta"):
                yield from self._delta(event)
        if self._call_refused and not any(item["type"] == "function_call" for item in self.response["output"]):
            if politicas_ferramentas()[1]:
                if not self._written['message'] and self._generation.reason != 'length':
                    raise OpenAIError(422, 'The model requested a tool outside allowed_tools.',
                                      'model_output_error', code='invalid_tool_call')
            else:
                notice = "The model requested a tool outside allowed_tools. Please retry."
                yield from self._delta({"type": "text", "synthetic": True,
                                        "delta": ("\n\n" if self._written["message"] else "") + notice})
        cut = self._generation.reason == "length"
        status = "incomplete" if cut else "completed"
        yield from self._close(status)
        self.response["status"] = status
        if cut:
            self.response["incomplete_details"] = {"reason": "max_output_tokens"}
        else:
            self.response["completed_at"] = int(time.time())
        self.response["usage"] = self._usage()
        self.response["timings"] = self._generation.timings()
        yield self._event(f"response.{status}", response=self.response)

    def blocks(self) -> Iterator[str]:
        """Produce the SSE blocks of the stream.

        @return One block per event; a failure ends the stream with `response.failed`, with the output so far.
        """
        try:
            for event in self.events():
                yield sse_block(event["type"], event)
        except OpenAIError as error:
            for event in self._close("incomplete"):
                yield sse_block(event["type"], event)
            self.response["status"] = "failed"
            codigo = 'server_error' if error.status >= 500 else 'invalid_prompt'
            self.response["error"] = {"code": error.code if error.code == 'invalid_tool_call' else codigo,
                                      "message": error.message, "type": error.kind, "param": error.parameter}
            event = self._event("response.failed", response=self.response)
            yield sse_block(event["type"], event)


def _read_thinking(body: dict, capabilities: Capabilities, ignored: list[str]) -> tuple[dict[str, Any], dict]:
    """Translate `reasoning`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names of the options without effect.
    @return Template variables, as in the chat route, and `reasoning` as the answer shows it.
    @throws OpenAIError 400 for a wrong type, an unknown effort or context, or an execution mode of the OpenAI models.
    @llmdoc `context` is the `preserve_thinking` of the template: `all_turns` keeps the thinking of every turn of the history,
            `current_turn` only the one of the last turn, and `auto` leaves it to the template.
    """
    reasoning = _object(body, "reasoning")
    if reasoning.get("mode") not in (None, "standard"):
        raise _invalid("reasoning.mode", "only accepts `standard`", "unsupported_value")
    if reasoning.get("experimental"):
        raise _invalid("reasoning.experimental", "is not supported", "unsupported_parameter")
    context = reasoning.get("context")
    if context not in (None, "auto", "all_turns", "current_turn"):
        raise _invalid("reasoning.context", "accepts `auto`, `all_turns` and `current_turn`")
    ignored.extend(f"reasoning.{name}" for name in ("summary", "generate_summary") if reasoning.get(name) is not None)
    options = {name: body[name] for name in ('enable_thinking', 'chat_template_kwargs', 'thinking_budget')
               if body.get(name) is not None}
    if reasoning.get("effort") is not None:
        options["reasoning_effort"] = reasoning["effort"]
    shown = {"effort": reasoning.get("effort"), "summary": None}
    if context in ("all_turns", "current_turn"):
        kwargs = options.get("chat_template_kwargs", {})
        if (isinstance(kwargs, dict) and 'preserve_thinking' in kwargs
                and kwargs['preserve_thinking'] is not (context == 'all_turns')):
            raise _invalid('reasoning.context', 'conflicts with chat_template_kwargs.preserve_thinking')
        if not capabilities.thinking_history:
            ignored.append("reasoning.context")
        elif isinstance(kwargs, dict):
            options["chat_template_kwargs"] = {**kwargs, "preserve_thinking": context == "all_turns"}
            shown["context"] = context
    with _renamed({"reasoning_effort": "reasoning.effort"}):
        return thinking_options(options, capabilities, ignored), shown


def _read_format(body: dict, capabilities: Capabilities, ignored: list[str]) -> tuple[dict | None, dict]:
    """Translate `text`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names of the options without effect.
    @return `response_format` of the contract, or None for plain text, and `text` as the answer shows it.
    @throws OpenAIError 400 for a malformed format.
    """
    text = _object(body, "text")
    if text.get("verbosity") is not None:
        ignored.append("text.verbosity")
    try:
        wanted = structured_output(text.get("format"), "text.format", capabilities, ignored)
    except InvalidParameter as error:
        raise parameter_error(error) from error
    if wanted is None:
        return None, {"format": {"type": "text"}}
    if wanted["type"] == "json_schema" and text["format"].get("description") is not None:
        return wanted, {"format": {**wanted, "description": text["format"]["description"]}}
    return wanted, {"format": wanted}


def _read_logprobs(body: dict, capabilities: Capabilities, ignored: list[str], *, protegida: bool = False) -> int | None:
    """Read `include` and `top_logprobs`.

    @param body Request body.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the name of the field when the engine does not report log probabilities.
    @return Alternatives per token, or None when the client asks for no log probability.
    @throws OpenAIError 400 for an unknown value of `include` or a number out of range.
    @llmdoc Either field turns the log probabilities on; `include` alone gives them without alternatives.
    """
    include = body.get("include")
    if include is not None and (not isinstance(include, list) or any(value not in INCLUDE_VALUES for value in include)):
        raise _invalid("include", f"must be a list with any of {', '.join(INCLUDE_VALUES)}")
    if "reasoning.encrypted_content" in (include or []):
        ignored.append("include.reasoning.encrypted_content")
    top = body.get("top_logprobs")
    suporte = 'chat_logprobs' in capabilities.recursos_http
    limit = min(MAX_TOP_LOGPROBS, capabilities.max_logprobs) if suporte else MAX_TOP_LOGPROBS
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= limit):
        raise _invalid("top_logprobs", f"must be an integer between 0 and {limit}")
    if not top and INCLUDE_LOGPROBS not in (include or []):
        return None
    if protegida or not suporte:
        if top:
            ignored.append('top_logprobs')
        if INCLUDE_LOGPROBS in (include or []):
            ignored.append(f'include.{INCLUDE_LOGPROBS}')
        return None
    return top or 0


def _validar_numeros_finitos(valor: Any, campo: str) -> None:
    """Reject non-finite floats in values that will be echoed in JSON or SSE."""
    pendentes = [valor]
    while pendentes:
        item = pendentes.pop()
        if isinstance(item, float) and not math.isfinite(item):
            raise _invalid(campo, "must contain only finite numbers")
        if isinstance(item, dict):
            pendentes.extend(item.values())
        elif isinstance(item, list):
            pendentes.extend(item)


def create_response(context: dict) -> dict:
    """Answer `POST /v1/responses`.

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
        _refuse_unsupported(body)
        metadata = _read_metadata(body)
        reader = MediaReader(engine, options=read_media_kwargs(body, capabilities, ignored), ignored=ignored)
        system, messages = _translate_input(body, reader, ignored)
        variables, shown_reasoning = _read_thinking(body, capabilities, ignored)
        preparar_historico(messages, variables, capabilities)
        tools, shown_tools = _read_tools(body)
        if "tool_choice" in tools and (variables.get("enable_thinking") is True or "reasoning_effort" in variables):
            raise _invalid("tool_choice", "that forces a call turns thinking off; do not combine it with a "
                           "`reasoning.effort` other than `none` or with `enable_thinking: true`")
        identifier = f"resp_{uuid.uuid4().hex}"
        request = {"id": identifier, "model": model, "system": system, "messages": messages, **tools}
        if variables:
            request["template_variables"] = variables
        limit = read_positive_integer(body, "max_output_tokens")
        request.update(read_parameters({**body, "max_tokens": limit}, engine, thinking_active(request, capabilities),
                                       ignored))
        response_format, shown_text = _read_format(body, capabilities, ignored)
        if response_format is not None:
            request["response_format"] = response_format
        protegida = bool(request.get('tools')) and any(politicas_ferramentas())
        logprobs = _read_logprobs(body, capabilities, ignored, protegida=protegida)
        if logprobs is not None:
            request["logprobs"] = logprobs
        stream, _ = read_stream(body)
        resposta = {
            "id": identifier, "object": "response", "created_at": int(time.time()), "status": "in_progress",
            "background": False, "completed_at": None, "error": None, "incomplete_details": None,
            "instructions": body.get("instructions"), "max_output_tokens": limit, "max_tool_calls": body.get("max_tool_calls"),
            "model": model, "output": [], "parallel_tool_calls": body.get("parallel_tool_calls") is not False,
            "previous_response_id": None, "prompt_cache_key": body.get("prompt_cache_key"), "reasoning": shown_reasoning,
            "safety_identifier": body.get("safety_identifier"), "service_tier": "default", "store": False,
            "temperature": request.get("temperature"), "text": shown_text,
            "tool_choice": "auto" if body.get("tool_choice") is None else body["tool_choice"], "tools": shown_tools,
            "top_logprobs": logprobs or 0, "top_p": request.get("top_p"), "truncation": "disabled", "usage": None,
            "user": body.get("user"), "metadata": metadata,
        }
        for campo, valor in resposta.items():
            _validar_numeros_finitos(valor, campo)
        check_in_engine(engine, request)
        generation = Generation(context, request, stream)
    except OpenAIError as error:
        return error_response(error)
    finally:
        release_context_leases(context)

    builder = _ResponseBuilder(resposta, generation)
    headers = ignored_headers(ignored)
    if stream:
        return {"status": 200, "headers": headers, "sse": GenerationStream(builder.blocks(), generation.origin)}
    try:
        for _ in builder.events():
            pass
    except OpenAIError as error:
        return error_response(error)
    return {"status": 200, "headers": headers, "json": builder.response}


def register_routes(routes: Any) -> None:
    """Register the route of the Responses API.

    @param routes Router with `register(method, path, function)`.
    """
    routes.register("POST", "/v1/responses", create_response)
