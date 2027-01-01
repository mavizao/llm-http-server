"""Translator of the Anthropic Messages API.

Responsibilities:
- `POST /v1/messages`: translate the body into a contract request and answer a message, as JSON or as SSE
  (`message_start`, `ping`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`,
  `message_stop`).
- `POST /v1/messages/count_tokens`: count the prompt of the same body, through the same conversion.
- Errors always as `{"type": "error", "error": {"type", "message"}}`.

Messages:
- `system` messages before the conversation join the `system` field. Later ones, such as the context a coding client adds
  in the middle of a session, keep their chronological position, so the prefix before them does not change between turns.
- `tool_use` blocks become `tool_calls`; each `tool_result` becomes a `tool` message, in block order, and the user text after
  it a `user` message. The templates have no error field, so `is_error` puts TOOL_ERROR_PREFIX before the result.
- The `thinking` blocks of the history become the `thinking` of the assistant message, for an engine with
  `Capabilities.thinking_history`; the others do not render them, so they are dropped. `redacted_thinking` has no readable
  text and is always dropped. The text of a `compaction` block stays in the assistant message.
- `search_result`, in a user message or in a `tool_result`, becomes text. `tool_reference`, in a `tool_result`, becomes a
  text mark with the name of the tool: every tool of `tools` is already in the prompt.

Media, in user messages and in `tool_result`, always inline: `image` in base64 and `document` as base64 PDF, text or
content blocks. A PDF with a text layer becomes text in any engine; images and scanned files need the type in
`Capabilities.media`. Consecutive texts are joined by a line break, and nothing goes between a text and a media item.

Tools:
- `tools` becomes `tools`; tools run by Anthropic are refused. The list is validated even with `tool_choice`
  `none`, which then drops it. `any` and `tool` force the call; `disable_parallel_tool_use` keeps only the first one.
- A `tool_addition` block of a `system` message adds a tool after those of `tools`. The templates have a single list, at
  the beginning of the prompt, so a new tool changes the prompt from there on, a definition cannot be replaced and
  `tool_removal` is refused.

Thinking: `disabled` turns it off, `enabled` and `adaptive` turn it on, and an absent field keeps the default of the engine.
`budget_tokens` becomes `thinking_budget`. Thinking on with a forced call is a 400. In the answer it is a `thinking` block
with an empty signature. `output_config.effort` becomes the nearest effort the engine has; as it does not turn thinking on,
it has no effect while thinking is off.

Structured output: `output_config.format`, or the older `output_format`, becomes `response_format`.

Sampling: an omitted field takes the default of the engine for the thinking mode of the request. `max_tokens` above the
engine limit is reduced by the engine, not refused.

Parameters without effect: a parameter the engine does not declare is accepted, and the answer names it in the
`x-ignored-parameters` header. Budget enforcement and output effort require separate HTTP features.
Without budget support the server still validates the budget but does not forward it.

The answer echoes the requested model name. Version, beta and authentication headers are ignored here. A refusal found by
`Engine.check_request` is a JSON 400 even with `stream: true`; one that comes after the start is an `error` event.

@package llm_http_server.translators.anthropic
@llmdoc Streams go through `core.keepalive.GenerationStream`: the `ping` depends on an event of the engine, and
        `message_start` only leaves after the queue.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterator

from ..contract import (Capabilities, MediaError, ModelSwitchInProgress, Engine, Request, InvalidRequest,
                        REFUSAL_CONTEXT_EXCEEDED, thinking_active, resolve_prompt_tokens)
from ..core.keepalive import GenerationStream
from ..core.router_engine import ModelNotLoadedError, release_context_leases, resolve_context_engine
from ..tools import (template_tool, prepare_tools, serialize_arguments, validate_tools,
                     validate_history)
from . import (EngineDefaultsError, InvalidParameter, closest_effort, ignored_headers, open_generation,
               preparar_historico, read_sampling, structured_output, validar_orcamento)
from .media import (AUDIO_REFUSAL, URL_REFUSAL, MediaReader, Piece, check_mime, decode_base64, join_parts,
                    file_name)

REASONS = {"end_turn": "end_turn", "max_tokens": "max_tokens", "stop_sequence": "stop_sequence", "tool_call": "tool_use"}
"""End reason of the engine to `stop_reason`."""

STATUS_ERROR = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}
"""HTTP status of each error type."""

MAX_TEMPERATURE = 1.0

EFFORTS = ("low", "medium", "high", "xhigh", "max")
"""Values of `output_config.effort`."""

SCHEMA_NAME = "output"
"""Name given to the schema of a structured output, which has none in this API."""

TOOL_ID_PREFIX = "toolu_"
"""Prefix of the emitted `tool_use` ids; the engine generates the rest."""

TOOL_ERROR_PREFIX = "[tool error]\n"

CHOICES = {"auto": None, "any": {"type": "required"}}
"""`tool_choice.type` to `tool_choice`; `tool` and `none` are handled apart."""

DELTA_BLOCKS = {"text": "text", "thinking": "thinking"}
"""Event of the engine to block type, which is also the name of the content field."""

DELTAS_SSE = {"text": "text_delta", "thinking": "thinking_delta"}
"""Block type to the `delta` type of a stream."""


class AnthropicError(Exception):
    """Error answered in the format of the Anthropic API."""

    def __init__(self, kind: str, message: str, *, status: int | None = None) -> None:
        """Store the type, HTTP status and message.

        @param kind Key of STATUS_ERROR.
        @param message English message.
        @param status Optional explicit HTTP status override.
        @throws ValueError Unknown type.
        """
        super().__init__(message)
        if kind not in STATUS_ERROR:
            raise ValueError(f"unknown Anthropic error type: {kind}")
        self.kind = kind
        self.message = message
        self.status = STATUS_ERROR[kind] if status is None else int(status)


def _invalid(message: str) -> AnthropicError:
    """Build the error of an invalid request.

    @param message English message, starting with the path of the field.
    @return `invalid_request_error`.
    """
    return AnthropicError("invalid_request_error", message)


def register_routes(routes: Any) -> None:
    """Register the routes of the Anthropic API.

    @param routes Router with `register(method, path, function)`.
    """
    routes.register("POST", "/v1/messages", handle_messages)
    routes.register("POST", "/v1/messages/count_tokens", handle_count)


def error_response(kind: str, message: str, *, status: int | None = None) -> dict:
    """Build the route response of an error.

    @param kind Key of STATUS_ERROR.
    @param message English message.
    @param status Optional explicit HTTP status override.
    @return Response in the format of the core.
    """
    http_status = STATUS_ERROR[kind] if status is None else int(status)
    return {"status": http_status, "headers": {"Content-Type": "application/json"},
            "json": {"type": "error", "error": {"type": kind, "message": message}}}


def sse_block(event: str, data: dict) -> str:
    """Format a complete SSE block.

    @param event Event name.
    @param data Data of the event.
    @return `event:` and `data:` lines ended by an empty line.
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _block_type(block: Any, where: str) -> Any:
    """Read the `type` of a block.

    @param block Content block.
    @param where Path of the field, for the message.
    @return Value of `type`.
    @throws AnthropicError Not an object.
    """
    if not isinstance(block, dict):
        raise _invalid(f"{where}: block must be an object")
    return block.get("type")


def _block_text(block: dict, where: str) -> str:
    """Read the text of a `text` block.

    @param block `text` block.
    @param where Path of the field, for the message.
    @return Text.
    @throws AnthropicError No text.
    """
    if not isinstance(block.get("text"), str):
        raise _invalid(f"{where}: text block without a text field")
    return block["text"]


def _block_refusal(kind: Any, where: str) -> AnthropicError:
    """Build the refusal of a block that is not accepted there.

    @param kind `type` of the block.
    @param where Path of the field, for the message.
    @return Error ready to raise.
    """
    if kind in ("audio", "input_audio"):
        return _invalid(f"{where}: {AUDIO_REFUSAL}")
    if kind in ("image", "document"):
        return _invalid(f"{where}: '{kind}' blocks are only accepted in user messages and inside tool_result")
    return _invalid(f"{where}: unsupported block type: {kind}")


def _texts(content: Any, where: str) -> str:
    """Read content that only accepts text.

    @param content String, list of `text` blocks or None.
    @param where Path of the field, for the message.
    @return Texts joined by a line break; empty for None.
    @throws AnthropicError Another block type or an invalid format.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _invalid(f"{where}: expected text or a list of blocks")
    parts = []
    for block in content:
        kind = _block_type(block, where)
        if kind != "text":
            raise _block_refusal(kind, where)
        parts.append(_block_text(block, where))
    return "\n".join(parts)


def _source(block: dict, where: str) -> dict:
    """Read the `source` of an `image` or `document` block.

    @param block Block.
    @param where Path of the block, for the message.
    @return Source object.
    @throws AnthropicError Missing, or a URL.
    """
    source = block.get("source")
    if not isinstance(source, dict):
        raise _invalid(f"{where}.source: required field (object)")
    if source.get("type") == "url":
        raise _invalid(f"{where}.source: {URL_REFUSAL}")
    return source


def _read_image(block: dict, where: str, reader: MediaReader) -> Piece:
    """Read an `image` block.

    @param block `image` block.
    @param where Path of the block, for the message.
    @param reader Media of the request.
    @return `media` part.
    @throws AnthropicError Source that is not base64. MediaRefusal, MediaError or InvalidRequest From the reader.
    """
    source = _source(block, where)
    if source.get("type") != "base64":
        raise _invalid(f"{where}.source.type: only 'base64' image sources are supported (got {source.get('type')!r})")
    return reader.to_base64(source.get("data"), source.get("media_type"), "image")


def _read_document(block: dict, where: str, reader: MediaReader) -> list[Piece]:
    """Read a `document` block.

    @param block `document` block, with a `base64` PDF, `text` or `content` source.
    @param where Path of the block, for the message.
    @param reader Media of the request.
    @return Texts and `media` parts, in order. A titled text starts with `[Document: title]`.
    @throws AnthropicError Invalid source. MediaRefusal, MediaError or InvalidRequest From the reader.
    """
    source = _source(block, where)
    title = file_name(block.get("title"))
    kind = source.get("type")
    if kind == "base64":
        mime = check_mime(source.get("media_type"), "pdf")
        return [reader.pdf(mime, decode_base64(source.get("data")), title, "Document")]
    if kind == "text":
        if not isinstance(source.get("data"), str):
            raise _invalid(f"{where}.source.data: text document requires a string")
        pieces: list[Piece] = [source["data"]]
    elif kind == "content":
        content = source.get("content")
        where = f"{where}.source.content"
        if isinstance(content, str):
            pieces = [content]
        elif isinstance(content, list):
            pieces = []
            for position, sub_block in enumerate(content):
                subtype = _block_type(sub_block, where)
                if subtype == "text":
                    pieces.append(_block_text(sub_block, where))
                elif subtype == "image":
                    pieces.append(_read_image(sub_block, f"{where}.{position}", reader))
                else:
                    raise _block_refusal(subtype, where)
        else:
            raise _invalid(f"{where}: content document requires a string or a list of blocks")
    else:
        raise _invalid(f"{where}.source.type: expected 'base64', 'text' or 'content'")
    return [f"[Document: {title}]", *pieces] if title else pieces


def _read_media(block: dict, where: str, reader: MediaReader) -> list[Piece]:
    """Read an `image` or `document` block, turning its refusals into errors of the API.

    @param block Block.
    @param where Path of the block, for the message.
    @param reader Media of the request.
    @return Texts and `media` parts, in order.
    @throws AnthropicError `invalid_request_error` for a refusal, `api_error` when the engine fails to prepare the item.
    """
    try:
        return [_read_image(block, where, reader)] if block["type"] == "image" else _read_document(block, where, reader)
    except AnthropicError:
        raise
    except MediaError as error:
        raise _invalid(f"{where}: {error}") from error
    except ModelSwitchInProgress as switch:
        raise AnthropicError("overloaded_error", f"engine: {switch}") from switch
    except InvalidRequest as refusal:
        if refusal.refusal == REFUSAL_CONTEXT_EXCEEDED and str(refusal).startswith("prompt is too long:"):
            raise _invalid(f"{refusal} ({where})") from refusal
        raise _invalid(f"engine: {where}: {refusal}") from refusal
    except Exception as error:
        raise AnthropicError("api_error", f"engine: failure while preparing media: {type(error).__name__}: "
                             f"{error}") from error


def _read_search_result(block: dict, where: str) -> str:
    """Turn a `search_result` block into text. Only the inline data is read; nothing is fetched.

    @param block `search_result` block.
    @param where Path of the field, for the message.
    @return Text, after a `[Search Result: title (source)]` line when either is given.
    @throws AnthropicError Wrong type of `title`, `source` or `content`.
    """
    for field in ("title", "source"):
        if block.get(field) is not None and not isinstance(block[field], str):
            raise _invalid(f"{where}.{field}: must be a string")
    title, source = (block.get("title") or "").strip(), (block.get("source") or "").strip()
    text = _texts(block.get("content"), f"{where}.content")
    header = " ".join(part for part in (title, f"({source})" if source else "") if part)
    if not header:
        return text
    return f"[Search Result: {header}]\n{text}" if text else f"[Search Result: {header}]"


def _read_tool_reference(block: dict, where: str) -> str:
    """Turn a `tool_reference` block of a `tool_result` into a text mark.

    @param block Block with `tool_name` (or `name`).
    @param where Path of the field, for the message.
    @return `[tool_reference: name]`.
    @throws AnthropicError No name.
    """
    name = block.get("tool_name") if block.get("tool_name") is not None else block.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _invalid(f"{where}: tool_reference block requires a non-empty tool_name")
    return f"[tool_reference: {name.strip()}]"


def _read_user_block(block: dict, kind: Any, where: str, position: int, reader: MediaReader) -> list[Piece]:
    """Read a block accepted both in a user message and in a `tool_result`.

    @param block Block.
    @param kind `type` of the block.
    @param where Path of the list, for the message.
    @param position Position in the list.
    @param reader Media of the request.
    @return Texts and `media` parts, in order.
    @throws AnthropicError Block not accepted, or invalid.
    """
    if kind == "text":
        return [_block_text(block, where)]
    if kind in ("image", "document"):
        return _read_media(block, f"{where}.{position}", reader)
    if kind == "search_result":
        return [_read_search_result(block, where)]
    raise _block_refusal(kind, where)


def _read_tool_result(block: dict, where: str, reader: MediaReader) -> str | list[dict]:
    """Read the content of a `tool_result` block.

    @param block `tool_result` block.
    @param where Path of the field, for the message.
    @param reader Media of the request.
    @return Content of the `tool` message, starting with TOOL_ERROR_PREFIX when `is_error`.
    @throws AnthropicError Invalid format or block.
    """
    if not isinstance(block.get("is_error"), (bool, type(None))):
        raise _invalid(f"{where}: is_error must be a boolean")
    content = block.get("content")
    pieces: list[Piece] = []
    if isinstance(content, str):
        pieces.append(content)
    elif isinstance(content, list):
        for position, sub_block in enumerate(content):
            kind = _block_type(sub_block, where)
            if kind == "tool_reference":
                pieces.append(_read_tool_reference(sub_block, where))
            else:
                pieces.extend(_read_user_block(sub_block, kind, where, position, reader))
    elif content is not None:
        raise _invalid(f"{where}: expected text or a list of blocks")
    if block.get("is_error"):
        if pieces and isinstance(pieces[0], str):
            pieces[0] = TOOL_ERROR_PREFIX + pieces[0]
        else:
            pieces.insert(0, TOOL_ERROR_PREFIX)
    return join_parts(pieces, "\n")


def _user_messages(blocks: list, where: str, reader: MediaReader) -> list[dict]:
    """Translate the blocks of a user message.

    @param blocks List of blocks.
    @param where Path of the field, for the message.
    @param reader Media of the request.
    @return One `tool` message per `tool_result` and one `user` message per run of other blocks, in order. No block at all
            gives an empty `user` message.
    @throws AnthropicError Invalid block.
    """
    output: list[dict] = []
    pieces: list[Piece] = []
    for position, block in enumerate(blocks):
        kind = _block_type(block, where)
        if kind != "tool_result":
            pieces.extend(_read_user_block(block, kind, where, position, reader))
            continue
        if pieces:
            output.append({"role": "user", "content": join_parts(pieces, "\n")})
            pieces = []
        output.append({"role": "tool", "content": _read_tool_result(block, f"{where}.tool_result", reader),
                       "tool_call_id": block.get("tool_use_id")})
    if pieces or not output:
        output.append({"role": "user", "content": join_parts(pieces, "\n")})
    return output


def _assistant_message(blocks: list, where: str, capabilities: Capabilities, ignored: list[str]) -> dict:
    """Translate the blocks of an assistant message.

    @param blocks List of blocks.
    @param where Path of the field, for the message.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives `messages.thinking` when the engine does not take the thinking of the history.
    @return `assistant` message, with `tool_calls` when there are `tool_use` blocks and `thinking` when there is any. The
            templates put the thinking before the text and the calls after it.
    @throws AnthropicError Invalid block.
    """
    texts, calls, thinking = [], [], []
    for block in blocks:
        kind = _block_type(block, where)
        if kind == "text":
            texts.append(_block_text(block, where))
        elif kind == "tool_use":
            if not isinstance(block.get("input"), dict):
                raise _invalid(f"{where}: tool_use block needs an object input")
            calls.append({"id": block.get("id"), "name": block.get("name"), "arguments": block["input"]})
        elif kind == "compaction":
            summary = block.get("content")
            if summary is not None and not isinstance(summary, str):
                raise _invalid(f"{where}: compaction block content must be a string or null")
            if summary:
                texts.append(summary)
        elif kind == "thinking":
            if not capabilities.thinking_history:
                ignored.append("messages.thinking")
            elif not isinstance(block.get("thinking"), str):
                raise _invalid(f"{where}: thinking block without a thinking field")
            elif block["thinking"]:
                thinking.append(block["thinking"])
        elif kind == 'redacted_thinking':
            ignored.append('messages.redacted_thinking')
        else:
            raise _block_refusal(kind, where)
    message = {"role": "assistant", "content": "\n".join(texts)}
    if thinking:
        message["thinking"] = "\n".join(thinking)
    if calls:
        message["tool_calls"] = calls
    return message


def _system_message(content: Any, where: str) -> tuple[str, list[tuple[str, dict]]]:
    """Split a `system` message into its text and its tool additions.

    @param content String or list of blocks.
    @param where Path of the field, for the message.
    @return Texts joined by a line break, and each `tool_addition` as (path of the block, `tool` object).
    @throws AnthropicError Any other block. `tool_removal` is refused because the engine cannot take a tool out of a prompt
            from some point of the conversation on.
    """
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise _invalid(f"{where}: expected text or a list of blocks")
    texts, additions = [], []
    for position, block in enumerate(content):
        kind = _block_type(block, where)
        if kind == "text":
            texts.append(_block_text(block, where))
        elif kind == "tool_addition":
            if not isinstance(block.get("tool"), dict):
                raise _invalid(f"{where}.{position}.tool: required field (object)")
            additions.append((f"{where}.{position}", block["tool"]))
        elif kind == "tool_removal":
            raise _invalid(f"{where}.{position}: tool_removal is not supported; the local engine cannot remove a tool "
                           "mid-conversation")
        else:
            raise _block_refusal(kind, where)
    return "\n".join(texts), additions


def convert_messages(messages: Any, reader: MediaReader,
                     ignored: list[str] | None = None) -> tuple[list[dict], list[str], list[tuple[str, dict]]]:
    """Translate `messages`.

    @param messages Value of `messages`.
    @param reader Media of the request.
    @param ignored List that receives the names of what the engine does not take.
    @return Contract messages (late `system` ones in place, dropped when blank), texts of the initial `system` messages,
            and the tool additions of all `system` messages, in order.
    @throws AnthropicError Empty list, unknown role, invalid block, or a `tool_result` without a pending `tool_use`.
    """
    if not isinstance(messages, list) or not messages:
        raise _invalid("messages: must be a non-empty list")
    converted_messages: list[dict] = []
    system_texts: list[str] = []
    additions: list[tuple[str, dict]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise _invalid(f"messages.{index}: must be an object")
        role, content = message.get("role"), message.get("content")
        where = f"messages.{index}.content"
        if role == "system":
            text, new_ones = _system_message(content, where)
            additions.extend(new_ones)
            if not converted_messages:
                system_texts.append(text)
            elif text.strip():
                converted_messages.append({"role": "system", "content": text})
        elif role not in ("user", "assistant"):
            raise _invalid(f"messages.{index}.role: use 'user', 'assistant' or 'system'")
        elif isinstance(content, str):
            converted_messages.append({"role": role, "content": content})
        elif not isinstance(content, list):
            raise _invalid(f"{where}: expected text or a list of blocks")
        elif role == "assistant":
            converted_messages.append(_assistant_message(content, where, reader.capabilities,
                                                         [] if ignored is None else ignored))
        else:
            converted_messages.extend(_user_messages(content, where, reader))
    if not converted_messages:
        raise _invalid("messages: needs at least one 'user' or 'assistant' message")
    try:
        validate_history(converted_messages)
    except ValueError as error:
        raise _invalid(f"messages: {error}") from error
    return converted_messages, system_texts, additions


def request_system(body: dict, system_texts: list[str]) -> str:
    """Build the system prompt.

    @param body Request body.
    @param system_texts Texts of the initial `system` messages.
    @return The `system` field and those texts, separated by an empty line; blank ones are dropped.
    @throws AnthropicError Invalid `system`.
    """
    parts = [_texts(body.get("system"), "system"), *system_texts]
    return "\n\n".join(part for part in parts if part.strip())


def _tool_from_body(tool: Any, where: str) -> dict:
    """Translate a tool definition.

    @param tool Item of `tools`, or `definition` of a `tool_addition`.
    @param where Path of the field, for the message.
    @return Tool in the form of `template_tool`. Fields that do not change the prompt (`cache_control`,
            `defer_loading`, `eager_input_streaming`) stay out.
    @throws AnthropicError Not an object, a tool run by Anthropic, or no `input_schema`.
    """
    kind = _block_type(tool, where)
    if kind not in (None, "custom"):
        raise _invalid(f"{where}: '{kind}' tools (run by Anthropic) are not supported")
    if not isinstance(tool.get("input_schema"), dict):
        raise _invalid(f"{where}.input_schema: required field (object)")
    return template_tool(tool.get("name"), tool.get("description"), tool["input_schema"])


def _canonical_json(value: Any) -> str:
    """Serialize a JSON value in a single form, to compare definitions.

    @param value JSON value.
    @return JSON with sorted keys. Unlike `==`, it tells `true` from `1`, as the prompt does.
    """
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _join_additions(list_: list[dict], additions: list[tuple[str, dict]]) -> None:
    """Add the tools of the `tool_addition` blocks to the list, in order.

    @param list_ Tools of `tools`, changed in place.
    @param additions Pairs of `convert_messages`.
    @throws AnthropicError `tool_reference` to a tool outside `tools`, unknown type, invalid definition, or a different
            definition for a name already in the list.
    @llmdoc `tool_reference` only confirms that the name is in `tools`: deferred tools are in the prompt from the start.
            Sending the same definition again changes nothing.
    """
    by_name = {tool["function"]["name"]: tool for tool in list_
               if isinstance(tool["function"].get("name"), str)}
    declared = set(by_name)
    for where, tool in additions:
        kind = tool.get("type")
        if kind == "tool_reference":
            name = tool.get("name")
            if not isinstance(name, str) or name not in declared:
                raise _invalid(f"{where}.tool.name: tool_reference must name a tool declared in tools: {name!r}")
            continue
        if kind != "tool_definition":
            raise _invalid(f"{where}.tool.type: use 'tool_reference' or 'tool_definition' (got {kind!r})")
        new_one = _tool_from_body(tool.get("definition"), f"{where}.tool.definition")
        try:
            validate_tools([new_one])
        except ValueError as error:
            raise _invalid(f"{where}.tool.definition: {error}") from error
        name = new_one["function"]["name"]
        if name not in by_name:
            list_.append(new_one)
            by_name[name] = new_one
        elif _canonical_json(by_name[name]) != _canonical_json(new_one):
            raise _invalid(f"{where}.tool.definition: tool {name!r} already exists with a different definition; "
                           "the local engine cannot replace a definition mid-conversation")


def convert_tools(body: dict, additions: list[tuple[str, dict]]) -> dict[str, Any]:
    """Translate `tools`, the tool additions and `tool_choice`.

    @param body Request body.
    @param additions Tool additions of `convert_messages`.
    @return `tools`, `tool_choice` and `single_call`, each only when it applies. Empty without tools or
            with `tool_choice` `none`. A null `tool_choice` counts as `auto`.
    @throws AnthropicError Malformed tools, addition or choice, or a forced choice of a tool that is not in the list.
    """
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise _invalid("tools: must be a list")
    list_ = [_tool_from_body(tool, f"tools.{index}") for index, tool in enumerate(tools or [])]
    _join_additions(list_, additions)
    raw_choice = body.get("tool_choice")
    if raw_choice is None:
        raw_choice = {"type": "auto"}
    if not isinstance(raw_choice, dict) or raw_choice.get("type") not in ("auto", "any", "tool", "none"):
        raise _invalid("tool_choice: type must be auto, any, tool or none")
    without_parallel = raw_choice.get("disable_parallel_tool_use", False)
    if not isinstance(without_parallel, bool):
        raise _invalid("tool_choice.disable_parallel_tool_use: must be a boolean")
    fields: dict[str, Any] = {}
    if list_:
        fields["tools"] = list_
    try:
        prepare_tools(fields)
    except ValueError as error:
        raise _invalid(f"tools: {error}") from error
    if raw_choice["type"] == "none":
        return {}
    if raw_choice["type"] == "tool":
        choice = {"type": "specific", "name": raw_choice.get("name")}
    else:
        choice = CHOICES[raw_choice["type"]]
    if choice is not None:
        fields["tool_choice"] = choice
    if list_ and without_parallel:
        fields["single_call"] = True
    try:
        prepare_tools(fields)
    except ValueError as error:
        raise _invalid(f"tool_choice: {error}") from error
    return fields


def convert_thinking(thinking: Any, forced: bool, capabilities: Capabilities,
                     ignored: list[str] | None = None) -> dict[str, Any]:
    """Translate the `thinking` field.

    @param thinking Value of the field, or None.
    @param forced True when `tool_choice` forces a call.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives `thinking.budget_tokens` when the engine does not take it.
    @return `{"template_variables": {"enable_thinking": bool}, "thinking_budget"?: int}`, or empty to keep the default of
            the engine.
    @throws AnthropicError Malformed field, `enabled` without a `budget_tokens` of at least 1024, or thinking on with a
            forced call, which the official API refuses too.
    """
    if thinking is None:
        return {}
    if not isinstance(thinking, dict):
        raise _invalid("thinking: must be an object with a type field")
    kind = thinking.get("type")
    if kind == "disabled":
        return {"template_variables": {"enable_thinking": False}}
    if kind not in ("enabled", "adaptive"):
        raise _invalid("thinking.type: use 'enabled', 'disabled' or 'adaptive'")
    if kind == "enabled":
        budget = thinking.get("budget_tokens")
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1024:
            raise _invalid("thinking.budget_tokens: must be an integer greater than or equal to 1024")
    if forced:
        raise _invalid("thinking: tool_choice any or tool forces the tool call and turns thinking off; "
                       "use thinking disabled or tool_choice auto")
    fields: dict[str, Any] = {"template_variables": {"enable_thinking": True}}
    if kind == "enabled":
        if 'thinking_budget' in capabilities.recursos_http:
            fields["thinking_budget"] = budget
        elif ignored is not None:
            ignored.append("thinking.budget_tokens")
    return fields


def convert_output(body: dict, request: Request, capabilities: Capabilities,
                   ignored: list[str] | None = None) -> dict[str, Any]:
    """Translate `output_config` and the older `output_format`.

    @param body Request body.
    @param request Request so far, with `tool_choice` and `template_variables`.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the names of the fields without effect.
    @return `response_format` and `template_variables` with the effort, each only when it applies.
    @throws AnthropicError Invalid field.
    @llmdoc The official API always obeys the schema, so `strict` is true.
    """
    unused = [] if ignored is None else ignored
    config = body.get("output_config")
    aceita_esforco = 'anthropic_effort' in capabilities.recursos_http
    if not capabilities.extended and not aceita_esforco:
        if isinstance(config, dict):
            if config.get('effort') is not None:
                unused.append('output_config.effort')
            structured_output(config.get('format'), 'output_config.format', capabilities, unused)
        structured_output(body.get('output_format'), 'output_format', capabilities, unused)
        return {}
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise _invalid("output_config: must be an object")
    fields: dict[str, Any] = {}
    where, format_ = "output_config.format", config.get("format")
    if format_ is None:
        where, format_ = "output_format", body.get("output_format")
    if isinstance(format_, dict):
        format_ = {**format_, "strict": True}
    try:
        response_format = structured_output(format_, where, capabilities, unused, default_name=SCHEMA_NAME)
    except InvalidParameter as error:
        raise _invalid(f"{error.parameter}: {error.rule}") from error
    if response_format is not None:
        fields["response_format"] = response_format
    effort = config.get("effort")
    if effort is None:
        return fields
    if not aceita_esforco:
        unused.append('output_config.effort')
        return fields
    if effort not in EFFORTS:
        raise _invalid(f"output_config.effort: use {', '.join(EFFORTS)}")
    level = closest_effort(effort, capabilities.thinking_efforts) if thinking_active(request, capabilities) else None
    if level is None:
        unused.append("output_config.effort")
    else:
        fields["template_variables"] = {**(request.get("template_variables") or {}), "reasoning_effort": level}
    return fields


def _check_body(context: dict) -> dict:
    """Read the body, resolve `context["engine"]` for `model` and check the requested model, on both routes.

    @param context Route context.
    @return Body.
    @throws AnthropicError `invalid_request_error` when the body is not an object or has no `model`; `not_found_error` (404)
            when the router or switch controller refuses the model; `overloaded_error` (529) when the model is
            being loaded or replaced.
    """
    body = context.get("body")
    if not isinstance(body, dict):
        raise _invalid("request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _invalid("model: required field")
    try:
        engine = resolve_context_engine(context, model)
    except ModelNotLoadedError as not_loaded:
        raise AnthropicError("not_found_error", str(not_loaded)) from not_loaded
    except ModelSwitchInProgress as switch_busy:
        raise AnthropicError("overloaded_error", f"engine: {switch_busy}") from switch_busy
    refusal = context["switch"].refuse_model(model, engine.model_metadata())
    if refusal is not None:
        raise AnthropicError("not_found_error", refusal)
    return body


def convert_prompt(body: dict, reader: MediaReader, ignored: list[str] | None = None) -> Request:
    """Translate the fields that shape the prompt, the same way to generate and to count.

    @param body Checked body.
    @param reader Media of the request.
    @param ignored List that receives the names of the fields without effect.
    @return Request with the model asked by the client, `system`, `messages`, tools, `template_variables`,
            `thinking_budget` and `response_format`, which some templates write in the prompt.
    @throws AnthropicError Invalid field.
    @llmdoc Messages come before tools, because their `tool_addition` blocks enter the tool list.
    """
    messages, system_texts, additions = convert_messages(body.get("messages"), reader, ignored)
    tools = convert_tools(body, additions)
    request = {"model": body["model"], "system": request_system(body, system_texts), "messages": messages, **tools,
               **convert_thinking(body.get("thinking"), "tool_choice" in tools, reader.capabilities, ignored)}
    direto = body.get('thinking_budget')
    if direto is not None:
        try:
            validar_orcamento(direto, reader.capabilities)
        except InvalidParameter as error:
            raise _invalid(f'{error.parameter}: {error.rule}') from error
        thinking = body.get('thinking') or {}
        if thinking.get('budget_tokens') is not None and direto != thinking['budget_tokens']:
            raise _invalid('thinking_budget conflicts with thinking.budget_tokens')
        if 'thinking_budget' in reader.capabilities.recursos_http:
            if (direto == 0 and reader.capabilities.http_features is not None
                    and thinking.get('type') in ('enabled', 'adaptive')):
                raise _invalid('thinking_budget: 0 conflicts with explicitly enabled thinking')
            request['thinking_budget'] = direto
        elif ignored is not None:
            ignored.append('thinking_budget')
    preparar_historico(messages, request.get('template_variables', {}), reader.capabilities)
    request.update(convert_output(body, request, reader.capabilities, ignored))
    return request


def convert_body(body: dict, engine: Engine, ignored: list[str] | None = None) -> Request:
    """Translate the body of `POST /v1/messages`.

    @param body Checked body. `metadata` and unknown fields are ignored.
    @param engine Engine of the route.
    @param ignored List that receives the names of the fields without effect.
    @return Complete request.
    @throws AnthropicError Invalid field, or `api_error` when the engine cannot give its sampling defaults.
    """
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise _invalid("max_tokens: must be an integer greater than zero")
    request = convert_prompt(body, MediaReader(engine, ignored=ignored), ignored)
    # Both budget spellings were handled together in convert_prompt, also used for counting.
    try:
        request.update(read_sampling({**body, 'thinking_budget': None}, engine,
                                     thinking_active(request, engine.capabilities), MAX_TEMPERATURE, ignored))
    except InvalidParameter as error:
        raise _invalid(f"{error.parameter}: {error.rule}") from error
    except EngineDefaultsError as error:
        raise AnthropicError("api_error", f"engine: invalid sampling configuration: {error}") from error
    stop = [] if body.get("stop_sequences") is None else body["stop_sequences"]
    if not isinstance(stop, list) or not all(isinstance(item, str) for item in stop):
        raise _invalid("stop_sequences: must be a list of strings")
    request.update(id="msg_" + uuid.uuid4().hex[:24], max_tokens=max_tokens, stop=stop)
    return request


def _error_class(event: dict) -> str:
    """Choose the error type of an `error` event.

    @param event `error` event.
    @return `invalid_request_error` for a refused request, `overloaded_error` during a model switch (the type clients of
            the API retry), `api_error` otherwise.
    """
    if event.get("invalid_request") is True:
        return "invalid_request_error"
    return "overloaded_error" if event.get("model_switch") is True else "api_error"


def _error_from_event(event: dict) -> AnthropicError:
    """Translate an `error` event.

    @param event `error` event.
    @return Error ready to raise.
    @llmdoc Context refusals keep `prompt is too long: ...` at the start of `message` so Anthropic clients parse the
            token counts and trigger automatic compaction.
    """
    message = str(event.get("message", "error without a message"))
    if event.get('reason') == 'invalid_tool_call':
        return AnthropicError('api_error', message, status=422)
    if event.get("refusal") == REFUSAL_CONTEXT_EXCEEDED and message.startswith("prompt is too long:"):
        return AnthropicError(_error_class(event), message)
    return AnthropicError(_error_class(event), f"engine: {message}")


def _error_from_exception(error: Exception) -> AnthropicError:
    """Translate an exception of `check_request` or `count_tokens`.

    @param error Exception.
    @return `invalid_request_error` for a refusal or a malformed request, `overloaded_error` during a model switch,
            `api_error` for any other failure.
    """
    if isinstance(error, ModelNotLoadedError):
        return AnthropicError("not_found_error", str(error))
    if isinstance(error, ModelSwitchInProgress):
        return AnthropicError("overloaded_error", f"engine: {error}")
    if isinstance(error, InvalidRequest) and error.refusal == REFUSAL_CONTEXT_EXCEEDED and str(error).startswith("prompt is too long:"):
        return _invalid(str(error))
    if isinstance(error, ValueError):
        return _invalid(f"engine: {error}")
    return AnthropicError("api_error", f"engine: {type(error).__name__}: {error}")


def _first_event(events: Iterator[dict]) -> dict:
    """Read the `start` event, needed before `message_start`, which already carries `input_tokens`.

    @param events Events of the engine.
    @return `start` event.
    @throws AnthropicError Error, unexpected event or end before it.
    """
    for event in events:
        kind = event.get("type")
        if kind == "start":
            return event
        if kind == "error":
            raise _error_from_event(event)
        if kind != "phase":
            raise AnthropicError("api_error", f"engine: unexpected event before the start: {kind}")
    raise AnthropicError("api_error", "engine: ended without a start event")


def _base_message(request: Request, content: list, usage: dict) -> dict:
    """Build the `message` object of the stream and of the JSON answer.

    @param request Request, with the id and the model name asked by the client.
    @param content Content blocks.
    @param usage `usage` object.
    @return Message with a null `stop_reason`.
    """
    return {"id": request["id"], "type": "message", "role": "assistant", "model": request["model"], "content": content,
            "stop_reason": None, "stop_sequence": None, "usage": usage}


def _usage(start_event: dict, end: dict | None = None) -> dict:
    """Build the `usage` object.

    @param start_event `start` event, whose cache reuse is an estimate.
    @param end `end` event, with the output tokens and the real cache reuse; None at the start of a stream.
    @return Usage in which, as in the API, `input_tokens` leaves out the tokens read from the cache.
    """
    end = end or {}
    prompt, reused = resolve_prompt_tokens(int(start_event.get("prompt_tokens", 0)),
                                           int(start_event.get("reused_tokens", 0)), end)
    return {"input_tokens": prompt - reused, "output_tokens": int(end.get("output_tokens", 0)),
            "cache_read_input_tokens": reused}


def _stop(end_event: dict, stop: list[str]) -> dict:
    """Build `stop_reason` and `stop_sequence`.

    @param end_event `end` event.
    @param stop Stop sequences of the request.
    @return Both fields. The sequence is the one the engine reports or, without it, the only one of the request.
    @throws AnthropicError Unknown reason.
    """
    reason = end_event.get("reason")
    if reason not in REASONS:
        raise AnthropicError("api_error", f"engine: unknown finish reason: {reason}")
    sequence = None
    if reason == "stop_sequence":
        sequence = end_event.get("matched_stop")
        if not isinstance(sequence, str):
            sequence = stop[0] if len(stop) == 1 else None
    return {"stop_reason": REASONS[reason], "stop_sequence": sequence}


def _tool_use_block(event: dict, entry: dict) -> dict:
    """Build the `tool_use` block of a `tool_call` event.

    @param event `tool_call` event.
    @param entry Value of `input` (empty in the `content_block_start` of a stream).
    @return Block.
    """
    return {"type": "tool_use", "id": TOOL_ID_PREFIX + event["id"], "name": event["name"], "input": entry}


def _empty_block(kind: str) -> dict:
    """Build an empty `text` or `thinking` block.

    @param kind Value of DELTA_BLOCKS.
    @return Block; the engine does not sign its thinking, so `signature` is empty.
    """
    if kind == "thinking":
        return {"type": "thinking", "thinking": "", "signature": ""}
    return {"type": "text", "text": ""}


def handle_messages(context: dict) -> dict:
    """Answer `POST /v1/messages`.

    @param context Route context.
    @return JSON or SSE response.
    @llmdoc The request is checked in the engine before choosing between JSON and SSE.
    """
    try:
        body = _check_body(context)
        engine = context["engine"]
        if not isinstance(body.get("stream"), (bool, type(None))):
            raise _invalid("stream: must be a boolean")
        ignored: list[str] = []
        request = convert_body(body, engine, ignored)
        headers = ignored_headers(ignored)
        try:
            engine.check_request(request)
            stream = bool(body.get("stream"))
            events = open_generation(engine, request, context.get('client_disconnected'))
        except Exception as error:
            raise _error_from_exception(error) from error
        if stream:
            return {"status": 200, "headers": {"Content-Type": "text/event-stream", "Cache-Control": "no-cache", **headers},
                    "sse": GenerationStream(generate_stream(events, request), events)}
        return {"status": 200, "headers": {"Content-Type": "application/json", **headers},
                "json": generate_response(events, request)}
    except AnthropicError as error:
        return error_response(error.kind, error.message, status=error.status)
    finally:
        release_context_leases(context)


def generate_response(events: Iterator[dict], request: Request) -> dict:
    """Consume a generation and build the whole message.

    @param events Generation opened with `open_generation`; closed at the end.
    @param request Checked request.
    @return Message with the `thinking`, `text` and `tool_use` blocks in order; without any content, an empty `text` block.
    @throws AnthropicError Failure of the engine, or call arguments with a non-finite number.
    """
    try:
        start_event = _first_event(events)
        content: list[dict] = []
        for event in events:
            kind = event.get("type")
            if kind in DELTA_BLOCKS:
                delta = event.get("delta", "")
                if not delta:
                    continue
                block_type = DELTA_BLOCKS[kind]
                if not content or content[-1]["type"] != block_type:
                    content.append(_empty_block(block_type))
                content[-1][block_type] += delta
            elif kind == "tool_call":
                # The core serializes `input` with the rest of the body, so non-finite numbers are refused here.
                serialize_arguments(event["arguments"])
                content.append(_tool_use_block(event, event["arguments"]))
            elif kind == "end":
                message = _base_message(request, content or [_empty_block("text")],
                                        _usage(start_event, event))
                return {**message, **_stop(event, request["stop"])}
            elif kind == "error":
                raise _error_from_event(event)
    except AnthropicError:
        raise
    except Exception as error:
        raise AnthropicError("api_error", f"engine: {type(error).__name__}: {error}") from error
    finally:
        events.close()
    raise AnthropicError("api_error", "engine: ended without an end event")


def generate_stream(events: Iterator[dict], request: Request) -> Iterator[str]:
    """Produce the SSE blocks of a message.

    @param events Generation opened with `open_generation`.
    @param request Checked request.
    @return `message_start`, `ping`, content blocks with increasing indexes, `message_delta` and `message_stop`; a failure
            becomes an `error` event and ends the stream.
    @llmdoc A block opens at its first delta and closes when another type or a call arrives, so there is no empty text
            block before a `tool_use`. Each `phase` event becomes an extra `ping`. `message_delta` repeats the input
            tokens, since the cache reuse of `message_start` is an estimate.
    """
    def block(name: str, **data: Any) -> str:
        """Format an event whose `type` repeats its name.

        @param name Event name.
        @param data Other fields.
        @return SSE block.
        """
        return sse_block(name, {"type": name, **data})

    try:
        start_event = _first_event(events)
        yield block("message_start", message=_base_message(request, [], _usage(start_event)))
        yield block("ping")
        index, is_open = -1, None
        for event in events:
            kind = event.get("type")
            if kind == "phase":
                yield block("ping")
            elif kind in DELTA_BLOCKS:
                delta = event.get("delta", "")
                if not delta:
                    continue
                block_type = DELTA_BLOCKS[kind]
                if is_open != block_type:
                    if is_open is not None:
                        yield block("content_block_stop", index=index)
                    index, is_open = index + 1, block_type
                    yield block("content_block_start", index=index, content_block=_empty_block(block_type))
                yield block("content_block_delta", index=index,
                            delta={"type": DELTAS_SSE[block_type], block_type: delta})
            elif kind == "tool_call":
                arguments = serialize_arguments(event["arguments"])
                if is_open is not None:
                    yield block("content_block_stop", index=index)
                    is_open = None
                index += 1
                yield block("content_block_start", index=index, content_block=_tool_use_block(event, {}))
                yield block("content_block_delta", index=index,
                            delta={"type": "input_json_delta", "partial_json": arguments})
                yield block("content_block_stop", index=index)
            elif kind == "end":
                events.close()  # the slot is free before the end of the answer is written
                stop_match = _stop(event, request["stop"])
                if index < 0:
                    index, is_open = 0, "text"
                    yield block("content_block_start", index=0, content_block=_empty_block("text"))
                if is_open is not None:
                    yield block("content_block_stop", index=index)
                yield block("message_delta", delta=stop_match, usage=_usage(start_event, event))
                yield block("message_stop")
                return
            elif kind == "error":
                raise _error_from_event(event)
        raise AnthropicError("api_error", "engine: ended without an end event")
    except AnthropicError as error:
        yield block("error", error={"type": error.kind, "message": error.message})
    except Exception as error:
        yield block("error", error={"type": "api_error", "message": f"engine: {type(error).__name__}: {error}"})


def handle_count(context: dict) -> dict:
    """Answer `POST /v1/messages/count_tokens`.

    @param context Route context.
    @return `{"input_tokens": n}`, or an error.
    @llmdoc The body goes through the same `convert_prompt` as the generation, so both agree on the prompt.
    """
    try:
        checked = _check_body(context)
        engine = context["engine"]
        ignored: list[str] = []
        request = convert_prompt(checked, MediaReader(engine, count_only=True, ignored=ignored), ignored)
        try:
            total = int(engine.count_tokens(request))
        except Exception as error:
            raise _error_from_exception(error) from error
    except AnthropicError as error:
        return error_response(error.kind, error.message, status=error.status)
    finally:
        release_context_leases(context)
    return {"status": 200, "headers": {"Content-Type": "application/json", **ignored_headers(ignored)},
            "json": {"input_tokens": total}}
