"""Simulated engine, to develop, demonstrate and test the server without a GPU.

Responsibilities:
- Implement `Engine` with realistic timing: prefill at `prefill_rate` tok/s with progress events, and decode at
  `decode_rate` tok/s with a variation per token.
- Generate deterministic text from the seed and the prompt, or exactly `fixed_answer` (3 characters per token), which
  lets a test emit `<tool_call>` or `</think>` split between events.
- Run up to `capabilities.slots` generations at the same time. With more than one slot, `state()` publishes `sequences`.
- Keep a prefix cache per slot: the beginning shared with the last context of the slot (prompt and answer) becomes
  `reused_tokens` and costs no prefill.
- Read the media types declared in `capabilities.media`, each item counting a fixed number of tokens.
- Interpret thinking and tool calls through `tools.parse_events`, like a real engine.
- Accept raw prompts, with or without a suffix, and report log probabilities of a made up distribution, when the
  capabilities declare them.
- Obey what a request may ask and can be seen from outside: `response_format` (a small value that fits the schema),
  `thinking_budget` (the thinking closes there), the thinking of the history, `preserve_thinking`, `add_vision_id` and the
  media options (they change the prompt and its token count).
- Mix `seed`, the penalties and `logit_bias` into the draw of the text: the same values give the same text again. There are
  no logits here, so they have no other meaning.
- Fail on purpose in a chosen phase, to test the failure path.

Time: every duration is computed in simulated time and the engine really sleeps `duration × time_scale`. With 1.0 the
wall clock follows the metrics; with 0.0 the generation is instantaneous and the metrics stay the same.

Tokens: about 4 characters per token over the serialized prompt. It is an approximation, not a tokenizer.

@package llm_http_server.mock
@llmdoc Reference implementation of `contract.Engine`; the core and the translators are tested against it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

from .contract import (EXTENDED_PARAMETERS, PHASES, ROLES, Capabilities, State, Event, Media, Engine, MediaBudget, Request,
                       InvalidRequest, output_budget, thinking_active, media_refusal)
from .reasoning import THINKING_END
from .tools import PreparedTools, parse_events, prepare_tools, validate_history

DEFAULT_CAPABILITIES = Capabilities(slots=1, max_context=131072)
SIMULATED_MODEL = "simulated-model"
CHARS_PER_TOKEN = 4
CHARS_PER_FIXED_CHUNK = 3
TOKENS_PER_MEDIA = 256
PIXELS_PER_TOKEN = 1024
"""Pixels of one media token, to turn `min_pixels` and `max_pixels` into tokens."""
SAMPLE_SCHEMA_DEPTH = 8
ERROR_PHASES = ("start",) + PHASES

SAMPLE_SENTENCES = (
    "Sure, I can help with that.",
    "Let's take it step by step to make the explanation clearer.",
    "The first step is to understand what the result should look like.",
    "Next, it is worth checking that the input data is complete.",
    "A good practice is to test with a small example before scaling up.",
    "If something does not work as expected, calmly review the previous step.",
    "The official documentation usually has useful examples.",
    "It also helps to write down each decision made along the way.",
    "That makes the process easier to repeat later.",
    "In short, organize, test, and only then move on.",
    "A small table can summarize the options side by side.",
    "What matters is keeping the main goal in sight.",
    "Remember that each case may need a different adjustment.",
    "When in doubt, start with the simplest option.",
    "After that, just follow the results for a few days.",
    "I hope these ideas are a useful starting point.",
)


@dataclass(frozen=True)
class SimulatedMedia:
    """Media item as the simulated engine wants it inside the message parts.

    @llmdoc `summary` is the SHA-256 of the data and of the options: two different items never share a prompt prefix.
    """

    kind: str
    summary: str
    tokens: int


def _content_text(content: str | list[dict]) -> str:
    """Serialize the content of a message.

    @param content Text or the list of parts.
    @return Text in which each media item takes exactly the characters of its tokens, so the count and the prefix cache
            treat text and media alike.
    """
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append(part["text"])
        else:
            media_item = part["media"]
            size = media_item.tokens * CHARS_PER_TOKEN
            parts.append((media_item.summary * math.ceil(size / len(media_item.summary)))[:size])
    return "".join(parts)


def serialize_prompt(messages: list[dict], system: str = "", tools: list | None = None,
                     prefix: str = "") -> str:
    """Build the continuous text the simulated engine "tokenizes".

    @param messages Contract messages.
    @param system System text, or empty.
    @param tools `tools` of the request, or None.
    @param prefix Forced beginning of the answer, or empty.
    @return Prompt with role markers, the forced prefix at the end.
    @llmdoc The answer is appended in the same form as an assistant message, so the next turn of the conversation matches
            the prefix. Generation and counting share this function.
    """
    parts = []
    if tools:
        parts.append("<tools>" + "\n".join(json.dumps(f, ensure_ascii=False) for f in tools) + "</tools>\n")
    if system:
        parts.append(f"<system>{system}\n")
    for message in messages:
        calls = "".join(
            "<tool_call>" + json.dumps({"name": c["name"], "arguments": c["arguments"]}, ensure_ascii=False)
            + "</tool_call>" for c in message.get("tool_calls") or [])
        thinking = f"{message['thinking']}\n{THINKING_END}\n\n" if message.get("thinking") else ""
        parts.append(f"<{message['role']}>{thinking}{_content_text(message['content'])}{calls}\n")
    return "".join(parts) + prefix


def _apply_template_variables(messages: list[dict], variables: dict) -> list[dict]:
    """Apply `preserve_thinking` and `add_vision_id` to the messages, as a chat template does.

    @param messages Contract messages, not changed.
    @param variables `template_variables` of the request.
    @return Messages. With `preserve_thinking` false, only the answers after the last user message keep their thinking;
            with `add_vision_id`, a numbered label goes before each image and each video.
    """
    if variables.get("preserve_thinking") is False:
        last = max((index for index, message in enumerate(messages) if message["role"] == "user"), default=0)
        messages = [{key: value for key, value in message.items() if key != "thinking" or index > last}
                    for index, message in enumerate(messages)]
    if not variables.get("add_vision_id"):
        return messages
    totals = {"Picture": 0, "Video": 0}
    output = []
    for message in messages:
        if isinstance(message["content"], list):
            parts = []
            for part in message["content"]:
                if part["type"] == "media":
                    label = "Video" if part["media"].kind == "video" else "Picture"
                    totals[label] += 1
                    parts.append({"type": "text", "text": f"{label} {totals[label]}: "})
                parts.append(part)
            message = {**message, "content": parts}
        output.append(message)
    return output


def sample_value(schema: Any, root: Any = None, depth: int = 0) -> Any:
    """Build a small value for a JSON Schema.

    @param schema Schema.
    @param root Whole schema, where a local `$ref` is looked up; None for `schema` itself.
    @param depth Levels above this one; below SAMPLE_SCHEMA_DEPTH only the mandatory properties are written.
    @return Value that fits the types, `enum`, `const`, `minItems` and mandatory properties of the schema. Other rules, such
            as `pattern`, are not followed.
    """
    root = schema if root is None else root
    if not isinstance(schema, dict) or depth > 4 * SAMPLE_SCHEMA_DEPTH:
        return "sample"
    if isinstance(schema.get("$ref"), str):
        target = root
        for key in schema["$ref"].lstrip("#/").split("/"):
            target = target.get(key) if isinstance(target, dict) else None
        return sample_value(target, root, depth + 1)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    for key in ("anyOf", "oneOf", "allOf"):
        if schema.get(key):
            return sample_value(schema[key][0], root, depth + 1)
    kind = schema.get("type", "object" if "properties" in schema else "string")
    kind = kind[0] if isinstance(kind, list) else kind
    if kind == "object":
        properties = schema.get("properties") or {}
        names = properties if depth < SAMPLE_SCHEMA_DEPTH else schema.get("required") or ()
        return {name: sample_value(properties.get(name), root, depth + 1) for name in names}
    if kind == "array":
        size = max(schema.get("minItems", 1), 1 if depth < SAMPLE_SCHEMA_DEPTH else 0)
        return [sample_value(schema.get("items"), root, depth + 1) for _ in range(size)]
    if kind in ("integer", "number"):
        return schema.get("minimum", 1)
    return {"boolean": True, "null": None}.get(kind, "sample")


def text_tokens(text: str) -> int:
    """Approximate the number of tokens of a text.

    @param text Any text.
    @return Ceiling of len(text) / 4.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _common_prefix(a: str, b: str) -> int:
    """Measure the shared beginning of two texts.

    @param a First text.
    @param b Second text.
    @return Number of equal characters from the start.
    """
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class SimulatedEngine(Engine):
    """Deterministic engine without a GPU, with realistic timing."""

    def __init__(
        self,
        capabilities: Capabilities = DEFAULT_CAPABILITIES,
        prefill_rate: float = 1500.0,
        decode_rate: float = 45.0,
        decode_variation: float = 0.15,
        seed: int = 0,
        time_scale: float = 1.0,
        model: str = SIMULATED_MODEL,
        mtp_acceptance: float = 0.69,
        answer_tokens: tuple[int, int] = (40, 220),
        media_tokens: int = TOKENS_PER_MEDIA,
        error_phase: str | None = None,
        error_message: str = "error injected into the simulated engine",
        fixed_answer: str | None = None,
    ) -> None:
        """Configure the simulated engine.

        @param capabilities What the engine declares: slots, context, media types, parameters and default thinking.
        @param prefill_rate Prefill tok/s.
        @param decode_rate Average decode tok/s of each generation.
        @param decode_variation Random variation of the interval between tokens (0.15 = ±15%).
        @param seed Seed of the text and of the variations.
        @param time_scale Multiplier of the real sleep (1.0 = wall clock, 0.0 = instantaneous).
        @param model Model id shown in `state()`.
        @param mtp_acceptance Average draft acceptance shown in the metrics.
        @param answer_tokens Range (minimum, maximum) of the natural answer length, which defines `end_turn`.
        @param media_tokens Tokens of each media item.
        @param error_phase When set (`start`, `reading` or `generating`), every request fails in that phase.
        @param error_message Message of the injected error.
        @param fixed_answer When set, every answer is exactly this text. With an open thinking block it starts inside the
               thinking; with a forced call it continues the forced prefix.
        @throws ValueError Invalid configuration.
        """
        if fixed_answer is not None and (not isinstance(fixed_answer, str) or not fixed_answer):
            raise ValueError("fixed_answer must be a non-empty string")
        if prefill_rate <= 0 or decode_rate <= 0:
            raise ValueError("prefill_rate and decode_rate must be positive")
        if time_scale < 0:
            raise ValueError("time_scale cannot be negative")
        if not 0 <= decode_variation < 1:
            raise ValueError("decode_variation must be in [0, 1)")
        if answer_tokens[0] < 1 or answer_tokens[1] < answer_tokens[0]:
            raise ValueError("answer_tokens must be (minimum >= 1, maximum >= minimum)")
        if media_tokens < 1:
            raise ValueError("media_tokens must be >= 1")
        self._validate_error_phase(error_phase)
        self.capabilities = capabilities
        self.prefill_rate = float(prefill_rate)
        self.decode_rate = float(decode_rate)
        self.decode_variation = float(decode_variation)
        self.seed = seed
        self.time_scale = float(time_scale)
        self.model = model
        self.mtp_acceptance = float(mtp_acceptance)
        self.answer_tokens = answer_tokens
        self.media_tokens = media_tokens
        self.error_phase = error_phase
        self.error_message = error_message
        self.fixed_answer = fixed_answer
        self._one_time_error: tuple[str, str] | None = None
        self._lock = threading.Lock()
        # Under `_lock`: running request of each slot (None = free), its cached text, and whether the last one failed.
        self._sequences: list[dict[str, Any] | None] = [None] * capabilities.slots
        self._caches = [""] * capabilities.slots
        self._order = 0
        self._failed = False

    @staticmethod
    def _validate_error_phase(phase: str | None) -> None:
        """Check the phase of an injected error.

        @param phase None or one of ERROR_PHASES.
        @throws ValueError Unknown phase.
        """
        if phase is not None and phase not in ERROR_PHASES:
            raise ValueError(f"unknown error phase: {phase!r} (use {ERROR_PHASES})")

    def fail_next(self, phase: str = "start", message: str = "error injected into the simulated engine") -> None:
        """Make only the next request fail.

        @param phase `start` (before the `start` event), `reading` (middle of the prefill) or `generating` (middle of the
               decode).
        @param message Message of the `error` event.
        @throws ValueError Unknown phase.
        """
        self._validate_error_phase(phase)
        with self._lock:
            self._one_time_error = (phase, message)

    def clear_cache(self) -> None:
        """Empty the prefix cache of every slot: the next request pays the whole prefill."""
        with self._lock:
            self._caches = [""] * self.capabilities.slots

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> SimulatedMedia:
        """Accept a media item without decoding it.

        @param media_item Validated item.
        @param budget Budget of the request.
        @return Item with the fixed number of tokens, inside the limits of `min_pixels` and `max_pixels`. In a video,
                `max_frames` is also a limit of tokens.
        @throws InvalidRequest Type not declared in `capabilities.media`, or above the budget.
        """
        if media_item.kind not in self.capabilities.media:
            raise media_refusal(media_item.kind)
        options, summary, tokens = media_item.options, hashlib.sha256(media_item.data), self.media_tokens
        if options:
            summary.update(json.dumps(options, sort_keys=True).encode())
            tokens = max(tokens, options.get("min_pixels", 0) // PIXELS_PER_TOKEN)
            for limit in (options.get("max_frames"), options.get("max_pixels", 0) // PIXELS_PER_TOKEN or None):
                tokens = tokens if limit is None else min(tokens, limit)
        budget.reserve(tokens)
        return SimulatedMedia(media_item.kind, summary.hexdigest(), tokens)

    def count_tokens(self, request: Request) -> int:
        """Count the prompt tokens by approximation, through the same path as the generation.

        @param request Request; `max_tokens` and `stop` are not read.
        @return Approximate tokens, with media and the forced prefix.
        @throws ValueError Invalid messages, tools or history. InvalidRequest Media the engine does not read.
        """
        return text_tokens(self._build_prompt(request)[1])

    def check_request(self, request: Request) -> None:
        """Check a request without taking a slot.

        @param request Request in the contract format.
        @throws ValueError Malformed request. InvalidRequest Does not fit the context, or media the engine does not read.
        """
        self._check(request)

    def _check(self, request: Request) -> tuple[PreparedTools, str, int, int]:
        """Validate a request and compute its budget.

        @param request Request in the contract format.
        @return Validated tools, serialized prompt, prompt tokens and output limit.
        @throws ValueError or InvalidRequest, as in `check_request`.
        """
        prepared, text = self._build_prompt(request)
        max_tokens = request.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
                                       or max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer")
        stop = request.get("stop") or []
        if not isinstance(stop, list) or not all(isinstance(p, str) and p for p in stop):
            raise ValueError("stop sequences must be a list of non-empty strings")
        response_format = request.get("response_format")
        if response_format is not None and response_format["type"] not in self.capabilities.structured_output:
            raise ValueError("response_format not declared in the capabilities")
        if (request.get("logprobs") or 0) > self.capabilities.max_logprobs:
            raise ValueError("logprobs above the capabilities")
        tokens = text_tokens(text)
        return prepared, text, tokens, output_budget(tokens, max_tokens, self.capabilities)

    def _build_prompt(self, request: Request) -> tuple[PreparedTools, str]:
        """Validate the fields that shape the prompt and serialize it.

        @param request Request in the contract format.
        @return Validated tools and serialized prompt.
        @throws ValueError Malformed request. InvalidRequest Media the engine does not read.
        """
        if not isinstance(request, dict):
            raise ValueError("request must be an object")
        if "prompt" in request:
            prompt, suffix = request["prompt"], request.get("suffix")
            if not self.capabilities.raw_prompt or not (prompt or suffix):
                raise ValueError("raw prompt empty or not declared in the capabilities")
            if suffix is not None and not (self.capabilities.fill_in_middle and isinstance(prompt, str)):
                raise ValueError("suffix not declared in the capabilities, or after token ids")
            text = prompt if isinstance(prompt, str) else "".join(f"{item % 0x10000:04x}" for item in prompt)
            return prepare_tools({}), text if suffix is None else f"<prefix>{text}<suffix>{suffix}<middle>"
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("request without messages")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ROLES:
                raise ValueError(f"message with an invalid role (use {ROLES})")
            self._validate_content(message)
        validate_history(messages)
        system = request.get("system") or ""
        if not isinstance(system, str):
            raise ValueError("the system prompt must be a string")
        prepared = prepare_tools(request)
        messages = _apply_template_variables(messages, request.get("template_variables") or {})
        return prepared, serialize_prompt(messages, system, prepared.tools, prepared.prefix)

    def _validate_content(self, message: dict) -> None:
        """Check the content of a message.

        @param message Contract message.
        @throws ValueError Neither text nor valid parts. InvalidRequest Media type the engine does not read.
        """
        if "thinking" in message and (message["role"] != "assistant" or not isinstance(message["thinking"], str)
                                      or not self.capabilities.thinking_history):
            raise ValueError("thinking outside an assistant message, or not declared in the capabilities")
        content = message.get("content")
        if isinstance(content, str):
            return
        if not isinstance(content, list) or message["role"] not in ("user", "tool"):
            raise ValueError("message without text content")
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                continue
            if kind != "media" or not isinstance(part.get("media"), SimulatedMedia):
                raise ValueError("message with an invalid content part")
            if part["media"].kind not in self.capabilities.media:
                raise media_refusal(part["media"].kind)

    def state(self) -> State:
        """Return a snapshot of the engine state.

        @return State in the contract format. `context_used` is the context of the running request, or what stayed
                cached when idle, summed over the slots.
        @llmdoc `current_request` is the oldest running request. `sequences` only exists with more than one slot.
        """
        with self._lock:
            active_ones = sorted((s for s in self._sequences if s is not None), key=lambda s: s["order"])
            sequences = [{key: value for key, value in s.items() if key != "order"} for s in active_ones]
            used = sum(text_tokens(cache) if sequence is None else sequence["consumed"] + sequence["output_tokens"]
                       for sequence, cache in zip(self._sequences, self._caches))
            failed = self._failed
        phases = {s["state"] for s in sequences}
        situation = "generating" if "generating" in phases else "reading" if phases else "error" if failed else "idle"
        state = {
            "state": situation,
            "context_used": used,
            "max_context": self.capabilities.max_context,
            "current_request": self._current_request(sequences[0]) if sequences else None,
            **self.model_metadata(),
        }
        if self.capabilities.slots > 1:
            state["sequences"] = sequences
        return state

    @staticmethod
    def _current_request(sequence: dict) -> dict:
        """Build `current_request` from a running request.

        @param sequence Item of `sequences`.
        @return Dictionary with `output_tokens` only once the decode has started.
        """
        fields = ["id", "tokens", "progress", "consumed", "base"]
        if sequence["state"] == "generating":
            fields.append("output_tokens")
        return {field: sequence[field] for field in fields}

    def model_metadata(self) -> State:
        """Return the model fields of the state.

        @return `model`, `model_name`, `active_model` and `max_context`.
        """
        return {"model": self.model, "model_name": self.model,
                "active_model": {"id": self.model, "name": self.model}, "max_context": self.capabilities.max_context}

    def _sleep(self, simulated_seconds: float) -> None:
        """Sleep a simulated duration, scaled by `time_scale`.

        @param simulated_seconds Duration in simulated time.
        """
        if self.time_scale > 0 and simulated_seconds > 0:
            time.sleep(simulated_seconds * self.time_scale)

    def _enter(self, request_id: str, prompt_text: str, prompt_tokens: int, use_cache: bool = True) -> int | None:
        """Take the free slot whose cache shares the longest beginning with the prompt.

        @param request_id Request id.
        @param prompt_text Serialized prompt.
        @param prompt_tokens Prompt tokens.
        @param use_cache False computes the whole prompt (`cache_prompt: false`).
        @return Slot, or None when all are busy.
        """
        with self._lock:
            free_slots = [slot for slot, sequence in enumerate(self._sequences) if sequence is None]
            if not free_slots:
                return None
            slot = max(free_slots, key=lambda v: _common_prefix(prompt_text, self._caches[v]))
            # At least one token is always computed.
            base = (min(_common_prefix(prompt_text, self._caches[slot]) // CHARS_PER_TOKEN, prompt_tokens - 1)
                    if use_cache else 0)
            self._order += 1
            self._failed = False
            self._sequences[slot] = {
                "order": self._order, "id": request_id, "slot": slot, "state": "reading", "tokens": prompt_tokens,
                "prompt_tokens": prompt_tokens, "consumed": base, "base": base, "progress": 0.0, "output_tokens": 0,
            }
            return slot

    def _update(self, slot: int, **fields: Any) -> None:
        """Update the running request of a slot.

        @param slot Slot.
        @param fields Fields of the request.
        """
        with self._lock:
            self._sequences[slot].update(fields)

    def _error(self, message: str) -> Event:
        """Record a failure and build its event.

        @param message Message of the error.
        @return `error` event. An idle engine reports `error` until the next request takes a slot.
        """
        with self._lock:
            self._failed = True
        return {"type": "error", "message": message}

    def generate(self, request: Request) -> Iterator[Event]:
        """Simulate a whole generation.

        @param request Request in the contract format.
        @return Contract events. Invalid request, busy engine and injected error become an `error` event.
        @llmdoc A `InvalidRequest` leaves the engine idle; other failures put it in `error`.
        """
        with self._lock:
            injected_error = self._one_time_error or ((self.error_phase, self.error_message) if self.error_phase else None)
            self._one_time_error = None
        try:
            prepared, prompt_text, prompt_tokens, max_tokens = self._check(request)
        except InvalidRequest as refusal:
            yield refusal.event()
            return
        except ValueError as problem:
            yield self._error(str(problem))
            return
        if injected_error and injected_error[0] == "start":
            yield self._error(injected_error[1])
            return
        request_id = str(request.get("id") or "req_simulated")
        slot = self._enter(request_id, prompt_text, prompt_tokens, request.get("cache_prompt") is not False)
        if slot is None:
            yield {"type": "error", "message": "engine busy: the server core must queue requests"}
            return
        try:
            events = self._simulate(request, slot, prompt_text, prompt_tokens, max_tokens, injected_error)
            if "prompt" in request:
                yield from events
            else:
                yield from parse_events(events, prepared, thinking_active(request, self.capabilities))
        finally:
            with self._lock:
                self._sequences[slot] = None

    def _simulate(self, request: Request, slot: int, prompt_text: str, prompt_tokens: int, max_tokens: int,
                  injected_error: tuple[str, str] | None) -> Iterator[Event]:
        """Simulate prefill and decode in a slot already taken.

        @param request Validated request.
        @param slot Slot.
        @param prompt_text Serialized prompt, with the forced prefix at the end.
        @param prompt_tokens Prompt tokens.
        @param max_tokens Output limit.
        @param injected_error (phase, message) of the error to inject, or None.
        @return `start`, `phase`, raw `text` and `end` events; the wrapper splits thinking and calls.
        """
        stop = request.get("stop") or []
        with self._lock:
            sequence = self._sequences[slot]
            request_id, reused = sequence["id"], sequence["base"]
        new_items = prompt_tokens - reused
        yield {"type": "start", "id": request_id, "prompt_tokens": prompt_tokens,
               "reused_tokens": reused}

        # Prefill in steps of up to 512 tokens, with at most 20 progress events after the initial 0.0.
        prefill_duration = new_items / self.prefill_rate
        steps = max(1, min(20, math.ceil(new_items / 512)))
        yield {"type": "phase", "phase": "reading", "progress": 0.0}
        for step in range(1, steps + 1):
            self._sleep(prefill_duration / steps)
            progress = step / steps
            if injected_error and injected_error[0] == "reading" and progress >= 0.5:
                yield self._error(injected_error[1])
                return
            self._update(slot, progress=progress, consumed=reused + round(new_items * progress))
            yield {"type": "phase", "phase": "reading", "progress": progress}

        drawn = {name: request[name] for name in ("seed", *EXTENDED_PARAMETERS) if name in request}
        key = f"{self.seed}\0{prompt_text}" + (json.dumps(drawn, sort_keys=True) if drawn else "")
        draw = random.Random(hashlib.sha256(key.encode("utf-8")).hexdigest())
        thinking = "prompt" not in request and thinking_active(request, self.capabilities)
        budget = request.get("thinking_budget") if thinking else None
        fixed_answer = self.fixed_answer
        if fixed_answer is None and "response_format" in request and "tool_choice" not in request:
            fixed_answer = self._structured_answer(request["response_format"], thinking)
        if fixed_answer is not None:
            if budget is not None:
                fixed_answer = self._cut_thinking(fixed_answer, budget * CHARS_PER_FIXED_CHUNK)
            fixed_ones = [fixed_answer[i:i + CHARS_PER_FIXED_CHUNK]
                          for i in range(0, len(fixed_answer), CHARS_PER_FIXED_CHUNK)]
            natural_length, pieces = len(fixed_ones), iter(fixed_ones)
        else:
            natural_length, pieces = draw.randint(*self.answer_tokens), self._pieces(draw)
            if budget is not None:
                pieces = itertools.chain(itertools.islice(pieces, budget), (f"\n{THINKING_END}\n\n",), pieces)
        if request.get("ignore_eos"):
            natural_length, pieces = max_tokens, itertools.chain(pieces, self._pieces(draw))
        self._update(slot, state="generating", progress=0.0)
        yield {"type": "phase", "phase": "generating"}

        accumulated = ""
        emitted = 0
        output_tokens = 0
        decode_time = 0.0
        first_token = 0.0
        reason = "end_turn"
        longest_stop = max((len(p) for p in stop), default=0)
        while True:
            interval = (1.0 / self.decode_rate) * (1.0 + draw.uniform(-self.decode_variation, self.decode_variation))
            self._sleep(interval)
            decode_time += interval
            if output_tokens == 0:
                first_token = interval
            piece = next(pieces)
            accumulated += piece
            output_tokens += 1
            if request.get("logprobs") is not None:
                yield {"type": "logprobs", "tokens": [self._logprobs(piece, request["logprobs"])]}
            if injected_error and injected_error[0] == "generating" and output_tokens * 2 >= min(natural_length, max_tokens):
                yield self._error(injected_error[1])
                return
            self._update(slot, progress=min(1.0, output_tokens / max_tokens), output_tokens=output_tokens)

            found = self._find_stop(accumulated, stop, max(0, emitted - longest_stop))
            if found is not None:
                stop_position, stop_sequence = found
                if stop_position > emitted:
                    yield {"type": "text", "delta": accumulated[emitted:stop_position]}
                accumulated = accumulated[:stop_position]
                emitted = stop_position
                reason = "stop_sequence"
                break
            safe = len(accumulated) - max(0, longest_stop - 1)
            if safe > emitted:
                yield {"type": "text", "delta": accumulated[emitted:safe]}
                emitted = safe
            if output_tokens >= max_tokens:
                reason = "max_tokens"
                break
            if output_tokens >= natural_length:
                break
        if emitted < len(accumulated):
            yield {"type": "text", "delta": accumulated[emitted:]}

        with self._lock:
            self._caches[slot] = prompt_text + f"<assistant>{accumulated}\n"
        yield {"type": "end", "reason": reason, "output_tokens": output_tokens, "metrics": {
            "prefill_tok_s": round(new_items / prefill_duration, 3),
            "decode_tok_s": round(output_tokens / decode_time, 3),
            "ttft_ms": round((prefill_duration + first_token) * 1000.0, 3),
            "time_per_token_ms": round(decode_time * 1000.0 / output_tokens, 3),
            "mtp_acceptance": round(min(1.0, max(0.0, self.mtp_acceptance + draw.uniform(-0.05, 0.05))), 4),
            "engram_misses": draw.randint(0, 40) * output_tokens,
            "engram_wait_ms": 0.0,
            "duration_ms": round((prefill_duration + decode_time) * 1000.0, 3),
        }, **({"matched_stop": stop_sequence} if reason == "stop_sequence" else {})}

    @staticmethod
    def _structured_answer(response_format: dict, thinking: bool) -> str:
        """Write an answer in the format asked.

        @param response_format `response_format` of the request.
        @param thinking True when the answer starts inside the thinking.
        @return JSON text, after a short thinking when it is on.
        """
        value = (sample_value(response_format["schema"]) if response_format["type"] == "json_schema"
                 else {"answer": SAMPLE_SENTENCES[0]})
        text = json.dumps(value, ensure_ascii=False)
        return f"The answer has to follow the format.\n{THINKING_END}\n\n{text}" if thinking else text

    @staticmethod
    def _cut_thinking(text: str, limit: int) -> str:
        """Close the thinking of a fixed answer at the budget.

        @param text Answer that starts inside the thinking.
        @param limit Most characters of thinking.
        @return Text with at most `limit` characters before the closing mark; the same one when it already fits.
        """
        end = text.find(THINKING_END)
        if 0 <= end <= limit or end < 0 and len(text) <= limit:
            return text
        rest = text[end + len(THINKING_END):].lstrip() if end >= 0 else ""
        return f"{text[:limit]}\n{THINKING_END}\n\n{rest}"

    @staticmethod
    def _logprobs(piece: str, alternatives: int) -> dict[str, Any]:
        """Build a distribution for a simulated token.

        @param piece Text of the token.
        @param alternatives Tokens wanted in `top`.
        @return Item of a `logprobs` event. The generated token is the most likely, with a probability from 0.5 to 0.9 that
                depends on its text; each alternative has half of what is left by the ones before.
        """
        chosen = 0.5 + 0.4 * hashlib.sha256(piece.encode("utf-8")).digest()[0] / 255
        top = [(piece if rank == 0 else f"alternative{rank}", math.log(chosen if rank == 0 else (1 - chosen) / 2 ** rank))
               for rank in range(alternatives)]
        return {"token": piece, "logprob": math.log(chosen), "top": top}

    @staticmethod
    def _pieces(draw: random.Random) -> Iterator[str]:
        """Generate, without end, the pieces of text emitted as tokens.

        @param draw Generator seeded by the prompt.
        @return Words of SAMPLE_SENTENCES, each with its leading space.
        """
        first = True
        while True:
            for word in draw.choice(SAMPLE_SENTENCES).split(" "):
                yield word if first else " " + word
                first = False

    @staticmethod
    def _find_stop(text: str, stop: list[str], start: int) -> tuple[int, str] | None:
        """Find the leftmost stop sequence.

        @param text Text generated so far.
        @param stop Stop sequences.
        @param start Position to search from; what comes before was already checked.
        @return (position, sequence), or None. At the same position, the first of the list wins.
        """
        found_ones = [(position, seq) for seq in stop if (position := text.find(seq, start)) >= 0]
        return min(found_ones, key=lambda found: found[0]) if found_ones else None
