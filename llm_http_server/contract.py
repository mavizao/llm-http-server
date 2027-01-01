"""Contract between the HTTP server package and the inference engines that plug into it.

Responsibilities:
- Define the abstract engine (`Engine`) and what it declares about itself (`Capabilities`).
- Define the neutral media item (`Media`) and the per-request media token budget (`MediaBudget`).
- Define the model switch controller (`SwitchController`), the handle it receives from the server
  (`ServerControl`) and the default for servers that hold a single model (`NoSwitch`).
- Define the metrics reader (`MetricsReader`), the brand (`Brand`) and the composition (`Composition`).
- Hold the vocabulary shared by engines and translators: event types, phases, end reasons, states, roles and refusals.

Dependency rule: this package never imports an engine. An engine imports this module, implements the classes and hands
a `Composition` to `llm_http_server.app.run`.

Naming rule: the keys and the enumerated values of the state, the events and the metrics go to the clients as the engine
wrote them, so every one of them is part of the public API.

Request (`Request`)::

    {"id": "req_01", "model": "model id", "system": "optional text",
     "messages": [{"role": "system|user|assistant|tool", "content": "text or parts"}],
     "max_tokens": 1024,                      # absent = engine default
     "temperature": 0.7, "stop": ["</end>"],
     "top_p", "top_k", "min_p", "seed", "presence_penalty", "thinking_budget", "anti_loop",   # only the ones declared
     "frequency_penalty", "repetition_penalty", "logit_bias",                                 # in Capabilities.parameters
     "logprobs": 5,                           # only when the client asks for it
     "response_format": {"type": "json_schema", "name": "answer", "schema": {...}, "strict": true},
     "tools": [{"type": "function", "function": {"name", "description", "parameters"}}],
     "tool_choice": {"type": "auto|required|specific", "name": "only for specific"},
     "single_call": false,
     "template_variables": {"enable_thinking": true, "reasoning_effort": "medium", "preserve_thinking": true,
                            "add_vision_id": false}}

Every field below is optional; an absent one keeps the default of the engine.

- `seed`: 64-bit signed integer. `frequency_penalty`: from -2 to 2. `repetition_penalty`: from 0.01 to 2.
  `logit_bias`: `dict[int, float]`, token id to a value from -100 to 100. `thinking_budget`: most tokens of thinking, 0 or
  more; 0 closes the thinking at once. The translators leave out the values that change nothing (`frequency_penalty` 0,
  `repetition_penalty` 1, an empty `logit_bias`), so the engine only sees a field that has work to do.
- `response_format`: `{"type": "json_object"}`, or `{"type": "json_schema", "name": str, "schema": dict, "strict": bool}`.
  Only the types of `Capabilities.structured_output` get here.
- `logprobs`: how many of the most likely tokens to report per position, from 0 to `Capabilities.max_logprobs`, in a chat
  request or in a raw completion.
- `template_variables` only has the keys the client gave. `preserve_thinking` keeps the thinking of every turn of the
  history in the prompt; `add_vision_id` numbers the images and the videos in it.

Raw completion (`POST /v1/completions` on an engine with `Capabilities.raw_prompt`)::

    {"id": "cmpl-01", "model": "model id", "prompt": "text" | [token ids], "logprobs": 20, ...}

- `prompt` replaces `system`, `messages`, `tools` and `template_variables`, which are absent. The engine tokenizes the text
  without the chat template and without adding any token, or takes the ids as they are. The output is plain text: no
  thinking and no tool calls are read from it.
- `suffix`, on an engine with `Capabilities.fill_in_middle`, is the text that comes after the answer: the engine fills the
  gap between `prompt` and `suffix`. It only comes with a text `prompt`, which may then be empty.
- `ignore_eos` keeps generating after an end token, until `max_tokens`; `cache_prompt: false` computes the whole prompt,
  without reusing a cached prefix. Both are optional parameters and also reach chat requests.

Messages:

- `content` is text or, in `user` and `tool` messages that carry media, the ordered list of parts
  `{"type": "text", "text": str}` and `{"type": "media", "media": object}`. `object` is whatever
  `Engine.prepare_media` returned for that item.
- A `system` message inside `messages` is a late system message: it keeps its chronological position, so the prefix
  before it stays identical between turns. The engine adapter renders it in the form its chat template accepts.
- An `assistant` message may carry `tool_calls` (`[{"id", "name", "arguments": dict}]`); a `tool` message carries
  `tool_call_id`.
- An `assistant` message may carry `thinking`, the text of the thinking of that answer as the engine sent it, without
  marks. It is never empty, and only comes to an engine with `Capabilities.thinking_history`.

Events yielded by `Engine.generate`, in order::

    {"type": "start", "id", "prompt_tokens", "reused_tokens"}
    {"type": "phase", "phase": "reading", "progress": 0.0..1.0}
    {"type": "phase", "phase": "generating"}
    {"type": "thinking", "delta"} | {"type": "text", "delta"} | {"type": "tool_call", "id", "name", "arguments"}
    {"type": "logprobs", "tokens": [{"token": str, "logprob": float, "top": [(str, float), ...]}]}
    {"type": "end", "reason": one of END_REASONS, "output_tokens", "metrics": {...}}
    {"type": "error", "message", "invalid_request"?: true, "refusal"?: str, "tokens_needed"?: int}

`logprobs` only exists in a request that asked for it: one item per generated token, the end token included, before the
`text` those tokens produce. `logprob` is the natural logarithm of the probability of the token in the distribution of the
model, before temperature and any cut, and `top` has the most likely tokens, best first. A structural delimiter imposed
by the engine instead of a prediction uses `forced: true`, `logprob: -9999.0` (unavailable, not a measured score) and
an empty `top`. This keeps the boundary in the stream without attributing the rejected prediction's score to it.
`channel_start: true` marks the last token of a channel header. Responses excludes that header from output text scores.

`end` may also carry `real_engine`, `batch`, `usage`, `matched_stop` and `tool_diagnostics`.

State returned by `Engine.state()` (required keys)::

    {"state": one of STATES, "context_used": int, "max_context": int, "current_request": dict | None,
     "model": "real model id", "model_name": "display name", "active_model": {"id": "real model id", "name": ...}}

Optional keys: `engine_version` (name and version of the loaded engine, shown in the dashboard), `sequences`, `prefix_cache`,
`real_engine` and `batch`. The server adds its own version as `server_version`. Engine specific telemetry may be added under
English keys, which pass through unchanged.

@package llm_http_server.contract
@llmdoc Pure definitions: no I/O, no global state, standard library only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, runtime_checkable

Request = dict[str, Any]
"""Request in the contract format (see the module documentation)."""
Event = dict[str, Any]
"""Generation event in the contract format (see the module documentation)."""
State = dict[str, Any]
"""Engine state in the contract format (see the module documentation)."""

EVENT_TYPES = ("start", "phase", "thinking", "text", "tool_call", "logprobs", "end", "error")
PHASES = ("reading", "generating")
END_REASONS = ("end_turn", "max_tokens", "stop_sequence", "tool_call")
STATES = ("idle", "reading", "generating", "queued", "error")
ROLES = ("system", "user", "assistant", "tool")
METRICS_KEYS = ("prefill_tok_s", "decode_tok_s", "ttft_ms", "time_per_token_ms", "mtp_acceptance", "engram_misses",
                "engram_wait_ms", "duration_ms")
MEDIA_TYPES = ("image", "video", "pdf")
MEDIA_OPTIONS = ("fps", "max_frames", "do_sample_frames", "min_pixels", "max_pixels")
"""Keys of `Media.options`."""
EXTENDED_PARAMETERS = ("frequency_penalty", "repetition_penalty", "logit_bias")
"""Optional parameters added in version 1.3.0 (see `Capabilities.extended`)."""
OPTIONAL_PARAMETERS = ("top_p", "top_k", "min_p", "seed", "presence_penalty", "thinking_budget", "anti_loop", "ignore_eos",
                       "cache_prompt", *EXTENDED_PARAMETERS)
"""Request parameters an engine may support. One that is not in `Capabilities.parameters` is accepted from the client and
ignored, and the answer names it in the IGNORED_HEADER header."""
IGNORED_HEADER = "x-ignored-parameters"
"""Response header with the names of the parameters of the request that had no effect, separated by commas."""
STRUCTURED_OUTPUTS = ("json_object", "json_schema")
"""Types of `response_format` an engine may support."""

DEFAULT_MAX_TOKENS = 16384
MAX_OUTPUT = 32000
"""Default of `Capabilities.max_output_tokens`, and the most output `output_budget` demands room for."""

REFUSAL_CONTEXT_EXCEEDED = "context_exceeded"
REFUSAL_ENGINE = "engine_refusal"
REFUSAL_VISION_MISSING = "vision_missing"
REFUSAL_MEDIA_EXCEEDED = "media_exceeded"
REFUSAL_INVALID_CONTENT = "invalid_content"
REFUSALS = (REFUSAL_CONTEXT_EXCEEDED, REFUSAL_ENGINE, REFUSAL_VISION_MISSING, REFUSAL_MEDIA_EXCEEDED,
            REFUSAL_INVALID_CONTENT)

MEDIA_NAMES = {"image": "images", "video": "video", "pdf": "scanned PDF files"}
"""Media type names used in messages to the client."""


class InvalidRequest(ValueError):
    """The engine refuses the request because of its content or size, before generating.

    @llmdoc `refusal` is one of REFUSALS and decides the error code of each API. `tokens_needed` is the context the
            request would need, when the refusal is about context; the queue uses it to suggest a larger profile.
    """

    def __init__(self, refusal: str, message: str, tokens_needed: int | None = None) -> None:
        """Store the refusal.

        @param refusal One of REFUSALS.
        @param message English message for the client.
        @param tokens_needed Context tokens the request needs, or None.
        @throws ValueError Unknown refusal.
        """
        if refusal not in REFUSALS:
            raise ValueError(f"unknown refusal: {refusal!r}")
        super().__init__(message)
        self.refusal = refusal
        self.tokens_needed = tokens_needed

    def event(self) -> Event:
        """Build the `error` event equivalent to this refusal.

        @return Event with `invalid_request` true, `refusal` and, when known, `tokens_needed`.
        """
        event = {"type": "error", "message": str(self), "invalid_request": True, "refusal": self.refusal}
        if self.tokens_needed is not None:
            event["tokens_needed"] = self.tokens_needed
        return event


class MediaError(ValueError):
    """A media item is malformed or cannot be decoded. The translators answer 400 with the message."""


class ModelSwitchError(RuntimeError):
    """A model switch request was refused or failed to start.

    @llmdoc `status` is the HTTP status of `POST /api/model/switch` and `message` the English text of the answer.
    """

    def __init__(self, status: int, message: str) -> None:
        """Store the HTTP status and the message.

        @param status HTTP status (400, 409, 500, 501, 503).
        @param message English message.
        """
        super().__init__(message)
        self.status = int(status)
        self.message = message


class ModelSwitchInProgress(RuntimeError):
    """New generations are blocked because the queue is reserved for a model switch.

    @llmdoc The OpenAI API answers 503; the Anthropic API answers 529 `overloaded_error`, which its clients retry.
    """


class ServerStopping(ModelSwitchInProgress):
    """New generations are blocked because the server is stopping. Answered with the same status as a model switch."""


@dataclass(frozen=True)
class Media:
    """Media item already validated by the server: inline data, accepted MIME type and size within the limits.

    @llmdoc `data` holds the decoded bytes. The server never fetches a URL, so an item always comes from the request
            body. A PDF only gets here when it has scanned pages; one with text in every page is converted to text before.
            `options` has the keys of MEDIA_OPTIONS the client gave, already validated: `fps` (float above 0), `max_frames`
            (int >= 1) and `do_sample_frames` (bool) only in a video, and `min_pixels` and `max_pixels` (int >= 1) in any
            item. Empty means the defaults of the engine.

            `page_texts` and `scanned_pages` are filled when the engine should read only selected pages as images; other
            pages may have text or be blank. In page order, the engine writes each `page_texts` entry as is, with no separator,
            and then the image of the page when its number, starting at 1, is in `scanned_pages`. An engine that ignores both
            and reads every page as an image loses nothing.
    """

    kind: str
    mime: str
    data: bytes
    name: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    page_texts: tuple[str, ...] = ()
    scanned_pages: tuple[int, ...] = ()


HTTP_FEATURES = frozenset({"chat_logprobs", "multiple_choices", "media_options", "add_vision_id",
                           "anthropic_effort", "thinking_budget", "template_history_scope"})


@dataclass(frozen=True)
class Capabilities:
    """What the loaded engine supports. Fixed for the life of the process.

    @llmdoc `max_context` is per slot. `max_media_tokens` limits the media tokens of one request (None = only the
            context limits them). The chat page enables its attachment buttons from `media`. `thinking_effort_labels` maps an
            effort of `thinking_efforts` to the name the pages show, for a model that calls its levels something
            else; the API keeps the values of `thinking_efforts`. `raw_prompt` says the engine takes the `prompt` of a
            raw completion, text or token ids; without it, `/v1/completions` sends the text as a `user` message.
            `max_logprobs` is the largest `logprobs` of a request, 0 when the engine does not report them.
            `thinking_history` says the engine puts previous assistant thinking in the prompt. `http_features` opts
            into individual HTTP extensions. `structured_output` has the types of `response_format` it obeys. `fill_in_middle` says it
            takes `suffix` in a raw completion.
    """

    slots: int
    max_context: int
    media: frozenset[str] = frozenset()
    parameters: frozenset[str] = frozenset()
    default_thinking: bool = False
    thinking_efforts: tuple[str, ...] = ("xhigh", "medium", "low")
    default_max_tokens: int = DEFAULT_MAX_TOKENS
    max_output_tokens: int = MAX_OUTPUT
    max_media_tokens: int | None = None
    thinking_effort_labels: dict[str, str] = field(default_factory=dict)
    raw_prompt: bool = False
    max_logprobs: int = 0
    thinking_history: bool = False
    structured_output: frozenset[str] = frozenset()
    fill_in_middle: bool = False
    http_features: frozenset[str] | None = None
    positional_tool_results: bool = True

    @property
    def extended(self) -> bool:
        """Legacy validation dialect. Reading history alone never opts an engine into it."""
        return bool(self.structured_output or self.fill_in_middle
                    or self.parameters & frozenset(EXTENDED_PARAMETERS))

    @property
    def recursos_http(self) -> frozenset[str]:
        """Resolve legacy defaults or an explicit allowlist, subject to native limits."""
        ativos = self.http_features
        if ativos is None:
            # Some legacy engines accept history but reject a template-level opt-out.
            ativos = HTTP_FEATURES - {'template_history_scope'} if self.extended else frozenset()
        if not self.max_logprobs:
            ativos = ativos - {'chat_logprobs'}
        if not self.media:
            ativos = ativos - {'media_options', 'add_vision_id'}
        if 'thinking_budget' not in self.parameters:
            ativos = ativos - {'thinking_budget'}
        if not self.thinking_history:
            ativos = ativos - {'template_history_scope'}
        return ativos

    @property
    def parametros_http(self) -> frozenset[str]:
        """Effective direct sampling parameters, including legacy positive-only budgets."""
        if self.http_features is not None and 'thinking_budget' not in self.http_features:
            return self.parameters - {'thinking_budget'}
        return self.parameters

    def __post_init__(self) -> None:
        """Validate the declaration, so a wrong adapter fails at startup.

        @throws ValueError Non positive numbers, unknown media type, parameter or structured output, a label of an effort
                not declared, or `fill_in_middle` without raw prompts.
        """
        if isinstance(self.max_logprobs, bool) or not isinstance(self.max_logprobs, int) or self.max_logprobs < 0:
            raise ValueError(f"engine capabilities: max_logprobs must be an integer >= 0, got {self.max_logprobs!r}")
        if not isinstance(self.positional_tool_results, bool) or not isinstance(self.thinking_history, bool):
            raise ValueError('engine capabilities: positional_tool_results and thinking_history must be boolean')
        if self.http_features is not None:
            if not isinstance(self.http_features, frozenset) or not self.http_features <= HTTP_FEATURES:
                raise ValueError(f'engine capabilities: invalid http_features: {self.http_features!r}')
            incompativeis = self.http_features - self.recursos_http
            if incompativeis:
                raise ValueError('engine capabilities: missing prerequisites for ' + ', '.join(sorted(incompativeis)))
        if self.fill_in_middle and not self.raw_prompt:
            raise ValueError("engine capabilities: fill_in_middle needs raw_prompt")
        for name in ("slots", "max_context", "default_max_tokens", "max_output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"engine capabilities: {name} must be an integer >= 1, got {value!r}")
        if self.max_media_tokens is not None and self.max_media_tokens < 1:
            raise ValueError(f"engine capabilities: max_media_tokens must be >= 1, got {self.max_media_tokens!r}")
        for name, accepted in (("media", MEDIA_TYPES), ("parameters", OPTIONAL_PARAMETERS),
                               ("structured_output", STRUCTURED_OUTPUTS),
                               ("thinking_effort_labels", self.thinking_efforts)):
            unexpected = sorted(set(getattr(self, name)) - set(accepted))
            if unexpected:
                raise ValueError(f"engine capabilities: unknown {name}: {', '.join(unexpected)}")


class MediaBudget:
    """Media tokens of one request, checked item by item while the translator reads the body.

    @llmdoc The engine calls `reserve` as soon as it knows the token count of an item (from the header, before
            decoding pixels), so an oversized request is refused before the expensive work. With `count_only` the
            engine may skip building the tensors: only the count is wanted.
    """

    def __init__(self, capabilities: Capabilities, count_only: bool = False) -> None:
        """Start an empty budget.

        @param capabilities Capabilities of the engine.
        @param count_only True on the token counting route.
        """
        self.capabilities = capabilities
        self.count_only = count_only
        self.tokens = 0
        self.items = 0

    def reserve(self, tokens: int) -> None:
        """Add the tokens of one more item.

        @param tokens Tokens of the item, without its start and end markers.
        @throws InvalidRequest `media_exceeded` above the per-request limit; `context_exceeded` when the media alone
                fills the context (two marker tokens per item included).
        """
        self.tokens += tokens
        self.items += 1
        limit = self.capabilities.max_media_tokens
        if limit is not None and self.tokens > limit:
            raise InvalidRequest(REFUSAL_MEDIA_EXCEEDED,
                                 f"the first {self.items} media items of this request already take {self.tokens} "
                                 f"tokens, above the engine limit of {limit} media tokens per request; send fewer or "
                                 "smaller items. Media included in conversation history counts toward this limit; start "
                                 "a new conversation or resend without older media")
        used_tokens = self.tokens + 2 * self.items
        if used_tokens >= self.capabilities.max_context:
            raise InvalidRequest(REFUSAL_CONTEXT_EXCEEDED,
                                 f"the first {self.items} media items of this request already take {used_tokens} tokens "
                                 f"and leave no room in the context of {self.capabilities.max_context} tokens; send "
                                 "fewer or smaller items. Media included in conversation history also counts toward "
                                 "the context limit")


def output_budget(prompt_tokens: int, max_tokens: int | None, capabilities: Capabilities) -> int:
    """Resolve the output limit of a request.

    @param prompt_tokens Prompt size in tokens.
    @param max_tokens Limit asked by the client, or None for the engine default.
    @param capabilities Capabilities of the engine.
    @return Output tokens the generation may use.
    @throws InvalidRequest `context_exceeded` when the prompt and the output asked for, counted up to MAX_OUTPUT, do not fit
            the context.
    @llmdoc A limit above `max_output_tokens` is reduced to it, never refused: coding clients routinely ask for more. The part
            above MAX_OUTPUT is reduced to the free context, so an engine that raises `max_output_tokens` never refuses a
            request it used to accept. Without a limit, the default is reduced to the free context, and only a prompt that
            leaves no room is refused.
    """
    context = capabilities.max_context
    if max_tokens is None:
        free = context - prompt_tokens
        if free < 1:
            needed = prompt_tokens + 1
            detail = (f"prompt of {prompt_tokens} tokens leaves no room for output in the context of "
                      f"{context} tokens; shorten the prompt")
            message = (f"prompt is too long: {prompt_tokens} tokens > {context - 1} maximum ({detail})"
                       if context > 1 else detail)
            raise InvalidRequest(REFUSAL_CONTEXT_EXCEEDED, message, tokens_needed=needed)
        return min(capabilities.default_max_tokens, capabilities.max_output_tokens, free)
    effective = min(max_tokens, capabilities.max_output_tokens)
    required = min(effective, MAX_OUTPUT)
    needed = prompt_tokens + required
    if needed > context:
        max_prompt = context - required
        detail = (f"prompt of {prompt_tokens} tokens + max_tokens {required} = {needed} tokens, above the "
                  f"context of {context} tokens; shorten the prompt or lower max_tokens")
        message = (f"prompt is too long: {prompt_tokens} tokens > {max_prompt} maximum ({detail})"
                   if max_prompt >= context // 2 else detail)
        raise InvalidRequest(REFUSAL_CONTEXT_EXCEEDED, message, tokens_needed=needed)
    return min(effective, context - prompt_tokens)


def resolve_prompt_tokens(prompt_tokens: int, reused: int, end: Event) -> tuple[int, int]:
    """Resolve the prompt tokens of a finished generation and how many came from the cache.

    @param prompt_tokens Value of the `start` event.
    @param reused Value of the `start` event, which is only an estimate.
    @param end `end` event. `real_engine.reused_tokens`, then `usage`, replace the estimate when present.
    @return (prompt tokens, reused tokens).
    """
    usage, detail = end.get("usage") or {}, end.get("real_engine") or {}
    for value in (usage.get("reused_tokens"), detail.get("reused_tokens")):
        if isinstance(value, int) and not isinstance(value, bool):
            reused = value
    entry = usage.get("input_tokens")
    if isinstance(entry, int) and not isinstance(entry, bool):
        prompt_tokens = entry
    return prompt_tokens, reused


def thinking_active(request: Request, capabilities: Capabilities) -> bool:
    """Say whether a request starts with thinking on.

    @param request Request (or just its `tool_choice` and `template_variables`).
    @param capabilities Capabilities of the engine.
    @return False for a forced tool call or `enable_thinking: false`; True for `enable_thinking: true` or any effort;
            the engine default otherwise.
    @llmdoc Single rule used by both translators to pick the sampling defaults and by the engines to open the prompt.
    """
    if request.get('thinking_budget') == 0 and capabilities.http_features is not None and 'thinking_budget' in capabilities.recursos_http:
        return False
    choice = request.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") in ("required", "specific"):
        return False
    variables = request.get("template_variables") or {}
    if variables.get("enable_thinking") is False:
        return False
    if variables.get("enable_thinking") is True or "reasoning_effort" in variables:
        return True
    return capabilities.default_thinking


class Engine(ABC):
    """Inference engine as the server sees it.

    @llmdoc Called from several threads: one per HTTP connection. The server admits at most `capabilities.slots`
            simultaneous `generate` calls; the other methods may run at any time.
    """

    capabilities: Capabilities

    @abstractmethod
    def check_request(self, request: Request) -> None:
        """Check a request without generating, before the HTTP response is opened.

        @param request Request in the contract format.
        @throws InvalidRequest The request does not fit this engine. ValueError The request is malformed.
        """

    @abstractmethod
    def count_tokens(self, request: Request) -> int:
        """Count the prompt tokens of a request, by the same path the generation uses.

        @param request Request; only the fields that shape the prompt are read.
        @return Prompt tokens, media and forced tool prefix included.
        @throws InvalidRequest or ValueError, as in `check_request`.
        """

    @abstractmethod
    def generate(self, request: Request) -> Iterator[Event]:
        """Generate the events of a request.

        @param request Request in the contract format.
        @return Iterator of events; closing it cancels the generation and releases the slot.
        """

    @abstractmethod
    def state(self) -> State:
        """Return a snapshot of the engine state, safe to call from any thread.

        @return State in the contract format, as a dictionary the caller may change.
        """

    def model_metadata(self) -> State:
        """Return only the model fields of `state()`: `model`, `model_name`, `active_model` and `max_context`.

        @return Dictionary with the model fields.
        @llmdoc Read on every request. Override it when building the whole state is expensive.
        """
        state = self.state()
        return {key: state.get(key) for key in ("model", "model_name", "active_model", "max_context")}

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Return the sampling values used for the fields the client omits.

        @param thinking True when the request starts with thinking on.
        @return Dictionary with `temperature` and, when the engine wants them filled, `top_p`, `top_k`,
                `min_p` and `presence_penalty`. A field left out reaches the engine as absent.
        @throws ValueError Invalid configuration of the engine; answered as a server error.
        """
        return {"temperature": 0.7}

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> object:
        """Turn a media item into the object the engine wants inside the message parts.

        @param media_item Validated item, of a type declared in `capabilities.media`.
        @param budget Budget of the request; the engine reserves the tokens of the item in it.
        @return Object stored in the `media` part.
        @throws MediaError Undecodable item. InvalidRequest Item above the limits.
        """
        raise media_refusal(media_item.kind)

    def start_engine(self) -> dict[str, Any]:
        """Open the engine session before the first request.

        @return `{"phase": "ready" | "deferred" | "failed" | "not_applicable", "reason"?, "error"?}`.
        """
        return {"phase": "ready"}

    def pending_work(self) -> str | None:
        """Report the work that outlives the requests, before `shut_down()` in a server with several models.

        @return "starting" while the session opens, even if the request that asked for it is gone; "finishing" while a
                cancelled request still runs in the engine; None when idle.
        @llmdoc Called with no request of this engine admitted or waiting, and none can enter until it answers. It must answer
                in about a second.
        """
        return None

    def shut_down(self) -> None:
        """Release what the engine holds. Called once, when the server stops."""


def media_refusal(kind: str) -> InvalidRequest:
    """Build the refusal of a media type the loaded engine does not read.

    @param kind One of MEDIA_TYPES.
    @return Exception ready to raise.
    """
    return InvalidRequest(REFUSAL_VISION_MISSING, f"{MEDIA_NAMES.get(kind, kind)} are not supported by the loaded model"
                          if kind != "video" else "video is not supported by the loaded model")


class ServerControl(Protocol):
    """Handle the server gives to the switch controller."""

    def state(self) -> State:
        """Return the engine state completed by the queue (`queue`, `in_flight`, `slots`)."""

    def reserve_switch(self) -> bool:
        """Block new generations for a switch. False when a request is running or waiting, or already reserved."""

    def release_switch(self) -> None:
        """Undo `reserve_switch` after a switch that failed or ended without restarting the process."""

    def request_stop(self, exit_code: int) -> None:
        """Stop the server after the current response, making `run` return `exit_code`."""


@runtime_checkable
class SwitchController(Protocol):
    """Model catalog and model switch of an engine. Each engine has its own.

    @llmdoc Profiles are `{"id", "slots", "context", "label", "production", "cataloged"}`. The switch state is
            `{"in_progress", "phase", "model", "profile", "profile_label", "production", "label", "error",
            "updated_at"}`, and goes to the clients as it is; `profile` is null while the target profile is not chosen yet.
    """

    enabled: bool
    timeout_s: float

    def bind(self, control: ServerControl) -> None:
        """Receive the server handle, once, before the server accepts connections."""

    def refuse_model(self, model: str, state: State) -> str | None:
        """Return the English refusal of a `model` this server does not serve, or None to accept it (answered 404)."""

    def active_profile(self, state: State) -> dict[str, Any]:
        """Return the profile the live engine is running."""

    def catalog(self, state: State) -> list[dict[str, Any]]:
        """Return the models of `GET /api/models`, each with its `profiles`.

        @param state State of the live engine.
        @return Models. `largest_context_on_switch` true tells the pages that a switch to the model without a profile loads
                the largest context that fits, and not the default profile.
        """

    def openai_models(self, state: State) -> list[dict[str, Any]]:
        """Return the entries of `GET /v1/models`, the active model first."""

    def switch_state(self, state: State) -> dict[str, Any]:
        """Return the current switch, reconciled with the live engine."""

    def context_hint(self, state: State, tokens: int) -> str:
        """Return the English hint added to a context refusal, or an empty string."""

    def request_switch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Start a switch. Return `(200, body)` when already active or `(202, body)`; raise ModelSwitchError."""


class NoSwitch:
    """Switch controller of a server that holds a single model.

    @llmdoc The catalog has only the live model and its live profile, and every switch request answers 501.
    """

    enabled = False
    timeout_s = 300.0

    def __init__(self, owned_by: str = "local") -> None:
        """Store the owner shown in `GET /v1/models`.

        @param owned_by Value of `owned_by`.
        """
        self._owned_by = owned_by

    def bind(self, control: ServerControl) -> None:
        """Ignore the server handle: nothing is ever switched."""

    def refuse_model(self, model: str, state: State) -> str | None:
        """Accept any model name: the live model answers it."""
        return None

    def active_profile(self, state: State) -> dict[str, Any]:
        """Describe the live profile from the state (using primary model dimensions on `MultiEngineRouter`)."""
        if state.get("multi_engine") is True:
            p_slots, p_ctx = state.get("primary_slots"), state.get("primary_max_context")
            slots = p_slots if isinstance(p_slots, int) and p_slots > 0 else None
            context = p_ctx if isinstance(p_ctx, int) and p_ctx > 0 else None
        else:
            slots, context = state.get("slots"), state.get("max_context")
        if not isinstance(slots, int) or not isinstance(context, int):
            return {"id": None, "slots": None, "context": None, "label": None, "production": None, "cataloged": False}
        return {"id": f"{slots}x{context}", "slots": slots, "context": context,
                "label": profile_label(slots, context), "production": None, "cataloged": True}

    def catalog(self, state: State) -> list[dict[str, Any]]:
        """Return the live model (or all co-resident loaded models on `MultiEngineRouter`)."""
        if state.get("multi_engine") is True and isinstance(state.get("models_state"), dict):
            entries = []
            for model_id in state.get("loaded_models") or ():
                m_state = state["models_state"].get(model_id) or {}
                profile = self.active_profile(m_state)
                active = m_state.get("active_model") or {}
                entries.append({
                    "id": model_id,
                    "name": active.get("name") or m_state.get("model_name") or model_id,
                    "owned_by": self._owned_by,
                    "active": True,
                    "loaded": True,
                    "available": True,
                    "max_context": m_state.get("max_context"),
                    "slots": m_state.get("slots"),
                    "profiles": [dict(profile, switchable=False, on_trial=False, default=True, active=True)],
                    "active_profile": profile["id"],
                })
            return entries
        profile = self.active_profile(state)
        active = state.get("active_model") or {}
        return [{"id": active.get("id") or state.get("model"), "name": active.get("name") or state.get("model_name"),
                 "owned_by": self._owned_by, "active": True, "available": True,
                 "max_context": state.get("max_context"), "slots": state.get("slots"),
                 "profiles": [dict(profile, switchable=False, on_trial=False, default=True, active=True)],
                 "active_profile": profile["id"]}]

    def openai_models(self, state: State) -> list[dict[str, Any]]:
        """Return the live model as the only entry, or all co-resident models on `MultiEngineRouter`."""
        if state.get("multi_engine") is True and isinstance(state.get("models_state"), dict):
            return [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": self._owned_by,
                    "active": True,
                    "loaded": True,
                }
                for model_id in (state.get("loaded_models") or ())
            ]
        return [{"id": state.get("model"), "object": "model", "created": 0, "owned_by": self._owned_by,
                 "active": True}]

    def switch_state(self, state: State) -> dict[str, Any]:
        """Return the idle switch state."""
        return {"in_progress": False, "phase": "idle", "model": None, "profile": None, "profile_label": None,
                "production": None, "label": None, "error": None, "updated_at": None}

    def context_hint(self, state: State, tokens: int) -> str:
        """Return no hint: there is no other profile to suggest."""
        return ""

    def request_switch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Refuse the switch.

        @throws ModelSwitchError Always, with status 501.
        """
        raise ModelSwitchError(501, "Model switching is not available on this server.")


def profile_label(slots: int, context: int) -> str:
    """Format the display label of a profile.

    @param slots Slots.
    @param context Context tokens per slot.
    @return For example `4 slots × 65,536 tokens`.
    """
    return f"{slots} {'slot' if slots == 1 else 'slots'} × {context:,} tokens"


class MetricsReader(Protocol):
    """Source of system metrics (GPU, CPU, memory, disk). The collector polls every reader once per interval."""

    def start(self) -> None:
        """Open the source. A source that is missing reports it in `sources`, it does not raise."""

    def sample(self) -> dict[str, float]:
        """Return the metrics available now, by internal metric name (`SYSTEM_METRICS`)."""

    def sources(self) -> dict[str, dict[str, Any]]:
        """Describe each metric the reader covers: `{name: {"source": str, "available": bool, "reason": str}}`."""

    def stop(self) -> None:
        """Close the source."""


@dataclass(frozen=True)
class Brand:
    """Product identity shown by the server.

    @llmdoc `storage_prefix` prefixes the browser storage keys, so a product keeps the conversations saved before
            it adopted this package. `extension_key` names the metrics extension of the OpenAI usage chunk.
    """

    name: str
    letter: str
    storage_prefix: str
    extension_key: str
    token_variables: tuple[str, ...] = field(default=("HTTP_SERVE_API_TOKEN",))


@dataclass(frozen=True)
class Composition:
    """Everything an engine hands to `llm_http_server.app.run`."""

    brand: Brand
    engine: Engine
    switch: SwitchController = field(default_factory=NoSwitch)
    readers: tuple[MetricsReader, ...] = ()
