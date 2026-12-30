"""Tests of the OpenAI translator (`llm_http_server.translators.openai`).

`StubEngine`, `call_api` and the media helpers are also used by `test_anthropic`.

@package tests.test_openai
"""

from __future__ import annotations

import base64
import json

import pytest
from support import BRAND, FakeRegistry, make_pdf, running_server
from test_pdf_media import FOLHA, montar_pdf

from llm_http_server.contract import (OPTIONAL_PARAMETERS, MEDIA_TYPES, Capabilities, MediaError, ModelSwitchInProgress,
                                      Engine, InvalidRequest, NoSwitch)
from llm_http_server.mock import SimulatedEngine
from llm_http_server.reasoning import THINKING_EFFORTS
from llm_http_server.translators import anthropic, media, openai

DEFAULTS = {True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
            False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}}
TEXT_PDF = make_pdf(["This page has enough text to be read as text by any engine at all"])
SCANNED_PDF = montar_pdf([("", FOLHA)])
CHAT = "/v1/chat/completions"
LEGACY = "/v1/completions"


class StubEngine(Engine):
    """Engine that yields fixed events and keeps what it receives.

    @llmdoc `prepare_media` returns the `Media` itself, 64 tokens each, so a test can compare it.
    """

    def __init__(self, deltas=("Hello", ", world"), reason="end_turn", thinking=(), error=None, without_end=False,
                 end=None, defaults=None, failure=None, **capabilities) -> None:
        """Configure the engine.

        @param deltas Texts, or ready events.
        @param reason Reason of `end`.
        @param thinking Thinking texts, before `deltas`.
        @param error `error` event (or its message) yielded after `start`, or None.
        @param without_end True to end without `end`.
        @param end Extra fields of `end`.
        @param defaults Sampling defaults by thinking mode, or an exception; None keeps the ones of the contract.
        @param failure Exception of `check_request` and `count_tokens`, or None.
        @param capabilities Fields of `Capabilities`.
        """
        self.capabilities = Capabilities(**{"slots": 1, "max_context": 131072, **capabilities})
        self.deltas, self.reason, self.thinking = deltas, reason, thinking
        self.error = {"message": error} if isinstance(error, str) else error
        self.without_end, self.end, self.defaults, self.failure = without_end, end or {}, defaults, failure
        self.last_request: dict | None = None
        self.counted: dict | None = None
        self.budget = None

    def check_request(self, request: dict) -> None:
        """Accept the request, or raise `failure`."""
        if self.failure is not None:
            raise self.failure

    def count_tokens(self, request: dict) -> int:
        """Count words, plus one per tool."""
        if self.failure is not None:
            raise self.failure
        self.counted = request
        text = " ".join([request["system"], *(m["content"] for m in request["messages"] if isinstance(m["content"], str))])
        return len(text.split()) + len(request.get("tools") or [])

    def sampling_defaults(self, thinking: bool) -> dict:
        """Return the configured defaults."""
        if isinstance(self.defaults, Exception):
            raise self.defaults
        return super().sampling_defaults(thinking) if self.defaults is None else self.defaults[thinking]

    def prepare_media(self, media_item, budget):
        """Reserve 64 tokens and return the item; `corrupt` data cannot be decoded and `crash` breaks the engine."""
        if media_item.data == b"corrupt":
            raise MediaError("cannot decode the item")
        if media_item.data == b"crash":
            raise ImportError("no decoder")
        self.budget = budget
        budget.reserve(64)
        return media_item

    def generate(self, request: dict):
        """Yield the configured events: 100 prompt tokens, 40 of them cached."""
        self.last_request = request
        yield {"type": "start", "id": request["id"], "prompt_tokens": 100, "reused_tokens": 40}
        yield {"type": "phase", "phase": "reading", "progress": 0.5}
        yield {"type": "phase", "phase": "generating"}
        if self.error:
            yield {"type": "error", **self.error}
            return
        for delta in self.thinking:
            yield {"type": "thinking", "delta": delta}
        for delta in self.deltas:
            yield delta if isinstance(delta, dict) else {"type": "text", "delta": delta}
        if not self.without_end:
            yield {"type": "end", "reason": self.reason, "output_tokens": len(self.deltas), "metrics": {}, **self.end}

    def state(self) -> dict:
        """Return a fixed idle state."""
        return {"state": "idle", "queue": 0, "context_used": 0, "max_context": 131072, "current_request": None,
                "model": "active-model", "model_name": "Active", "active_model": {"id": "active-model", "name": "Active"}}


class SingleModelSwitch(NoSwitch):
    """Controller that refuses `other-model`."""

    def refuse_model(self, model: str, state: dict) -> str | None:
        """Refuse one id, naming the active one."""
        return f"'{model}' is not loaded; this server serves '{state['model']}'" if model == "other-model" else None


class FakeRoutes:
    """Router that only keeps what is registered."""

    def __init__(self) -> None:
        """Create the empty map."""
        self.table = {}

    def register(self, method: str, path: str, function) -> None:
        """Keep a route."""
        self.table[(method, path)] = function


MAP = FakeRoutes()
openai.register_routes(MAP)
anthropic.register_routes(MAP)


def call_api(path: str, body=None, engine: Engine | None = None, method: str = "POST") -> dict:
    """Call a route with a minimal context."""
    return MAP.table[(method, path)]({"body": body, "headers": {}, "query": {}, "engine": engine or StubEngine(),
                                      "registry": None, "switch": SingleModelSwitch(), "brand": BRAND})


def fixed(response: str, with_thinking: bool = False) -> SimulatedEngine:
    """Build a simulated engine with a fixed answer; the tags arrive split between deltas."""
    return SimulatedEngine(Capabilities(slots=1, max_context=131072, default_thinking=with_thinking), time_scale=0,
                           fixed_answer=response)


def data_uri(mime: str, data: bytes) -> str:
    """Build a `data:` URI."""
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def chat(engine: Engine | None = None, **extra) -> dict:
    """Call Chat Completions with a user message."""
    return call_api(CHAT, {"messages": [{"role": "user", "content": "hi"}], **extra}, engine)


def blocks(response: dict) -> list:
    """Read the SSE blocks of a response."""
    output = []
    for block in response["sse"]:
        assert block.startswith("data: ") and block.endswith("\n\n"), block
        data = block[len("data: "):-2]
        output.append(data if data == "[DONE]" else json.loads(data))
    return output


def deltas_of(received: list) -> list[dict]:
    """Return the deltas of a chat stream."""
    return [b["choices"][0]["delta"] for b in received if b != "[DONE]" and b.get("choices")]


TOOLS = [{"type": "function", "function": {
    "name": "read", "description": "Reads a file", "strict": True,
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "lines": {"type": "integer"}, "scale": {"type": "number"}}}}}]
TOOL_CALL = ("<tool_call>\n<function=read>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n"
             "<parameter=lines>\n10\n</parameter>\n</function>\n</tool_call>")
TWO = TOOL_CALL + "\n" + TOOL_CALL.replace("a.txt", "b.txt")
THINKING = "Need call read with path /tmp/a.txt."


def test_registered_routes() -> None:
    """The four routes of the API."""
    routes = FakeRoutes()
    openai.register_routes(routes)
    assert set(routes.table) == {("POST", CHAT), ("POST", LEGACY), ("GET", "/v1/models"), ("GET", "/health")}


def test_messages_and_parameters() -> None:
    """Roles, text parts, tool history and parameters reach the engine."""
    engine = StubEngine(parameters=frozenset({"seed"}))
    response = call_api(CHAT, {"model": "anything", "messages": [
        {"role": "system", "content": "S1"},
        {"role": "developer", "content": [{"type": "text", "text": "S2"}]},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "user", "content": "and so?"}],
        "max_tokens": 10, "max_completion_tokens": 20, "temperature": 0, "stop": "END", "user": "u", "seed": 7, "n": 1,
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "tool_choice": "auto"}, engine)
    assert response["status"] == 200, response
    request = dict(engine.last_request)
    assert request.pop("id").startswith("chatcmpl-")
    assert request == {
        "model": "active-model", "system": "S1\n\nS2", "max_tokens": 20, "temperature": 0.0, "stop": ["END"], "seed": 7,
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "messages": [
            {"role": "user", "content": "ab\n\nc"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "f", "arguments": {}}]},
            {"role": "tool", "content": "42", "tool_call_id": "c1"},
            {"role": "user", "content": "and so?"}]}


def test_late_system_messages_keep_their_position() -> None:
    """They do not touch the system prompt nor the previous messages; a blank one is dropped."""
    turn = [{"role": "system", "content": "S0"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    engine = StubEngine()
    call_api(CHAT, {"messages": turn}, engine)
    before = engine.last_request
    call_api(CHAT, {"messages": [
        *turn, {"role": "system", "content": "   "}, {"role": "system", "content": "Late 1"},
        {"role": "developer", "content": [{"type": "text", "text": "Late 2"}]}, {"role": "user", "content": "u2"}]}, engine)
    assert engine.last_request["system"] == before["system"] == "S0"
    assert engine.last_request["messages"] == before["messages"] + [
        {"role": "system", "content": "Late 1"}, {"role": "system", "content": "Late 2"},
        {"role": "user", "content": "u2"}]


def test_json_answer() -> None:
    """Message, finish reason, usage with cached tokens, and timings."""
    body = chat()["json"]
    assert body["object"] == "chat.completion" and body["model"] == "active-model"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello, world", "refusal": None}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                             "prompt_tokens_details": {"cached_tokens": 40}}
    assert (body["timings"]["prompt_n"], body["timings"]["cache_n"], body["timings"]["predicted_n"]) == (60, 40, 2)
    assert chat(StubEngine(reason="max_tokens"))["json"]["choices"][0]["finish_reason"] == "length"


def test_stream_with_and_without_usage() -> None:
    """Role, content, finish reason, optional usage chunk and `[DONE]`."""
    received = blocks(chat(stream=True, stream_options={"include_usage": True}))
    assert received[-1] == "[DONE]"
    assert received[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(d.get("content", "") for d in deltas_of(received)) == "Hello, world"
    assert received[-3]["choices"][0]["finish_reason"] == "stop" and received[-3]["usage"] is None
    assert received[-2]["choices"] == [] and received[-2]["usage"]["total_tokens"] == 102 and "timings" in received[-2]
    assert BRAND.extension_key not in received[-2]
    assert len({b["id"] for b in received[:-1]}) == 1
    received = blocks(chat(stream=True))
    assert received[-2]["choices"][0]["finish_reason"] == "stop" and "usage" not in received[-2]


def test_metrics_extension_and_timings() -> None:
    """The metrics of any engine leave in English under the key of the brand, and `timings` is computed from them."""
    engine = StubEngine(end={"metrics": {"decode_tok_s": 40.0, "ttft_ms": 250.0, "prefill_tok_s": 240.0,
                                         "mtp_acceptance": 0.7},
                             "real_engine": {"setup_ms": 40, "ttft_with_setup_ms": 290, "slot": 1}})
    usage = blocks(chat(engine, stream=True, stream_options={"include_usage": True}))[-2]
    assert usage["x_testbrand"] == {"metrics": {"decode_tok_s": 40.0, "ttft_ms": 250.0, "prefill_tok_s": 240.0,
                                                "mtp_acceptance": 0.7, "setup_ms": 40, "ttft_with_setup_ms": 290}}
    assert usage["timings"] == {"prompt_n": 60, "cache_n": 40, "prompt_ms": 250.0, "predicted_n": 2, "predicted_ms": 50.0,
                                "ttft_ms": 250.0, "prompt_per_second": 240.0, "predicted_per_second": 40.0}


def test_engine_failure() -> None:
    """500 in JSON; an error block without `[DONE]` in a stream."""
    for engine in (StubEngine(error="breakdown"), StubEngine(without_end=True), StubEngine(reason="unknown")):
        response = chat(engine)
        assert (response["status"], response["json"]["error"]["type"]) == (500, "server_error")
    received = blocks(chat(StubEngine(error="breakdown"), stream=True))
    assert "breakdown" in received[-1]["error"]["message"] and "[DONE]" not in received


@pytest.mark.parametrize("refusal, status, code", [
    ("context_exceeded", 400, "context_length_exceeded"), ("engine_refusal", 400, "engine_refused_request"),
    ("vision_missing", 400, "unsupported_content"), ("media_exceeded", 400, "invalid_value"),
    ("invalid_content", 400, "invalid_value"), ("other", 500, "engine_error"),
])
def test_refusal_during_the_generation(refusal, status, code) -> None:
    """The code follows the refusal; an unknown one is a failure of the engine."""
    engine = StubEngine(error={"message": "refused", "invalid_request": True, "refusal": refusal})
    response = chat(engine)
    assert (response["status"], response["json"]["error"]["code"]) == (status, code)
    assert blocks(chat(engine, stream=True))[-1]["error"]["code"] == code


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure, status, code", [
    (InvalidRequest("context_exceeded", "does not fit"), 400, "context_length_exceeded"),
    (ValueError("bad template variable"), 400, "invalid_value"),
    (ModelSwitchInProgress("switching"), 503, "model_switch_in_progress"),
    (RuntimeError("breakdown"), 500, "engine_error"),
])
def test_refusal_before_the_generation(failure, status, code, stream) -> None:
    """The check of the engine answers in JSON, even for a stream, and nothing is generated."""
    for path, body in ((CHAT, {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}),
                       (LEGACY, {"prompt": "hi"})):
        engine = StubEngine(failure=failure)
        response = call_api(path, {**body, "stream": stream}, engine)
        assert (response["status"], response["json"]["error"]["code"]) == (status, code)
        assert str(failure) in response["json"]["error"]["message"]
        assert engine.last_request is None


def test_thinking_in_reasoning_content() -> None:
    """Thinking never enters the content, in JSON, in a stream and in legacy completions."""
    engine = StubEngine(thinking=("Let me", " see."), deltas=("Hello",))
    assert chat(engine)["json"]["choices"][0]["message"] == {
        "role": "assistant", "content": "Hello", "refusal": None, "reasoning_content": "Let me see."}
    deltas = deltas_of(blocks(chat(engine, stream=True)))
    assert [next(iter(d.items())) for d in deltas[1:-1]] == [
        ("reasoning_content", "Let me"), ("reasoning_content", " see."), ("content", "Hello")]
    choice = call_api(LEGACY, {"prompt": "x"}, engine)["json"]["choices"][0]
    assert (choice["text"], choice["reasoning_content"]) == ("Hello", "Let me see.")
    received = blocks(call_api(LEGACY, {"prompt": "x", "stream": True}, engine))[:-1]
    assert "".join(b["choices"][0].get("reasoning_content", "") for b in received) == "Let me see."
    assert "".join(b["choices"][0]["text"] for b in received) == "Hello"
    assert "reasoning_content" not in chat()["json"]["choices"][0]["message"]


@pytest.mark.parametrize("extra, expected", [
    ({}, None),
    ({"reasoning_effort": "none"}, {"enable_thinking": False}),
    ({"reasoning_effort": "none", "enable_thinking": False}, {"enable_thinking": False}),
    ({"reasoning_effort": "minimal"}, {"reasoning_effort": "low"}),
    ({"reasoning_effort": "medium"}, {"reasoning_effort": "medium"}),
    ({"reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}),
    ({"enable_thinking": True, "reasoning_effort": "low"}, {"enable_thinking": True, "reasoning_effort": "low"}),
    ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
    ({"chat_template_kwargs": {"reasoning_effort": "xhigh"}, "reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}),
    ({"chat_template_kwargs": {}}, None),
    ({"chat_template_kwargs": None, "reasoning_effort": "none"}, {"enable_thinking": False}),
])
def test_thinking_options(extra, expected) -> None:
    """The vocabulary of the API and the raw template values become `template_variables`."""
    engine = StubEngine()
    assert chat(engine, **extra)["status"] == 200
    assert engine.last_request.get("template_variables") == expected
    assert {v for candidates in openai.OPENAI_EFFORTS.values() for v in candidates} >= set(THINKING_EFFORTS)


@pytest.mark.parametrize("extra, parameter", [
    ({"reasoning_effort": "most"}, "reasoning_effort"),
    ({"reasoning_effort": "none", "enable_thinking": True}, "reasoning_effort"),
    ({"reasoning_effort": "low", "enable_thinking": False}, "reasoning_effort"),
    ({"enable_thinking": "no"}, "enable_thinking"),
    ({"chat_template_kwargs": []}, "chat_template_kwargs"),
    ({"chat_template_kwargs": {"preserve_thinking": False}}, "chat_template_kwargs.preserve_thinking"),
    ({"chat_template_kwargs": {"reasoning_effort": "high"}}, "chat_template_kwargs.reasoning_effort"),
    ({"chat_template_kwargs": {"enable_thinking": True}, "enable_thinking": False}, "chat_template_kwargs.enable_thinking"),
    ({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "none"},
     "chat_template_kwargs.enable_thinking"),
    ({"chat_template_kwargs": {"reasoning_effort": "low"}, "enable_thinking": False}, "reasoning_effort"),
])
def test_invalid_thinking_options(extra, parameter) -> None:
    """Unknown values and contradictions are a JSON 400, even for a stream."""
    engine = StubEngine()
    response = chat(engine, stream=True, **extra)
    assert (response["status"], response["json"]["error"]["param"]) == (400, parameter)
    assert engine.last_request is None


def test_effort_the_engine_does_not_have() -> None:
    """The efforts come from the capabilities."""
    engine = StubEngine(thinking_efforts=("low",))
    assert chat(engine, reasoning_effort="low")["status"] == 200
    assert chat(engine, reasoning_effort="high")["json"]["error"]["message"].endswith("accepts none, minimal, low.")


SAMPLING = ("temperature", "top_p", "top_k", "presence_penalty")


@pytest.mark.parametrize("extra, default, with_thinking", [
    ({}, False, False), ({}, True, True), ({"enable_thinking": True}, False, True), ({"reasoning_effort": "low"}, False, True),
    ({"reasoning_effort": "none"}, True, False), ({"tools": TOOLS, "tool_choice": "required"}, True, False),
])
def test_sampling_defaults_follow_the_thinking_mode(extra, default, with_thinking) -> None:
    """An omitted or null field takes the default of the engine for the mode of the request."""
    engine = StubEngine(defaults=DEFAULTS, parameters=frozenset(OPTIONAL_PARAMETERS), default_thinking=default)
    assert chat(engine, temperature=None, **extra)["status"] == 200
    assert {field: engine.last_request[field] for field in SAMPLING} == DEFAULTS[with_thinking]
    call_api(LEGACY, {"prompt": "x"}, engine)
    assert engine.last_request["temperature"] == DEFAULTS[default]["temperature"]


def test_sampling_values_of_the_client() -> None:
    """They win over the defaults, and only the parameters the engine supports reach it."""
    sent = {"top_p": 0.0, "top_k": 0, "seed": -3, "presence_penalty": -0.0, "thinking_budget": 512, "anti_loop": True}
    full = StubEngine(defaults=DEFAULTS, parameters=frozenset(OPTIONAL_PARAMETERS))
    chat(full, temperature=2, **sent)
    assert {field: full.last_request[field] for field in sent} == sent
    assert str(full.last_request["presence_penalty"]) == "0.0"
    basic = StubEngine(defaults=DEFAULTS)
    chat(basic, temperature=2, **sent)
    assert not set(OPTIONAL_PARAMETERS) & set(basic.last_request) and basic.last_request["temperature"] == 2.0
    without_defaults = StubEngine(defaults={False: {}}, parameters=frozenset(OPTIONAL_PARAMETERS))
    chat(without_defaults)
    assert not {*SAMPLING, *OPTIONAL_PARAMETERS, "max_tokens"} & set(without_defaults.last_request)


def test_invalid_sampling_configuration_of_the_engine() -> None:
    """It is a server error, not a client one."""
    response = chat(StubEngine(defaults=ValueError("bad variable")))
    assert (response["status"], response["json"]["error"]["type"]) == (500, "server_error")


@pytest.mark.parametrize("extra, parameter", [
    *(({name: value}, name) for name, values in {
        "temperature": (3, float("nan"), 10**400, "1"), "top_p": (True, float("nan"), float("inf"), 1.2, -0.1),
        "top_k": (True, -1, 20.0, 2**32), "seed": (1.5, True), "presence_penalty": (True, 2.1, -2.1, float("nan")),
        "thinking_budget": (0, True), "anti_loop": (1,), "n": (2,), "max_tokens": (0,), "stream": ("yes",),
        "stop": (["a", "b", "c", "d", "e"], 5, [""]), "parallel_tool_calls": ("no",)}.items() for value in values),
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "system", "content": "x"}]}, "messages"),
    ({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role"),
    ({"messages": [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c9", "content": "r"}]}, "messages"),
    ({"messages": [{"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "[1]"}}]}]},
     "messages[0].tool_calls[0].function.arguments"),
    ({"tools": [{"type": "web"}]}, "tools[0]"),
    ({"tools": [{"type": "function", "function": {"name": "a b"}}]}, "tools"),
    ({"tools": TOOLS * 2, "tool_choice": "none"}, "tools"),
    ({"tool_choice": "required"}, "tool_choice"),
    ({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "x"}}}, "tool_choice"),
    ({"tools": TOOLS, "tool_choice": "maybe"}, "tool_choice"),
    ({"tools": TOOLS, "tool_choice": "required", "reasoning_effort": "low"}, "tool_choice"),
])
def test_validation_errors(extra, parameter) -> None:
    """Each invalid field is a 400 that names it, even when the engine does not support the parameter."""
    response = chat(**extra)
    assert response["status"] == 400
    error = response["json"]["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert (error["type"], error["param"]) == ("invalid_request_error", parameter)


def test_body_that_is_not_an_object() -> None:
    """There is no parameter to name."""
    response = call_api(CHAT, None)
    assert (response["status"], response["json"]["error"]["code"]) == (400, "invalid_body")


def test_legacy_completions() -> None:
    """The prompt becomes a user message; tokens, several prompts and `echo` are refused."""
    engine = StubEngine()
    body = call_api(LEGACY, {"prompt": ["Once upon a time"], "max_tokens": 5}, engine)["json"]
    assert (body["object"], body["choices"][0]["text"]) == ("text_completion", "Hello, world")
    assert "timings" in body
    assert engine.last_request["messages"] == [{"role": "user", "content": "Once upon a time"}]
    assert engine.last_request["max_tokens"] == 5
    received = blocks(call_api(LEGACY, {"prompt": "x", "stream": True, "stream_options": {"include_usage": True}}))
    assert "".join(b["choices"][0]["text"] for b in received[:-2]) == "Hello, world"
    assert received[-2]["usage"]["completion_tokens"] == 2 and "timings" in received[-2] and received[-1] == "[DONE]"
    for bad in ({"prompt": [1, 2]}, {"prompt": ["a", "b"]}, {"prompt": "x", "echo": True}):
        assert call_api(LEGACY, bad)["status"] == 400


def test_models_and_health() -> None:
    """The list comes from the switch controller, in English; the health follows the state of the engine."""
    assert call_api("/v1/models", method="GET")["json"] == {"object": "list", "data": [
        {"id": "active-model", "object": "model", "created": 0, "owned_by": "local", "active": True}]}
    assert call_api("/health", method="GET")["json"] == {"status": "ok", "engine": "idle", "queue": 0}
    in_error, broken = StubEngine(), StubEngine()
    in_error.state = lambda: {"state": "error"}
    broken.state = lambda: 1 / 0
    for engine in (in_error, broken):
        assert call_api("/health", engine=engine, method="GET")["status"] == 503
    with pytest.raises(ZeroDivisionError):
        call_api("/v1/models", engine=broken, method="GET")


@pytest.mark.parametrize("path, body", [(CHAT, {"messages": [{"role": "user", "content": "hi"}]}),
                                        (LEGACY, {"prompt": "hi"})])
def test_requested_model(path, body) -> None:
    """The controller may refuse a name with 404; any other is answered with the active id."""
    engine = StubEngine()
    response = call_api(path, {**body, "model": "other-model", "stream": True}, engine)
    error = response["json"]["error"]
    assert (response["status"], error["code"], error["param"]) == (404, "model_not_found", None)
    assert "serves 'active-model'" in error["message"] and engine.last_request is None
    for model in ("active-model", "gpt-4o", None):
        assert call_api(path, {**body, "model": model})["json"]["model"] == "active-model"


# Media


def with_parts(*parts, engine: Engine | None = None, role: str = "user") -> dict:
    """Call Chat Completions with a message of content parts."""
    messages = [{"role": role, "content": list(parts)}]
    if role != "user":
        messages.insert(0, {"role": "user", "content": "hi"})
    return call_api(CHAT, {"messages": messages}, engine)


ALL = frozenset(MEDIA_TYPES)
PNG = data_uri("image/png", b"pixels")


def test_media_in_order() -> None:
    """Texts and items keep their order, and consecutive user messages are merged around them."""
    engine = StubEngine(media=ALL)
    response = call_api(CHAT, {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                                     {"type": "image_url", "image_url": {"url": PNG, "detail": "high"}},
                                     {"type": "video_url", "video_url": {"url": data_uri("video/mp4", b"frames")}}]},
        {"role": "user", "content": "c"}]}, engine)
    assert response["status"] == 200, response
    parts = engine.last_request["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "media", "media", "text"]
    assert (parts[0]["text"], parts[3]["text"]) == ("ab", "\n\nc")
    assert [(p["media"].kind, p["media"].mime, p["media"].data) for p in parts[1:3]] == [
        ("image", "image/png", b"pixels"), ("video", "video/mp4", b"frames")]


@pytest.mark.parametrize("part, mime", [
    ({"type": "image_url", "image_url": PNG}, "image/png"),
    ({"type": "input_image", "image_url": data_uri("image/jpg", b"pixels")}, "image/jpeg"),
    ({"type": "input_image", "image_url": {"url": PNG}}, "image/png"),
    ({"type": "input_image", "b64_json": base64.b64encode(b"pixels").decode()}, "image/png"),
    ({"type": "input_image", "b64_json": "cGl4\nZWxz", "mime_type": "image/webp"}, "image/webp"),
    ({"type": "input_image", "b64_json": PNG}, "image/png"),
])
def test_image_forms(part, mime) -> None:
    """Every form of an inline image gives the same item, also in a `tool` message."""
    engine = StubEngine(media=ALL)
    assert with_parts(part, engine=engine)["status"] == 200
    media_item = engine.last_request["messages"][0]["content"][0]["media"]
    assert (media_item.kind, media_item.mime, media_item.data) == ("image", mime, b"pixels")
    call = {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f"}}]}
    call_api(CHAT, {"messages": [call, {"role": "tool", "tool_call_id": "c", "content": [part]}]}, engine)
    assert engine.last_request["messages"][1]["content"][0]["media"].data == b"pixels"


def file(data: bytes, **extra) -> dict:
    """Build a `file` part with a PDF."""
    return {"type": "file", "file": {"file_data": data_uri("application/pdf", data), **extra}}


def test_pdf() -> None:
    """A text layer becomes text in any engine; a scanned file is media and needs the capability."""
    text = StubEngine()
    raw = {"type": "input_file", "file_data": base64.b64encode(TEXT_PDF).decode()}
    assert with_parts(file(TEXT_PDF, filename="dir/note.pdf"), raw, engine=text)["status"] == 200
    content = text.last_request["messages"][0]["content"]
    assert content.startswith("[PDF: note.pdf]\n") and content.count("enough text") == 2
    response = with_parts(file(SCANNED_PDF), engine=text)
    assert (response["status"], response["json"]["error"]["code"]) == (400, "unsupported_content")
    assert "scanned PDF" in response["json"]["error"]["message"]
    view = StubEngine(media=frozenset({"pdf"}))
    assert with_parts(file(SCANNED_PDF, filename="scan.pdf"), engine=view)["status"] == 200
    media_item = view.last_request["messages"][0]["content"][0]["media"]
    assert (media_item.kind, media_item.data, media_item.name) == ("pdf", SCANNED_PDF, "scan.pdf")


@pytest.mark.parametrize("part, code, excerpt", [
    ({"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}, "invalid_value", "SSRF"),
    ({"type": "input_image", "b64_json": "http://example.invalid/a.png"}, "invalid_value", "SSRF"),
    ({"type": "video", "video": {"url": "file:///etc/passwd"}}, "invalid_value", "SSRF"),
    ({"type": "input_file", "file_url": "https://example.invalid/a.pdf"}, "invalid_value", "SSRF"),
    ({"type": "file", "file": {"file_data": "ftp://example.invalid/a.pdf"}}, "invalid_value", "SSRF"),
    ({"type": "image_url"}, "invalid_value", "non-empty"),
    ({"type": "image_url", "image_url": {"url": "data:image/png,abc"}}, "invalid_value", "base64-encoded"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@@"}}, "invalid_value", "invalid base64"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}, "invalid_value", "non-empty"),
    ({"type": "image_url", "image_url": {"url": data_uri("image/tiff", b"x")}}, "unsupported_content", "MIME type"),
    ({"type": "image_url", "image_url": {"url": data_uri("audio/wav", b"x")}}, "unsupported_content", "audio"),
    ({"type": "input_image"}, "invalid_value", "requires"),
    ({"type": "image", "image": PNG}, "invalid_value", "use `image_url`"),
    ({"type": "input_audio", "input_audio": {}}, "unsupported_content", "audio"),
    ({"type": "file", "file": {"filename": "a.pdf"}}, "invalid_value", "file_data"),
    (file(b"not a pdf"), "invalid_value", ""),
    ({"type": "image_url", "image_url": {"url": data_uri("image/png", b"corrupt")}}, "invalid_image", "cannot decode"),
    ({"type": "hologram"}, "invalid_value", "unknown part type"),
])
def test_refused_parts(part, code, excerpt) -> None:
    """Nothing is fetched, and each refusal names the part."""
    engine = StubEngine(media=ALL)
    error = with_parts({"type": "text", "text": "a"}, part, engine=engine)
    assert error["status"] == 400, error
    assert (error["json"]["error"]["code"], error["json"]["error"]["param"]) == (code, "messages[0].content[1]")
    assert excerpt in error["json"]["error"]["message"] and engine.last_request is None


@pytest.mark.parametrize("engine", [StubEngine(), SimulatedEngine(time_scale=0)])
def test_media_the_engine_does_not_read(engine) -> None:
    """A text engine refuses images and video."""
    for part in ({"type": "image_url", "image_url": {"url": PNG}},
                 {"type": "video_url", "video_url": {"url": data_uri("video/mp4", b"x")}}):
        response = with_parts(part, engine=engine)
        assert (response["status"], response["json"]["error"]["code"]) == (400, "unsupported_content")
        assert "not supported by the loaded model" in response["json"]["error"]["message"]


def test_media_only_in_user_and_tool_messages() -> None:
    """The templates do not take media elsewhere."""
    for role in ("system", "assistant"):
        response = with_parts({"type": "image_url", "image_url": {"url": PNG}}, engine=StubEngine(media=ALL), role=role)
        assert response["status"] == 400
        assert "only accepted in user and tool messages" in response["json"]["error"]["message"]


def test_media_limits(monkeypatch) -> None:
    """Size per item, size of the request and media tokens of the engine."""
    part = {"type": "image_url", "image_url": {"url": PNG}}
    engine = StubEngine(media=ALL, max_media_tokens=100)
    error = with_parts(part, part, engine=engine)["json"]["error"]
    assert (error["code"], error["param"]) == ("invalid_value", "messages[0].content[1]")
    assert "above the engine limit of 100 media tokens" in error["message"]
    engine = StubEngine(media=ALL)
    monkeypatch.setattr(media, "TOTAL_LIMIT_BYTES", 11)
    assert with_parts(part, engine=engine)["status"] == 200
    assert "total media size" in with_parts(part, part, engine=engine)["json"]["error"]["message"]
    monkeypatch.setattr(media, "ITEM_LIMIT_BYTES", 5)
    assert "media item exceeds" in with_parts(part, engine=engine)["json"]["error"]["message"]


def test_engine_that_breaks_while_preparing_media() -> None:
    """A missing decoder is a server error."""
    part = {"type": "image_url", "image_url": {"url": data_uri("image/png", b"crash")}}
    assert with_parts(part, engine=StubEngine(media=ALL))["status"] == 500


# Tools, with the simulated engine


def test_call_in_json() -> None:
    """Arguments as a JSON string, converted by the schema, and a null content."""
    choice = chat(fixed(TOOL_CALL), tools=TOOLS)["json"]["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    call, = choice["message"]["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert call["function"]["name"] == "read"
    assert json.loads(call["function"]["arguments"]) == {"path": "/tmp/a.txt", "lines": 10}


def test_text_and_two_calls_in_a_stream() -> None:
    """Content first, then two chunks per call, with increasing indexes."""
    received = blocks(chat(fixed("Reading both.\n" + TWO), tools=TOOLS, stream=True))
    deltas = deltas_of(received)
    assert "".join(d.get("content") or "" for d in deltas) == "Reading both."
    calls = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert [c["index"] for c in calls] == [0, 0, 1, 1]
    assert calls[0]["function"] == {"name": "read", "arguments": ""} and "id" not in calls[1]
    assert [json.loads(c["function"]["arguments"])["path"] for c in calls[1::2]] == ["/tmp/a.txt", "/tmp/b.txt"]
    assert received[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_text_around_a_call_is_not_glued() -> None:
    """The content is the same in JSON and in a stream."""
    response = "Reading.\n" + TOOL_CALL + "\n\nThen a summary."
    assert chat(fixed(response), tools=TOOLS)["json"]["choices"][0]["message"]["content"] == (
        "Reading.\n\nThen a summary.")
    deltas = deltas_of(blocks(chat(fixed(response), tools=TOOLS, stream=True)))
    assert "".join(d.get("content") or "" for d in deltas) == "Reading.\n\nThen a summary."


@pytest.mark.parametrize("response", [TOOL_CALL.replace("=lines", "=pages"), TOOL_CALL.replace("\n10\n", "\n1.5\n")])
def test_malformed_call_is_text_in_compat(response, monkeypatch) -> None:
    """The legacy policy returns the whole answer as content."""
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', 'compat')
    choice = chat(fixed(response), tools=TOOLS)["json"]["choices"][0]
    assert (choice["message"]["content"], choice["finish_reason"]) == (response, "stop")


def test_tool_choice() -> None:
    """`none` hides the tools; `required` and a named function force the prefix."""
    assert chat(fixed(TOOL_CALL), tools=TOOLS, tool_choice="none")["json"]["choices"][0]["message"][
        "content"] == TOOL_CALL
    named = {"type": "function", "function": {"name": "read"}}
    continuation = "<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>"
    for choice, response in ((named, continuation), ("required", "<function=read>\n" + continuation)):
        message = chat(fixed(response, with_thinking=True), tools=TOOLS, tool_choice=choice,
                       reasoning_effort="none")["json"]["choices"][0]["message"]
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"path": "/x"}
        assert "reasoning_content" not in message
    engine = StubEngine()
    chat(engine, tools=TOOLS, tool_choice=named)
    assert engine.last_request["tool_choice"] == {"type": "specific", "name": "read"}


def test_history_round_trip() -> None:
    """An answer with calls, sent back with the result, reaches the engine structured."""
    message = chat(fixed(TOOL_CALL), tools=TOOLS)["json"]["choices"][0]["message"]
    call_id = message["tool_calls"][0]["id"]
    history = [{"role": "user", "content": "read"}, message,
               {"role": "tool", "tool_call_id": call_id, "content": "line 1"}]
    assert chat(SimulatedEngine(time_scale=0), messages=history, tools=TOOLS)["status"] == 200
    engine = StubEngine()
    chat(engine, messages=history, tools=TOOLS)
    assert engine.last_request["messages"][1:] == [
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": call_id, "name": "read", "arguments": {"path": "/tmp/a.txt", "lines": 10}}]},
        {"role": "tool", "content": "line 1", "tool_call_id": call_id}]


def test_parallel_calls_off() -> None:
    """Only the first call leaves."""
    for parallel, total in ((False, 1), (True, 2)):
        choice = chat(fixed(TWO), tools=TOOLS, parallel_tool_calls=parallel)["json"]["choices"][0]
        assert (len(choice["message"]["tool_calls"]), choice["finish_reason"]) == (total, "tool_calls")


def test_non_finite_arguments() -> None:
    """They are an error, before any chunk of the call."""
    call = {"type": "tool_call", "id": "ab", "name": "read", "arguments": {"scale": float("inf")}}
    engine = StubEngine(deltas=["Reading", call], reason="tool_call")
    assert chat(engine, tools=TOOLS)["status"] == 500
    received = blocks(chat(engine, tools=TOOLS, stream=True))
    assert "error" in received[-1] and not any("tool_calls" in d for d in deltas_of(received))


@pytest.mark.parametrize("final, text, reason", [(TOOL_CALL, None, "tool_calls"), ("It has 3 lines.", "It has 3 lines.",
                                                                                   "stop")])
def test_thinking_before_the_answer(final, text, reason) -> None:
    """With an open thinking block, neither the thinking nor the mark reaches the content."""
    response = f"{THINKING}\n</think>\n\n{final}"
    choice = chat(fixed(response, with_thinking=True), tools=TOOLS)["json"]["choices"][0]
    assert (choice["message"]["reasoning_content"], choice["message"]["content"]) == (THINKING, text)
    assert choice["finish_reason"] == reason
    received = blocks(chat(fixed(response, with_thinking=True), tools=TOOLS, stream=True))
    assert "</think>" not in json.dumps(received)
    assert "".join(d.get("reasoning_content", "") for d in deltas_of(received)) == THINKING


def test_official_sdk() -> None:
    """The official client reads models, answer, stream and error."""
    sdk = pytest.importorskip("openai")
    with running_server(StubEngine(), FakeRegistry()) as server:
        client = sdk.OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", api_key="local", max_retries=0)
        request = {"model": "active-model", "messages": [{"role": "user", "content": "hi"}]}
        assert [m.id for m in client.models.list()] == ["active-model"]
        response = client.chat.completions.create(**request)
        assert response.choices[0].message.content == "Hello, world"
        assert response.usage.prompt_tokens_details.cached_tokens == 40
        chunks = list(client.chat.completions.create(**request, stream=True, stream_options={"include_usage": True}))
        assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Hello, world"
        assert chunks[-1].usage.total_tokens == 102
        with pytest.raises(sdk.BadRequestError):
            client.chat.completions.create(**request, n=2)
