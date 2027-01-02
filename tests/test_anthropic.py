"""Tests of the Anthropic translator (`llm_http_server.translators.anthropic`).

@package tests.test_anthropic
"""

from __future__ import annotations

import base64
import json

import pytest
from support import FakeRegistry, http_request, running_server
from test_openai import (DEFAULTS, SCANNED_PDF, TEXT_PDF, ALL, StubEngine, FakeRoutes, call_api, fixed)

from llm_http_server.contract import OPTIONAL_PARAMETERS, ModelSwitchInProgress, InvalidRequest
from llm_http_server.mock import SimulatedEngine
from llm_http_server.translators import anthropic

MESSAGES_ROUTE = "/v1/messages"
COUNT_ROUTE = "/v1/messages/count_tokens"
BODY = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "system": [{"type": "text", "text": "Be useful."}],
        "messages": [{"role": "user", "content": "Say hello"}]}
READ = {"name": "Read", "description": "Reads a file", "input_schema": {
    "type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
    "required": ["file_path"]}}
TOOL_CALL = ("<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.txt\n</parameter>\n"
             "<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>")
TWO = TOOL_CALL + "\n" + TOOL_CALL.replace("a.txt", "b.txt")
THINKING = "Need call Read with file_path /tmp/a.txt."


def message(engine=None, **extra) -> dict:
    """Call the messages route."""
    return call_api(MESSAGES_ROUTE, {**BODY, **extra}, engine)


def count_request(engine=None, **extra) -> dict:
    """Call the counting route, whose body has no `max_tokens`."""
    return call_api(COUNT_ROUTE, {k: v for k, v in {**BODY, **extra}.items() if k != "max_tokens"}, engine)


def user(*blocks) -> list[dict]:
    """Build `messages` with a single user message."""
    return [{"role": "user", "content": list(blocks)}]


def events(response: dict) -> list[tuple[str, dict]]:
    """Read the SSE events of a response."""
    output = []
    for block in response["sse"]:
        assert block.endswith("\n\n"), block
        name, data = block.strip("\n").split("\n")
        assert name.startswith("event: ") and data.startswith("data: "), block
        output.append((name[7:], json.loads(data[6:])))
        assert output[-1][0] == output[-1][1]["type"]
    return output


def error_400(response: dict) -> str:
    """Check an `invalid_request_error` in JSON and return its message."""
    assert response["status"] == 400 and "sse" not in response, response
    assert response["json"]["type"] == "error" and response["json"]["error"]["type"] == "invalid_request_error"
    return response["json"]["error"]["message"]


def test_registered_routes() -> None:
    """The two routes of the API."""
    routes = FakeRoutes()
    anthropic.register_routes(routes)
    assert set(routes.table) == {("POST", MESSAGES_ROUTE), ("POST", COUNT_ROUTE)}


def test_json_answer() -> None:
    """The message echoes the requested model, and `input_tokens` leaves out the cached ones."""
    engine = StubEngine()
    body = message(engine, metadata={"user_id": "u"})["json"]
    assert body.pop("id").startswith("msg_")
    assert body == {"type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "Hello, world"}], "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 60, "output_tokens": 2, "cache_read_input_tokens": 40}}
    request = dict(engine.last_request)
    assert request.pop("id").startswith("msg_")
    assert request == {"model": "claude-sonnet-4-5", "system": "Be useful.", "max_tokens": 1024, "temperature": 0.7,
                       "stop": [], "messages": [{"role": "user", "content": "Say hello"}]}


@pytest.mark.parametrize("reason, end, expected", [
    ("end_turn", {}, ("end_turn", None)), ("max_tokens", {}, ("max_tokens", None)),
    ("stop_sequence", {}, ("stop_sequence", None)), ("stop_sequence", {"matched_stop": "B"}, ("stop_sequence", "B")),
])
def test_stop_reason(reason, end, expected) -> None:
    """The sequence is the one the engine reports, or the only one of the request."""
    body = message(StubEngine(reason=reason, end=end), stop_sequences=["A", "B"])["json"]
    assert (body["stop_reason"], body["stop_sequence"]) == expected
    if reason == "stop_sequence" and not end:
        assert message(StubEngine(reason=reason), stop_sequences=["A"])["json"]["stop_sequence"] == "A"


def test_stream() -> None:
    """The exact sequence of the API; each `phase` of the engine is an extra ping."""
    response = message(stream=True)
    assert response["headers"]["Content-Type"] == "text/event-stream"
    received = events(response)
    assert [name for name, _ in received] == [
        "message_start", "ping", "ping", "ping", "content_block_start", "content_block_delta", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop"]
    start = received[0][1]["message"]
    assert start["content"] == [] and start["stop_reason"] is None
    assert start["usage"] == {"input_tokens": 60, "output_tokens": 0, "cache_read_input_tokens": 40}
    assert received[4][1]["content_block"] == {"type": "text", "text": ""}
    assert [d["delta"] for _, d in received[5:7]] == [{"type": "text_delta", "text": t} for t in ("Hello", ", world")]
    assert received[8][1] == {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                              "usage": {"input_tokens": 60, "output_tokens": 2, "cache_read_input_tokens": 40}}


def test_answer_without_content() -> None:
    """An empty text block, in JSON and in a stream."""
    engine = StubEngine(deltas=())
    assert message(engine)["json"]["content"] == [{"type": "text", "text": ""}]
    assert [n for n, _ in events(message(engine, stream=True))][-4:] == [
        "content_block_start", "content_block_stop", "message_delta", "message_stop"]


@pytest.mark.parametrize("error, status, kind", [
    ("out of memory", 500, "api_error"),
    ({"message": "refused", "invalid_request": True, "refusal": "engine_refusal"}, 400, "invalid_request_error"),
    ({"message": "switching", "model_switch": True}, 529, "overloaded_error"),
])
def test_error_during_the_generation(error, status, kind) -> None:
    """The type follows the event; in a stream it is an `error` event at the end."""
    response = message(StubEngine(error=error))
    assert (response["status"], response["json"]["error"]["type"]) == (status, kind)
    name, data = events(message(StubEngine(error=error), stream=True))[-1]
    assert (name, data["error"]["type"]) == ("error", kind)


@pytest.mark.parametrize("failure, status, kind", [
    (InvalidRequest("context_exceeded", "does not fit"), 400, "invalid_request_error"),
    (ValueError("bad template variable"), 400, "invalid_request_error"),
    (ModelSwitchInProgress("switching"), 529, "overloaded_error"),
    (RuntimeError("breakdown"), 500, "api_error"),
])
def test_refusal_before_the_generation(failure, status, kind) -> None:
    """Both routes answer in JSON, even for a stream, and nothing is generated."""
    engine = StubEngine(failure=failure)
    for response in (message(engine), message(engine, stream=True, tools=[READ]), count_request(engine)):
        assert (response["status"], response["json"]["error"]["type"]) == (status, kind)
        assert str(failure) in response["json"]["error"]["message"]
    assert engine.last_request is None


@pytest.mark.parametrize("extra", [
    {"max_tokens": None}, {"max_tokens": 0}, {"messages": []}, {"messages": [{"role": "system", "content": "x"}]},
    {"messages": [{"role": "tool", "content": "y"}]}, {"messages": [{"role": "user"}]}, {"model": None},
    {"stop_sequences": [1]}, {"system": [{"type": "tool_reference", "tool_name": "Read"}]},
    *({name: value} for name, values in {
        "temperature": (2, float("nan"), 10**400), "top_p": (True, float("inf"), -0.1, 1.5), "top_k": (True, -1, 20.0, 2**32),
        "seed": ("1",), "presence_penalty": (True, 2.5, 10**400), "thinking_budget": (0,), "anti_loop": ("no",),
    }.items() for value in values),
])
def test_validation_errors(extra) -> None:
    """Each invalid field is a 400, even when the engine does not support the parameter."""
    error_400(message(**extra))


def test_body_that_is_not_an_object() -> None:
    """On both routes."""
    error_400(call_api(MESSAGES_ROUTE, None))
    error_400(call_api(COUNT_ROUTE, []))


@pytest.mark.parametrize("thinking, default, with_thinking", [
    (None, False, False), (None, True, True), ({"type": "disabled"}, True, False),
    ({"type": "enabled", "budget_tokens": 1024}, False, True), ({"type": "adaptive"}, False, True),
])
def test_thinking_field_and_sampling_defaults(thinking, default, with_thinking) -> None:
    """The field becomes `enable_thinking`, on both routes, and chooses the defaults of the engine."""
    engine = StubEngine(defaults=DEFAULTS, parameters=frozenset(OPTIONAL_PARAMETERS), default_thinking=default)
    assert message(engine, thinking=thinking, temperature=None)["status"] == 200
    assert {field: engine.last_request[field] for field in DEFAULTS[with_thinking]} == DEFAULTS[with_thinking]
    expected = None if thinking is None else {"enable_thinking": with_thinking}
    assert count_request(engine, thinking=thinking)["status"] == 200
    assert engine.last_request.get("template_variables") == engine.counted.get("template_variables") == expected


def test_sampling_values_of_the_client() -> None:
    """They win over the defaults, and only the parameters the engine supports reach it."""
    sent = {"top_p": 0.0, "top_k": 0, "seed": 7, "presence_penalty": 0.5}
    engine = StubEngine(defaults=DEFAULTS, parameters=frozenset(OPTIONAL_PARAMETERS))
    message(engine, **sent)
    assert {field: engine.last_request[field] for field in sent} == sent
    basic = StubEngine(defaults=DEFAULTS)
    message(basic, **sent)
    assert not set(OPTIONAL_PARAMETERS) & set(basic.last_request)
    response = message(StubEngine(defaults=ValueError("bad variable")))
    assert (response["status"], response["json"]["error"]["type"]) == (500, "api_error")


@pytest.mark.parametrize("thinking", [
    "disabled", {"kind": "disabled"}, {"type": "on"}, {"type": "enabled"}, {"type": "enabled", "budget_tokens": 512},
    {"type": "enabled", "budget_tokens": True}, {"type": "enabled", "budget_tokens": "2048"},
])
def test_invalid_thinking(thinking) -> None:
    """Malformed `thinking` is refused on both routes."""
    assert "thinking" in error_400(message(thinking=thinking, stream=True))
    error_400(count_request(thinking=thinking))


@pytest.mark.parametrize("choice", [{"type": "any"}, {"type": "tool", "name": "Read"}])
def test_thinking_with_a_forced_call(choice) -> None:
    """Turning it on contradicts the forced call; turning it off does not."""
    for thinking in ({"type": "enabled", "budget_tokens": 2048}, {"type": "adaptive"}):
        assert "tool_choice" in error_400(message(tools=[READ], tool_choice=choice, thinking=thinking))
    assert message(tools=[READ], tool_choice=choice, thinking={"type": "disabled"})["status"] == 200


def test_thinking_block() -> None:
    """Thinking is a block of its own, before the text."""
    engine = StubEngine(thinking=("Let me", " see."), deltas=("Hello",))
    assert message(engine)["json"]["content"] == [
        {"type": "thinking", "thinking": "Let me see.", "signature": ""}, {"type": "text", "text": "Hello"}]
    blocks = [(n, d["index"]) for n, d in events(message(engine, stream=True)) if n.startswith("content_block")]
    assert blocks == [("content_block_start", 0), ("content_block_delta", 0), ("content_block_delta", 0),
                      ("content_block_stop", 0), ("content_block_start", 1), ("content_block_delta", 1),
                      ("content_block_stop", 1)]
    text_only = message(fixed("Three lines.", with_thinking=True), thinking={"type": "disabled"})["json"]["content"]
    assert text_only == [{"type": "text", "text": "Three lines."}]


def test_requested_model() -> None:
    """The controller may refuse a name with 404, on both routes; any other is echoed."""
    for route in (message, count_request):
        engine = StubEngine()
        response = route(engine, model="other-model")
        assert (response["status"], response["json"]["error"]["type"]) == (404, "not_found_error")
        assert engine.last_request is engine.counted is None
    assert message(model="anything")["json"]["model"] == "anything"


def test_count_tokens() -> None:
    """The engine receives the same prompt as in the generation, forced prefix included."""
    engine = StubEngine()
    assert count_request(engine, tools=[READ])["json"] == {"input_tokens": 5}
    assert count_request(engine, tools=[READ], tool_choice={"type": "none"})["json"] == {"input_tokens": 4}
    forced_prefix = {"tools": [READ], "tool_choice": {"type": "tool", "name": "Read"}}
    message(engine, **forced_prefix)
    count_request(engine, **forced_prefix)
    assert engine.counted == {k: v for k, v in engine.last_request.items() if k in engine.counted}
    assert engine.counted["tool_choice"] == {"type": "specific", "name": "Read"}
    simulated = SimulatedEngine(time_scale=0, fixed_answer=TOOL_CALL.removeprefix('<tool_call>\n<function=Read>\n'))
    counted = count_request(simulated, **forced_prefix)["json"]["input_tokens"]
    assert counted > count_request(simulated, tools=[READ])["json"]["input_tokens"]
    assert counted == message(simulated, **forced_prefix)["json"]["usage"]["input_tokens"]


# History


def test_structured_history() -> None:
    """Calls, results in order, error prefix, dropped thinking, compaction and text after the results."""
    engine = StubEngine()
    response = message(engine, tools=[READ], messages=[
        {"role": "user", "content": [{"type": "text", "text": "read"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "compaction", "content": "Summary."},
            {"type": "compaction", "content": None}, {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/a"}},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "/b"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "content"}]},
            {"type": "tool_result", "tool_use_id": "t2", "content": "gone", "is_error": True},
            {"type": "text", "text": "and now?"}]}])
    assert response["status"] == 200, response
    assert engine.last_request["tools"] == [{"type": "function", "function": {
        "name": "Read", "description": "Reads a file", "parameters": READ["input_schema"]}}]
    assert engine.last_request["messages"] == [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "Summary.\nReading.", "tool_calls": [
            {"id": "t1", "name": "Read", "arguments": {"file_path": "/a"}},
            {"id": "t2", "name": "Read", "arguments": {"file_path": "/b"}}]},
        {"role": "tool", "content": "content", "tool_call_id": "t1"},
        {"role": "tool", "content": "[tool error]\ngone", "tool_call_id": "t2"},
        {"role": "user", "content": "and now?"}]


@pytest.mark.parametrize("extra", [
    {"messages": user({"type": "tool_result", "tool_use_id": "x", "content": "r"})},
    {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": 123}]}]},
    {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read"}]}]},
    {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
    {"tools": [{"name": "Read"}]},
    {"tools": [READ], "tool_choice": {"type": "tool", "name": "Other"}},
    {"tool_choice": {"type": "any"}},
    {"tools": [READ], "tool_choice": {"type": "maybe"}},
    {"tools": [READ], "tool_choice": {"type": "auto", "disable_parallel_tool_use": 1}},
    {"tools": [READ, READ], "tool_choice": {"type": "none"}},
    {"tools": [{**READ, "name": "Read file"}], "tool_choice": {"type": "none"}},
])
def test_invalid_history_and_tools(extra) -> None:
    """Refused on both routes, before the engine; `tools` is validated even with `none`."""
    engine = StubEngine()
    error_400(message(engine, **extra))
    error_400(count_request(engine, **extra))
    assert engine.last_request is engine.counted is None


def test_system_messages() -> None:
    """The initial ones join the `system` field; the late ones keep their position and the prefix before them."""
    engine = StubEngine()
    note = {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: linux"}]}
    message(engine, messages=[note, {"role": "user", "content": "hi"}])
    assert engine.last_request["system"] == "Be useful.\n\n# Environment\nPlatform: linux"
    assert engine.last_request["messages"] == [{"role": "user", "content": "hi"}]
    turn = [{"role": "user", "content": "hi"}, note, {"role": "assistant", "content": "Ok"}]
    message(engine, messages=turn)
    before = engine.last_request
    assert before["system"] == "Be useful."
    assert before["messages"][1] == {"role": "system", "content": "# Environment\nPlatform: linux"}
    message(engine, messages=[*turn, {"role": "system", "content": "  "}, {"role": "system", "content": "Late"},
                              {"role": "user", "content": "go"}])
    assert engine.last_request["system"] == before["system"]
    assert engine.last_request["messages"] == before["messages"] + [
        {"role": "system", "content": "Late"}, {"role": "user", "content": "go"}]
    for content in ([{"type": "image", "source": {}}], None):
        assert "messages.1.content" in error_400(message(
            messages=[{"role": "user", "content": "hi"}, {"role": "system", "content": content}]))


def test_tool_reference_and_search_result() -> None:
    """Both become text, `tool_reference` only inside a `tool_result`."""
    engine = StubEngine()
    search = {"type": "search_result", "title": "Guide", "source": "local://doc",
              "content": [{"type": "text", "text": "Found."}]}
    history = [{"role": "user", "content": [search, {"type": "text", "text": "use it"}]},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "ToolSearch", "input": {}}]}]
    result = [{"type": "tool_reference", "tool_name": "WebFetch"}, {"type": "tool_reference", "name": "Docs"},
              {**search, "source": None}]

    def with_result(content) -> list[dict]:
        """Add a `tool_result` to the history."""
        return [*history, *user({"type": "tool_result", "tool_use_id": "t", "content": content})]

    assert message(engine, messages=with_result(result))["status"] == 200
    assert engine.last_request["messages"][0]["content"] == "[Search Result: Guide (local://doc)]\nFound.\nuse it"
    assert engine.last_request["messages"][2]["content"] == (
        "[tool_reference: WebFetch]\n[tool_reference: Docs]\n[Search Result: Guide]\nFound.")
    assert "tool_name" in error_400(message(messages=with_result([{"type": "tool_reference"}])))
    assert "title" in error_400(message(messages=user({**search, "title": 1})))
    error_400(message(messages=user({"type": "tool_reference", "tool_name": "Read"})))


# Media


def source(mime: str, data: bytes) -> dict:
    """Build a base64 source."""
    return {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}


IMAGE = {"type": "image", "source": source("image/png", b"pixels")}


def test_images_in_order() -> None:
    """Consecutive texts are joined by a line break, and items keep their place, on both routes."""
    engine = StubEngine(media=ALL)
    body = {"messages": user({"type": "text", "text": "a"}, {"type": "text", "text": "b"}, IMAGE,
                             {"type": "text", "text": "c"})}
    assert message(engine, **body)["status"] == 200
    assert not engine.budget.count_only
    parts = engine.last_request["messages"][0]["content"]
    assert (parts[0], parts[2]) == ({"type": "text", "text": "a\nb"}, {"type": "text", "text": "c"})
    assert (parts[1]["type"], parts[1]["media"].mime, parts[1]["media"].data) == ("media", "image/png", b"pixels")
    assert count_request(engine, **body)["status"] == 200
    assert engine.budget.count_only
    assert engine.counted["messages"] == engine.last_request["messages"]


@pytest.mark.parametrize("error, content, types, first", [
    (False, [IMAGE, {"type": "text", "text": "ok"}], ["media", "text"], None),
    (True, [IMAGE, {"type": "text", "text": "ok"}], ["text", "media", "text"], "[tool error]\n"),
    (True, [{"type": "text", "text": "ok"}, IMAGE], ["text", "media"], "[tool error]\nok"),
])
def test_image_in_a_tool_result(error, content, types, first) -> None:
    """The error prefix comes before everything."""
    engine = StubEngine(media=ALL)
    message(engine, messages=[
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]},
        *user({"type": "tool_result", "tool_use_id": "t", "is_error": error, "content": content})])
    parts = engine.last_request["messages"][1]["content"]
    assert [p["type"] for p in parts] == types
    assert first is None or parts[0]["text"] == first


def test_documents() -> None:
    """Text, content and a PDF with text work in any engine; images inside and scanned files need the capability."""
    text = StubEngine()
    blocks = [{"type": "document", "title": "note.txt", "source": {"type": "text", "data": "Plain."}},
              {"type": "document", "source": {"type": "content", "content": "Inline."}},
              {"type": "document", "title": "a.pdf", "source": source("application/pdf", TEXT_PDF)}]
    assert message(text, messages=user(*blocks))["status"] == 200
    content = text.last_request["messages"][0]["content"]
    assert content.startswith("[Document: note.txt]\nPlain.\nInline.\n[Document: a.pdf]\n") and "enough text" in content
    mixed = {"type": "document", "title": "mix", "source": {"type": "content", "content": [
        {"type": "text", "text": "See:"}, IMAGE]}}
    scanned = {"type": "document", "title": "scan.pdf", "source": source("application/pdf", SCANNED_PDF)}
    assert "images are not supported by the loaded model" in error_400(message(text, messages=user(mixed)))
    assert "scanned PDF files are not supported" in error_400(message(text, messages=user(scanned)))
    view = StubEngine(media=ALL)
    assert message(view, messages=user(mixed, scanned))["status"] == 200
    parts = view.last_request["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "[Document: mix]\nSee:"}
    assert [(p["media"].kind, p["media"].name) for p in parts[1:]] == [("image", None), ("pdf", "scan.pdf")]


@pytest.mark.parametrize("block, excerpt", [
    ({"type": "image", "source": {"type": "url", "url": "http://169.254.169.254/latest"}}, "SSRF"),
    ({"type": "document", "source": {"type": "url", "url": "http://example.invalid/a.pdf"}}, "SSRF"),
    ({"type": "document", "source": {"type": "content", "content": [
        {"type": "image", "source": {"type": "url", "url": "http://example.invalid/a.png"}}]}}, "SSRF"),
    ({"type": "image", "source": {"type": "file", "file_id": "f"}}, "only 'base64'"),
    ({"type": "image"}, "source: required"),
    ({"type": "image", "source": {"type": "base64", "data": "AA=="}}, "MIME type is required"),
    ({"type": "image", "source": source("image/tiff", b"x")}, "MIME type 'image/tiff'"),
    ({"type": "image", "source": source("audio/wav", b"x")}, "audio"),
    ({"type": "image", "source": {**source("image/png", b"x"), "data": "@@"}}, "invalid base64"),
    ({"type": "image", "source": source("image/png", b"corrupt")}, "cannot decode"),
    ({"type": "document", "source": source("application/pdf", b"not a pdf")}, "messages.0.content.0"),
    ({"type": "document", "source": {"type": "file"}}, "expected 'base64', 'text' or 'content'"),
    ({"type": "document", "title": 1, "source": {"type": "text", "data": "x"}}, "must be a string"),
    ({"type": "audio", "source": {}}, "audio"),
    ({"type": "video", "source": {}}, "unsupported block type: video"),
])
def test_refused_blocks(block, excerpt) -> None:
    """Nothing is fetched, and the refusal is the same on both routes."""
    engine = StubEngine(media=ALL)
    for route in (message, count_request):
        assert excerpt in error_400(route(engine, messages=user(block)))
    assert engine.last_request is engine.counted is None


def test_media_the_engine_or_the_role_does_not_take() -> None:
    """Text engine, `system`, assistant, and the token limit of the engine."""
    for engine in (StubEngine(), SimulatedEngine(time_scale=0)):
        for route in (message, count_request):
            assert "images are not supported by the loaded model" in error_400(route(engine, messages=user(IMAGE)))
    view = StubEngine(media=ALL, max_media_tokens=100)
    for extra in ({"system": [IMAGE]}, {"messages": [{"role": "assistant", "content": [IMAGE]}]}):
        assert "only accepted in user messages" in error_400(message(view, **extra))
    for route in (message, count_request):
        assert "above the engine limit of 100" in error_400(route(view, messages=user(IMAGE, IMAGE)))
    broken_one = {"type": "image", "source": source("image/png", b"crash")}
    assert message(view, messages=user(broken_one))["status"] == 500


# Tools, with the simulated engine


def test_text_and_call() -> None:
    """The call becomes a `tool_use` block with the input converted by the schema, in JSON and in a stream."""
    engine = fixed("Reading the file.\n\n" + TOOL_CALL)
    body = message(engine, tools=[READ])["json"]
    text, usage = body["content"]
    assert body["stop_reason"] == "tool_use" and text == {"type": "text", "text": "Reading the file."}
    assert (usage["type"], usage["name"], usage["input"]) == ("tool_use", "Read", {"file_path": "/tmp/a.txt", "limit": 10})
    assert usage["id"].startswith("toolu_")
    received = events(message(engine, tools=[READ], stream=True))
    assert "".join(d["delta"]["text"] for n, d in received if n == "content_block_delta" and d["index"] == 0) == text["text"]
    start, delta, end = [d for n, d in received if n.startswith("content_block") and d["index"] == 1]
    assert (start["content_block"]["name"], start["content_block"]["input"]) == ("Read", {})
    assert delta["delta"]["type"] == "input_json_delta" and json.loads(delta["delta"]["partial_json"]) == usage["input"]
    assert end["type"] == "content_block_stop" and received[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_two_calls_and_only_one_allowed() -> None:
    """`disable_parallel_tool_use` keeps the first call."""
    for choice, paths in ((None, ["/tmp/a.txt", "/tmp/b.txt"]),
                          ({"type": "auto", "disable_parallel_tool_use": True}, ["/tmp/a.txt"])):
        body = message(fixed(TWO), tools=[READ], tool_choice=choice)["json"]
        assert [b["input"]["file_path"] for b in body["content"]] == paths and body["stop_reason"] == "tool_use"
        received = events(message(fixed(TWO), tools=[READ], tool_choice=choice, stream=True))
        assert [d["index"] for n, d in received if n == "content_block_start"] == list(range(len(paths)))


def test_malformed_call_is_text_in_compat(monkeypatch) -> None:
    """Only the legacy policy echoes the malformed block."""
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', 'compat')
    for response in (TOOL_CALL.replace("=limit", "=file_path"), TOOL_CALL.replace("\n10\n", "\nNaN\n"), "Text " + TOOL_CALL[:-12]):
        body = message(fixed(response), tools=[READ])["json"]
        assert (body["content"], body["stop_reason"]) == ([{"type": "text", "text": response}], "end_turn")


def test_tool_choice() -> None:
    """`none` hides the tools; `tool` and `any` force the prefix and turn thinking off."""
    assert message(fixed(TOOL_CALL), tools=[READ], tool_choice={"type": "none"})["json"]["content"][0]["text"] == TOOL_CALL
    continuation = "<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call>"
    for choice, response in (({"type": "tool", "name": "Read"}, continuation),
                             ({"type": "any"}, "<function=Read>\n" + continuation)):
        block, = message(fixed(response, with_thinking=True), tools=[READ], tool_choice=choice)["json"]["content"]
        assert block["input"] == {"file_path": "/x"}


def test_history_round_trip() -> None:
    """An answer with a call, sent back with the result, reaches the engine structured."""
    content = message(fixed("Reading.\n" + TOOL_CALL), tools=[READ])["json"]["content"]
    call_id = content[1]["id"]
    history = [BODY["messages"][0], {"role": "assistant", "content": content},
               *user({"type": "tool_result", "tool_use_id": call_id, "content": "line 1"})]
    assert message(SimulatedEngine(time_scale=0), tools=[READ], messages=history)["status"] == 200
    engine = StubEngine()
    message(engine, tools=[READ], messages=history)
    assert engine.last_request["messages"][1:] == [
        {"role": "assistant", "content": "Reading.",
         "tool_calls": [{"id": call_id, "name": "Read", "arguments": {"file_path": "/tmp/a.txt", "limit": 10}}]},
        {"role": "tool", "content": "line 1", "tool_call_id": call_id}]


def test_non_finite_arguments() -> None:
    """They are an error, before the block of the call."""
    call = {"type": "tool_call", "id": "ab", "name": "Read", "arguments": {"limit": float("nan")}}
    engine = StubEngine(deltas=["Reading", call], reason="tool_call")
    assert message(engine, tools=[READ])["status"] == 500
    received = events(message(engine, tools=[READ], stream=True))
    assert received[-1][0] == "error" and [n for n, _ in received].count("content_block_start") == 1


@pytest.mark.parametrize("final, second", [(TOOL_CALL, "tool_use"), ("It has 3 lines.", "text")])
def test_thinking_before_the_answer(final, second) -> None:
    """With an open thinking block, the mark never leaves and the blocks open and close in order."""
    response = f"{THINKING}\n</think>\n\n{final}"
    content = message(fixed(response, with_thinking=True), tools=[READ])["json"]["content"]
    assert content[0] == {"type": "thinking", "thinking": THINKING, "signature": ""}
    assert [b["type"] for b in content] == ["thinking", second]
    received = events(message(fixed(response, with_thinking=True), tools=[READ], stream=True))
    assert "</think>" not in json.dumps(received)
    assert [d["content_block"]["type"] for n, d in received if n == "content_block_start"] == ["thinking", second]
    assert [d["index"] for n, d in received if n == "content_block_stop"] == [0, 1]


# Tools added by `system` messages

REPORT = {"name": "report", "description": "Reports the state.", "eager_input_streaming": True, "input_schema": {
    "type": "object", "properties": {"state": {"type": "string", "enum": ["ready", "blocked"]}}, "required": ["state"]}}


def definition(*tools) -> dict:
    """Build a `system` message that adds tools by definition."""
    return {"role": "system", "content": [{"type": "text", "text": "New tools."}, *(
        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": f}} for f in tools)]}


def reference(name: str) -> dict:
    """Build a `system` message that refers to a declared tool."""
    return {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "name": name}}]}


def with_system(*systems) -> list[dict]:
    """Build `messages` with a user message and `system` messages after it."""
    return [{"role": "user", "content": "hi"}, *systems]


def names(request: dict) -> list[str]:
    """List the tools of a request."""
    return [f["function"]["name"] for f in request["tools"]]


def test_added_tools() -> None:
    """They come after those of `tools`, in order, on both routes; the text stays in the history."""
    engine = StubEngine()
    zeta, alnum = ({"name": name, "input_schema": {"type": "object"}} for name in ("zeta", "alnum"))
    extra = {"tools": [READ], "messages": with_system(definition(zeta, alnum), {"role": "assistant", "content": "ok"},
                                                      {"role": "user", "content": "go"}, definition(REPORT))}
    assert message(engine, **extra)["status"] == count_request(engine, **extra)["status"] == 200
    assert names(engine.last_request) == names(engine.counted) == ["Read", "zeta", "alnum", "report"]
    assert engine.last_request["system"] == "Be useful."
    assert engine.last_request["messages"][1] == {"role": "system", "content": "New tools."}
    call = "<tool_call>\n<function=report>\n<parameter=state>\nready\n</parameter>\n</function>\n</tool_call>"
    block, = message(fixed(call), messages=with_system(definition(REPORT)))["json"]["content"]
    assert (block["name"], block["input"]) == ("report", {"state": "ready"})


def test_repeated_definition_and_reference() -> None:
    """The same definition and a reference to a declared tool change nothing."""
    engine = StubEngine()
    declared_one = {**{k: v for k, v in REPORT.items() if k != "eager_input_streaming"}, "defer_loading": True}
    message(engine, tools=[READ, declared_one], messages=with_system(definition(REPORT), definition(REPORT), reference("report")))
    assert names(engine.last_request) == ["Read", "report"]


def test_invalid_additions() -> None:
    """Different definition, unknown reference, removal and unsupported forms are refused, even with `none`."""
    def flag(default) -> dict:
        """Build a tool whose schema has a default, to tell `true` from `1`."""
        return {"name": "flag", "input_schema": {"type": "object", "properties": {"on": {"default": default}}}}

    def block(data) -> dict:
        """Build a `system` message with one block."""
        return {"role": "system", "content": [data]}

    cases = [
        ([READ], definition({**READ, "description": "Other."}), "different definition"),
        ([flag(True)], definition(flag(1)), "different definition"),
        ([READ], reference("report"), "tool.name"),
        ([READ], block({"type": "tool_removal", "tool": {"type": "tool_reference", "name": "Read"}}), "tool_removal"),
        ([READ], block({"type": "tool_addition"}), "tool: required"),
        ([READ], block({"type": "tool_addition", "tool": {"type": "mcp_toolset_reference"}}), "tool.type"),
        ([READ], definition({"name": "Bare"}), "input_schema"),
        ([READ], definition({"type": "mcp_toolset", "mcp_server_name": "calendar"}), "not supported"),
        ([READ], definition({**REPORT, "name": "with space"}), "without spaces"),
        ([READ], definition("Read"), "must be an object"),
    ]
    for tools, system, excerpt in cases:
        for route in (message, count_request):
            for choice in (None, {"type": "none"}):
                text = error_400(route(tools=tools, tool_choice=choice, messages=with_system(system)))
                assert excerpt in text and "messages.1.content" in text


# Over HTTP


def test_over_http() -> None:
    """Stream, counting and error arrive whole through the server."""
    with running_server(StubEngine(), FakeRegistry()) as server:
        headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "x", "x-api-key": "any"}
        status, _, raw = http_request(server, "POST", MESSAGES_ROUTE + "?beta=true", {**BODY, "stream": True}, headers)
        received = events({"sse": [block + "\n\n" for block in raw.decode().split("\n\n") if block]})
        assert status == 200 and received[0][0] == "message_start" and received[-1][0] == "message_stop"
        status, _, raw = http_request(server, "POST", COUNT_ROUTE, BODY)
        assert (status, json.loads(raw)) == (200, {"input_tokens": 4})
        status, _, raw = http_request(server, "POST", MESSAGES_ROUTE, {**BODY, "max_tokens": 0})
        assert (status, json.loads(raw)["error"]["type"]) == (400, "invalid_request_error")


def test_official_sdk() -> None:
    """The official client reads the answer, the stream and the count."""
    sdk = pytest.importorskip("anthropic")
    with running_server(StubEngine(), FakeRegistry()) as server:
        client = sdk.Anthropic(base_url=f"http://127.0.0.1:{server.server_address[1]}", api_key="any")
        response = client.messages.create(**BODY)
        assert (response.content[0].text, response.usage.cache_read_input_tokens) == ("Hello, world", 40)
        with client.messages.stream(**BODY) as stream:
            assert "".join(stream.text_stream) == "Hello, world"
        assert client.messages.count_tokens(model=BODY["model"], messages=BODY["messages"]).input_tokens == 2
