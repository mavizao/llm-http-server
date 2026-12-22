"""Tests of the simulated engine (`llm_http_server.mock`) against the engine contract.

@package tests.test_mock
"""

from __future__ import annotations

import threading
import time

import pytest

from llm_http_server.contract import (METRICS_KEYS, MAX_OUTPUT, Capabilities, Media, MediaBudget, InvalidRequest,
                                      output_budget)
from llm_http_server.mock import SimulatedEngine


def request(content="Explain how to organize a task list.", **extra) -> dict:
    """Build a minimal request."""
    return {"id": "req_01", "system": "You are a helpful assistant.",
            "messages": [{"role": "user", "content": content}], "max_tokens": 1024, "temperature": 0.0, **extra}


def text_of(events: list[dict], kind: str = "text") -> str:
    """Join the deltas of one type."""
    return "".join(e["delta"] for e in events if e["type"] == kind)


def engine(**options) -> SimulatedEngine:
    """Build an instantaneous engine; `max_context` and the other capabilities may come among the options."""
    fields = {name: options.pop(name) for name in ("slots", "max_context", "media", "default_thinking", "max_media_tokens")
              if name in options}
    capabilities = Capabilities(**{"slots": 1, "max_context": 131072, **fields})
    return SimulatedEngine(**{"capabilities": capabilities, "time_scale": 0.0, "seed": 7, **options})


def test_events_in_the_order_of_the_contract() -> None:
    """`start`, reading progress, `generating`, text and `end` with every metric."""
    simulated = engine()
    events = list(simulated.generate(request()))
    assert events[0] == {"type": "start", "id": "req_01", "prompt_tokens": simulated.count_tokens(request()),
                         "reused_tokens": 0}
    generating_at = events.index({"type": "phase", "phase": "generating"})
    progresses = [e["progress"] for e in events[1:generating_at]]
    assert progresses == sorted(progresses) and progresses[-1] == 1.0
    assert {e["type"] for e in events[generating_at + 1:-1]} == {"text"}
    assert events[-1]["reason"] == "end_turn"
    assert set(events[-1]["metrics"]) == set(METRICS_KEYS)


def test_deterministic_text() -> None:
    """The seed and the prompt define the text."""
    a, b, c = (text_of(list(engine(seed=s).generate(request()))) for s in (1, 1, 2))
    assert a == b != c


def test_max_tokens_and_stop() -> None:
    """`max_tokens` cuts the answer; a stop sequence ends it and does not show up."""
    events = list(engine().generate(request(max_tokens=5)))
    assert (events[-1]["reason"], events[-1]["output_tokens"]) == ("max_tokens", 5)
    full = text_of(list(engine().generate(request())))
    target = " ".join(full.split(" ")[6:8])
    events = list(engine().generate(request(stop=["zzz", target])))
    assert events[-1]["reason"] == "stop_sequence"
    assert text_of(events) == full[:full.find(target)]


def test_prefix_cache() -> None:
    """The next turn reuses the previous prompt and answer, until the cache is cleared."""
    simulated = engine()
    first = list(simulated.generate(request()))
    second = request()
    second["messages"] += [{"role": "assistant", "content": text_of(first)},
                           {"role": "user", "content": "And then?"}]
    started = next(simulated.generate(second))
    assert first[0]["prompt_tokens"] < started["reused_tokens"] < started["prompt_tokens"]
    simulated.clear_cache()
    assert next(simulated.generate(second))["reused_tokens"] == 0


def test_metrics_agree_with_the_configuration() -> None:
    """Rates, TTFT and duration agree with each other."""
    events = list(engine(prefill_rate=1000.0, decode_rate=50.0).generate(request("x" * 8000)))
    metrics = events[-1]["metrics"]
    prefill_ms = events[0]["prompt_tokens"]
    assert metrics["prefill_tok_s"] == pytest.approx(1000.0)
    assert metrics["decode_tok_s"] == pytest.approx(50.0, rel=0.15)
    decode_ms = metrics["time_per_token_ms"] * events[-1]["output_tokens"]
    assert metrics["duration_ms"] == pytest.approx(prefill_ms + decode_ms, abs=1.0)
    assert prefill_ms < metrics["ttft_ms"] < prefill_ms + 40.0


@pytest.mark.parametrize("phase, previous", [("start", None), ("reading", "phase"), ("generating", "text")])
def test_injected_error(phase, previous) -> None:
    """The error is the last event and the engine stays in `error` until the next request."""
    simulated = engine()
    simulated.fail_next(phase, "failed")
    events = list(simulated.generate(request("y" * 4000)))
    assert events[-1] == {"type": "error", "message": "failed"}
    assert previous is None or events[-2]["type"] == previous
    assert simulated.state()["state"] == "error"
    assert list(simulated.generate(request()))[-1]["type"] == "end"
    assert simulated.state()["state"] == "idle"
    assert list(engine(error_phase=phase).generate(request()))[-1]["type"] == "error"


ORPHAN = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "r", "tool_call_id": "x"}]


@pytest.mark.parametrize("bad", [
    {"id": "a", "messages": []},
    request(max_tokens=0),
    request(stop=[""]),
    {"id": "a", "messages": [{"role": "robot", "content": "hi"}]},
    request(tools=[{"type": "web"}]),
    request(messages=ORPHAN),
    request(tool_choice={"type": "required"}),
])
def test_malformed_request(bad) -> None:
    """The check raises ValueError and the generation yields a single `error`."""
    simulated = engine()
    with pytest.raises(ValueError):
        simulated.check_request(bad)
    assert [e["type"] for e in simulated.generate(bad)] == ["error"]


def test_context_refusal() -> None:
    """The exact fit passes; one token above is a refusal that leaves the engine idle, before and during `generate`."""
    simulated = engine(max_context=600)
    exact = 600 - simulated.count_tokens(request())
    simulated.check_request(request(max_tokens=exact))
    assert list(simulated.generate(request(max_tokens=exact)))[-1]["type"] == "end"
    with pytest.raises(InvalidRequest) as refusal:
        simulated.check_request(request(max_tokens=exact + 1))
    assert (refusal.value.refusal, refusal.value.tokens_needed) == ("context_exceeded", 601)
    assert list(simulated.generate(request(max_tokens=exact + 1))) == [refusal.value.event()]
    assert simulated.state()["state"] == "idle"
    tools = [{"type": "function", "function": {"name": "read", "description": "Reads a file from disk"}}]
    with pytest.raises(InvalidRequest):
        simulated.check_request(request(max_tokens=exact, tools=tools))


def test_output_budget() -> None:
    """Without a limit the default is cut to the free context; a limit above the maximum is reduced, never refused."""
    def budget(prompt, maximum, context):
        """Resolve the limit for a context size."""
        return output_budget(prompt, maximum, Capabilities(slots=1, max_context=context))

    assert [budget(768, None, c) for c in (262144, 32768)] == [16384, 16384]
    assert budget(20000, None, 32768) == 12768
    assert budget(1000, MAX_OUTPUT + 1, 262144) == MAX_OUTPUT
    with pytest.raises(InvalidRequest):
        budget(769, 32001, 32768)
    without_limit = request()
    del without_limit["max_tokens"]
    tokens = engine().count_tokens(without_limit)
    for context, expected in ((600, ("end_turn", 2)), (tokens + 1, ("max_tokens", 1))):
        end = list(engine(fixed_answer="abcdef", max_context=context).generate(without_limit))[-1]
        assert (end["reason"], end["output_tokens"]) == expected


def test_thinking_follows_the_request() -> None:
    """The options of the request win over the default of the engine."""
    response = "Let me think.\n</think>\n\nDone."
    thinks, direct = engine(fixed_answer=response, default_thinking=True), engine(fixed_answer=response)
    events = list(thinks.generate(request()))
    assert (text_of(events, "thinking"), text_of(events)) == ("Let me think.", "Done.")
    assert text_of(list(thinks.generate(request(template_variables={"enable_thinking": False})))) == response
    assert text_of(list(direct.generate(request()))) == response
    assert text_of(list(direct.generate(request(template_variables={"reasoning_effort": "low"})))) == "Done."


def test_state_and_cancellation() -> None:
    """The state follows the phase, a busy engine refuses, and closing the generator frees the slot."""
    simulated = engine()
    assert simulated.state() == {
        "state": "idle", "context_used": 0, "max_context": 131072, "current_request": None,
        "model": "simulated-model", "model_name": "simulated-model",
        "active_model": {"id": "simulated-model", "name": "simulated-model"}}
    generator = simulated.generate(request())
    next(generator), next(generator)
    state = simulated.state()
    assert state["state"] == "reading" and state["current_request"]["id"] == "req_01"
    assert "output_tokens" not in state["current_request"]
    next(e for e in generator if e["type"] == "text")
    assert simulated.state()["state"] == "generating"
    assert simulated.state()["current_request"]["output_tokens"] == 1
    assert [e["type"] for e in simulated.generate(request())] == ["error"]
    generator.close()
    assert simulated.state()["state"] == "idle" and simulated.state()["current_request"] is None


def test_several_generations_at_once() -> None:
    """Each slot runs its own request, `sequences` lists them, and the slot with the best prefix is chosen."""
    simulated = engine(slots=2)
    assert simulated.state()["sequences"] == []
    a, b = simulated.generate(request("first", id="a")), simulated.generate(request("second", id="b"))
    next(a), next(b)
    next(e for e in b if e["type"] == "text")
    state = simulated.state()
    assert [(s["id"], s["slot"], s["state"]) for s in state["sequences"]] == [("a", 0, "reading"), ("b", 1, "generating")]
    assert state["state"] == "generating" and state["current_request"]["id"] == "a"
    assert next(simulated.generate(request()))["type"] == "error"
    assert list(a)[-1]["type"] == list(b)[-1]["type"] == "end"
    assert simulated.state()["sequences"] == []
    repeated = simulated.generate(request("second", id="c"))
    next(repeated)
    assert simulated.state()["sequences"][0]["slot"] == 1
    repeated.close()


def test_wall_clock_and_state_from_another_thread() -> None:
    """With scale 1 the generation takes the time of the metrics, and `state()` may be read meanwhile."""
    simulated = engine(time_scale=1.0, prefill_rate=20000.0, decode_rate=2000.0, answer_tokens=(50, 50))
    seen, end = set(), threading.Event()

    def observe() -> None:
        """Collect the states until the generation ends."""
        while not end.is_set():
            seen.add(simulated.state()["state"])
            time.sleep(0.001)

    thread = threading.Thread(target=observe)
    thread.start()
    started = time.monotonic()
    events = list(simulated.generate(request("w" * 20000)))
    elapsed_ms = (time.monotonic() - started) * 1000.0
    end.set()
    thread.join()
    assert elapsed_ms >= events[-1]["metrics"]["duration_ms"] * 0.9
    assert {"reading", "generating"} <= seen


def test_fixed_answer_with_a_call() -> None:
    """With tools the fixed answer gives text and a call; without them it is all text; a forced choice adds the prefix."""
    response = "Reading.\n<tool_call>\n<function=read>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    tools = [{"type": "function", "function": {"name": "read", "parameters": {
        "type": "object", "properties": {"n": {"type": "integer"}}}}}]
    simulated = engine(fixed_answer=response)
    events = list(simulated.generate(request(tools=tools)))
    assert text_of(events) == "Reading."
    assert [(e["name"], e["arguments"]) for e in events if e["type"] == "tool_call"] == [("read", {"n": 2})]
    assert (events[-1]["reason"], events[-1]["output_tokens"]) == ("tool_call", -(-len(response) // 3))
    assert text_of(list(simulated.generate(request()))) == response
    with_media = simulated.count_tokens(request(tools=tools))
    forced_prefix = simulated.count_tokens(request(tools=tools, tool_choice={"type": "required"}))
    assert simulated.count_tokens(request()) < with_media < forced_prefix
    with pytest.raises(ValueError):
        engine(fixed_answer="")


def test_late_system_message() -> None:
    """A `system` message in the middle keeps its place in the prompt."""
    messages = [{"role": "user", "content": "Look at the file."}, {"role": "assistant", "content": "Sure."},
                {"role": "system", "content": "New tool available."}, {"role": "user", "content": "Go on."}]
    simulated = engine(fixed_answer="Sure.")
    list(simulated.generate(request(messages=messages[:1])))
    assert next(simulated.generate(request(messages=messages)))["reused_tokens"] > 0


def test_media_counts_a_fixed_number_of_tokens() -> None:
    """Each item adds `media_tokens` to the count, inside the budget; two items share the prefix only when equal."""
    simulated = engine(media=frozenset({"image"}), media_tokens=100, max_media_tokens=250)
    budget = MediaBudget(simulated.capabilities)
    image, other_one = (simulated.prepare_media(Media("image", "image/png", data), budget) for data in (b"a", b"b"))

    def with_media(*media) -> dict:
        """Build a request with media before the text."""
        return request([{"type": "media", "media": m} for m in media] + [{"type": "text", "text": "What is it?"}])

    base = simulated.count_tokens(request("What is it?"))
    assert [simulated.count_tokens(with_media(*m)) - base for m in ([image], [image, other_one])] == [100, 200]
    list(simulated.generate(with_media(image)))
    equal = next(simulated.generate(with_media(image)))["reused_tokens"]
    assert equal > 100 > next(simulated.generate(with_media(other_one)))["reused_tokens"]
    with pytest.raises(InvalidRequest) as refusal:
        simulated.prepare_media(Media("image", "image/png", b"c"), budget)
    assert refusal.value.refusal == "media_exceeded"
    with pytest.raises(InvalidRequest):
        simulated.prepare_media(Media("video", "video/mp4", b"c"), budget)
    events = list(engine().generate(with_media(image)))
    assert (events[0]["invalid_request"], events[0]["refusal"]) == (True, "vision_missing")
