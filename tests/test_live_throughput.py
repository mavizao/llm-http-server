"""Tests of the per-second throughput sampler (`llm_http_server.metrics.live_throughput`).

Responsibilities:
- Check, with hand-made states and explicit clocks, the rate per second of each counter: prefill in blocks with the
  pending seconds filled by the rate of the block, reused prefix left out, waiting time (`queue`) outside the phase and
  first change without a reference discarded.
- Check the batch state (one series per slot, added total, finished request kept with `end`).
- Check the closing figures of the engine (`record_finish`).
- Check the thread against a source that decodes in real time, and the refusal of invalid parameters.

@package tests.test_live_throughput
@llmdoc In the tests without a thread, each `register` gets the same Unix and monotonic time, one per second.
"""

from __future__ import annotations

import time

import pytest

from llm_http_server.metrics.live_throughput import RECENTLY_FINISHED_WINDOW_S, ThroughputSampler, extract_sequences


def one_slot_state(name: str, consumed: int | None = None, base: int | None = None,
                   output_tokens: int | None = None, request_id: str = "r1") -> dict:
    """Build the state of a single-slot engine with a running request.

    @param name Global state (`reading`, `generating`, `queue`).
    @param consumed Prompt tokens already sent, base included, or None to leave it out.
    @param base Reused prefix, or None to leave it out.
    @param output_tokens Generated tokens, or None to leave it out.
    @param request_id Request id.
    """
    req = {"id": request_id, "tokens": 9000}
    for key, value in (("consumed", consumed), ("base", base), ("output_tokens", output_tokens)):
        if value is not None:
            req[key] = value
    return {"state": name, "current_request": req}


def sequence(slot: int, name: str, consumed: int, base: int, output: int | None, request_id: str) -> dict:
    """Build one sequence of a batch state.

    @param slot Slot.
    @param name State of the sequence.
    @param consumed Prompt tokens already sent, base included.
    @param base Reused prefix.
    @param output Generated tokens.
    @param request_id Request id.
    """
    return {"id": request_id, "slot": slot, "state": name, "consumed": consumed, "base": base,
            "output_tokens": output}


@pytest.fixture
def sampler() -> ThroughputSampler:
    """Sampler without a thread, with both clocks stopped at 100 s; reading the state is an error."""
    def do_not_read() -> dict:
        """Fail: only `register` may feed this sampler."""
        raise AssertionError("read_state must not be called")
    return ThroughputSampler(do_not_read, clock=lambda: 100.0, monotonic=lambda: 100.0)


def test_prefill_blocks_fill_the_pending_seconds(sampler) -> None:
    """A block of 2048 every 2 s gives 1024 tok/s to both seconds; the decode comes out at 45 tok/s."""
    a = sampler
    a.register(one_slot_state("reading", 0, 0), 100.0, 100.0)
    a.register(one_slot_state("reading", 0, 0), 101.0, 101.0)
    a.register(one_slot_state("reading", 2048, 0), 102.0, 102.0)
    a.register(one_slot_state("reading", 2048, 0), 103.0, 103.0)
    a.register(one_slot_state("generating", 4096, 0, 0), 104.0, 104.0)
    a.register(one_slot_state("generating", 4096, 0, 45), 105.0, 105.0)
    a.register(one_slot_state("generating", 4096, 0, 90), 106.0, 106.0)
    request = a.snapshot_view()["requests"][0]
    assert request["series"] == [[101.0, 1024.0, None], [102.0, 1024.0, None], [103.0, 1024.0, None],
                                 [104.0, 1024.0, None], [105.0, None, 45.0], [106.0, None, 45.0]]
    assert (request["prefill_tokens"], request["decode_tokens"], request["active"], request["phase"]) == (
        4096, 90, True, "decode")


def test_reused_prefix_is_not_throughput(sampler) -> None:
    """With base 4096, 2048 tokens computed in 2 s give 1024 tok/s, not 3072."""
    a = sampler
    a.register(one_slot_state("reading", 0, 0), 10.0, 10.0)
    a.register(one_slot_state("reading", 4096, 4096), 11.0, 11.0)
    assert a.snapshot_view()["requests"][0]["decode_tokens"] == 0
    a.register(one_slot_state("reading", 6144, 4096), 12.0, 12.0)
    request = a.snapshot_view()["requests"][0]
    assert request["series"] == [[11.0, 1024.0, None], [12.0, 1024.0, None]]
    assert request["prefill_tokens"] == 2048


def test_waiting_time_is_not_prefill(sampler) -> None:
    """During `queue` the reference slides, then jumps to the first reading in `reading`."""
    a = sampler
    for t in (0.0, 1.0, 2.0, 3.0):
        a.register(one_slot_state("queued", 0, 0), t, t)
    a.register(one_slot_state("reading", 0, 0), 4.0, 4.0)
    a.register(one_slot_state("reading", 2048, 0), 5.0, 5.0)
    assert a.snapshot_view()["requests"][0]["series"] == [[5.0, 2048.0, None]]


@pytest.mark.parametrize("initial_tokens", [4, 0])
def test_decode_start_is_not_divided_by_the_prefill_tail(sampler, initial_tokens) -> None:
    """The first decode reading only sets the reference, with or without tokens already generated."""
    a = sampler
    a.register(one_slot_state("reading", 0, 0), 9.0, 9.0)
    a.register(one_slot_state("reading", 0, 0), 10.0, 10.0)
    a.register(one_slot_state("generating", 9000, 0, initial_tokens), 11.0, 11.0)
    a.register(one_slot_state("generating", 9000, 0, initial_tokens + 40), 12.0, 12.0)
    assert [p[2] for p in a.snapshot_view()["requests"][0]["series"] if p[2] is not None] == [40.0]


def test_first_change_without_reference_is_discarded(sampler) -> None:
    """A request first seen with tokens already generated has a rate only from the second change on."""
    a = sampler
    a.register(one_slot_state("generating", 2048, 0, 30), 0.0, 0.0)
    a.register(one_slot_state("generating", 2048, 0, 70), 1.0, 1.0)
    a.register(one_slot_state("generating", 2048, 0, 110), 2.0, 2.0)
    assert a.snapshot_view()["requests"][0]["series"] == [[2.0, None, 40.0]]


def test_missing_counters_give_no_point(sampler) -> None:
    """An engine that publishes no counter gets no point, and the counters stay None."""
    a = sampler
    for t in (0.0, 1.0, 2.0):
        a.register(one_slot_state("generating"), t, t)
    request = a.snapshot_view()["requests"][0]
    assert (request["series"], request["prefill_tokens"], request["decode_tokens"]) == ([], None, None)


def test_batch_adds_the_slots_and_keeps_the_finished_request(sampler) -> None:
    """The total per second is the sum of the slots; a slot that leaves the state is kept with `end`."""
    a = sampler
    a.register({"sequences": [sequence(0, "generating", 3000, 0, 0, "a"), sequence(1, "reading", 0, 0, 0, "b")]},
               50.0, 50.0)
    a.register({"sequences": [sequence(0, "generating", 3000, 0, 20, "a"), sequence(1, "reading", 2048, 0, 0, "b")]},
               51.0, 51.0)
    a.register({"sequences": [sequence(1, "generating", 4096, 0, 0, "b")]}, 52.0, 52.0)
    snapshot_view = a.snapshot_view()
    assert snapshot_view["total"] == [[50.0, None, None, 0], [51.0, 2048.0, 20.0, 2], [52.0, 2048.0, None, 1]]
    per_slot = {p["slot"]: p for p in snapshot_view["requests"]}
    assert (per_slot[0]["active"], per_slot[0]["end"], per_slot[1]["active"]) == (False, 52.0, True)
    assert per_slot[0]["series"] == [[51.0, None, 20.0]]


def test_batch_sequence_before_the_decode_counts_zero_tokens() -> None:
    """A sequence still reading, without `output_tokens`, has a measured zero; one already decoding has None."""
    state = {"sequences": [sequence(0, "admitting", 0, 0, None, "a"), sequence(1, "generating", 10, 0, None, "b")]}
    assert [(s["phase"], s["decode"]) for s in extract_sequences(state)] == [("prefill", 0), ("decode", None)]


def test_idle_state(sampler) -> None:
    """Idle: nothing to track and a snapshot with empty lists."""
    is_idle = {"state": "idle", "current_request": None}
    assert extract_sequences(is_idle) == []
    sampler.register(is_idle, 0.0, 0.0)
    assert sampler.snapshot_view() == {"interval_s": 1.0, "total": [], "requests": []}


def test_published_times_always_increase(sampler) -> None:
    """A reading that does not advance past the last tick is published 1 ms after it."""
    a = sampler
    for instant, monotonic in ((10.0, 10.0), (10.0, 11.0), (9.0, 12.0)):
        a.register(one_slot_state("reading", 0, 0), instant, monotonic)
    assert [point[0] for point in a.snapshot_view()["total"]] == [10.0, 10.001, 10.002]


def test_conclusion_of_a_request_the_sampling_never_saw(sampler) -> None:
    """A request shorter than the interval appears with the figures measured by the engine."""
    sampler.record_finish("x", slot=2, start_time=99.5, end=100.0, prefill_tokens=512, decode_tokens=30,
                          prefill_tok_s=9000.0, decode_tok_s=120.0)
    assert sampler.snapshot_view() == {
        "interval_s": 1.0,
        "total": [[100.0, 9000.0, 120.0, 1]],
        "requests": [{"id": "x", "slot": 2, "active": False, "phase": "decode", "start": 99.5, "end": 100.0,
                      "prefill_tokens": 512, "decode_tokens": 30, "series": [[100.0, 9000.0, 120.0]]}]}


def test_conclusion_fills_only_the_phases_without_points(sampler) -> None:
    """The sampled decode stays as measured; the prefill, too fast for the sampling, gets the engine rate."""
    a = sampler
    a.register(one_slot_state("generating", 2048, 0, 0), 97.0, 97.0)
    a.register(one_slot_state("generating", 2048, 0, 40), 98.0, 98.0)
    a.record_finish("r1", end=99.0, prefill_tokens=2048, decode_tokens=55, prefill_tok_s=8000.0,
                    decode_tok_s=44.0)
    request = a.snapshot_view()["requests"][0]
    assert request["series"] == [[97.0, 8000.0, None], [98.0, None, 40.0]]
    assert (request["active"], request["end"], request["decode_tokens"]) == (False, 99.0, 55)


def test_conclusion_without_a_valid_rate_adds_no_point(sampler) -> None:
    """Absent, zero and non finite rates never become a point."""
    sampler.record_finish("x", end=100.0, prefill_tokens=0, decode_tokens=5, prefill_tok_s=9000.0,
                          decode_tok_s=float("nan"))
    sampler.record_finish("y", end=100.0, decode_tok_s=0.0)
    assert [p["series"] for p in sampler.snapshot_view()["requests"]] == [[], []]


def test_conclusion_joins_the_last_tick_while_others_run(sampler) -> None:
    """With another request running, the point goes into the last tick, and the total adds both."""
    a = sampler
    a.register({"sequences": [sequence(0, "generating", 10, 0, 0, "a")]}, 98.0, 98.0)
    a.register({"sequences": [sequence(0, "generating", 10, 0, 50, "a")]}, 99.0, 99.0)
    a.record_finish("b", slot=1, start_time=99.2, end=99.6, decode_tokens=20, decode_tok_s=70.0)
    assert a.snapshot_view()["total"] == [[98.0, None, None, 0], [99.0, None, 120.0, 2]]


def test_late_reading_does_not_bring_a_finished_request_back(sampler) -> None:
    """A finished request still in the state is ignored for a few seconds, then accepted as a new one."""
    a = sampler
    a.record_finish("r1", slot=0, end=100.0, decode_tokens=5, decode_tok_s=50.0)
    a.register(one_slot_state("generating", 10, 0, 5), 101.0, 101.0)
    assert [p["active"] for p in a.snapshot_view()["requests"]] == [False]
    after = 100.0 + RECENTLY_FINISHED_WINDOW_S
    a.register(one_slot_state("generating", 10, 0, 5), after, after)
    assert [p["active"] for p in a.snapshot_view()["requests"]] == [False, True]


def test_keeps_the_last_12_finished_requests(sampler) -> None:
    """The snapshot holds the 12 most recently finished requests."""
    for i in range(15):
        sampler.record_finish(f"r{i}", end=100.0 + i, decode_tokens=5, decode_tok_s=50.0)
    assert [p["id"] for p in sampler.snapshot_view()["requests"]] == [f"r{i}" for i in range(3, 15)]


@pytest.mark.parametrize("arguments", [{"interval_s": 0}, {"tick_window": 0}, {"points_per_request": 0},
                                       {"finished": -1}])
def test_invalid_parameters(arguments) -> None:
    """Interval, window or limits that are not positive raise ValueError."""
    with pytest.raises(ValueError):
        ThroughputSampler(dict, **arguments)


def test_thread_measures_a_running_decode() -> None:
    """The thread, reading every 0.25 s, measures a decode of 40 tok/s that lasts 1.75 s."""
    start_time = time.monotonic()

    def read_state() -> dict:
        """Return the state of an engine that generates 40 tok/s until it reaches 70 tokens."""
        generated = int(40 * (time.monotonic() - start_time))
        if generated >= 70:
            return {"state": "idle", "current_request": None}
        return one_slot_state("generating", 100, 0, generated, "sim1")

    sampler = ThroughputSampler(read_state, interval_s=0.25)
    sampler.start()
    try:
        limit = time.monotonic() + 20
        while time.monotonic() < limit and not any(not p["active"] for p in sampler.snapshot_view()["requests"]):
            time.sleep(0.05)
    finally:
        sampler.stop()
    requests = sampler.snapshot_view()["requests"]
    assert [(p["id"], p["active"]) for p in requests] == [("sim1", False)]
    decode = [point[2] for point in requests[0]["series"] if point[2] is not None]
    assert len(decode) >= 3
    assert all(20.0 <= v <= 80.0 for v in decode), decode
