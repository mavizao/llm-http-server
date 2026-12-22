"""Tests of the SSE keep-alive comments, alone and through the server.

@package tests.test_keepalive
"""

from __future__ import annotations

import threading
import time

import pytest

from llm_http_server.core import keepalive
from llm_http_server.core.keepalive import KEEP_ALIVE_COMMENT, interleave_keep_alive
from llm_http_server.mock import SimulatedEngine
from support import FakeRegistry, http_request, running_server

INTERVAL_S = 0.05
SILENCE_S = 0.4


class SlowEngine(SimulatedEngine):
    """Simulated engine that stays silent after `start`, as in a long prefill."""

    def generate(self, request: dict):
        """Yield `start`, wait and go on with the simulated generation."""
        events = super().generate(request)
        yield next(events)
        time.sleep(SILENCE_S)
        yield from events


def test_comment_only_in_silence():
    """Blocks keep their order and only a silence gets comments."""

    def stream():
        """One block, a silence, two blocks."""
        yield "data: 1\n\n"
        time.sleep(SILENCE_S)
        yield "data: 2\n\n"
        yield "data: [DONE]\n\n"

    output = list(interleave_keep_alive(stream(), INTERVAL_S))
    assert [b for b in output if b != KEEP_ALIVE_COMMENT] == ["data: 1\n\n", "data: 2\n\n", "data: [DONE]\n\n"]
    assert KEEP_ALIVE_COMMENT in output
    assert output[0] == "data: 1\n\n" and output[-2:] == ["data: 2\n\n", "data: [DONE]\n\n"]


def test_early_close_happens_in_the_iterating_thread():
    """Closing in the middle closes the route stream in the thread that iterates it, before returning."""
    closed_at = []

    def stream():
        """Stream that records the thread that closed it."""
        try:
            yield "data: 1\n\n"
            time.sleep(SILENCE_S)
            yield "data: 2\n\n"
            yield "data: 3\n\n"
        finally:
            closed_at.append(threading.current_thread().name)

    generator = interleave_keep_alive(stream(), INTERVAL_S)
    assert (next(generator), next(generator)) == ("data: 1\n\n", KEEP_ALIVE_COMMENT)
    generator.close()
    assert closed_at == ["sse-keep-alive"]


def test_exception_while_closing_goes_to_stderr(capsys):
    """A failure while closing after the client left is written with its traceback."""

    def stream():
        """Stream that fails while closing."""
        try:
            yield "data: 1\n\n"
            time.sleep(SILENCE_S)
            yield "data: 2\n\n"
        finally:
            raise RuntimeError("failure while closing")

    generator = interleave_keep_alive(stream(), INTERVAL_S)
    assert (next(generator), next(generator)) == ("data: 1\n\n", KEEP_ALIVE_COMMENT)
    generator.close()
    text = capsys.readouterr().err
    assert "keepalive: exception while stopping the route stream after the client disconnected" in text
    assert "Traceback" in text and "RuntimeError: failure while closing" in text


def test_exception_of_the_stream_is_raised_again():
    """The exception of the route stream arrives after its blocks."""

    def stream():
        """One block and a failure."""
        yield "data: 1\n\n"
        raise RuntimeError("broke")

    generator = interleave_keep_alive(stream(), INTERVAL_S)
    assert next(generator) == "data: 1\n\n"
    with pytest.raises(RuntimeError, match="broke"):
        next(generator)


def test_closed_before_starting_creates_no_thread():
    """A stream closed before the first `next()` never runs the route."""
    iterated = []

    def stream():
        """Stream that records that it ran."""
        iterated.append(True)
        yield "data: 1\n\n"

    before = threading.active_count()
    interleave_keep_alive(stream(), INTERVAL_S).close()
    assert (iterated, threading.active_count()) == ([], before)


def test_non_positive_interval_is_refused():
    """Zero is refused instead of looping without waiting."""
    with pytest.raises(ValueError):
        next(interleave_keep_alive(iter(["data: 1\n\n"]), 0))


@pytest.mark.parametrize("path, body, end", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}, "data: [DONE]\n\n"),
    ("/v1/completions", {"prompt": "Hi"}, "data: [DONE]\n\n"),
    ("/v1/messages", {"messages": [{"role": "user", "content": "Hi"}]}, 'data: {"type": "message_stop"}\n\n')])
def test_streams_of_both_apis(monkeypatch, path, body, end):
    """Every generation stream sends the comment while the engine is silent and still ends normally."""
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_S", INTERVAL_S)
    with running_server(SlowEngine(time_scale=0.0), FakeRegistry()) as server:
        status, headers, data = http_request(server, "POST", path,
                                             body={"model": "m", "stream": True, "max_tokens": 8, **body})
    text = data.decode()
    assert status == 200 and headers["content-type"].startswith("text/event-stream")
    assert KEEP_ALIVE_COMMENT in text and text.endswith(end)
