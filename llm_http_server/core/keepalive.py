"""Keep an SSE connection alive while the generation has nothing to send.

Responsibilities:
- Insert the standard SSE comment (a line starting with `:`) after every KEEP_ALIVE_INTERVAL_S of silence. Waiting in
  the queue, opening the engine session and a long prefill can keep a stream silent for many minutes, and proxies and
  SDKs with a read timeout would drop it. SSE parsers discard comments, so the content of the stream does not change.
- Preserve the closing of the stream: when the client disconnects, the route stream is closed in the thread that was
  iterating it, and closing only returns after that.

@package llm_http_server.core.keepalive
"""

from __future__ import annotations

import queue
import sys
import threading
import traceback
from typing import Callable, Iterator

KEEP_ALIVE_INTERVAL_S = 15.0
"""Longest silence before a comment: below the usual idle timeouts (30 to 60 s in proxies and load balancers)."""

KEEP_ALIVE_COMMENT = ": keep-alive\n\n"


class _EndOfStream:
    """End of the route stream, in the queue between the threads. Carries the exception of the stream, if any."""

    def __init__(self, error: BaseException | None) -> None:
        """Store the exception.

        @param error Exception raised by the route stream, or None.
        """
        self.error = error


class GenerationStream:
    """SSE stream of a generation that already has its place in the queue.

    @llmdoc The server closes it in every case. That gives the place back even when the client left before the first
            block.
    """

    def __init__(self, blocks: Iterator[str], events: Iterator[dict], interval_s: float | None = None) -> None:
        """Bind the stream to its generation.

        @param blocks SSE blocks built from `events`, not started yet.
        @param events Generation: `core.queue.AdmittedGeneration`, or the generator of an engine without a queue.
        @param interval_s As in `interleave_keep_alive`.
        """
        self._events = events
        self._blocks = interleave_keep_alive(blocks, interval_s, getattr(events, "cancel", None))

    def __iter__(self) -> "GenerationStream":
        """Return the object itself."""
        return self

    def __next__(self) -> str:
        """Return the next block."""
        return next(self._blocks)

    def close(self) -> None:
        """Stop the stream and give the place back."""
        try:
            self._blocks.close()
        finally:
            self._events.close()


def interleave_keep_alive(blocks: Iterator[str], interval_s: float | None = None,
                          on_stop: Callable[[], None] | None = None) -> Iterator[str]:
    """Pass the SSE blocks of a route through, adding a comment on every silence.

    @param blocks SSE block generator of the route, not started yet.
    @param interval_s Seconds of silence before each comment; None reads KEEP_ALIVE_INTERVAL_S.
    @param on_stop Called when this generator is closed early, before waiting for the route stream, to take a
           generation that still waits for a slot out of the queue.
    @return The blocks of the route, in order, with the comments between them.
    @throws ValueError Non positive interval, on the first `next()`. The exception of the route stream is raised as is.
    @llmdoc A thread iterates the route stream and puts each block in a queue; this function waits on the queue with a
            deadline. The thread starts on the first `next()`, so a stream closed before it starts never calls the
            engine. The route stream is always iterated and closed in the same thread. An exception raised after the
            server closed this generator has nobody to go to and is written to stderr.
    """
    interval = KEEP_ALIVE_INTERVAL_S if interval_s is None else interval_s
    if interval <= 0:
        raise ValueError("interval_s must be positive: %r" % (interval,))
    deliveries: queue.Queue = queue.Queue()
    stop = threading.Event()

    def pump() -> None:
        """Iterate the route stream and deliver each block, and always the end, to the queue."""
        error = None
        try:
            for block in blocks:
                if stop.is_set():
                    break
                deliveries.put(block)
        except BaseException as exception:  # raised again by the consumer
            error = exception
        finally:
            try:
                close = getattr(blocks, "close", None)
                if close is not None:
                    close()
            except BaseException as exception:  # raised again by the consumer
                if error is None:
                    error = exception
                else:
                    _log_lost_exception(exception, "while closing the route stream after another failure")
            deliveries.put(_EndOfStream(error))

    thread = threading.Thread(target=pump, name="sse-keep-alive", daemon=True)
    thread.start()
    end_read = False
    try:
        while True:
            try:
                item = deliveries.get(timeout=interval)
            except queue.Empty:
                yield KEEP_ALIVE_COMMENT
                continue
            if isinstance(item, _EndOfStream):
                end_read = True
                if item.error is not None:
                    raise item.error
                return
            yield item
    finally:
        stop.set()
        if not end_read and on_stop is not None:
            on_stop()
        thread.join()
        if not end_read:
            while not deliveries.empty():
                item = deliveries.get_nowait()
                if isinstance(item, _EndOfStream) and item.error is not None:
                    _log_lost_exception(item.error,
                                        "while stopping the route stream after the client disconnected")


def _log_lost_exception(error: BaseException, when: str) -> None:
    """Write to stderr an exception of the route stream that nobody is left to handle.

    @param error Exception raised while iterating or closing the route stream.
    @param when When it happened, in English.
    """
    print("keepalive: exception %s:" % when, file=sys.stderr)
    traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
