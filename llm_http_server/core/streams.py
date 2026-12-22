"""Follow streams: long SSE responses that only read published state.

Responsibilities:
- Register the open follow streams (`GET /api/metrics`), which never end on their own.
- Tell them the server is stopping, so each one sends its last event and leaves before the socket closes.

@package llm_http_server.core.streams
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

FOLLOW_END_BLOCK = 'event: end\ndata: {"reason": "server shutting down"}\n\n'
"""Last block of a follow stream. The dashboard treats the end of the stream as a drop and reconnects."""


class FollowStreams:
    """Open follow streams of one server and the stop signal for them."""

    def __init__(self) -> None:
        """Create an empty register with the signal off."""
        self._condition = threading.Condition()
        self._open = 0
        self.end_signal = threading.Event()

    @contextmanager
    def subscribe(self) -> Iterator[threading.Event]:
        """Register the current stream while the `with` block lasts.

        @return Context manager that gives the stop event, for the stream to wait on instead of sleeping.
        """
        with self._condition:
            self._open += 1
        try:
            yield self.end_signal
        finally:
            with self._condition:
                self._open -= 1
                self._condition.notify_all()

    def open_count(self) -> int:
        """Return the number of open follow streams."""
        with self._condition:
            return self._open

    def request_stop(self, timeout_s: float) -> int:
        """Send the stop signal and wait for the streams to leave.

        @param timeout_s Longest wait, in seconds.
        @return Streams still open at the deadline (clients that stopped reading).
        """
        self.end_signal.set()
        with self._condition:
            self._condition.wait_for(lambda: self._open == 0, timeout=timeout_s)
            return self._open
