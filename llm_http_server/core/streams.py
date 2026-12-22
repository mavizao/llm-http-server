"""Follow streams: long SSE responses that only read published state.

Responsibilities:
- Register the open follow streams (`GET /api/metricas`), which never end on their own.
- Tell them the server is stopping, so each one sends its last event and leaves before the socket closes.

@package llm_http_server.core.streams
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

BLOCO_FIM_ACOMPANHAMENTO = 'event: fim\ndata: {"reason": "server shutting down"}\n\n'
"""Last block of a follow stream. The dashboard treats the end of the stream as a drop and reconnects."""


class FluxosAcompanhamento:
    """Open follow streams of one server and the stop signal for them."""

    def __init__(self) -> None:
        """Create an empty register with the signal off."""
        self._condicao = threading.Condition()
        self._abertos = 0
        self.sinal_fim = threading.Event()

    @contextmanager
    def inscrever(self) -> Iterator[threading.Event]:
        """Register the current stream while the `with` block lasts.

        @return Context manager that gives the stop event, for the stream to wait on instead of sleeping.
        """
        with self._condicao:
            self._abertos += 1
        try:
            yield self.sinal_fim
        finally:
            with self._condicao:
                self._abertos -= 1
                self._condicao.notify_all()

    def abertos(self) -> int:
        """Return the number of open follow streams."""
        with self._condicao:
            return self._abertos

    def encerrar(self, prazo_s: float) -> int:
        """Send the stop signal and wait for the streams to leave.

        @param prazo_s Longest wait, in seconds.
        @return Streams still open at the deadline (clients that stopped reading).
        """
        self.sinal_fim.set()
        with self._condicao:
            self._condicao.wait_for(lambda: self._abertos == 0, timeout=prazo_s)
            return self._abertos
