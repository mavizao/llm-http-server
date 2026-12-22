"""Keep an SSE connection alive while the generation has nothing to send.

Responsibilities:
- Insert the standard SSE comment (a line starting with `:`) after every INTERVALO_MANTER_VIVO_S of silence. Waiting in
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

INTERVALO_MANTER_VIVO_S = 15.0
"""Longest silence before a comment: below the usual idle timeouts (30 to 60 s in proxies and load balancers)."""

COMENTARIO_MANTER_VIVO = ": keep-alive\n\n"


class _FimDoFluxo:
    """End of the route stream, in the queue between the threads. Carries the exception of the stream, if any."""

    def __init__(self, erro: BaseException | None) -> None:
        """Store the exception.

        @param erro Exception raised by the route stream, or None.
        """
        self.erro = erro


class FluxoGeracao:
    """SSE stream of a generation that already has its place in the queue.

    @llmdoc The server closes it in every case. That gives the place back even when the client left before the first
            block.
    """

    def __init__(self, blocos: Iterator[str], eventos: Iterator[dict], intervalo_s: float | None = None) -> None:
        """Bind the stream to its generation.

        @param blocos SSE blocks built from `eventos`, not started yet.
        @param eventos Generation: `core.queue.GeracaoAdmitida`, or the generator of an engine without a queue.
        @param intervalo_s As in `intercalar_manter_vivo`.
        """
        self._eventos = eventos
        self._blocos = intercalar_manter_vivo(blocos, intervalo_s, getattr(eventos, "cancelar", None))

    def __iter__(self) -> "FluxoGeracao":
        """Return the object itself."""
        return self

    def __next__(self) -> str:
        """Return the next block."""
        return next(self._blocos)

    def close(self) -> None:
        """Stop the stream and give the place back."""
        try:
            self._blocos.close()
        finally:
            self._eventos.close()


def intercalar_manter_vivo(blocos: Iterator[str], intervalo_s: float | None = None,
                           ao_parar: Callable[[], None] | None = None) -> Iterator[str]:
    """Pass the SSE blocks of a route through, adding a comment on every silence.

    @param blocos SSE block generator of the route, not started yet.
    @param intervalo_s Seconds of silence before each comment; None reads INTERVALO_MANTER_VIVO_S.
    @param ao_parar Called when this generator is closed early, before waiting for the route stream, to take a
           generation that still waits for a slot out of the queue.
    @return The blocks of the route, in order, with the comments between them.
    @throws ValueError Non positive interval, on the first `next()`. The exception of the route stream is raised as is.
    @llmdoc A thread iterates the route stream and puts each block in a queue; this function waits on the queue with a
            deadline. The thread starts on the first `next()`, so a stream closed before it starts never calls the
            engine. The route stream is always iterated and closed in the same thread. An exception raised after the
            server closed this generator has nobody to go to and is written to stderr.
    """
    intervalo = INTERVALO_MANTER_VIVO_S if intervalo_s is None else intervalo_s
    if intervalo <= 0:
        raise ValueError("intervalo_s must be positive: %r" % (intervalo,))
    entregas: queue.Queue = queue.Queue()
    parar = threading.Event()

    def bombear() -> None:
        """Iterate the route stream and deliver each block, and always the end, to the queue."""
        erro = None
        try:
            for bloco in blocos:
                if parar.is_set():
                    break
                entregas.put(bloco)
        except BaseException as excecao:  # raised again by the consumer
            erro = excecao
        finally:
            try:
                fechar = getattr(blocos, "close", None)
                if fechar is not None:
                    fechar()
            except BaseException as excecao:  # raised again by the consumer
                if erro is None:
                    erro = excecao
                else:
                    _registrar_excecao_perdida(excecao, "while closing the route stream after another failure")
            entregas.put(_FimDoFluxo(erro))

    fio = threading.Thread(target=bombear, name="sse-keep-alive", daemon=True)
    fio.start()
    fim_lido = False
    try:
        while True:
            try:
                item = entregas.get(timeout=intervalo)
            except queue.Empty:
                yield COMENTARIO_MANTER_VIVO
                continue
            if isinstance(item, _FimDoFluxo):
                fim_lido = True
                if item.erro is not None:
                    raise item.erro
                return
            yield item
    finally:
        parar.set()
        if not fim_lido and ao_parar is not None:
            ao_parar()
        fio.join()
        if not fim_lido:
            while not entregas.empty():
                item = entregas.get_nowait()
                if isinstance(item, _FimDoFluxo) and item.erro is not None:
                    _registrar_excecao_perdida(item.erro,
                                               "while stopping the route stream after the client disconnected")


def _registrar_excecao_perdida(erro: BaseException, quando: str) -> None:
    """Write to stderr an exception of the route stream that nobody is left to handle.

    @param erro Exception raised while iterating or closing the route stream.
    @param quando When it happened, in English.
    """
    print("keepalive: exception %s:" % quando, file=sys.stderr)
    traceback.print_exception(type(erro), erro, erro.__traceback__, file=sys.stderr)
