"""Tests of the SSE keep-alive comments, alone and through the server.

@package tests.test_keepalive
"""

from __future__ import annotations

import threading
import time

import pytest

from llm_http_server.core import keepalive
from llm_http_server.core.keepalive import COMENTARIO_MANTER_VIVO, intercalar_manter_vivo
from llm_http_server.mock import MotorSimulado
from support import RegistroFalso, requisitar, servidor_no_ar

INTERVALO_S = 0.05
SILENCIO_S = 0.4


class MotorLento(MotorSimulado):
    """Simulated engine that stays silent after `inicio`, as in a long prefill."""

    def gerar(self, pedido: dict):
        """Yield `inicio`, wait and go on with the simulated generation."""
        eventos = super().gerar(pedido)
        yield next(eventos)
        time.sleep(SILENCIO_S)
        yield from eventos


def test_comment_only_in_silence():
    """Blocks keep their order and only a silence gets comments."""

    def fluxo():
        """One block, a silence, two blocks."""
        yield "data: 1\n\n"
        time.sleep(SILENCIO_S)
        yield "data: 2\n\n"
        yield "data: [DONE]\n\n"

    saida = list(intercalar_manter_vivo(fluxo(), INTERVALO_S))
    assert [b for b in saida if b != COMENTARIO_MANTER_VIVO] == ["data: 1\n\n", "data: 2\n\n", "data: [DONE]\n\n"]
    assert COMENTARIO_MANTER_VIVO in saida
    assert saida[0] == "data: 1\n\n" and saida[-2:] == ["data: 2\n\n", "data: [DONE]\n\n"]


def test_early_close_happens_in_the_iterating_thread():
    """Closing in the middle closes the route stream in the thread that iterates it, before returning."""
    fechado_em = []

    def fluxo():
        """Stream that records the thread that closed it."""
        try:
            yield "data: 1\n\n"
            time.sleep(SILENCIO_S)
            yield "data: 2\n\n"
            yield "data: 3\n\n"
        finally:
            fechado_em.append(threading.current_thread().name)

    gerador = intercalar_manter_vivo(fluxo(), INTERVALO_S)
    assert (next(gerador), next(gerador)) == ("data: 1\n\n", COMENTARIO_MANTER_VIVO)
    gerador.close()
    assert fechado_em == ["sse-keep-alive"]


def test_exception_while_closing_goes_to_stderr(capsys):
    """A failure while closing after the client left is written with its traceback."""

    def fluxo():
        """Stream that fails while closing."""
        try:
            yield "data: 1\n\n"
            time.sleep(SILENCIO_S)
            yield "data: 2\n\n"
        finally:
            raise RuntimeError("failure while closing")

    gerador = intercalar_manter_vivo(fluxo(), INTERVALO_S)
    assert (next(gerador), next(gerador)) == ("data: 1\n\n", COMENTARIO_MANTER_VIVO)
    gerador.close()
    texto = capsys.readouterr().err
    assert "keepalive: exception while stopping the route stream after the client disconnected" in texto
    assert "Traceback" in texto and "RuntimeError: failure while closing" in texto


def test_exception_of_the_stream_is_raised_again():
    """The exception of the route stream arrives after its blocks."""

    def fluxo():
        """One block and a failure."""
        yield "data: 1\n\n"
        raise RuntimeError("broke")

    gerador = intercalar_manter_vivo(fluxo(), INTERVALO_S)
    assert next(gerador) == "data: 1\n\n"
    with pytest.raises(RuntimeError, match="broke"):
        next(gerador)


def test_closed_before_starting_creates_no_thread():
    """A stream closed before the first `next()` never runs the route."""
    iterado = []

    def fluxo():
        """Stream that records that it ran."""
        iterado.append(True)
        yield "data: 1\n\n"

    antes = threading.active_count()
    intercalar_manter_vivo(fluxo(), INTERVALO_S).close()
    assert (iterado, threading.active_count()) == ([], antes)


def test_non_positive_interval_is_refused():
    """Zero is refused instead of looping without waiting."""
    with pytest.raises(ValueError):
        next(intercalar_manter_vivo(iter(["data: 1\n\n"]), 0))


@pytest.mark.parametrize("caminho, corpo, fim", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}, "data: [DONE]\n\n"),
    ("/v1/completions", {"prompt": "Hi"}, "data: [DONE]\n\n"),
    ("/v1/messages", {"messages": [{"role": "user", "content": "Hi"}]}, 'data: {"type": "message_stop"}\n\n')])
def test_streams_of_both_apis(monkeypatch, caminho, corpo, fim):
    """Every generation stream sends the comment while the engine is silent and still ends normally."""
    monkeypatch.setattr(keepalive, "INTERVALO_MANTER_VIVO_S", INTERVALO_S)
    with servidor_no_ar(MotorLento(escala_tempo=0.0), RegistroFalso()) as servidor:
        status, cabecalhos, dados = requisitar(servidor, "POST", caminho,
                                               corpo={"model": "m", "stream": True, "max_tokens": 8, **corpo})
    texto = dados.decode()
    assert status == 200 and cabecalhos["content-type"].startswith("text/event-stream")
    assert COMENTARIO_MANTER_VIVO in texto and texto.endswith(fim)
