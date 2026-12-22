"""Tests of the per-second throughput sampler (`llm_http_server.metrics.live_throughput`).

Responsibilities:
- Check, with hand-made states and explicit clocks, the rate per second of each counter: prefill in blocks with the
  pending seconds filled by the rate of the block, reused prefix left out, waiting time (`fila`) outside the phase and
  first change without a reference discarded.
- Check the batch state (one series per slot, added total, finished request kept with `fim`).
- Check the closing figures of the engine (`registrar_conclusao`).
- Check the thread against a source that decodes in real time, and the refusal of invalid parameters.

@package tests.test_live_throughput
@llmdoc In the tests without a thread, each `registrar` gets the same Unix and monotonic time, one per second.
"""

from __future__ import annotations

import time

import pytest

from llm_http_server.metrics.live_throughput import JANELA_ENCERRADO_RECENTE_S, AmostradorVazao, extrair_sequencias


def estado_uma_vaga(nome: str, consumidos: int | None = None, base: int | None = None,
                    tokens_saida: int | None = None, id_pedido: str = "r1") -> dict:
    """Build the state of a single-slot engine with a running request.

    @param nome Global state (`lendo`, `gerando`, `fila`).
    @param consumidos Prompt tokens already sent, base included, or None to leave it out.
    @param base Reused prefix, or None to leave it out.
    @param tokens_saida Generated tokens, or None to leave it out.
    @param id_pedido Request id.
    """
    req = {"id": id_pedido, "tokens": 9000}
    for chave, valor in (("consumidos", consumidos), ("base", base), ("tokens_saida", tokens_saida)):
        if valor is not None:
            req[chave] = valor
    return {"estado": nome, "requisicao_atual": req}


def sequencia(vaga: int, nome: str, consumidos: int, base: int, saida: int | None, id_pedido: str) -> dict:
    """Build one sequence of a batch state.

    @param vaga Slot.
    @param nome State of the sequence.
    @param consumidos Prompt tokens already sent, base included.
    @param base Reused prefix.
    @param saida Generated tokens.
    @param id_pedido Request id.
    """
    return {"id": id_pedido, "vaga": vaga, "estado": nome, "consumidos": consumidos, "base": base,
            "tokens_saida": saida}


@pytest.fixture
def amostrador() -> AmostradorVazao:
    """Sampler without a thread, with both clocks stopped at 100 s; reading the state is an error."""
    def nao_ler() -> dict:
        """Fail: only `registrar` may feed this sampler."""
        raise AssertionError("ler_estado must not be called")
    return AmostradorVazao(nao_ler, relogio=lambda: 100.0, monotonico=lambda: 100.0)


def test_prefill_blocks_fill_the_pending_seconds(amostrador) -> None:
    """A block of 2048 every 2 s gives 1024 tok/s to both seconds; the decode comes out at 45 tok/s."""
    a = amostrador
    a.registrar(estado_uma_vaga("lendo", 0, 0), 100.0, 100.0)
    a.registrar(estado_uma_vaga("lendo", 0, 0), 101.0, 101.0)
    a.registrar(estado_uma_vaga("lendo", 2048, 0), 102.0, 102.0)
    a.registrar(estado_uma_vaga("lendo", 2048, 0), 103.0, 103.0)
    a.registrar(estado_uma_vaga("gerando", 4096, 0, 0), 104.0, 104.0)
    a.registrar(estado_uma_vaga("gerando", 4096, 0, 45), 105.0, 105.0)
    a.registrar(estado_uma_vaga("gerando", 4096, 0, 90), 106.0, 106.0)
    pedido = a.retrato()["pedidos"][0]
    assert pedido["serie"] == [[101.0, 1024.0, None], [102.0, 1024.0, None], [103.0, 1024.0, None],
                               [104.0, 1024.0, None], [105.0, None, 45.0], [106.0, None, 45.0]]
    assert (pedido["prefill_tokens"], pedido["decode_tokens"], pedido["ativo"], pedido["fase"]) == (
        4096, 90, True, "decode")


def test_reused_prefix_is_not_throughput(amostrador) -> None:
    """With base 4096, 2048 tokens computed in 2 s give 1024 tok/s, not 3072."""
    a = amostrador
    a.registrar(estado_uma_vaga("lendo", 0, 0), 10.0, 10.0)
    a.registrar(estado_uma_vaga("lendo", 4096, 4096), 11.0, 11.0)
    assert a.retrato()["pedidos"][0]["decode_tokens"] == 0
    a.registrar(estado_uma_vaga("lendo", 6144, 4096), 12.0, 12.0)
    pedido = a.retrato()["pedidos"][0]
    assert pedido["serie"] == [[11.0, 1024.0, None], [12.0, 1024.0, None]]
    assert pedido["prefill_tokens"] == 2048


def test_waiting_time_is_not_prefill(amostrador) -> None:
    """During `fila` the reference slides, then jumps to the first reading in `lendo`."""
    a = amostrador
    for t in (0.0, 1.0, 2.0, 3.0):
        a.registrar(estado_uma_vaga("fila", 0, 0), t, t)
    a.registrar(estado_uma_vaga("lendo", 0, 0), 4.0, 4.0)
    a.registrar(estado_uma_vaga("lendo", 2048, 0), 5.0, 5.0)
    assert a.retrato()["pedidos"][0]["serie"] == [[5.0, 2048.0, None]]


@pytest.mark.parametrize("tokens_iniciais", [4, 0])
def test_decode_start_is_not_divided_by_the_prefill_tail(amostrador, tokens_iniciais) -> None:
    """The first decode reading only sets the reference, with or without tokens already generated."""
    a = amostrador
    a.registrar(estado_uma_vaga("lendo", 0, 0), 9.0, 9.0)
    a.registrar(estado_uma_vaga("lendo", 0, 0), 10.0, 10.0)
    a.registrar(estado_uma_vaga("gerando", 9000, 0, tokens_iniciais), 11.0, 11.0)
    a.registrar(estado_uma_vaga("gerando", 9000, 0, tokens_iniciais + 40), 12.0, 12.0)
    assert [p[2] for p in a.retrato()["pedidos"][0]["serie"] if p[2] is not None] == [40.0]


def test_first_change_without_reference_is_discarded(amostrador) -> None:
    """A request first seen with tokens already generated has a rate only from the second change on."""
    a = amostrador
    a.registrar(estado_uma_vaga("gerando", 2048, 0, 30), 0.0, 0.0)
    a.registrar(estado_uma_vaga("gerando", 2048, 0, 70), 1.0, 1.0)
    a.registrar(estado_uma_vaga("gerando", 2048, 0, 110), 2.0, 2.0)
    assert a.retrato()["pedidos"][0]["serie"] == [[2.0, None, 40.0]]


def test_missing_counters_give_no_point(amostrador) -> None:
    """An engine that publishes no counter gets no point, and the counters stay None."""
    a = amostrador
    for t in (0.0, 1.0, 2.0):
        a.registrar(estado_uma_vaga("gerando"), t, t)
    pedido = a.retrato()["pedidos"][0]
    assert (pedido["serie"], pedido["prefill_tokens"], pedido["decode_tokens"]) == ([], None, None)


def test_batch_adds_the_slots_and_keeps_the_finished_request(amostrador) -> None:
    """The total per second is the sum of the slots; a slot that leaves the state is kept with `fim`."""
    a = amostrador
    a.registrar({"sequencias": [sequencia(0, "gerando", 3000, 0, 0, "a"), sequencia(1, "lendo", 0, 0, 0, "b")]},
                50.0, 50.0)
    a.registrar({"sequencias": [sequencia(0, "gerando", 3000, 0, 20, "a"), sequencia(1, "lendo", 2048, 0, 0, "b")]},
                51.0, 51.0)
    a.registrar({"sequencias": [sequencia(1, "gerando", 4096, 0, 0, "b")]}, 52.0, 52.0)
    retrato = a.retrato()
    assert retrato["total"] == [[50.0, None, None, 0], [51.0, 2048.0, 20.0, 2], [52.0, 2048.0, None, 1]]
    por_vaga = {p["vaga"]: p for p in retrato["pedidos"]}
    assert (por_vaga[0]["ativo"], por_vaga[0]["fim"], por_vaga[1]["ativo"]) == (False, 52.0, True)
    assert por_vaga[0]["serie"] == [[51.0, None, 20.0]]


def test_batch_sequence_before_the_decode_counts_zero_tokens() -> None:
    """A sequence still reading, without `tokens_saida`, has a measured zero; one already decoding has None."""
    estado = {"sequencias": [sequencia(0, "entrando", 0, 0, None, "a"), sequencia(1, "gerando", 10, 0, None, "b")]}
    assert [(s["fase"], s["decode"]) for s in extrair_sequencias(estado)] == [("prefill", 0), ("decode", None)]


def test_idle_state(amostrador) -> None:
    """Idle: nothing to track and a snapshot with empty lists."""
    ocioso = {"estado": "ocioso", "requisicao_atual": None}
    assert extrair_sequencias(ocioso) == []
    amostrador.registrar(ocioso, 0.0, 0.0)
    assert amostrador.retrato() == {"intervalo_s": 1.0, "total": [], "pedidos": []}


def test_published_times_always_increase(amostrador) -> None:
    """A reading that does not advance past the last tick is published 1 ms after it."""
    a = amostrador
    for instante, monotonico in ((10.0, 10.0), (10.0, 11.0), (9.0, 12.0)):
        a.registrar(estado_uma_vaga("lendo", 0, 0), instante, monotonico)
    assert [ponto[0] for ponto in a.retrato()["total"]] == [10.0, 10.001, 10.002]


def test_conclusion_of_a_request_the_sampling_never_saw(amostrador) -> None:
    """A request shorter than the interval appears with the figures measured by the engine."""
    amostrador.registrar_conclusao("x", vaga=2, inicio=99.5, fim=100.0, prefill_tokens=512, decode_tokens=30,
                                   prefill_tok_s=9000.0, decode_tok_s=120.0)
    assert amostrador.retrato() == {
        "intervalo_s": 1.0,
        "total": [[100.0, 9000.0, 120.0, 1]],
        "pedidos": [{"id": "x", "vaga": 2, "ativo": False, "fase": "decode", "inicio": 99.5, "fim": 100.0,
                     "prefill_tokens": 512, "decode_tokens": 30, "serie": [[100.0, 9000.0, 120.0]]}]}


def test_conclusion_fills_only_the_phases_without_points(amostrador) -> None:
    """The sampled decode stays as measured; the prefill, too fast for the sampling, gets the engine rate."""
    a = amostrador
    a.registrar(estado_uma_vaga("gerando", 2048, 0, 0), 97.0, 97.0)
    a.registrar(estado_uma_vaga("gerando", 2048, 0, 40), 98.0, 98.0)
    a.registrar_conclusao("r1", fim=99.0, prefill_tokens=2048, decode_tokens=55, prefill_tok_s=8000.0,
                          decode_tok_s=44.0)
    pedido = a.retrato()["pedidos"][0]
    assert pedido["serie"] == [[97.0, 8000.0, None], [98.0, None, 40.0]]
    assert (pedido["ativo"], pedido["fim"], pedido["decode_tokens"]) == (False, 99.0, 55)


def test_conclusion_without_a_valid_rate_adds_no_point(amostrador) -> None:
    """Absent, zero and non finite rates never become a point."""
    amostrador.registrar_conclusao("x", fim=100.0, prefill_tokens=0, decode_tokens=5, prefill_tok_s=9000.0,
                                   decode_tok_s=float("nan"))
    amostrador.registrar_conclusao("y", fim=100.0, decode_tok_s=0.0)
    assert [p["serie"] for p in amostrador.retrato()["pedidos"]] == [[], []]


def test_conclusion_joins_the_last_tick_while_others_run(amostrador) -> None:
    """With another request running, the point goes into the last tick, and the total adds both."""
    a = amostrador
    a.registrar({"sequencias": [sequencia(0, "gerando", 10, 0, 0, "a")]}, 98.0, 98.0)
    a.registrar({"sequencias": [sequencia(0, "gerando", 10, 0, 50, "a")]}, 99.0, 99.0)
    a.registrar_conclusao("b", vaga=1, inicio=99.2, fim=99.6, decode_tokens=20, decode_tok_s=70.0)
    assert a.retrato()["total"] == [[98.0, None, None, 0], [99.0, None, 120.0, 2]]


def test_late_reading_does_not_bring_a_finished_request_back(amostrador) -> None:
    """A finished request still in the state is ignored for a few seconds, then accepted as a new one."""
    a = amostrador
    a.registrar_conclusao("r1", vaga=0, fim=100.0, decode_tokens=5, decode_tok_s=50.0)
    a.registrar(estado_uma_vaga("gerando", 10, 0, 5), 101.0, 101.0)
    assert [p["ativo"] for p in a.retrato()["pedidos"]] == [False]
    depois = 100.0 + JANELA_ENCERRADO_RECENTE_S
    a.registrar(estado_uma_vaga("gerando", 10, 0, 5), depois, depois)
    assert [p["ativo"] for p in a.retrato()["pedidos"]] == [False, True]


def test_keeps_the_last_12_finished_requests(amostrador) -> None:
    """The snapshot holds the 12 most recently finished requests."""
    for i in range(15):
        amostrador.registrar_conclusao(f"r{i}", fim=100.0 + i, decode_tokens=5, decode_tok_s=50.0)
    assert [p["id"] for p in amostrador.retrato()["pedidos"]] == [f"r{i}" for i in range(3, 15)]


@pytest.mark.parametrize("argumentos", [{"intervalo_s": 0}, {"janela_ticks": 0}, {"pontos_por_pedido": 0},
                                        {"concluidos": -1}])
def test_invalid_parameters(argumentos) -> None:
    """Interval, window or limits that are not positive raise ValueError."""
    with pytest.raises(ValueError):
        AmostradorVazao(dict, **argumentos)


def test_thread_measures_a_running_decode() -> None:
    """The thread, reading every 0.25 s, measures a decode of 40 tok/s that lasts 1.75 s."""
    inicio = time.monotonic()

    def ler_estado() -> dict:
        """Return the state of an engine that generates 40 tok/s until it reaches 70 tokens."""
        gerados = int(40 * (time.monotonic() - inicio))
        if gerados >= 70:
            return {"estado": "ocioso", "requisicao_atual": None}
        return estado_uma_vaga("gerando", 100, 0, gerados, "sim1")

    amostrador = AmostradorVazao(ler_estado, intervalo_s=0.25)
    amostrador.iniciar()
    try:
        limite = time.monotonic() + 20
        while time.monotonic() < limite and not any(not p["ativo"] for p in amostrador.retrato()["pedidos"]):
            time.sleep(0.05)
    finally:
        amostrador.parar()
    pedidos = amostrador.retrato()["pedidos"]
    assert [(p["id"], p["ativo"]) for p in pedidos] == [("sim1", False)]
    decode = [ponto[2] for ponto in pedidos[0]["serie"] if ponto[2] is not None]
    assert len(decode) >= 3
    assert all(20.0 <= v <= 80.0 for v in decode), decode
