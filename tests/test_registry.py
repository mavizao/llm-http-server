"""Tests of the metrics registry (`llm_http_server.metrics.registry`).

Responsibilities:
- Check the 120 s ring and the aggregates of `instantaneo()`.
- Check the batch writes, the 1 min and 1 h rollups, the retention and the history, simulating 30 days with an
  injectable clock.
- Check requests, token ratio, storage, input validation, concurrency and the writer thread.

@package tests.test_registry
@llmdoc Each test uses its own temporary database; the writer thread is off except in its own test.
"""

from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from llm_http_server.metrics.registry import Registro

INICIO = 1_800_000_000  # multiple of 3600, for predictable buckets


class Relogio:
    """Manual clock: calling it returns `agora`."""

    def __init__(self) -> None:
        """Start at INICIO."""
        self.agora = float(INICIO)

    def __call__(self) -> float:
        """Return the current time in seconds."""
        return self.agora

    def avancar(self, segundos: float) -> None:
        """Move the clock forward.

        @param segundos Seconds to add.
        """
        self.agora += segundos


def _requisicao(**campos) -> dict:
    """Build a request row with test defaults.

    @param campos Fields to override or add.
    @return Row ready for `registrar_requisicao`.
    """
    linha = {"status": 200, "prompt": 1000, "reaproveitado": 800, "saida": 100, "tok_s": 45.0,
             "duracao_ms": 4000.0, "ttft_ms": 500.0, "mtp_aceitacao": 0.7}
    linha.update(campos)
    return linha


@pytest.fixture
def caminho(tmp_path) -> str:
    """Path of the test database, in a directory that does not exist yet."""
    return str(tmp_path / "dados" / "metricas.sqlite")


@pytest.fixture
def relogio() -> Relogio:
    """Manual clock of the test."""
    return Relogio()


@pytest.fixture
def novo(caminho, relogio):
    """Factory of registries on the test database, closed at the end of the test."""
    abertos = []

    def criar(**opcoes) -> Registro:
        """Create a registry without the writer thread.

        @param opcoes Extra constructor options.
        """
        registro = Registro(caminho, relogio=relogio, gravacao_automatica=False, **opcoes)
        abertos.append(registro)
        return registro

    yield criar
    for registro in abertos:
        registro.fechar()


@pytest.fixture
def consultar(caminho):
    """Function that runs a query through its own connection and returns the first row."""
    def executar(sql: str, parametros: tuple = ()) -> tuple:
        """Run the query.

        @param sql Query.
        @param parametros Query parameters.
        """
        conexao = sqlite3.connect(caminho)
        try:
            return conexao.execute(sql, parametros).fetchone()
        finally:
            conexao.close()
    return executar


def test_snapshot_keeps_a_120_s_ring(novo, relogio) -> None:
    """The ring holds only the last 120 s and returns the last value."""
    r = novo()
    for i in range(200):
        r.publicar("decode_tok_s", float(i))
        relogio.avancar(1)
    metrica = r.instantaneo()["metricas"]["decode_tok_s"]
    assert metrica["ultimo"] == 199.0
    assert metrica["serie"][0][0] >= relogio.agora - 120
    assert len(metrica["serie"]) == 120
    relogio.avancar(500)
    assert "decode_tok_s" not in r.instantaneo()["metricas"]


def test_batch_write_aggregates_per_second(novo, consultar) -> None:
    """Samples of the same second become one bucket, and nothing is written before the flush."""
    r = novo()
    r.publicar("cpu_pct", 10.0, INICIO + 0.1)
    r.publicar("cpu_pct", 30.0, INICIO + 0.9)
    assert consultar("SELECT COUNT(*) FROM amostras_segundo") == (0,)
    r.descarregar()
    assert consultar("SELECT t, soma, contagem, maximo FROM amostras_segundo") == (INICIO, 40.0, 2.0, 30.0)
    r.publicar("cpu_pct", 50.0, INICIO + 0.5)
    r.descarregar()
    assert consultar("SELECT soma, contagem, maximo FROM amostras_segundo") == (90.0, 3.0, 50.0)


def test_rollups_and_history_per_window(novo, relogio, consultar) -> None:
    """The 1 min and 1 h rollups close and the history uses the resolution of the window."""
    r = novo()
    for s in range(2 * 3600):
        r.publicar("gpu_uso_pct", float(s // 60), INICIO + s)
        if s % 300 == 299:
            relogio.agora = INICIO + s + 1
            r.descarregar()
    relogio.agora = INICIO + 2 * 3600 + 5
    r.descarregar()
    assert consultar("SELECT COUNT(*) FROM amostras_minuto") == (120,)
    assert consultar("SELECT COUNT(*) FROM amostras_hora") == (2,)
    h15 = r.historico("15m")["gpu_uso_pct"]
    assert h15[1][0] - h15[0][0] == 5
    assert len(h15) == 179  # 15 min window up to t+7205, data up to t+7199
    h6 = r.historico("6h")["gpu_uso_pct"]
    assert len(h6) == 120
    assert h6[3] == [INICIO + 180, 3.0, 3.0]
    assert r.historico("30d")["gpu_uso_pct"] == [[INICIO, sum(range(120)) / 120, 119.0]]
    with pytest.raises(ValueError):
        r.historico("2h")


def test_late_sample_redoes_the_rollups(novo, relogio, consultar) -> None:
    """A sample in a closed minute recomputes its minute and its hour."""
    r = novo()
    for m in range(61):
        r.publicar("potencia_w", 100.0, INICIO + m * 60)
    relogio.agora = INICIO + 3600 + 120
    r.descarregar()
    assert r.historico("30d")["potencia_w"][0][2] == 100.0
    r.publicar("potencia_w", 500.0, INICIO + 30)
    r.descarregar()
    assert consultar("SELECT soma, contagem, maximo FROM amostras_minuto WHERE t = ?", (INICIO,)) == (600.0, 2.0, 500.0)
    assert consultar("SELECT maximo, contagem FROM amostras_hora WHERE t = ?", (INICIO,)) == (500.0, 61.0)


def test_thirty_days_with_retention(novo, relogio, consultar) -> None:
    """31 simulated days, one sample per minute, respect the 24 h, 7 day and 30 day retentions."""
    r = novo()
    for minuto in range(31 * 1440):
        t = INICIO + minuto * 60
        r.publicar("ram_usada_gb", 10.0 + (minuto % 1440) / 1440, t)
        if minuto % 60 == 59:
            relogio.agora = t + 60
            r.descarregar()
            if minuto % 1440 == 1439:
                r.registrar_requisicao(_requisicao(hora=t))
    relogio.avancar(5)
    agora = relogio.agora
    r._ultima_manutencao = float("-inf")
    r.descarregar()
    for tabela, retencao, folga in (("amostras_segundo", 86400, 120), ("amostras_minuto", 7 * 86400, 120),
                                    ("amostras_hora", 30 * 86400, 3600)):
        (primeiro,) = consultar(f"SELECT MIN(t) FROM {tabela}")
        assert agora - retencao <= primeiro < agora - retencao + folga
    # Each cut falls 5 s after a sample, so the oldest bucket of each table is already gone.
    assert consultar("SELECT COUNT(*) FROM amostras_segundo") == (1439,)
    assert consultar("SELECT COUNT(*) FROM amostras_minuto") == (7 * 1440 - 1,)
    assert consultar("SELECT COUNT(*) FROM amostras_hora") == (30 * 24 - 1,)
    assert consultar("SELECT COUNT(*) FROM requisicoes")[0] <= 31
    h30 = r.historico("30d")["ram_usada_gb"]
    assert len(h30) == 360
    assert h30[-1][0] - h30[0][0] > 29 * 86400
    assert len(r.historico("7d")["ram_usada_gb"]) == 336
    assert len(r.historico("24h")["ram_usada_gb"]) == 288
    armazenamento = r.armazenamento()
    assert armazenamento["bytes"] > 0
    assert armazenamento["linhas"]["amostras_hora"] == 30 * 24 - 1
    assert armazenamento["crescimento_bytes_dia"] is not None


def test_configurable_retention(novo, relogio, consultar) -> None:
    """A shorter raw retention deletes the old samples and keeps their rollup."""
    r = novo(retencao_bruta_s=600)
    for s in range(0, 3600, 10):
        r.publicar("fila", 1.0, INICIO + s)
    relogio.agora = INICIO + 3605
    r.descarregar()
    assert consultar("SELECT MIN(t) FROM amostras_segundo")[0] >= INICIO + 3005
    assert consultar("SELECT COUNT(*) FROM amostras_minuto") == (60,)


def test_requests_join_pending_and_stored_rows(novo) -> None:
    """The list goes from newest to oldest, without duplicates and with the extras."""
    r = novo()
    for i in range(5):
        r.registrar_requisicao(_requisicao(saida=i, id=f"req_{i}"))
    r.descarregar()
    for i in range(5, 8):
        r.registrar_requisicao(_requisicao(saida=i, id=f"req_{i}"))
    lista = r.requisicoes(limite=6)
    assert [x["saida"] for x in lista] == [7, 6, 5, 4, 3, 2]
    assert lista[0]["id"] == "req_7"
    assert lista[4]["id"] == "req_3"
    assert len(r.requisicoes()) == 8


def test_requests_keep_the_sampling_fields(novo) -> None:
    """The sampling fields come back with their internal names, both pending and stored."""
    amostragem = {"temperatura": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    r = novo()
    r.registrar_requisicao(_requisicao(**amostragem))
    pendente = r.requisicoes()[0]
    r.descarregar()
    gravada = r.requisicoes()[0]
    assert {campo: pendente[campo] for campo in amostragem} == amostragem
    assert gravada == pendente


def test_token_ratio_per_period(novo, relogio) -> None:
    """The token ratio separates last hour, last 24 h and since the load."""
    r = novo()
    r.registrar_requisicao(_requisicao(hora=INICIO, prompt=100, reaproveitado=0, saida=10))
    r.descarregar()
    relogio.agora = INICIO + 7200
    r.marcar_carga()
    r.registrar_requisicao(_requisicao(prompt=1000, reaproveitado=600, saida=50))
    razao = r.razao_tokens()
    assert razao["ultima_hora"] == {"gerados": 50, "prefill_novo": 400, "em_cache": 600, "requisicoes": 1}
    assert razao["ultimas_24h"]["gerados"] == 60
    assert razao["ultimas_24h"]["prefill_novo"] == 500
    assert razao["desde_carga"]["requisicoes"] == 1
    relogio.agora = INICIO + 2 * 86400
    assert r.razao_tokens()["ultimas_24h"]["requisicoes"] == 0


def test_dashboard_aggregates(novo, relogio) -> None:
    """P95, requests per minute, cache, re-ingestion and MTP over the last N requests."""
    r = novo(ultimas_n=20)
    r.registrar_requisicao(_requisicao(hora=INICIO - 3600, duracao_ms=99999.0))
    for i in range(1, 21):
        relogio.agora = INICIO + i
        r.registrar_requisicao(_requisicao(
            duracao_ms=100.0 * i, ttft_ms=10.0 * i, prompt=1000, reaproveitado=0 if i <= 5 else 1000,
            mtp_aceitacao=None if i == 1 else 0.5,
        ))
    a = r.instantaneo()["agregados"]
    assert a["amostra"] == 20
    assert a["p95_total_ms"] == 1900.0
    assert a["p95_ttft_ms"] == 190.0
    assert a["requisicoes_por_minuto"] == 20
    assert a["taxa_reaproveitamento_cache"] == pytest.approx(0.75)
    assert a["taxa_reingestao"] == pytest.approx(0.25)
    assert a["mtp_aceitacao_media"] == pytest.approx(0.5)
    r.registrar_requisicao(_requisicao(reaproveitado=0, reingestao=False))
    assert r.instantaneo()["agregados"]["taxa_reingestao"] == pytest.approx(0.2)
    relogio.avancar(120)
    assert r.instantaneo()["agregados"]["requisicoes_por_minuto"] == 0


def test_empty_aggregates_are_none(novo) -> None:
    """Without requests the aggregates are None instead of an invented zero."""
    a = novo().instantaneo()["agregados"]
    assert a["amostra"] == 0
    assert a["p95_total_ms"] is None
    assert a["taxa_reaproveitamento_cache"] is None
    assert a["requisicoes_por_minuto"] == 0


def test_reopening_recovers_the_state(novo, relogio) -> None:
    """After reopening the file, the aggregates and the rollup point continue from the database."""
    r = novo()
    r.registrar_requisicao(_requisicao(duracao_ms=1234.0))
    for s in range(180):
        r.publicar("cpu_pct", 5.0, INICIO + s)
    relogio.agora = INICIO + 200
    r.fechar()
    r2 = novo()
    assert r2.instantaneo()["agregados"]["p95_total_ms"] == 1234.0
    assert r2._minuto_feito == INICIO + 180
    assert len(r2.requisicoes()) == 1


def test_input_validation(novo) -> None:
    """Invalid input raises instead of being replaced by a default."""
    r = novo()
    with pytest.raises(TypeError):
        r.publicar("cpu_pct", None)
    with pytest.raises(ValueError):
        r.publicar("cpu_pct", float("nan"))
    with pytest.raises(ValueError):
        r.publicar("", 1.0)
    with pytest.raises(KeyError):
        r.registrar_requisicao({"status": 200, "prompt": 1})
    with pytest.raises(TypeError):
        r.registrar_requisicao(_requisicao(prompt="1000"))
    with pytest.raises(ValueError):
        r.requisicoes(limite=0)


def test_concurrency(novo, relogio, consultar) -> None:
    """Eight threads publishing while another one flushes and reads lose no sample."""
    r = novo()
    relogio.agora = INICIO + 10_000
    parar = threading.Event()

    def produzir(indice: int) -> None:
        """Publish 2000 samples and 20 requests.

        @param indice Index of the thread.
        """
        for i in range(2000):
            r.publicar("decode_tok_s", 1.0, INICIO + i)
            if i % 100 == 0:
                r.registrar_requisicao(_requisicao(saida=indice))

    def descarregar() -> None:
        """Flush and read until the producers finish."""
        while not parar.is_set():
            r.descarregar()
            r.requisicoes(10)
            r.razao_tokens()

    produtoras = [threading.Thread(target=produzir, args=(k,)) for k in range(8)]
    descarregadora = threading.Thread(target=descarregar)
    descarregadora.start()
    for p in produtoras:
        p.start()
    for p in produtoras:
        p.join()
    parar.set()
    descarregadora.join()
    r.descarregar()
    assert consultar("SELECT SUM(contagem) FROM amostras_segundo") == (8 * 2000,)
    assert consultar("SELECT COUNT(*) FROM requisicoes") == (8 * 20,)


def test_writer_thread(caminho, consultar) -> None:
    """The thread writes by itself and `fechar()`, which is idempotent, writes the rest."""
    r = Registro(caminho, intervalo_gravacao_s=0.05)
    r.publicar("cpu_pct", 1.0)
    r.registrar_requisicao(_requisicao())
    limite = time.monotonic() + 5
    while consultar("SELECT COUNT(*) FROM requisicoes") == (0,) and time.monotonic() < limite:
        time.sleep(0.02)
    assert consultar("SELECT COUNT(*) FROM requisicoes") == (1,)
    r.publicar("cpu_pct", 2.0)
    r.fechar()
    r.fechar()
    assert consultar("SELECT SUM(contagem) FROM amostras_segundo") == (2.0,)
