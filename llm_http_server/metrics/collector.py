"""System metrics collector: polls the metrics readers and publishes what they measured to the registry.

Responsibilities:
- Hold the list of system metrics the server knows (`METRICAS_SISTEMA`).
- Poll every `contract.LeitorMetricas` once per interval, in one thread, and publish to the registry only the values
  measured in that sample.
- Keep a reader that fails from affecting the other ones.
- Describe where each metric comes from and why it is missing (`fontes`), in English, because the dashboard shows it.

Units: memory in GiB (2^30 bytes), disk in decimal MB/s (10^6 bytes), usage in %, temperature in degrees Celsius, power
in W and clock in MHz.

@package llm_http_server.metrics.collector
@llmdoc The readers belong to the engine (`contract.Composicao.leitores`). `linux_readers` has the ones for Linux hosts.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Protocol, Sequence

from ..contract import LeitorMetricas

_registrador = logging.getLogger(__name__)

METRICAS_SISTEMA = (
    "gpu_uso_pct", "gpu_mem_dedicada_gb", "gpu_mem_compartilhada_gb", "gpu_mem_total_gb", "gpu_temp_c", "potencia_w",
    "gpu_sclk_mhz", "cpu_pct", "ram_usada_gb", "ram_total_gb", "disco_leitura_mb_s", "disco_escrita_mb_s",
    "npu_uso_pct",
)
"""Internal names of the system metrics. A name a reader returns outside this list is not published."""


class _Publicador(Protocol):
    """The part of `registry.Registro` the collector uses."""

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Publish one sample of a metric."""


class ColetorSistema:
    """Publish the system metrics of a list of readers at every interval.

    @llmdoc When two readers return the same metric, the first one of the list wins; the second one is used only in the
            samples where the first one has no value.
    """

    def __init__(self, registro: _Publicador, leitores: Sequence[LeitorMetricas], intervalo_s: float = 1.0,
                 relogio: Callable[[], float] = time.time) -> None:
        """Configure the collector without opening any source.

        @param registro Metrics registry.
        @param leitores Readers, in order of precedence.
        @param intervalo_s Interval between samples, in seconds.
        @param relogio Unix clock of the published samples.
        @throws ValueError The interval is not positive.
        """
        if not intervalo_s > 0:
            raise ValueError(f"intervalo_s must be positive, got {intervalo_s!r}")
        self.intervalo_s = intervalo_s
        self._registro = registro
        self._leitores = tuple(leitores)
        self._relogio = relogio
        self._parar = threading.Event()
        self._thread: threading.Thread | None = None
        self._falhas_partida: dict[int, str] = {}
        # Last sample, replaced as a whole: metric -> index of the reader that gave it, and reader index -> error.
        # None before the first sample.
        self._ultima: tuple[dict[str, int], dict[int, str]] | None = None

    def iniciar(self) -> None:
        """Open the readers and start the polling thread. Idempotent.

        @llmdoc A reader that raises here is left out of the polling, and the error becomes the reason of its metrics.
        """
        if self._thread is not None and self._thread.is_alive():
            return
        # A new event per run: a previous thread stuck in a slow reader still sees its own stop request.
        self._parar = threading.Event()
        self._falhas_partida = {}
        self._ultima = None
        for indice, leitor in enumerate(self._leitores):
            try:
                leitor.iniciar()
            except Exception as erro:
                self._falhas_partida[indice] = f"reader failed to start: {_descrever(erro)}"
                _registrador.exception("metrics reader %s failed to start", type(leitor).__name__)
        self._thread = threading.Thread(target=self._laco, args=(self._parar,), name="llm-http-server-system-metrics",
                                        daemon=True)
        self._thread.start()

    def parar(self) -> None:
        """Stop the thread, waiting up to 5 s for it, and close the readers. Idempotent."""
        if self._thread is None:
            return
        self._parar.set()
        self._thread.join(timeout=5)
        self._thread = None
        for leitor in self._leitores:
            try:
                leitor.parar()
            except Exception:
                _registrador.exception("metrics reader %s failed to stop", type(leitor).__name__)

    def amostrar(self) -> dict[str, float]:
        """Poll every reader once and merge the results.

        @return Metrics of `METRICAS_SISTEMA` measured now.
        @llmdoc Does not publish. A value that is not a finite number is dropped and reported as an error of its reader.
        """
        valores: dict[str, float] = {}
        origem: dict[str, int] = {}
        erros = dict(self._falhas_partida)
        for indice, leitor in enumerate(self._leitores):
            if indice in self._falhas_partida:
                continue
            try:
                for nome, valor in leitor.amostrar().items():
                    if nome not in METRICAS_SISTEMA or nome in valores:
                        continue
                    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
                        erros[indice] = f"reader returned an invalid value for {nome}: {valor!r}"
                        continue
                    valores[nome] = float(valor)
                    origem[nome] = indice
            except Exception as erro:
                erros[indice] = f"read failed: {_descrever(erro)}"
        self._ultima = (origem, erros)
        return valores

    def _laco(self, parar: threading.Event) -> None:
        """Publish one sample per interval until asked to stop.

        @param parar Stop request of this run.
        @llmdoc The wait is anchored to the monotonic clock, so the interval does not drift. After a sample slower than
                the interval, the missed ones are skipped instead of being taken in a burst.
        """
        proximo = time.monotonic()
        while not parar.is_set():
            instante = self._relogio()
            for nome, valor in self.amostrar().items():
                self._registro.publicar(nome, valor, instante)
            agora = time.monotonic()
            proximo = max(proximo + self.intervalo_s, agora)
            parar.wait(proximo - agora)

    def fontes(self) -> dict[str, dict[str, Any]]:
        """Say where each metric comes from and whether the last sample had it.

        @return `{name: {"fonte": str, "disponivel": bool, "motivo": str}}` for every name of `METRICAS_SISTEMA`.
                `motivo` is empty for an available metric and explains the absence of the other ones.
        @llmdoc An available metric is described by the reader that gave the value. A missing one is described by the
                first reader that covers it, with the reasons of all the readers that do.
        """
        ultima = self._ultima
        origem, erros = ultima if ultima is not None else ({}, self._falhas_partida)
        sem_valor = "no sample yet" if ultima is None else "no value in the last sample"
        descricoes: list[dict[str, dict[str, Any]]] = []
        falhas_descricao: list[str] = []
        for leitor in self._leitores:
            try:
                descricoes.append(leitor.fontes())
            except Exception as erro:
                descricoes.append({})
                falhas_descricao.append(f"{type(leitor).__name__} failed to describe its metrics: {_descrever(erro)}")
        resultado = {}
        for nome in METRICAS_SISTEMA:
            if nome in origem:
                indice = origem[nome]
                descricao = descricoes[indice].get(nome, {})
                resultado[nome] = {"fonte": descricao.get("fonte") or type(self._leitores[indice]).__name__,
                                   "disponivel": True, "motivo": ""}
                continue
            cobrem = [i for i, descricao in enumerate(descricoes) if nome in descricao]
            if cobrem:
                motivos = [erros.get(i) or descricoes[i][nome].get("motivo") or sem_valor for i in cobrem]
                fonte = descricoes[cobrem[0]][nome].get("fonte", "")
            else:
                motivos = ["no metrics reader covers this metric", *falhas_descricao]
                fonte = ""
            resultado[nome] = {"fonte": fonte, "disponivel": False, "motivo": "; ".join(dict.fromkeys(motivos))}
        return resultado


def _descrever(erro: Exception) -> str:
    """Format an exception for a reason shown on the dashboard.

    @param erro Exception raised by a reader.
    @return Type and message.
    """
    return f"{type(erro).__name__}: {erro}"
