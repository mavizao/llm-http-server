"""Tests of the system metrics collector and of the Linux readers (`llm_http_server.metrics.collector`, `linux_readers`).

Responsibilities:
- Check the `/proc` reader and the AMD sysfs reader on fake directory trees, including the absence of the files.
- Check the collector with fake readers: precedence, a reader that fails, invalid values and `fontes()`.
- Check the real polling thread.

@package tests.test_collector
@llmdoc No test depends on the hardware or on the operating system: every reader gets a temporary root.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from llm_http_server.metrics.collector import METRICAS_SISTEMA, ColetorSistema
from llm_http_server.metrics.linux_readers import LeitorHostLinux, LeitorSysfsAmd

GIB = 2**30


class RegistroFalso:
    """Minimal registry that keeps every publication in a list."""

    def __init__(self) -> None:
        """Start empty."""
        self.publicados: list[tuple[str, float, float | None]] = []

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Keep the publication.

        @param nome Metric.
        @param valor Value.
        @param instante Unix time.
        """
        self.publicados.append((nome, valor, instante))


class LeitorFalso:
    """Reader with fixed values that can fail on demand."""

    def __init__(self, nome: str, valores: dict, erro: Exception | None = None,
                 erro_partida: Exception | None = None) -> None:
        """Configure the reader.

        @param nome Text of `fonte`.
        @param valores Metrics it covers and returns.
        @param erro Exception raised by `amostrar`, or None.
        @param erro_partida Exception raised by `iniciar`, or None.
        """
        self.nome, self.valores, self.erro, self.erro_partida = nome, valores, erro, erro_partida
        self.leituras = 0
        self.parado = False

    def iniciar(self) -> None:
        """Raise the configured start error, if any."""
        if self.erro_partida:
            raise self.erro_partida

    def amostrar(self) -> dict:
        """Return the fixed values, or raise the configured error."""
        self.leituras += 1
        if self.erro:
            raise self.erro
        return self.valores

    def fontes(self) -> dict:
        """Describe the metrics it covers, without a reason of its own."""
        return {nome: {"fonte": self.nome, "disponivel": True, "motivo": ""} for nome in self.valores}

    def parar(self) -> None:
        """Record the call."""
        self.parado = True


def _arvore(raiz: Path, arquivos: dict[str, str]) -> None:
    """Write a tree of small files.

    @param raiz Root directory.
    @param arquivos Relative path to content.
    """
    for caminho, conteudo in arquivos.items():
        destino = raiz / caminho
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(conteudo, encoding="ascii")


def test_host_reader(tmp_path) -> None:
    """CPU from the change of `/proc/stat`, without the guest fields; memory tolerates a line without a value."""
    _arvore(tmp_path, {"stat": "cpu 100 0 0 900 0 0 0 0 50 0\n",
                       "meminfo": "MemTotal: 8388608 kB\nBroken:\nMemAvailable: 2097152 kB\n"})
    leitor = LeitorHostLinux(tmp_path)
    leitor.iniciar()
    assert leitor.amostrar() == {"ram_total_gb": 8.0, "ram_usada_gb": 6.0}
    assert leitor.fontes()["cpu_pct"]["motivo"] == "CPU usage needs two samples"
    _arvore(tmp_path, {"stat": "cpu 175 0 0 925 0 0 0 0 125 0\n"})
    assert leitor.amostrar()["cpu_pct"] == pytest.approx(75.0)
    assert all(info["disponivel"] and not info["motivo"] for info in leitor.fontes().values())


def test_sysfs_reader_picks_the_gpu_by_index(tmp_path) -> None:
    """Only AMD cards count, ordered by card number; every metric comes from the chosen one."""
    _arvore(tmp_path, {
        "card0/device/vendor": "0x8086\n",
        "card0-DP-1/device/vendor": "0x1002\n",
        "card10/device/vendor": "0x1002\n",
        "card10/device/gpu_busy_percent": "42\n",
        "card10/device/mem_info_vram_used": f"{3 * GIB}\n",
        "card10/device/mem_info_gtt_used": f"{2 * GIB}\n",
        "card10/device/mem_info_vram_total": f"{16 * GIB}\n",
        "card10/device/pp_dpm_sclk": "0: 500Mhz\n1: 2100Mhz *\n",
        "card10/device/hwmon/hwmon3/temp1_input": "51000\n",
        "card10/device/hwmon/hwmon3/temp2_input": "63000\n",
        "card10/device/hwmon/hwmon3/power1_average": "95000000\n",
        "card2/device/gpu_busy_percent": "7\n",
        "card2/device/hwmon/hwmon1/temp2_input": "40000\n",
        "card2/device/hwmon/hwmon1/power1_input": "20000000\n",
    })
    segunda = LeitorSysfsAmd(indice_gpu=1, raiz_drm=tmp_path)
    assert segunda.amostrar() == {
        "gpu_uso_pct": 42.0, "gpu_mem_dedicada_gb": 3.0, "gpu_mem_compartilhada_gb": 2.0, "gpu_mem_total_gb": 16.0,
        "gpu_temp_c": 51.0, "potencia_w": 95.0, "gpu_sclk_mhz": 2100.0}
    assert all(info["disponivel"] for info in segunda.fontes().values())
    primeira = LeitorSysfsAmd(raiz_drm=tmp_path)
    assert primeira.amostrar() == {"gpu_uso_pct": 7.0, "gpu_temp_c": 40.0, "potencia_w": 20.0}
    assert primeira.fontes()["gpu_sclk_mhz"] == {
        "fonte": "sysfs amdgpu pp_dpm_sclk (Linux)", "disponivel": False,
        "motivo": "not exposed by the amdgpu driver"}


def test_readers_explain_a_missing_source(tmp_path) -> None:
    """Outside Linux, or without an AMD GPU, the readers return nothing and say why."""
    ausente = tmp_path / "missing"
    for leitor in (LeitorHostLinux(ausente), LeitorSysfsAmd(raiz_drm=ausente)):
        leitor.iniciar()
        assert leitor.amostrar() == {}
        assert all(not info["disponivel"] and "available on Linux only" in info["motivo"]
                   for info in leitor.fontes().values())
    sem_gpu = LeitorSysfsAmd(raiz_drm=tmp_path)
    assert sem_gpu.amostrar() == {}
    assert "AMD GPU 0 not found: 0 AMD GPU(s)" in sem_gpu.fontes()["gpu_uso_pct"]["motivo"]


def test_first_reader_wins_and_a_failure_stays_in_its_source() -> None:
    """The first reader of the list wins; one that raises only makes its own metrics unavailable."""
    primeiro = LeitorFalso("first", {"cpu_pct": 10.0, "gpu_temp_c": float("nan")})
    quebrado = LeitorFalso("broken", {"cpu_pct": 0.0, "potencia_w": 0.0}, erro=OSError("sensor gone"))
    ultimo = LeitorFalso("last", {"cpu_pct": 99.0, "ram_total_gb": 8, "unknown_metric": 1.0})
    coletor = ColetorSistema(RegistroFalso(), [primeiro, quebrado, ultimo])
    assert coletor.fontes()["cpu_pct"]["motivo"] == "no sample yet"
    assert coletor.amostrar() == {"cpu_pct": 10.0, "ram_total_gb": 8.0}
    fontes = coletor.fontes()
    assert set(fontes) == set(METRICAS_SISTEMA)
    assert fontes["cpu_pct"] == {"fonte": "first", "disponivel": True, "motivo": ""}
    assert fontes["ram_total_gb"] == {"fonte": "last", "disponivel": True, "motivo": ""}
    assert fontes["potencia_w"] == {"fonte": "broken", "disponivel": False,
                                    "motivo": "read failed: OSError: sensor gone"}
    assert fontes["gpu_temp_c"]["motivo"] == "reader returned an invalid value for gpu_temp_c: nan"
    assert fontes["npu_uso_pct"] == {"fonte": "", "disponivel": False,
                                     "motivo": "no metrics reader covers this metric"}
    primeiro.erro = RuntimeError("down")
    assert coletor.amostrar()["cpu_pct"] == 99.0
    assert coletor.fontes()["cpu_pct"]["fonte"] == "last"


def test_thread_polls_and_publishes() -> None:
    """The thread survives failing readers, publishes at the interval and closes every reader."""
    registro = RegistroFalso()
    bom = LeitorFalso("good", {"cpu_pct": 10.0, "unknown_metric": 1.0})
    quebrado = LeitorFalso("broken", {"potencia_w": 0.0}, erro=OSError("sensor gone"))
    sem_partida = LeitorFalso("closed", {"gpu_temp_c": 50.0}, erro_partida=OSError("no device"))
    coletor = ColetorSistema(registro, [quebrado, sem_partida, bom], intervalo_s=0.05)
    coletor.iniciar()
    try:
        limite = time.monotonic() + 5
        while len(registro.publicados) < 3 and time.monotonic() < limite:
            time.sleep(0.01)
    finally:
        coletor.parar()
    assert len(registro.publicados) >= 3
    assert {(nome, valor) for nome, valor, _ in registro.publicados} == {("cpu_pct", 10.0)}
    assert quebrado.leituras >= 3
    assert sem_partida.leituras == 0
    assert coletor.fontes()["gpu_temp_c"]["motivo"] == "reader failed to start: OSError: no device"
    assert all(leitor.parado for leitor in (bom, quebrado, sem_partida))


def test_invalid_interval() -> None:
    """An interval that is not positive raises ValueError."""
    with pytest.raises(ValueError):
        ColetorSistema(RegistroFalso(), [], intervalo_s=0)
