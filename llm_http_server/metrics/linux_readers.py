"""Metrics readers for Linux hosts: CPU and memory from `/proc`, AMD GPU from sysfs.

Responsibilities:
- `LeitorHostLinux`: CPU usage from `/proc/stat` and memory from `/proc/meminfo`.
- `LeitorSysfsAmd`: usage, dedicated and shared memory, temperature, power and clock of one AMD GPU, from the files the
  `amdgpu` driver exposes under `/sys/class/drm/card*/device`.

@package llm_http_server.metrics.linux_readers
@llmdoc Both implement `contract.LeitorMetricas`. Read only: no process is started and no GPU setting is changed.
        Outside Linux, or without an AMD GPU, they return no metric and explain it in `fontes()`; they do not raise.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

GIB = float(1 << 30)
FABRICANTE_AMD = "0x1002"

_RE_CARD_DRM = re.compile(r"^card(\d+)$")
_RE_SCLK_ATIVO = re.compile(r"(\d+(?:\.\d+)?)\s*mhz\s*\*", re.IGNORECASE)


class LeitorHostLinux:
    """CPU and memory of the host, from `/proc`.

    @llmdoc Under WSL it measures the virtual machine, not Windows.
    """

    _FONTES = {
        "cpu_pct": "/proc/stat (Linux; under WSL this is the VM, not Windows)",
        "ram_usada_gb": "/proc/meminfo MemTotal − MemAvailable (Linux)",
        "ram_total_gb": "/proc/meminfo MemTotal (Linux)",
    }

    def __init__(self, raiz: str | os.PathLike[str] = "/proc") -> None:
        """Store the root of procfs.

        @param raiz Directory of procfs.
        """
        self._raiz = Path(raiz)
        self._anterior: tuple[int, int] | None = None
        self._motivos = dict.fromkeys(self._FONTES, "no sample yet")

    def iniciar(self) -> None:
        """Forget the previous CPU reading: the usage needs two readings of the same run."""
        self._anterior = None

    def amostrar(self) -> dict[str, float]:
        """Read the CPU usage since the previous sample and the memory in use.

        @return `cpu_pct` (from the second sample on), `ram_total_gb` and `ram_usada_gb`.
        """
        metricas: dict[str, float] = {}
        motivos: dict[str, str] = {}
        try:
            uso = self._ler_cpu()
            if uso is None:
                motivos["cpu_pct"] = "CPU usage needs two samples"
            else:
                metricas["cpu_pct"] = uso
        except (OSError, ValueError, IndexError) as erro:
            motivos["cpu_pct"] = _motivo_leitura(self._raiz / "stat", erro)
        arquivo_memoria = self._raiz / "meminfo"
        try:
            memoria = self._ler_memoria(arquivo_memoria)
            metricas.update(memoria)
            motivo = "" if memoria else f"MemTotal or MemAvailable missing in {arquivo_memoria}"
        except (OSError, ValueError) as erro:
            motivo = _motivo_leitura(arquivo_memoria, erro)
        if motivo:
            motivos["ram_total_gb"] = motivos["ram_usada_gb"] = motivo
        self._motivos = motivos
        return metricas

    def _ler_cpu(self) -> float | None:
        """Compute the CPU usage from the change of `/proc/stat` since the previous reading.

        @return Usage in %, or None on the first reading or when the counters did not advance.
        @throws OSError, ValueError or IndexError Missing or malformed file.
        @llmdoc Only the first 8 fields are added: the kernel already includes guest and guest_nice (9 and 10) in user
                and nice.
        """
        with open(self._raiz / "stat", encoding="ascii") as arquivo:
            partes = [int(x) for x in arquivo.readline().split()[1:]]
        ocioso = partes[3] + (partes[4] if len(partes) > 4 else 0)
        total = sum(partes[:8])
        anterior, self._anterior = self._anterior, (ocioso, total)
        if anterior is None or total <= anterior[1]:
            return None
        return 100.0 * (1 - (ocioso - anterior[0]) / (total - anterior[1]))

    @staticmethod
    def _ler_memoria(caminho: Path) -> dict[str, float]:
        """Read total and used memory (used = MemTotal - MemAvailable).

        @param caminho The `meminfo` file.
        @return `ram_total_gb` and `ram_usada_gb`, or an empty dictionary without both fields.
        @throws OSError or ValueError Missing or unreadable file.
        @llmdoc Lines without a value are skipped.
        """
        info = {}
        with open(caminho, encoding="ascii") as arquivo:
            for linha in arquivo:
                nome, _, resto = linha.partition(":")
                partes = resto.split()
                if partes and partes[0].isdigit():
                    info[nome] = int(partes[0]) * 1024
        if "MemTotal" not in info or "MemAvailable" not in info:
            return {}
        return {"ram_total_gb": info["MemTotal"] / GIB,
                "ram_usada_gb": (info["MemTotal"] - info["MemAvailable"]) / GIB}

    def fontes(self) -> dict[str, dict[str, Any]]:
        """Describe the source of each metric and its state in the last sample.

        @return `{name: {"fonte", "disponivel", "motivo"}}`.
        """
        return _descrever_fontes(self._FONTES, self._motivos)

    def parar(self) -> None:
        """Do nothing: no file stays open between samples."""


class LeitorSysfsAmd:
    """One AMD GPU, from the files the `amdgpu` driver exposes in sysfs.

    @llmdoc The device is looked up at every sample, so a driver loaded after the server started is found.
    """

    _FONTES = {
        "gpu_uso_pct": "sysfs amdgpu gpu_busy_percent (Linux)",
        "gpu_mem_dedicada_gb": "sysfs amdgpu mem_info_vram_used (Linux)",
        "gpu_mem_compartilhada_gb": "sysfs amdgpu mem_info_gtt_used (Linux)",
        "gpu_mem_total_gb": "sysfs amdgpu mem_info_vram_total (Linux)",
        "gpu_temp_c": "sysfs amdgpu hwmon temp*_input (Linux)",
        "potencia_w": "sysfs amdgpu hwmon power1_average or power1_input (Linux)",
        "gpu_sclk_mhz": "sysfs amdgpu pp_dpm_sclk (Linux)",
    }

    def __init__(self, indice_gpu: int = 0, raiz_drm: str | os.PathLike[str] = "/sys/class/drm") -> None:
        """Store which GPU to read.

        @param indice_gpu Position of the GPU among the AMD ones, ordered by card number.
        @param raiz_drm Directory of the DRM devices.
        """
        self.indice_gpu = int(indice_gpu)
        self._raiz_drm = Path(raiz_drm)
        self._motivos = dict.fromkeys(self._FONTES, "no sample yet")

    def iniciar(self) -> None:
        """Do nothing: the device is looked up at every sample."""

    def amostrar(self) -> dict[str, float]:
        """Read the sensors the driver exposes.

        @return Metrics of `_FONTES` that have a value now; empty without the GPU.
        """
        try:
            dispositivos = _listar_dispositivos_amd(self._raiz_drm)
        except OSError as erro:
            self._motivos = dict.fromkeys(self._FONTES, _motivo_leitura(self._raiz_drm, erro))
            return {}
        if not 0 <= self.indice_gpu < len(dispositivos):
            self._motivos = dict.fromkeys(self._FONTES, f"AMD GPU {self.indice_gpu} not found: {len(dispositivos)} AMD "
                                                        f"GPU(s) in {self._raiz_drm}")
            return {}
        metricas = _ler_dispositivo(dispositivos[self.indice_gpu])
        self._motivos = {nome: "not exposed by the amdgpu driver" for nome in self._FONTES if nome not in metricas}
        return metricas

    def fontes(self) -> dict[str, dict[str, Any]]:
        """Describe the source of each metric and its state in the last sample.

        @return `{name: {"fonte", "disponivel", "motivo"}}`.
        """
        return _descrever_fontes(self._FONTES, self._motivos)

    def parar(self) -> None:
        """Do nothing: no file stays open between samples."""


def _listar_dispositivos_amd(raiz_drm: Path) -> list[Path]:
    """List the `card*/device` directories of the AMD GPUs, ordered by card number.

    @param raiz_drm Directory of the DRM devices.
    @return Device directories.
    @throws OSError The directory does not exist or cannot be listed.
    @llmdoc A device counts as AMD by its vendor id or, failing that, by having `gpu_busy_percent` or
            `mem_info_vram_used`, which are files of the `amdgpu` driver.
    """
    encontrados: list[tuple[int, Path]] = []
    for entrada in raiz_drm.iterdir():
        casamento = _RE_CARD_DRM.match(entrada.name)
        dispositivo = entrada / "device"
        if not casamento or not dispositivo.is_dir():
            continue
        if (_ler_texto(dispositivo / "vendor").lower() == FABRICANTE_AMD
                or (dispositivo / "gpu_busy_percent").is_file() or (dispositivo / "mem_info_vram_used").is_file()):
            encontrados.append((int(casamento.group(1)), dispositivo))
    return [dispositivo for _, dispositivo in sorted(encontrados)]


def _ler_dispositivo(dispositivo: Path) -> dict[str, float]:
    """Read the metrics of one GPU.

    @param dispositivo Its `device` directory.
    @return Metrics with a value; a missing sensor is left out.
    @llmdoc Temperature: `temp1_input` (edge) first, then `temp2_input` (junction) and `temp3_input` (memory), because
            some accelerators have no edge sensor.
    """
    metricas: dict[str, float] = {}
    uso = _ler_numero(dispositivo / "gpu_busy_percent")
    if uso is not None:
        metricas["gpu_uso_pct"] = max(0.0, min(100.0, uso))
    for nome, arquivo in (("gpu_mem_dedicada_gb", "mem_info_vram_used"),
                          ("gpu_mem_compartilhada_gb", "mem_info_gtt_used"),
                          ("gpu_mem_total_gb", "mem_info_vram_total")):
        tamanho = _ler_numero(dispositivo / arquivo)
        if tamanho is not None:
            metricas[nome] = tamanho / GIB
    # The active level of pp_dpm_sclk is the one marked with an asterisk.
    clock = _RE_SCLK_ATIVO.search(_ler_texto(dispositivo / "pp_dpm_sclk"))
    if clock:
        metricas["gpu_sclk_mhz"] = float(clock.group(1))
    for hwmon in sorted(dispositivo.glob("hwmon/hwmon*")):
        for nome, arquivos, divisor in (("gpu_temp_c", ("temp1_input", "temp2_input", "temp3_input"), 1e3),
                                        ("potencia_w", ("power1_average", "power1_input"), 1e6)):
            for arquivo in arquivos:
                valor = None if nome in metricas else _ler_numero(hwmon / arquivo)
                if valor is not None:
                    metricas[nome] = valor / divisor
    return metricas


def _ler_texto(caminho: Path) -> str:
    """Read a small sysfs file.

    @param caminho File.
    @return Its text without surrounding blanks, or an empty string when absent or unreadable.
    """
    try:
        return caminho.read_text(encoding="ascii", errors="ignore").strip()
    except OSError:
        return ""


def _ler_numero(caminho: Path) -> float | None:
    """Read a sysfs file that holds a single number.

    @param caminho File.
    @return The number, or None when absent, unreadable or not a number.
    """
    try:
        return float(_ler_texto(caminho))
    except ValueError:
        return None


def _motivo_leitura(caminho: Path, erro: Exception) -> str:
    """Explain why a kernel file or directory could not be read.

    @param caminho File or directory.
    @param erro Exception raised by the read.
    @return English reason for `fontes()`.
    """
    if isinstance(erro, FileNotFoundError):
        return f"{caminho} not found (available on Linux only)"
    return f"cannot read {caminho}: {type(erro).__name__}: {erro}"


def _descrever_fontes(fontes: dict[str, str], motivos: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Build the answer of `LeitorMetricas.fontes`.

    @param fontes Metric name to source description.
    @param motivos Metric name to the reason of its absence in the last sample; a name left out is available.
    @return `{name: {"fonte", "disponivel", "motivo"}}`.
    """
    return {nome: {"fonte": fonte, "disponivel": nome not in motivos, "motivo": motivos.get(nome, "")}
            for nome, fonte in fontes.items()}
