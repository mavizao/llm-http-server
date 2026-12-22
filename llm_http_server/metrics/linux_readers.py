"""Metrics readers for Linux hosts: CPU and memory from `/proc`, AMD GPU from sysfs.

Responsibilities:
- `LinuxHostReader`: CPU usage from `/proc/stat` and memory from `/proc/meminfo`.
- `AmdSysfsReader`: usage, dedicated and shared memory, temperature, power and clock of one AMD GPU, from the files the
  `amdgpu` driver exposes under `/sys/class/drm/card*/device`.

@package llm_http_server.metrics.linux_readers
@llmdoc Both implement `contract.MetricsReader`. Read only: no process is started and no GPU setting is changed.
        Outside Linux, or without an AMD GPU, they return no metric and explain it in `sources()`; they do not raise.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

GIB = float(1 << 30)
AMD_VENDOR = "0x1002"

_RE_DRM_CARD = re.compile(r"^card(\d+)$")
_RE_ACTIVE_SCLK = re.compile(r"(\d+(?:\.\d+)?)\s*mhz\s*\*", re.IGNORECASE)


class LinuxHostReader:
    """CPU and memory of the host, from `/proc`.

    @llmdoc Under WSL it measures the virtual machine, not Windows.
    """

    _SOURCES = {
        "cpu_pct": "/proc/stat (Linux; under WSL this is the VM, not Windows)",
        "ram_used_gb": "/proc/meminfo MemTotal − MemAvailable (Linux)",
        "ram_total_gb": "/proc/meminfo MemTotal (Linux)",
    }

    def __init__(self, root: str | os.PathLike[str] = "/proc") -> None:
        """Store the root of procfs.

        @param root Directory of procfs.
        """
        self._root = Path(root)
        self._previous: tuple[int, int] | None = None
        self._reasons = dict.fromkeys(self._SOURCES, "no sample yet")

    def start(self) -> None:
        """Forget the previous CPU reading: the usage needs two readings of the same run."""
        self._previous = None

    def sample(self) -> dict[str, float]:
        """Read the CPU usage since the previous sample and the memory in use.

        @return `cpu_pct` (from the second sample on), `ram_total_gb` and `ram_used_gb`.
        """
        metrics: dict[str, float] = {}
        reasons: dict[str, str] = {}
        try:
            usage = self._ler_cpu()
            if usage is None:
                reasons["cpu_pct"] = "CPU usage needs two samples"
            else:
                metrics["cpu_pct"] = usage
        except (OSError, ValueError, IndexError) as error:
            reasons["cpu_pct"] = _read_reason(self._root / "stat", error)
        memory_file = self._root / "meminfo"
        try:
            memory = self._read_memory(memory_file)
            metrics.update(memory)
            reason = "" if memory else f"MemTotal or MemAvailable missing in {memory_file}"
        except (OSError, ValueError) as error:
            reason = _read_reason(memory_file, error)
        if reason:
            reasons["ram_total_gb"] = reasons["ram_used_gb"] = reason
        self._reasons = reasons
        return metrics

    def _ler_cpu(self) -> float | None:
        """Compute the CPU usage from the change of `/proc/stat` since the previous reading.

        @return Usage in %, or None on the first reading or when the counters did not advance.
        @throws OSError, ValueError or IndexError Missing or malformed file.
        @llmdoc Only the first 8 fields are added: the kernel already includes guest and guest_nice (9 and 10) in user
                and nice.
        """
        with open(self._root / "stat", encoding="ascii") as file:
            parts = [int(x) for x in file.readline().split()[1:]]
        is_idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts[:8])
        previous, self._previous = self._previous, (is_idle, total)
        if previous is None or total <= previous[1]:
            return None
        return 100.0 * (1 - (is_idle - previous[0]) / (total - previous[1]))

    @staticmethod
    def _read_memory(path: Path) -> dict[str, float]:
        """Read total and used memory (used = MemTotal - MemAvailable).

        @param path The `meminfo` file.
        @return `ram_total_gb` and `ram_used_gb`, or an empty dictionary without both fields.
        @throws OSError or ValueError Missing or unreadable file.
        @llmdoc Lines without a value are skipped.
        """
        info = {}
        with open(path, encoding="ascii") as file:
            for row in file:
                name, _, rest = row.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    info[name] = int(parts[0]) * 1024
        if "MemTotal" not in info or "MemAvailable" not in info:
            return {}
        return {"ram_total_gb": info["MemTotal"] / GIB,
                "ram_used_gb": (info["MemTotal"] - info["MemAvailable"]) / GIB}

    def sources(self) -> dict[str, dict[str, Any]]:
        """Describe the source of each metric and its state in the last sample.

        @return `{name: {"source", "available", "reason"}}`.
        """
        return _describe_sources(self._SOURCES, self._reasons)

    def stop(self) -> None:
        """Do nothing: no file stays open between samples."""


class AmdSysfsReader:
    """One AMD GPU, from the files the `amdgpu` driver exposes in sysfs.

    @llmdoc The device is looked up at every sample, so a driver loaded after the server started is found.
    """

    _SOURCES = {
        "gpu_usage_pct": "sysfs amdgpu gpu_busy_percent (Linux)",
        "gpu_mem_dedicated_gb": "sysfs amdgpu mem_info_vram_used (Linux)",
        "gpu_mem_shared_gb": "sysfs amdgpu mem_info_gtt_used (Linux)",
        "gpu_mem_total_gb": "sysfs amdgpu mem_info_vram_total (Linux)",
        "gpu_temp_c": "sysfs amdgpu hwmon temp*_input (Linux)",
        "power_w": "sysfs amdgpu hwmon power1_average or power1_input (Linux)",
        "gpu_sclk_mhz": "sysfs amdgpu pp_dpm_sclk (Linux)",
    }

    def __init__(self, gpu_index: int = 0, drm_root: str | os.PathLike[str] = "/sys/class/drm") -> None:
        """Store which GPU to read.

        @param gpu_index Position of the GPU among the AMD ones, ordered by card number.
        @param drm_root Directory of the DRM devices.
        """
        self.gpu_index = int(gpu_index)
        self._drm_root = Path(drm_root)
        self._reasons = dict.fromkeys(self._SOURCES, "no sample yet")

    def start(self) -> None:
        """Do nothing: the device is looked up at every sample."""

    def sample(self) -> dict[str, float]:
        """Read the sensors the driver exposes.

        @return Metrics of `_SOURCES` that have a value now; empty without the GPU.
        """
        try:
            devices = _list_amd_devices(self._drm_root)
        except OSError as error:
            self._reasons = dict.fromkeys(self._SOURCES, _read_reason(self._drm_root, error))
            return {}
        if not 0 <= self.gpu_index < len(devices):
            self._reasons = dict.fromkeys(self._SOURCES, f"AMD GPU {self.gpu_index} not found: {len(devices)} AMD "
                                          f"GPU(s) in {self._drm_root}")
            return {}
        metrics = _read_device(devices[self.gpu_index])
        self._reasons = {name: "not exposed by the amdgpu driver" for name in self._SOURCES if name not in metrics}
        return metrics

    def sources(self) -> dict[str, dict[str, Any]]:
        """Describe the source of each metric and its state in the last sample.

        @return `{name: {"source", "available", "reason"}}`.
        """
        return _describe_sources(self._SOURCES, self._reasons)

    def stop(self) -> None:
        """Do nothing: no file stays open between samples."""


def _list_amd_devices(drm_root: Path) -> list[Path]:
    """List the `card*/device` directories of the AMD GPUs, ordered by card number.

    @param drm_root Directory of the DRM devices.
    @return Device directories.
    @throws OSError The directory does not exist or cannot be listed.
    @llmdoc A device counts as AMD by its vendor id or, failing that, by having `gpu_busy_percent` or
            `mem_info_vram_used`, which are files of the `amdgpu` driver.
    """
    found_values: list[tuple[int, Path]] = []
    for entry in drm_root.iterdir():
        matched = _RE_DRM_CARD.match(entry.name)
        device = entry / "device"
        if not matched or not device.is_dir():
            continue
        if (_read_text(device / "vendor").lower() == AMD_VENDOR
            or (device / "gpu_busy_percent").is_file() or (device / "mem_info_vram_used").is_file()):
            found_values.append((int(matched.group(1)), device))
    return [device for _, device in sorted(found_values)]


def _read_device(device: Path) -> dict[str, float]:
    """Read the metrics of one GPU.

    @param device Its `device` directory.
    @return Metrics with a value; a missing sensor is left out.
    @llmdoc Temperature: `temp1_input` (edge) first, then `temp2_input` (junction) and `temp3_input` (memory), because
            some accelerators have no edge sensor.
    """
    metrics: dict[str, float] = {}
    usage = _read_number(device / "gpu_busy_percent")
    if usage is not None:
        metrics["gpu_usage_pct"] = max(0.0, min(100.0, usage))
    for name, file in (("gpu_mem_dedicated_gb", "mem_info_vram_used"),
                       ("gpu_mem_shared_gb", "mem_info_gtt_used"),
                       ("gpu_mem_total_gb", "mem_info_vram_total")):
        size = _read_number(device / file)
        if size is not None:
            metrics[name] = size / GIB
    # The active level of pp_dpm_sclk is the one marked with an asterisk.
    clock = _RE_ACTIVE_SCLK.search(_read_text(device / "pp_dpm_sclk"))
    if clock:
        metrics["gpu_sclk_mhz"] = float(clock.group(1))
    for hwmon in sorted(device.glob("hwmon/hwmon*")):
        for name, files, divisor in (("gpu_temp_c", ("temp1_input", "temp2_input", "temp3_input"), 1e3),
                                     ("power_w", ("power1_average", "power1_input"), 1e6)):
            for file in files:
                value = None if name in metrics else _read_number(hwmon / file)
                if value is not None:
                    metrics[name] = value / divisor
    return metrics


def _read_text(path: Path) -> str:
    """Read a small sysfs file.

    @param path File.
    @return Its text without surrounding blanks, or an empty string when absent or unreadable.
    """
    try:
        return path.read_text(encoding="ascii", errors="ignore").strip()
    except OSError:
        return ""


def _read_number(path: Path) -> float | None:
    """Read a sysfs file that holds a single number.

    @param path File.
    @return The number, or None when absent, unreadable or not a number.
    """
    try:
        return float(_read_text(path))
    except ValueError:
        return None


def _read_reason(path: Path, error: Exception) -> str:
    """Explain why a kernel file or directory could not be read.

    @param path File or directory.
    @param error Exception raised by the read.
    @return English reason for `sources()`.
    """
    if isinstance(error, FileNotFoundError):
        return f"{path} not found (available on Linux only)"
    return f"cannot read {path}: {type(error).__name__}: {error}"


def _describe_sources(sources: dict[str, str], reasons: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Build the answer of `MetricsReader.sources`.

    @param sources Metric name to source description.
    @param reasons Metric name to the reason of its absence in the last sample; a name left out is available.
    @return `{name: {"source", "available", "reason"}}`.
    """
    return {name: {"source": source, "available": name not in reasons, "reason": reasons.get(name, "")}
            for name, source in sources.items()}
