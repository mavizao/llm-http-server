"""Tests of the system metrics collector and of the Linux readers (`llm_http_server.metrics.collector`, `linux_readers`).

Responsibilities:
- Check the `/proc` reader and the AMD sysfs reader on fake directory trees, including the absence of the files.
- Check the collector with fake readers: precedence, a reader that fails, invalid values and `sources()`.
- Check the real polling thread.

@package tests.test_collector
@llmdoc No test depends on the hardware or on the operating system: every reader gets a temporary root.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from llm_http_server.metrics.collector import SYSTEM_METRICS, SystemCollector
from llm_http_server.metrics.linux_readers import LinuxHostReader, AmdSysfsReader

GIB = 2**30


class FakeRegistry:
    """Minimal registry that keeps every publication in a list."""

    def __init__(self) -> None:
        """Start empty."""
        self.published: list[tuple[str, float, float | None]] = []

    def publish(self, name: str, value: float, instant: float | None = None) -> None:
        """Keep the publication.

        @param name Metric.
        @param value Value.
        @param instant Unix time.
        """
        self.published.append((name, value, instant))


class FakeReader:
    """Reader with fixed values that can fail on demand."""

    def __init__(self, name: str, values: dict, error: Exception | None = None,
                 start_error: Exception | None = None) -> None:
        """Configure the reader.

        @param name Text of `source`.
        @param values Metrics it covers and returns.
        @param error Exception raised by `sample`, or None.
        @param start_error Exception raised by `start`, or None.
        """
        self.name, self.values, self.error, self.start_error = name, values, error, start_error
        self.readings = 0
        self.stopped = False

    def start(self) -> None:
        """Raise the configured start error, if any."""
        if self.start_error:
            raise self.start_error

    def sample(self) -> dict:
        """Return the fixed values, or raise the configured error."""
        self.readings += 1
        if self.error:
            raise self.error
        return self.values

    def sources(self) -> dict:
        """Describe the metrics it covers, without a reason of its own."""
        return {name: {"source": self.name, "available": True, "reason": ""} for name in self.values}

    def stop(self) -> None:
        """Record the call."""
        self.stopped = True


def _tree(root: Path, files: dict[str, str]) -> None:
    """Write a tree of small files.

    @param root Root directory.
    @param files Relative path to content.
    """
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="ascii")


def test_host_reader(tmp_path) -> None:
    """CPU from the change of `/proc/stat`, without the guest fields; memory tolerates a line without a value."""
    _tree(tmp_path, {"stat": "cpu 100 0 0 900 0 0 0 0 50 0\n",
                     "meminfo": "MemTotal: 8388608 kB\nBroken:\nMemAvailable: 2097152 kB\n"})
    reader = LinuxHostReader(tmp_path)
    reader.start()
    assert reader.sample() == {"ram_total_gb": 8.0, "ram_used_gb": 6.0}
    assert reader.sources()["cpu_pct"]["reason"] == "CPU usage needs two samples"
    _tree(tmp_path, {"stat": "cpu 175 0 0 925 0 0 0 0 125 0\n"})
    assert reader.sample()["cpu_pct"] == pytest.approx(75.0)
    assert all(info["available"] and not info["reason"] for info in reader.sources().values())


def test_sysfs_reader_picks_the_gpu_by_index(tmp_path) -> None:
    """Only AMD cards count, ordered by card number; every metric comes from the chosen one."""
    _tree(tmp_path, {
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
    second_one = AmdSysfsReader(gpu_index=1, drm_root=tmp_path)
    assert second_one.sample() == {
        "gpu_usage_pct": 42.0, "gpu_mem_dedicated_gb": 3.0, "gpu_mem_shared_gb": 2.0, "gpu_mem_total_gb": 16.0,
        "gpu_temp_c": 51.0, "power_w": 95.0, "gpu_sclk_mhz": 2100.0}
    assert all(info["available"] for info in second_one.sources().values())
    first_one = AmdSysfsReader(drm_root=tmp_path)
    assert first_one.sample() == {"gpu_usage_pct": 7.0, "gpu_temp_c": 40.0, "power_w": 20.0}
    assert first_one.sources()["gpu_sclk_mhz"] == {
        "source": "sysfs amdgpu pp_dpm_sclk (Linux)", "available": False,
        "reason": "not exposed by the amdgpu driver"}


def test_readers_explain_a_missing_source(tmp_path) -> None:
    """Outside Linux, or without an AMD GPU, the readers return nothing and say why."""
    absent = tmp_path / "missing"
    for reader in (LinuxHostReader(absent), AmdSysfsReader(drm_root=absent)):
        reader.start()
        assert reader.sample() == {}
        assert all(not info["available"] and "available on Linux only" in info["reason"]
                   for info in reader.sources().values())
    without_gpu = AmdSysfsReader(drm_root=tmp_path)
    assert without_gpu.sample() == {}
    assert "AMD GPU 0 not found: 0 AMD GPU(s)" in without_gpu.sources()["gpu_usage_pct"]["reason"]


def test_first_reader_wins_and_a_failure_stays_in_its_source() -> None:
    """The first reader of the list wins; one that raises only makes its own metrics unavailable."""
    first = FakeReader("first", {"cpu_pct": 10.0, "gpu_temp_c": float("nan")})
    broken = FakeReader("broken", {"cpu_pct": 0.0, "power_w": 0.0}, error=OSError("sensor gone"))
    last = FakeReader("last", {"cpu_pct": 99.0, "ram_total_gb": 8, "unknown_metric": 1.0})
    collector = SystemCollector(FakeRegistry(), [first, broken, last])
    assert collector.sources()["cpu_pct"]["reason"] == "no sample yet"
    assert collector.sample() == {"cpu_pct": 10.0, "ram_total_gb": 8.0}
    sources = collector.sources()
    assert set(sources) == set(SYSTEM_METRICS)
    assert sources["cpu_pct"] == {"source": "first", "available": True, "reason": ""}
    assert sources["ram_total_gb"] == {"source": "last", "available": True, "reason": ""}
    assert sources["power_w"] == {"source": "broken", "available": False,
                                  "reason": "read failed: OSError: sensor gone"}
    assert sources["gpu_temp_c"]["reason"] == "reader returned an invalid value for gpu_temp_c: nan"
    assert sources["npu_usage_pct"] == {"source": "", "available": False,
                                        "reason": "no metrics reader covers this metric"}
    first.error = RuntimeError("down")
    assert collector.sample()["cpu_pct"] == 99.0
    assert collector.sources()["cpu_pct"]["source"] == "last"


def test_thread_polls_and_publishes() -> None:
    """The thread survives failing readers, publishes at the interval and closes every reader."""
    registry = FakeRegistry()
    bom = FakeReader("good", {"cpu_pct": 10.0, "unknown_metric": 1.0})
    broken = FakeReader("broken", {"power_w": 0.0}, error=OSError("sensor gone"))
    without_start = FakeReader("closed", {"gpu_temp_c": 50.0}, start_error=OSError("no device"))
    collector = SystemCollector(registry, [broken, without_start, bom], interval_s=0.05)
    collector.start()
    try:
        limit = time.monotonic() + 5
        while len(registry.published) < 3 and time.monotonic() < limit:
            time.sleep(0.01)
    finally:
        collector.stop()
    assert len(registry.published) >= 3
    assert {(name, value) for name, value, _ in registry.published} == {("cpu_pct", 10.0)}
    assert broken.readings >= 3
    assert without_start.readings == 0
    assert collector.sources()["gpu_temp_c"]["reason"] == "reader failed to start: OSError: no device"
    assert all(reader.stopped for reader in (bom, broken, without_start))


def test_invalid_interval() -> None:
    """An interval that is not positive raises ValueError."""
    with pytest.raises(ValueError):
        SystemCollector(FakeRegistry(), [], interval_s=0)
