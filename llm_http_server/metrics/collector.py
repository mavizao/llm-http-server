"""System metrics collector: polls the metrics readers and publishes what they measured to the registry.

Responsibilities:
- Hold the list of system metrics the server knows (`SYSTEM_METRICS`).
- Poll every `contract.MetricsReader` once per interval, in one thread, and publish to the registry only the values
  measured in that sample.
- Keep a reader that fails from affecting the other ones.
- Describe where each metric comes from and why it is missing (`sources`), in English, because the dashboard shows it.

Units: memory in GiB (2^30 bytes), disk in decimal MB/s (10^6 bytes), usage in %, temperature in degrees Celsius, power
in W and clock in MHz.

@package llm_http_server.metrics.collector
@llmdoc The readers belong to the engine (`contract.Composition.readers`). `linux_readers` has the ones for Linux hosts.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Protocol, Sequence

from ..contract import MetricsReader

_logger = logging.getLogger(__name__)

SYSTEM_METRICS = (
    "gpu_usage_pct", "gpu_mem_dedicated_gb", "gpu_mem_shared_gb", "gpu_mem_total_gb", "gpu_temp_c", "power_w",
    "gpu_sclk_mhz", "cpu_pct", "ram_used_gb", "ram_total_gb", "disk_read_mb_s", "disk_write_mb_s",
    "npu_usage_pct",
)
"""Internal names of the system metrics. A name a reader returns outside this list is not published."""


class _Publisher(Protocol):
    """The part of `registry.Registry` the collector uses."""

    def publish(self, name: str, value: float, instant: float | None = None) -> None:
        """Publish one sample of a metric."""


class SystemCollector:
    """Publish the system metrics of a list of readers at every interval.

    @llmdoc When two readers return the same metric, the first one of the list wins; the second one is used only in the
            samples where the first one has no value.
    """

    def __init__(self, registry: _Publisher, readers: Sequence[MetricsReader], interval_s: float = 1.0,
                 clock: Callable[[], float] = time.time) -> None:
        """Configure the collector without opening any source.

        @param registry Metrics registry.
        @param readers Readers, in order of precedence.
        @param interval_s Interval between samples, in seconds.
        @param clock Unix clock of the published samples.
        @throws ValueError The interval is not positive.
        """
        if not interval_s > 0:
            raise ValueError(f"interval_s must be positive, got {interval_s!r}")
        self.interval_s = interval_s
        self._registry = registry
        self._readers = tuple(readers)
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_failures: dict[int, str] = {}
        # Last sample, replaced as a whole: metric -> index of the reader that gave it, and reader index -> error.
        # None before the first sample.
        self._last: tuple[dict[str, int], dict[int, str]] | None = None

    def start(self) -> None:
        """Open the readers and start the polling thread. Idempotent.

        @llmdoc A reader that raises here is left out of the polling, and the error becomes the reason of its metrics.
        """
        if self._thread is not None and self._thread.is_alive():
            return
        # A new event per run: a previous thread stuck in a slow reader still sees its own stop request.
        self._stop = threading.Event()
        self._start_failures = {}
        self._last = None
        for index, reader in enumerate(self._readers):
            try:
                reader.start()
            except Exception as error:
                self._start_failures[index] = f"reader failed to start: {_describe(error)}"
                _logger.exception("metrics reader %s failed to start", type(reader).__name__)
        self._thread = threading.Thread(target=self._loop, args=(self._stop,), name="llm-http-server-system-metrics",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread, waiting up to 5 s for it, and close the readers. Idempotent."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=5)
        self._thread = None
        for reader in self._readers:
            try:
                reader.stop()
            except Exception:
                _logger.exception("metrics reader %s failed to stop", type(reader).__name__)

    def sample(self) -> dict[str, float]:
        """Poll every reader once and merge the results.

        @return Metrics of `SYSTEM_METRICS` measured now.
        @llmdoc Does not publish. A value that is not a finite number is dropped and reported as an error of its reader.
        """
        values: dict[str, float] = {}
        origin: dict[str, int] = {}
        errors = dict(self._start_failures)
        for index, reader in enumerate(self._readers):
            if index in self._start_failures:
                continue
            try:
                for name, value in reader.sample().items():
                    if name not in SYSTEM_METRICS or name in values:
                        continue
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        errors[index] = f"reader returned an invalid value for {name}: {value!r}"
                        continue
                    values[name] = float(value)
                    origin[name] = index
            except Exception as error:
                errors[index] = f"read failed: {_describe(error)}"
        self._last = (origin, errors)
        return values

    def _loop(self, stop: threading.Event) -> None:
        """Publish one sample per interval until asked to stop.

        @param stop Stop request of this run.
        @llmdoc The wait is anchored to the monotonic clock, so the interval does not drift. After a sample slower than
                the interval, the missed ones are skipped instead of being taken in a burst.
        """
        next_one = time.monotonic()
        while not stop.is_set():
            instant = self._clock()
            for name, value in self.sample().items():
                self._registry.publish(name, value, instant)
            now = time.monotonic()
            next_one = max(next_one + self.interval_s, now)
            stop.wait(next_one - now)

    def sources(self) -> dict[str, dict[str, Any]]:
        """Say where each metric comes from and whether the last sample had it.

        @return `{name: {"source": str, "available": bool, "reason": str}}` for every name of `SYSTEM_METRICS`.
                `reason` is empty for an available metric and explains the absence of the other ones.
        @llmdoc An available metric is described by the reader that gave the value. A missing one is described by the
                first reader that covers it, with the reasons of all the readers that do.
        """
        last_one = self._last
        origin, errors = last_one if last_one is not None else ({}, self._start_failures)
        without_value = "no sample yet" if last_one is None else "no value in the last sample"
        descriptions: list[dict[str, dict[str, Any]]] = []
        failures_description: list[str] = []
        for reader in self._readers:
            try:
                descriptions.append(reader.sources())
            except Exception as error:
                descriptions.append({})
                failures_description.append(f"{type(reader).__name__} failed to describe its metrics: {_describe(error)}")
        result = {}
        for name in SYSTEM_METRICS:
            if name in origin:
                index = origin[name]
                description = descriptions[index].get(name, {})
                result[name] = {"source": description.get("source") or type(self._readers[index]).__name__,
                                "available": True, "reason": ""}
                continue
            covered = [i for i, description in enumerate(descriptions) if name in description]
            if covered:
                reasons = [errors.get(i) or descriptions[i][name].get("reason") or without_value for i in covered]
                source = descriptions[covered[0]][name].get("source", "")
            else:
                reasons = ["no metrics reader covers this metric", *failures_description]
                source = ""
            result[name] = {"source": source, "available": False, "reason": "; ".join(dict.fromkeys(reasons))}
        return result


def _describe(error: Exception) -> str:
    """Format an exception for a reason shown on the dashboard.

    @param error Exception raised by a reader.
    @return Type and message.
    """
    return f"{type(error).__name__}: {error}"
