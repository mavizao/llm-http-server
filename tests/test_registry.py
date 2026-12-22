"""Tests of the metrics registry (`llm_http_server.metrics.registry`).

Responsibilities:
- Check the 120 s ring and the aggregates of `snapshot()`.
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

from llm_http_server.metrics.registry import Registry

START = 1_800_000_000  # multiple of 3600, for predictable buckets


class Clock:
    """Manual clock: calling it returns `now`."""

    def __init__(self) -> None:
        """Start at START."""
        self.now = float(START)

    def __call__(self) -> float:
        """Return the current time in seconds."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the clock forward.

        @param seconds Seconds to add.
        """
        self.now += seconds


def _request(**fields) -> dict:
    """Build a request row with test defaults.

    @param fields Fields to override or add.
    @return Row ready for `record_request`.
    """
    row = {"status": 200, "prompt": 1000, "reused": 800, "output": 100, "tok_s": 45.0,
           "duration_ms": 4000.0, "ttft_ms": 500.0, "mtp_acceptance": 0.7}
    row.update(fields)
    return row


@pytest.fixture
def path(tmp_path) -> str:
    """Path of the test database, in a directory that does not exist yet."""
    return str(tmp_path / "data" / "metrics.sqlite")


@pytest.fixture
def clock() -> Clock:
    """Manual clock of the test."""
    return Clock()


@pytest.fixture
def new(path, clock):
    """Factory of registries on the test database, closed at the end of the test."""
    opened = []

    def create(**options) -> Registry:
        """Create a registry without the writer thread.

        @param options Extra constructor options.
        """
        registry = Registry(path, clock=clock, automatic_writes=False, **options)
        opened.append(registry)
        return registry

    yield create
    for registry in opened:
        registry.close()


@pytest.fixture
def query_value(path):
    """Function that runs a query through its own connection and returns the first row."""
    def run(sql: str, parameters: tuple = ()) -> tuple:
        """Run the query.

        @param sql Query.
        @param parameters Query parameters.
        """
        connection = sqlite3.connect(path)
        try:
            return connection.execute(sql, parameters).fetchone()
        finally:
            connection.close()
    return run


def test_snapshot_keeps_a_120_s_ring(new, clock) -> None:
    """The ring holds only the last 120 s and returns the last value."""
    r = new()
    for i in range(200):
        r.publish("decode_tok_s", float(i))
        clock.advance(1)
    metric = r.snapshot()["metrics"]["decode_tok_s"]
    assert metric["last"] == 199.0
    assert metric["series"][0][0] >= clock.now - 120
    assert len(metric["series"]) == 120
    clock.advance(500)
    assert "decode_tok_s" not in r.snapshot()["metrics"]


def test_batch_write_aggregates_per_second(new, query_value) -> None:
    """Samples of the same second become one bucket, and nothing is written before the flush."""
    r = new()
    r.publish("cpu_pct", 10.0, START + 0.1)
    r.publish("cpu_pct", 30.0, START + 0.9)
    assert query_value("SELECT COUNT(*) FROM samples_second") == (0,)
    r.flush()
    assert query_value("SELECT t, total, count, maximum FROM samples_second") == (START, 40.0, 2.0, 30.0)
    r.publish("cpu_pct", 50.0, START + 0.5)
    r.flush()
    assert query_value("SELECT total, count, maximum FROM samples_second") == (90.0, 3.0, 50.0)


def test_rollups_and_history_per_window(new, clock, query_value) -> None:
    """The 1 min and 1 h rollups close and the history uses the resolution of the window."""
    r = new()
    for s in range(2 * 3600):
        r.publish("gpu_usage_pct", float(s // 60), START + s)
        if s % 300 == 299:
            clock.now = START + s + 1
            r.flush()
    clock.now = START + 2 * 3600 + 5
    r.flush()
    assert query_value("SELECT COUNT(*) FROM samples_minute") == (120,)
    assert query_value("SELECT COUNT(*) FROM samples_hour") == (2,)
    h15 = r.history("15m")["gpu_usage_pct"]
    assert h15[1][0] - h15[0][0] == 5
    assert len(h15) == 179  # 15 min window up to t+7205, data up to t+7199
    h6 = r.history("6h")["gpu_usage_pct"]
    assert len(h6) == 120
    assert h6[3] == [START + 180, 3.0, 3.0]
    assert r.history("30d")["gpu_usage_pct"] == [[START, sum(range(120)) / 120, 119.0]]
    with pytest.raises(ValueError):
        r.history("2h")


def test_late_sample_redoes_the_rollups(new, clock, query_value) -> None:
    """A sample in a closed minute recomputes its minute and its hour."""
    r = new()
    for m in range(61):
        r.publish("power_w", 100.0, START + m * 60)
    clock.now = START + 3600 + 120
    r.flush()
    assert r.history("30d")["power_w"][0][2] == 100.0
    r.publish("power_w", 500.0, START + 30)
    r.flush()
    assert query_value("SELECT total, count, maximum FROM samples_minute WHERE t = ?", (START,)) == (600.0, 2.0, 500.0)
    assert query_value("SELECT maximum, count FROM samples_hour WHERE t = ?", (START,)) == (500.0, 61.0)


def test_thirty_days_with_retention(new, clock, query_value) -> None:
    """31 simulated days, one sample per minute, respect the 24 h, 7 day and 30 day retentions."""
    r = new()
    for minute in range(31 * 1440):
        t = START + minute * 60
        r.publish("ram_used_gb", 10.0 + (minute % 1440) / 1440, t)
        if minute % 60 == 59:
            clock.now = t + 60
            r.flush()
            if minute % 1440 == 1439:
                r.record_request(_request(time=t))
    clock.advance(5)
    now = clock.now
    r._last_maintenance = float("-inf")
    r.flush()
    for table, retention, margin in (("samples_second", 86400, 120), ("samples_minute", 7 * 86400, 120),
                                     ("samples_hour", 30 * 86400, 3600)):
        (first,) = query_value(f"SELECT MIN(t) FROM {table}")
        assert now - retention <= first < now - retention + margin
    # Each cut falls 5 s after a sample, so the oldest bucket of each table is already gone.
    assert query_value("SELECT COUNT(*) FROM samples_second") == (1439,)
    assert query_value("SELECT COUNT(*) FROM samples_minute") == (7 * 1440 - 1,)
    assert query_value("SELECT COUNT(*) FROM samples_hour") == (30 * 24 - 1,)
    assert query_value("SELECT COUNT(*) FROM requests")[0] <= 31
    h30 = r.history("30d")["ram_used_gb"]
    assert len(h30) == 360
    assert h30[-1][0] - h30[0][0] > 29 * 86400
    assert len(r.history("7d")["ram_used_gb"]) == 336
    assert len(r.history("24h")["ram_used_gb"]) == 288
    storage = r.storage()
    assert storage["bytes"] > 0
    assert storage["rows"]["samples_hour"] == 30 * 24 - 1
    assert storage["growth_bytes_per_day"] is not None


def test_configurable_retention(new, clock, query_value) -> None:
    """A shorter raw retention deletes the old samples and keeps their rollup."""
    r = new(raw_retention_s=600)
    for s in range(0, 3600, 10):
        r.publish("queue", 1.0, START + s)
    clock.now = START + 3605
    r.flush()
    assert query_value("SELECT MIN(t) FROM samples_second")[0] >= START + 3005
    assert query_value("SELECT COUNT(*) FROM samples_minute") == (60,)


def test_requests_join_pending_and_stored_rows(new) -> None:
    """The list goes from newest to oldest, without duplicates and with the extras."""
    r = new()
    for i in range(5):
        r.record_request(_request(output=i, id=f"req_{i}"))
    r.flush()
    for i in range(5, 8):
        r.record_request(_request(output=i, id=f"req_{i}"))
    listed = r.requests(limit=6)
    assert [x["output"] for x in listed] == [7, 6, 5, 4, 3, 2]
    assert listed[0]["id"] == "req_7"
    assert listed[4]["id"] == "req_3"
    assert len(r.requests()) == 8


def test_requests_keep_the_sampling_fields(new) -> None:
    """The sampling fields come back with their internal names, both pending and stored."""
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    r = new()
    r.record_request(_request(**sampling))
    pending_one = r.requests()[0]
    r.flush()
    written_at = r.requests()[0]
    assert {field: pending_one[field] for field in sampling} == sampling
    assert written_at == pending_one


def test_token_ratio_per_period(new, clock) -> None:
    """The token ratio separates last hour, last 24 h and since the load."""
    r = new()
    r.record_request(_request(time=START, prompt=100, reused=0, output=10))
    r.flush()
    clock.now = START + 7200
    r.mark_load()
    r.record_request(_request(prompt=1000, reused=600, output=50))
    ratio = r.token_ratio()
    assert ratio["last_hour"] == {"generated": 50, "new_prefill": 400, "cached": 600, "requests": 1}
    assert ratio["last_24h"]["generated"] == 60
    assert ratio["last_24h"]["new_prefill"] == 500
    assert ratio["since_load"]["requests"] == 1
    clock.now = START + 2 * 86400
    assert r.token_ratio()["last_24h"]["requests"] == 0


def test_dashboard_aggregates(new, clock) -> None:
    """P95, requests per minute, cache, re-ingestion and MTP over the last N requests."""
    r = new(last_n=20)
    clock.now = START - 3600
    r.record_request(_request(duration_ms=99999.0))
    for i in range(1, 21):
        clock.now = START + i
        r.record_request(_request(
            duration_ms=100.0 * i, ttft_ms=10.0 * i, prompt=1000, reused=0 if i <= 5 else 1000,
            mtp_acceptance=None if i == 1 else 0.5,
        ))
    a = r.snapshot()["aggregates"]
    assert a["sample_count"] == 20
    assert a["p95_total_ms"] == 1900.0
    assert a["p95_ttft_ms"] == 190.0
    assert a["requests_per_minute"] == 20
    assert a["cache_reuse_rate"] == pytest.approx(0.75)
    assert a["reingestion_rate"] == pytest.approx(0.25)
    assert a["mtp_acceptance_mean"] == pytest.approx(0.5)
    r.record_request(_request(reused=0, reingestion=False))
    assert r.snapshot()["aggregates"]["reingestion_rate"] == pytest.approx(0.2)
    clock.advance(120)
    assert r.snapshot()["aggregates"]["requests_per_minute"] == 0


def test_empty_aggregates_are_none(new) -> None:
    """Without requests the aggregates are None instead of an invented zero."""
    a = new().snapshot()["aggregates"]
    assert a["sample_count"] == 0
    assert a["p95_total_ms"] is None
    assert a["cache_reuse_rate"] is None
    assert a["requests_per_minute"] == 0


def test_reopening_recovers_the_state(new, clock) -> None:
    """After reopening the file, the aggregates and the rollup point continue from the database."""
    r = new()
    r.record_request(_request(duration_ms=1234.0))
    for s in range(180):
        r.publish("cpu_pct", 5.0, START + s)
    clock.now = START + 200
    r.close()
    r2 = new()
    assert r2.snapshot()["aggregates"]["p95_total_ms"] == 1234.0
    assert r2._minute_done == START + 180
    assert len(r2.requests()) == 1


def test_input_validation(new) -> None:
    """Invalid input raises instead of being replaced by a default."""
    r = new()
    with pytest.raises(TypeError):
        r.publish("cpu_pct", None)
    with pytest.raises(ValueError):
        r.publish("cpu_pct", float("nan"))
    with pytest.raises(ValueError):
        r.publish("", 1.0)
    with pytest.raises(KeyError):
        r.record_request({"status": 200, "prompt": 1})
    with pytest.raises(TypeError):
        r.record_request(_request(prompt="1000"))
    with pytest.raises(ValueError):
        r.requests(limit=0)


def test_concurrency(new, clock, query_value) -> None:
    """Eight threads publishing while another one flushes and reads lose no sample."""
    r = new()
    clock.now = START + 10_000
    stop = threading.Event()

    def produce(index: int) -> None:
        """Publish 2000 samples and 20 requests.

        @param index Index of the thread.
        """
        for i in range(2000):
            r.publish("decode_tok_s", 1.0, START + i)
            if i % 100 == 0:
                r.record_request(_request(output=index))

    def flush() -> None:
        """Flush and read until the producers finish."""
        while not stop.is_set():
            r.flush()
            r.requests(10)
            r.token_ratio()

    producers = [threading.Thread(target=produce, args=(k,)) for k in range(8)]
    flusher = threading.Thread(target=flush)
    flusher.start()
    for p in producers:
        p.start()
    for p in producers:
        p.join()
    stop.set()
    flusher.join()
    r.flush()
    assert query_value("SELECT SUM(count) FROM samples_second") == (8 * 2000,)
    assert query_value("SELECT COUNT(*) FROM requests") == (8 * 20,)


def test_writer_thread(path, query_value) -> None:
    """The thread writes by itself and `close()`, which is idempotent, writes the rest."""
    r = Registry(path, write_interval_s=0.05)
    r.publish("cpu_pct", 1.0)
    r.record_request(_request())
    limit = time.monotonic() + 5
    while query_value("SELECT COUNT(*) FROM requests") == (0,) and time.monotonic() < limit:
        time.sleep(0.02)
    assert query_value("SELECT COUNT(*) FROM requests") == (1,)
    r.publish("cpu_pct", 2.0)
    r.close()
    r.close()
    assert query_value("SELECT SUM(count) FROM samples_second") == (2.0,)
