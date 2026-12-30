"""Metrics registry of the HTTP server: in-memory ring, SQLite history and dashboard aggregates.

Responsibilities:
- Receive samples (`publish`) and request rows (`record_request`) without blocking the engine path: both only
  touch in-memory structures under a short lock; a dedicated thread writes to SQLite in batches, one transaction per
  second.
- Keep a 120 s ring per metric name for `snapshot()` (last value and recent series).
- Persist in SQLite the raw 1 s samples (kept for 24 h), the 1 min rollup (7 days), the 1 h rollup (30 days) and the
  request table, with configurable retention.
- Answer the history (`history`) with a resolution chosen by the window, the request list, the token ratio (last hour,
  last 24 h and since the model load) and the dashboard aggregates (P95, requests per minute, cache, re-ingestion and
  MTP acceptance).
- Measure the storage (database size, rows per table and growth per day).

SQLite schema (databases with the older names are migrated when opened, by `llm_http_server.metrics.legacy`):
- `samples_second(name, t, total, count, maximum)`: one bucket per name and whole second.
- `samples_minute(...)` and `samples_hour(...)`: same columns, with `t` at the start of the bucket.
- `requests(id, time, status, prompt, reused, output, tok_s, duration_ms, ttft_ms, mtp_acceptance, extras)`.
- `database_size(t, bytes)`: one sample of the file size per hour, for the growth per day.

@package llm_http_server.metrics.registry
@llmdoc Thread-safe: a short memory lock for the engine path and a database lock for the batch writes and the
        reads (fixed order: database before memory). The clock is injectable (`clock`), so tests can simulate 30 days.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import sqlite3
import threading
import time
from typing import Callable

from . import legacy

_logger = logging.getLogger(__name__)

# History window -> (source table, bucket width in seconds, window length in seconds).
_WINDOWS = {
    "15m": ("samples_second", 5, 15 * 60),
    "1h": ("samples_second", 15, 3600),
    "6h": ("samples_minute", 60, 6 * 3600),
    "24h": ("samples_minute", 300, 24 * 3600),
    "7d": ("samples_minute", 1800, 7 * 86400),
    "30d": ("samples_hour", 7200, 30 * 86400),
}

_REQUIRED_FIELDS = ("status", "prompt", "reused", "output")
_OPTIONAL_FIELDS = ("tok_s", "duration_ms", "ttft_ms", "mtp_acceptance")
_REQUEST_FIELDS = ("time",) + _REQUIRED_FIELDS + _OPTIONAL_FIELDS
_TABLES = ("samples_second", "samples_minute", "samples_hour", "requests")

# Slack for late samples before the rollup of a minute is closed.
_ROLLUP_MARGIN_S = 2
_MAINTENANCE_INTERVAL_S = 60
_SIZE_INTERVAL_S = 3600


class Registry:
    """Metrics registry with an in-memory ring, batch writes to SQLite and dashboard aggregates.

    @llmdoc `publish` and `record_request` are cheap (memory only); the writer thread flushes every
            `write_interval_s`. With `automatic_writes=False` (tests) the caller runs `flush()`.
    """

    def __init__(
        self,
        path: str,
        clock: Callable[[], float] = time.time,
        ring_window_s: float = 120.0,
        raw_retention_s: int = 86400,
        minute_retention_s: int = 7 * 86400,
        hour_retention_s: int = 30 * 86400,
        request_retention_s: int = 30 * 86400,
        last_n: int = 100,
        write_interval_s: float = 1.0,
        automatic_writes: bool = True,
    ) -> None:
        """Open (or create) the database, load the state it needs and, if asked, start the writer thread.

        @param path Path of the SQLite file; the directory is created when missing.
        @param clock Function that returns the current time in Unix seconds.
        @param ring_window_s Length of the in-memory series per name, used by `snapshot()`.
        @param raw_retention_s Retention of the 1 s samples.
        @param minute_retention_s Retention of the 1 min rollup.
        @param hour_retention_s Retention of the 1 h rollup.
        @param request_retention_s Retention of the request table.
        @param last_n Number of recent requests used by the dashboard aggregates.
        @param write_interval_s Interval between transactions of the writer thread.
        @param automatic_writes True to start the writer thread; False to call `flush()` by hand.
        @throws ValueError A numeric parameter is not positive.
        @llmdoc Uses WAL mode and `check_same_thread=False`; every database operation runs under `_database_lock`.
        """
        for label, value in (
            ("ring_window_s", ring_window_s), ("raw_retention_s", raw_retention_s),
            ("minute_retention_s", minute_retention_s), ("hour_retention_s", hour_retention_s),
            ("request_retention_s", request_retention_s), ("last_n", last_n),
            ("write_interval_s", write_interval_s),
        ):
            if not value > 0:
                raise ValueError(f"{label} must be positive, got {value!r}")

        self._path = path
        self._clock = clock
        self._ring_window_s = float(ring_window_s)
        self._retention = {
            "samples_second": int(raw_retention_s),
            "samples_minute": int(minute_retention_s),
            "samples_hour": int(hour_retention_s),
            "requests": int(request_retention_s),
        }
        self._last_n = int(last_n)
        self._write_interval_s = float(write_interval_s)

        self._memory_lock = threading.Lock()
        self._database_lock = threading.Lock()

        # In-memory state (guarded by _memory_lock).
        self._rings: dict[str, collections.deque] = {}
        self._pending_samples: dict[tuple[str, int], list[float]] = {}
        self._pending_requests: list[dict] = []
        self._recent: collections.deque = collections.deque(maxlen=self._last_n)
        self._last_minute_ends: list[float] = []
        self._loaded_at = float(clock())
        self._storage: dict | None = None
        self._last_error: str | None = None

        # Maintenance state (guarded by _database_lock).
        self._minute_done: int | None = None
        self._hour_done: int | None = None
        self._seconds_to_roll: set[int] = set()
        self._last_maintenance = -math.inf
        self._last_size_sample = -math.inf

        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._create_schema()
        self._load_state()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if automatic_writes:
            self._thread = threading.Thread(target=self._write_loop, name="llm-http-server-metrics-writer", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ main interface

    def publish(self, name: str, value: float, instant: float | None = None) -> None:
        """Publish one sample of a metric.

        @param name Internal metric name.
        @param value Finite number.
        @param instant Time of the sample in Unix seconds; None uses the clock.
        @throws TypeError The name is not a string or the value is not a number.
        @throws ValueError The name is empty or the value is not finite.
        @llmdoc Hot path: memory only. Adds to the pending bucket (name, second) and to the ring.
        """
        if not isinstance(name, str):
            raise TypeError(f"metric name must be a string, got {type(name).__name__}")
        if not name:
            raise ValueError("empty metric name")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"value of {name} must be a number, got {type(value).__name__}")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"value of {name} is not finite: {value!r}")
        t = float(self._clock()) if instant is None else float(instant)
        second = int(math.floor(t))
        with self._memory_lock:
            ring = self._rings.get(name)
            if ring is None:
                ring = self._rings[name] = collections.deque()
            ring.append((t, value))
            limit = t - self._ring_window_s
            while ring and ring[0][0] < limit:
                ring.popleft()
            bucket = self._pending_samples.get((name, second))
            if bucket is None:
                self._pending_samples[(name, second)] = [value, 1.0, value]
            else:
                bucket[0] += value
                bucket[1] += 1.0
                if value > bucket[2]:
                    bucket[2] = value

    def record_request(self, row: dict) -> None:
        """Record a finished (or failed) request.

        @param row Dictionary with `status`, `prompt`, `reused` and `output` (required); `time` (default: the
               clock); `tok_s`, `duration_ms`, `ttft_ms` and `mtp_acceptance` (optional, may be None); and `reingestion`
               (optional bool, stated by the engine). Any other key (`id`, `model`, `reason`, the sampling fields
               `temperature`, `top_p`, `top_k`, `min_p`...) is stored in `extras` and comes back in
               `requests()`.
        @throws KeyError A required field is missing.
        @throws TypeError A numeric field is not a number, or an extra value is not JSON serializable.
        @throws ValueError `time` is not finite, or an integer field does not fit in the database.
        @llmdoc Hot path: memory only. The row enters the pending queue and the recent aggregates. Every value is
                checked here, because a bad one would make every later write fail. The request ends now, whatever its
                `duration_ms`: an engine may leave its setup time out of it.
        """
        normal = self._normalize_request(row)
        end = float(self._clock())
        with self._memory_lock:
            self._pending_requests.append(normal)
            self._recent.append(normal)
            self._last_minute_ends.append(end)

    def snapshot(self) -> dict:
        """Return the current snapshot for the dashboard SSE.

        @return `{"now": t, "metrics": {name: {"last": v, "timestamp": t, "series": [[t, v], ...]}},
                "aggregates": {...}, "storage": {...} | None, "write_error": str | None}`. The series covers the
                last `ring_window_s`; `aggregates` comes from `_aggregates()`; `storage` is the last measurement of
                the maintenance, renewed every minute.
        @llmdoc Memory only, never touches the database. Safe to call every second.
        """
        now = float(self._clock())
        limit = now - self._ring_window_s
        with self._memory_lock:
            metrics = {}
            for name, ring in self._rings.items():
                while ring and ring[0][0] < limit:
                    ring.popleft()
                if not ring:
                    continue
                last_t, last_v = ring[-1]
                metrics[name] = {
                    "last": last_v,
                    "timestamp": last_t,
                    "series": [[t, v] for t, v in ring],
                }
            aggregates = self._aggregates(now)
            storage = dict(self._storage) if self._storage is not None else None
            error = self._last_error
        return {
            "now": now,
            "metrics": metrics,
            "aggregates": aggregates,
            "storage": storage,
            "write_error": error,
        }

    def history(self, window: str) -> dict:
        """Return the history of a window, aggregated in buckets.

        @param window One of `15m`, `1h`, `6h`, `24h`, `7d`, `30d`.
        @return `{name: [[bucket_start, average, maximum], ...]}` in time order. The window decides the resolution: 15m
                (5 s buckets) and 1h (15 s) read the 1 s samples; 6h (1 min), 24h (5 min) and 7d (30 min) read the 1 min
                rollup; 30d (2 h) reads the 1 h rollup. Samples not written yet (less than 1 s old) and minutes or hours
                still open are left out.
        @throws ValueError Unknown window.
        @llmdoc The average is weighted by the sample count.
        """
        if window not in _WINDOWS:
            raise ValueError(f"unknown window {window!r}; use one of {', '.join(_WINDOWS)}")
        table, bucket, duration = _WINDOWS[window]
        start_time = int(math.floor(float(self._clock()) - duration))
        sql = (
            f"SELECT name, (t / {bucket}) * {bucket} AS b, SUM(total) / SUM(count), MAX(maximum) "
            f"FROM {table} WHERE t >= ? GROUP BY name, b ORDER BY name, b"
        )
        result: dict[str, list] = {}
        with self._database_lock:
            for name, b, mean, maximum in self._connection.execute(sql, (start_time,)):
                result.setdefault(name, []).append([b, mean, maximum])
        return result

    def requests(self, limit: int = 50, model: str | None = None) -> list[dict]:
        """Return the most recent requests, newest first.

        @param limit Maximum number of rows.
        @param model Optional model identifier filter; None returns requests of all models.
        @return Rows with the fields given to `record_request`, extras included.
        @throws ValueError The limit is not a positive integer.
        @llmdoc Joins the pending rows with the database under both locks, so no row is duplicated.
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        columns = ", ".join(_REQUEST_FIELDS)
        if model is None:
            with self._database_lock:
                with self._memory_lock:
                    pending = [dict(r) for r in reversed(self._pending_requests[-limit:])]
                remaining = limit - len(pending)
                rows = []
                if remaining > 0:
                    rows = self._connection.execute(
                        f"SELECT {columns}, extras FROM requests ORDER BY id DESC LIMIT ?", (remaining,)
                    ).fetchall()
            output = pending
            for row in rows:
                record = dict(zip(_REQUEST_FIELDS, row[:-1]))
                if row[-1]:
                    record.update(json.loads(row[-1]))
                output.append(record)
            return output

        with self._database_lock:
            with self._memory_lock:
                output = [dict(r) for r in reversed(self._pending_requests) if r.get("model") == model][:limit]
            remaining = limit - len(output)
            if remaining > 0:
                cursor = self._connection.execute(f"SELECT {columns}, extras FROM requests ORDER BY id DESC")
                for row in cursor:
                    extras = json.loads(row[-1]) if row[-1] else {}
                    if extras.get("model") != model:
                        continue
                    record = dict(zip(_REQUEST_FIELDS, row[:-1]))
                    record.update(extras)
                    output.append(record)
                    if len(output) >= limit:
                        break
        return output

    def token_ratio(self) -> dict:
        """Return how the tokens split between generated, newly prefilled and cached.

        @return `{"last_hour": {...}, "last_24h": {...}, "since_load": {...}, "loaded_at": t}`. Each period has
                `generated` (sum of `output`), `new_prefill` (sum of `prompt - reused`), `cached` (sum of
                `reused`) and `requests`. The load time is the creation of the registry or the last
                `mark_load()`.
        @llmdoc Adds the database and the pending rows under both locks, so no row is lost or counted twice.
        """
        now = float(self._clock())
        with self._memory_lock:
            loaded_at = self._loaded_at
        periods = {"last_hour": now - 3600, "last_24h": now - 86400, "since_load": loaded_at}
        result: dict = {"loaded_at": loaded_at}
        with self._database_lock:
            with self._memory_lock:
                pending = list(self._pending_requests)
            for label, since in periods.items():
                generated, new, cache, n = self._connection.execute(
                    "SELECT COALESCE(SUM(output), 0), COALESCE(SUM(prompt - reused), 0), "
                    "COALESCE(SUM(reused), 0), COUNT(*) FROM requests WHERE time >= ?",
                    (since,),
                ).fetchone()
                for r in pending:
                    if r["time"] >= since:
                        generated += r["output"]
                        new += r["prompt"] - r["reused"]
                        cache += r["reused"]
                        n += 1
                result[label] = {"generated": generated, "new_prefill": new, "cached": cache, "requests": n}
        return result

    # ------------------------------------------------------------------ maintenance interface

    def mark_load(self, instant: float | None = None) -> None:
        """Mark when the model was loaded, the start of the `since_load` period of `token_ratio()`.

        @param instant Time of the load; None uses the clock.
        @llmdoc For an engine that reloads the model without recreating the registry.
        """
        t = float(self._clock()) if instant is None else float(instant)
        with self._memory_lock:
            self._loaded_at = t

    def storage(self) -> dict:
        """Measure the storage now, without waiting for the maintenance.

        @return `{"bytes": int, "rows": {table: int}, "growth_bytes_per_day": float | None,
                "rows_last_24h": {table: int}, "retention_s": {table: int}, "measured_at": t}`. The growth per day is
                None until the samples of the file size span at least 1 h.
        @llmdoc Also refreshes the value shown by `snapshot()`.
        """
        with self._database_lock:
            measure = self._measure_storage(float(self._clock()))
        with self._memory_lock:
            self._storage = measure
        return dict(measure)

    def flush(self) -> None:
        """Write the pending data in one transaction and run the maintenance that is due (rollup, retention, size).

        @throws sqlite3.Error The write failed; the pending data goes back to the queue.
        """
        with self._database_lock:
            self._flush_locked()

    def close(self) -> None:
        """Stop the writer thread, write what is pending and close the database.

        @llmdoc Idempotent; the registry must not be used afterwards.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._database_lock:
            if self._connection is None:
                return
            self._flush_locked()
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "Registry":
        """Allow the registry in a `with` block.

        @return The registry itself.
        """
        return self

    def __exit__(self, *exception) -> None:
        """Close the registry at the end of the `with` block.

        @param exception Type, value and traceback of the exception, if any.
        """
        self.close()

    # ------------------------------------------------------------------ internals

    def _create_schema(self) -> None:
        """Create the missing tables and indexes, turn WAL mode on and migrate the rows of an older schema."""
        c = self._connection
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        for table in ("samples_second", "samples_minute", "samples_hour"):
            c.execute(
                f"CREATE TABLE IF NOT EXISTS {table} (name TEXT NOT NULL, t INTEGER NOT NULL, total REAL NOT NULL, "
                f"count REAL NOT NULL, maximum REAL NOT NULL, PRIMARY KEY (name, t)) WITHOUT ROWID"
            )
            c.execute(f"CREATE INDEX IF NOT EXISTS {table}_t ON {table}(t)")
        c.execute(
            "CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY AUTOINCREMENT, time REAL NOT NULL, "
            "status INTEGER NOT NULL, prompt INTEGER NOT NULL, reused INTEGER NOT NULL, output INTEGER NOT NULL, "
            "tok_s REAL, duration_ms REAL, ttft_ms REAL, mtp_acceptance REAL, extras TEXT)"
        )
        c.execute("CREATE INDEX IF NOT EXISTS requests_time ON requests(time)")
        c.execute("CREATE TABLE IF NOT EXISTS database_size (t INTEGER PRIMARY KEY, bytes INTEGER NOT NULL)")
        if legacy.migrate(c):
            _logger.info("migrated %s to the current schema", self._path)

    def _load_state(self) -> None:
        """Recover from the database how far the rollups went and the last requests used by the aggregates.

        @llmdoc Lets the server restart without losing the aggregates or redoing the rollups.
        """
        c = self._connection
        (last_minute,) = c.execute("SELECT MAX(t) FROM samples_minute").fetchone()
        if last_minute is not None:
            self._minute_done = int(last_minute) + 60
        else:
            (first,) = c.execute("SELECT MIN(t) FROM samples_second").fetchone()
            self._minute_done = None if first is None else (int(first) // 60) * 60
        (last_hour,) = c.execute("SELECT MAX(t) FROM samples_hour").fetchone()
        if last_hour is not None:
            self._hour_done = int(last_hour) + 3600
        else:
            (first,) = c.execute("SELECT MIN(t) FROM samples_minute").fetchone()
            self._hour_done = None if first is None else (int(first) // 3600) * 3600
        columns = ", ".join(_REQUEST_FIELDS)
        rows = c.execute(
            f"SELECT {columns}, extras FROM requests ORDER BY id DESC LIMIT ?", (self._last_n,)
        ).fetchall()
        for row in reversed(rows):
            record = dict(zip(_REQUEST_FIELDS, row[:-1]))
            if row[-1]:
                record.update(json.loads(row[-1]))
            self._recent.append(record)

    def _normalize_request(self, row: dict) -> dict:
        """Validate and normalize a request row.

        @param row Row given to `record_request`.
        @return Copy with `time` filled in and the numbers converted.
        @throws KeyError A required field is missing.
        @throws TypeError The row is not a dictionary, a numeric field is not a number or an extra value is not
                JSON serializable.
        @throws ValueError `time` is not finite, or an integer field does not fit in the database.
        """
        if not isinstance(row, dict):
            raise TypeError(f"request row must be a dict, got {type(row).__name__}")
        missing_fields = [c for c in _REQUIRED_FIELDS if c not in row]
        if missing_fields:
            raise KeyError(f"request row missing {', '.join(missing_fields)}")
        normal = dict(row)
        normal["time"] = float(self._clock()) if row.get("time") is None else self._number("time", row["time"])
        if not math.isfinite(normal["time"]):
            raise ValueError(f"time is not finite: {normal['time']!r}")
        for field in _REQUIRED_FIELDS:
            normal[field] = int(self._number(field, row[field]))
            if abs(normal[field]) >= 2 ** 63:
                raise ValueError(f"{field} does not fit in the database: {normal[field]}")
        for field in _OPTIONAL_FIELDS:
            value = row.get(field)
            normal[field] = None if value is None else self._number(field, value)
        if "reingestion" in row and not isinstance(row["reingestion"], bool):
            raise TypeError(f"reingestion must be a bool, got {type(row['reingestion']).__name__}")
        if "model" in normal:
            if normal["model"] is None:
                del normal["model"]
            elif not isinstance(normal["model"], str):
                raise TypeError(f"model must be a string, got {type(normal['model']).__name__}")
        json.dumps({k: v for k, v in normal.items() if k not in _REQUEST_FIELDS})
        return normal

    @staticmethod
    def _number(field: str, value) -> float:
        """Convert a numeric value, refusing anything that is not a number.

        @param field Field name, for the error message.
        @param value Received value.
        @return The value as a float.
        @throws TypeError Not a number (bool is refused too).
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"field {field} must be a number, got {type(value).__name__}")
        return float(value)

    def _aggregates(self, now: float) -> dict:
        """Compute the dashboard aggregates over the last N requests (the caller holds the memory lock).

        @param now Current time.
        @return `{"sample_count": n, "p95_total_ms", "p95_ttft_ms", "requests_per_minute", "cache_reuse_rate",
                "reingestion_rate", "mtp_acceptance_mean"}`, each value None when there is no data for it. The cache
                reuse rate is sum(reused) / sum(prompt). The re-ingestion rate is the share of the requests with
                a prompt that read the whole prompt again (`reingestion` from the engine, or `reused == 0` when it
                is absent).
        @llmdoc Requests per minute count every request that finished in the last minute, without the limit of N.
        """
        self._last_minute_ends = [end for end in self._last_minute_ends if end >= now - 60.0]
        recent = list(self._recent)
        prompt_sum = sum(r["prompt"] for r in recent)
        cache_sum = sum(r["reused"] for r in recent)
        with_prompt = [r for r in recent if r["prompt"] > 0]
        reingestions = sum(1 for r in with_prompt if r.get("reingestion", r["reused"] == 0))
        mtp = [r["mtp_acceptance"] for r in recent if r["mtp_acceptance"] is not None]
        return {
            "sample_count": len(recent),
            "p95_total_ms": _p95([r["duration_ms"] for r in recent if r["duration_ms"] is not None]),
            "p95_ttft_ms": _p95([r["ttft_ms"] for r in recent if r["ttft_ms"] is not None]),
            "requests_per_minute": sum(1 for end in self._last_minute_ends if end <= now),
            "cache_reuse_rate": cache_sum / prompt_sum if prompt_sum > 0 else None,
            "reingestion_rate": reingestions / len(with_prompt) if with_prompt else None,
            "mtp_acceptance_mean": sum(mtp) / len(mtp) if mtp else None,
        }

    def _write_loop(self) -> None:
        """Flush at every interval until `close()`.

        @llmdoc A write failure goes to the log and to `write_error` of `snapshot()`; the pending data returns to
                the queue and is tried again in the next cycle.
        """
        while not self._stop.wait(self._write_interval_s):
            try:
                self.flush()
            except Exception:  # the thread has to survive: nobody would write the next samples
                _logger.exception("failed to write metrics to %s", self._path)

    def _flush_locked(self) -> None:
        """Write the pending data and run the maintenance (the caller holds the database lock).

        @throws sqlite3.Error The write, the rollup or the maintenance failed.
        @llmdoc One transaction for samples and requests; rollups, retention and size run right after it. Data goes
                back to the queue only when its own transaction failed: after the commit, a later failure must not
                write it twice. The seconds still to roll up are kept until a rollup succeeds.
        """
        with self._memory_lock:
            samples = self._pending_samples
            requests = self._pending_requests
            self._pending_samples = {}
            self._pending_requests = []
        now = float(self._clock())
        c = self._connection
        try:
            if samples or requests:
                c.execute("BEGIN")
                c.executemany(
                    "INSERT INTO samples_second (name, t, total, count, maximum) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(name, t) DO UPDATE SET total = total + excluded.total, "
                    "count = count + excluded.count, maximum = MAX(maximum, excluded.maximum)",
                    [(n, t, b[0], b[1], b[2]) for (n, t), b in samples.items()],
                )
                c.executemany(
                    "INSERT INTO requests (time, status, prompt, reused, output, tok_s, duration_ms, "
                    "ttft_ms, mtp_acceptance, extras) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self._database_row(r) for r in requests],
                )
                c.execute("COMMIT")
                self._seconds_to_roll.update(t for (_, t) in samples)
                samples, requests = {}, []
            self._roll_up(now, self._seconds_to_roll)
            self._seconds_to_roll.clear()
            if now - self._last_maintenance >= _MAINTENANCE_INTERVAL_S:
                self._keep(now)
                self._last_maintenance = now
        except Exception as error:
            if c.in_transaction:
                c.execute("ROLLBACK")
            with self._memory_lock:
                for key, bucket in samples.items():
                    current = self._pending_samples.get(key)
                    if current is None:
                        self._pending_samples[key] = bucket
                    else:
                        current[0] += bucket[0]
                        current[1] += bucket[1]
                        current[2] = max(current[2], bucket[2])
                self._pending_requests[:0] = requests
                self._last_error = f"{type(error).__name__}: {error}"
            raise
        with self._memory_lock:
            self._last_error = None

    @staticmethod
    def _database_row(r: dict) -> tuple:
        """Convert a normalized request into the tuple of the INSERT.

        @param r Normalized request.
        @return Tuple in column order, with the extra keys as JSON (or None).
        @llmdoc The JSON is pure ASCII: SQLite refuses the lone surrogates a client can send in a text.
        """
        extras = {k: v for k, v in r.items() if k not in _REQUEST_FIELDS}
        return tuple(r[c] for c in _REQUEST_FIELDS) + (json.dumps(extras) if extras else None,)

    def _roll_up(self, now: float, written_seconds: set[int]) -> None:
        """Close the 1 min and 1 h rollups that are due and redo the buckets hit by late samples.

        @param now Current time.
        @param written_seconds Seconds of the samples written since the last rollup that succeeded.
        @llmdoc A minute closes when `now` passes its end plus a slack of 2 s; an hour closes when all of its minutes
                did. A late sample (before the closed point, within the raw retention) recomputes its minute and hour.
                The closed points only advance after the commit, so a failure rolls the same period up again.
        """
        c = self._connection
        minute_limit = (int(math.floor(now - _ROLLUP_MARGIN_S)) // 60) * 60
        if self._minute_done is None:
            (first,) = c.execute("SELECT MIN(t) FROM samples_second").fetchone()
            self._minute_done = minute_limit if first is None else min((int(first) // 60) * 60, minute_limit)
        raw_floor = now - self._retention["samples_second"]
        minutes_to_redo = sorted({
            (t // 60) * 60 for t in written_seconds if t < self._minute_done and t >= raw_floor
        })
        c.execute("BEGIN")
        try:
            minute_sql = (
                "INSERT OR REPLACE INTO samples_minute (name, t, total, count, maximum) "
                "SELECT name, (t / 60) * 60, SUM(total), SUM(count), MAX(maximum) FROM samples_second "
                "WHERE t >= ? AND t < ? GROUP BY name, (t / 60) * 60"
            )
            for m in minutes_to_redo:
                c.execute(minute_sql, (m, m + 60))
            minute_done = max(self._minute_done, minute_limit)
            if minute_done > self._minute_done:
                c.execute(minute_sql, (self._minute_done, minute_done))

            hour_limit = (minute_done // 3600) * 3600
            hour_done = self._hour_done
            if hour_done is None:
                (first,) = c.execute("SELECT MIN(t) FROM samples_minute").fetchone()
                hour_done = hour_limit if first is None else min((int(first) // 3600) * 3600, hour_limit)
            hours_to_redo = sorted({(m // 3600) * 3600 for m in minutes_to_redo if m < hour_done})
            hour_sql = (
                "INSERT OR REPLACE INTO samples_hour (name, t, total, count, maximum) "
                "SELECT name, (t / 3600) * 3600, SUM(total), SUM(count), MAX(maximum) FROM samples_minute "
                "WHERE t >= ? AND t < ? GROUP BY name, (t / 3600) * 3600"
            )
            for h in hours_to_redo:
                c.execute(hour_sql, (h, h + 3600))
            if hour_limit > hour_done:
                c.execute(hour_sql, (hour_done, hour_limit))
                hour_done = hour_limit
            c.execute("COMMIT")
            self._minute_done, self._hour_done = minute_done, hour_done
        except Exception:
            c.execute("ROLLBACK")
            raise

    def _keep(self, now: float) -> None:
        """Apply the retention of each table, sample the file size and renew the storage measurement.

        @param now Current time.
        @llmdoc Runs at most once per minute. The file size is stored once per hour and kept for the longest retention.
        """
        c = self._connection
        c.execute("BEGIN")
        try:
            for table in ("samples_second", "samples_minute", "samples_hour"):
                c.execute(f"DELETE FROM {table} WHERE t < ?", (int(now - self._retention[table]),))
            c.execute("DELETE FROM requests WHERE time < ?", (now - self._retention["requests"],))
            c.execute("DELETE FROM database_size WHERE t < ?", (int(now - max(self._retention.values())),))
            if now - self._last_size_sample >= _SIZE_INTERVAL_S:
                c.execute(
                    "INSERT OR REPLACE INTO database_size (t, bytes) VALUES (?, ?)",
                    (int(now), self._file_bytes()),
                )
                self._last_size_sample = now
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        measure = self._measure_storage(now)
        with self._memory_lock:
            self._storage = measure

    def _file_bytes(self) -> int:
        """Add the sizes of the database file and of its WAL, which holds part of the data between checkpoints.

        @return Size in bytes.
        """
        total = 0
        for suffix in ("", "-wal"):
            path = self._path + suffix
            if os.path.exists(path):
                total += os.path.getsize(path)
        return total

    def _measure_storage(self, now: float) -> dict:
        """Measure size, rows per table and growth per day (the caller holds the database lock).

        @param now Current time.
        @return Dictionary described in `storage()`.
        @llmdoc The growth compares the current size with the oldest sample of the last 7 days; with less than 1 h
                between them it is None instead of an extrapolation.
        """
        c = self._connection
        rows = {}
        last_24h = {}
        for table in _TABLES:
            column = "time" if table == "requests" else "t"
            (rows[table],) = c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            (last_24h[table],) = c.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} >= ?", (now - 86400,)
            ).fetchone()
        bytes_now = self._file_bytes()
        growth = None
        old = c.execute(
            "SELECT t, bytes FROM database_size WHERE t >= ? ORDER BY t LIMIT 1", (int(now - 7 * 86400),)
        ).fetchone()
        if old is not None and now - old[0] >= 3600:
            growth = (bytes_now - old[1]) * 86400.0 / (now - old[0])
        return {
            "bytes": bytes_now,
            "rows": rows,
            "rows_last_24h": last_24h,
            "growth_bytes_per_day": growth,
            "retention_s": dict(self._retention),
            "measured_at": now,
        }


def _p95(values: list[float]) -> float | None:
    """Compute the 95th percentile by the nearest-rank method.

    @param values Numeric values.
    @return The P95, or None for an empty list.
    """
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
