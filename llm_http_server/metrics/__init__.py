"""Metrics of the HTTP server.

Responsibilities:
- Group the metrics registry (`registry`: in-memory ring, SQLite history with rollups and dashboard aggregates).
- Group the system metrics collector (`collector`), which polls the readers of the engine and publishes to the registry,
  and the readers for Linux hosts (`linux_readers`).
- Group the per-second sampler of prefill and decode throughput (`live_throughput`), read by the dashboard SSE.

@package llm_http_server.metrics
@llmdoc No implicit import: callers import the submodule they need, so no module depends on another one at load time.
"""
