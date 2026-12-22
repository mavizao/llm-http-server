"""Shared helpers of the server tests: fake engine, fake registry, live server and a small PDF writer.

@package tests.support
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from llm_http_server.contract import Capabilities, Brand, Engine, NoSwitch
from llm_http_server.core.security import Policy
from llm_http_server.core.server import InferenceServer, create_server

BRAND = Brand(name="TESTBRAND", letter="T", storage_prefix="testbrand", extension_key="x_testbrand",
              token_variables=("TESTBRAND_TOKEN",))


class FakeEngine(Engine):
    """Engine with a delay per event that records concurrency, order and early closing."""

    def __init__(self, text_events: int = 3, delay_s: float = 0.05) -> None:
        """Configure the fake engine.

        @param text_events `text` events of each generation.
        @param delay_s Wait before each of them.
        """
        self.capabilities = Capabilities(slots=1, max_context=131072)
        self.text_events = text_events
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.active_requests = 0
        self.max_active = 0
        self.order: list[str] = []
        self.closed_ids: list[str] = []
        self.previous_refusal: Exception | None = None

    def check_request(self, request: dict) -> None:
        """Accept the request, or raise `previous_refusal`."""
        if self.previous_refusal is not None:
            raise self.previous_refusal

    def count_tokens(self, request: dict) -> int:
        """Count words as tokens."""
        return sum(len(m["content"].split()) for m in request["messages"])

    def generate(self, request: dict) -> Iterator[dict]:
        """Yield the events of the contract, recording an early close in `closed_ids`."""
        with self.lock:
            self.active_requests += 1
            self.max_active = max(self.max_active, self.active_requests)
            self.order.append(request["id"])
        completed = False
        try:
            yield {"type": "start", "id": request["id"], "prompt_tokens": 10, "reused_tokens": 2}
            yield {"type": "phase", "phase": "generating"}
            for index in range(self.text_events):
                time.sleep(self.delay_s)
                yield {"type": "text", "delta": f"t{index} "}
            completed = True
            yield {"type": "end", "reason": "end_turn", "output_tokens": self.text_events,
                   "metrics": {"decode_tok_s": 45.0, "prefill_tok_s": 1500.0, "ttft_ms": 12.0, "mtp_acceptance": 0.7,
                               "duration_ms": 99.0}}
        finally:
            with self.lock:
                self.active_requests -= 1
                if not completed:
                    self.closed_ids.append(request["id"])

    def state(self) -> dict:
        """Return a fixed idle state."""
        return {"state": "idle", "context_used": 0, "max_context": 131072, "model": "test-model",
                "current_request": None}


class FakeRegistry:
    """Registry that keeps what it receives in lists."""

    def __init__(self) -> None:
        """Create the empty lists."""
        self.lock = threading.Lock()
        self.published: list[tuple[str, float]] = []
        self.rows: list[dict] = []

    def publish(self, name: str, value: float, instant: float | None = None) -> None:
        """Keep a metric."""
        with self.lock:
            self.published.append((name, value))

    def record_request(self, row: dict) -> None:
        """Keep a request line."""
        with self.lock:
            self.rows.append(row)

    def snapshot(self) -> dict:
        """Return the last value of each metric."""
        with self.lock:
            return dict(self.published)

    def history(self, window: str) -> dict:
        """Echo the window."""
        return {"window": window}

    def requests(self, limit: int = 50) -> list[dict]:
        """Return the last lines."""
        with self.lock:
            return self.rows[-limit:]

    def token_ratio(self) -> dict:
        """Return fixed totals."""
        return {"since_load": {"generated": 1, "new_prefill": 2, "cached": 3}}


@contextmanager
def running_server(engine: Engine, registry: Any, **options: Any) -> Iterator[InferenceServer]:
    """Run a server on a free loopback port while the `with` block lasts.

    @param engine Engine.
    @param registry Registry.
    @param options Extra arguments of `create_server`.
    @return Context manager that gives the server.
    """
    arguments = {"switch": NoSwitch(), "brand": BRAND, "policy": Policy.create("127.0.0.1"), "quiet": True,
                 "metrics_interval_s": 0.05, **options}
    server = create_server("127.0.0.1", 0, engine=engine, registry=registry, **arguments)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def http_request(server: InferenceServer, method: str, path: str, body: Any = None,
                 headers: dict[str, str] | None = None, raw: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    """Make a request on a new connection.

    @param server Running server.
    @param method HTTP method.
    @param path Path with query.
    @param body JSON object, or None.
    @param headers Extra headers.
    @param raw Raw body, which wins over `body`.
    @return (status, lower-case headers, body).
    """
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    connection.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    response = connection.getresponse()
    content = response.read()
    connection.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, content


def make_pdf(pages: list[str]) -> bytes:
    """Write a valid PDF 1.4 with one line of text per page.

    @param pages Latin-1 text of each page.
    @return File bytes.
    """
    children = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{children}] /Count {len(pages)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for index, text in enumerate(pages):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n"
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * index} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{d:010d} 00000 n \n".encode() for d in offsets)
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode()
    return bytes(output)
