"""Tests for co-resident multi-model routing, fair GPU execution arbitration and LRU hot-loading.

@package tests.test_multi_engine_router
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from llm_http_server import app
from llm_http_server.contract import (
    MEDIA_TYPES,
    NoSwitch,
    OPTIONAL_PARAMETERS,
    STRUCTURED_OUTPUTS,
    Capabilities,
    Composition,
    Engine,
    Media,
    MediaBudget,
    ModelSwitchInProgress,
    ServerStopping,
)
from llm_http_server.core.keepalive import GenerationStream
from llm_http_server.core.queue import GenerationCancelledError, MultiplexedQueue
from llm_http_server.core.router_engine import (
    ArbitroExecucaoGPU,
    GPUExecutionArbiter,
    LeasedQueueProxy,
    ModelLoadError,
    ModelNotLoadedError,
    MultiEngineRouter,
    release_context_leases,
    resolve_context_engine,
)
from llm_http_server.core.security import Policy
from llm_http_server.core.server import APIRoutes, create_server
from llm_http_server.metrics.live_throughput import ThroughputSampler
from llm_http_server.metrics.registry import Registry
from support import BRAND, FakeEngine, FakeRegistry, http_request, running_server


class CoResidentStubEngine(Engine):
    """Test engine with configurable model identity, capabilities, concurrency barriers and health state."""

    def __init__(
        self,
        model_id: str,
        *,
        answer: str = "ok",
        token_multiplier: int = 1,
        delay_s: float = 0.0,
        reading_chunks: int = 1,
        slots: int = 2,
        max_context: int = 131072,
        raw_prompt: bool = True,
        max_logprobs: int = 5,
        thinking_efforts: tuple[str, ...] = ("xhigh", "medium", "low"),
    ) -> None:
        """Initialize the co-resident stub engine.

        @param model_id Canonical model identifier.
        @param answer Text yielded by `generate`.
        @param token_multiplier Factor applied in `count_tokens` to verify per-model routing.
        @param delay_s Sleep duration during decode (`text` emission).
        @param reading_chunks Number of `phase="reading"` events emitted before decode.
        @param slots Concurrent slot capacity of this model.
        @param max_context Context window per slot.
        @param raw_prompt True to support raw `/v1/completions` token IDs.
        @param max_logprobs Maximum logprobs supported by this model.
        @param thinking_efforts Supported reasoning efforts.
        """
        self.model_id = model_id
        self.answer = answer
        self.token_multiplier = token_multiplier
        self.delay_s = delay_s
        self.reading_chunks = reading_chunks
        self.capabilities = Capabilities(
            slots=slots,
            max_context=max_context,
            parameters=frozenset(OPTIONAL_PARAMETERS),
            thinking_efforts=thinking_efforts,
            raw_prompt=raw_prompt,
            max_logprobs=max_logprobs,
            thinking_history=True,
            structured_output=frozenset(STRUCTURED_OUTPUTS),
        )
        self.lock = threading.Lock()
        self.active_requests = 0
        self.max_active = 0
        self.completed_requests = 0
        self.shut_down_called = 0
        self.engine_state = "idle"
        self.in_decode_event = threading.Event()
        self.release_decode_event: threading.Event | None = None

    def check_request(self, request: dict[str, Any]) -> None:
        """Accept valid requests."""

    def count_tokens(self, request: dict[str, Any]) -> int:
        """Return a model-distinct token count."""
        messages = request.get("messages") or []
        words = sum(len(str(m.get("content", "")).split()) for m in messages)
        return max(1, words) * self.token_multiplier

    def generate(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Emit start, prefill chunks, decode deltas and end."""
        with self.lock:
            self.active_requests += 1
            self.max_active = max(self.max_active, self.active_requests)
        try:
            yield {"type": "start", "id": request["id"], "prompt_tokens": 12 * self.token_multiplier, "reused_tokens": 4}
            for step in range(self.reading_chunks):
                yield {"type": "phase", "phase": "reading", "progress": (step + 1) / max(1, self.reading_chunks)}
            yield {"type": "phase", "phase": "generating"}
            self.in_decode_event.set()
            if self.release_decode_event is not None:
                self.release_decode_event.wait(timeout=5.0)
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            yield {"type": "text", "delta": f"[{self.model_id}] {self.answer}"}
            with self.lock:
                self.completed_requests += 1
            yield {
                "type": "end",
                "reason": "end_turn",
                "output_tokens": 3,
                "metrics": {"decode_tok_s": 180.0, "prefill_tok_s": 1400.0, "ttft_ms": 10.0, "duration_ms": 25.0},
            }
        finally:
            with self.lock:
                self.active_requests -= 1

    def state(self) -> dict[str, Any]:
        """Return live state for this model."""
        with self.lock:
            active = self.active_requests
        current_state = self.engine_state if self.engine_state == "error" else ("generating" if active > 0 else "idle")
        return {
            "state": current_state,
            "context_used": active * 16,
            "max_context": self.capabilities.max_context,
            "current_request": None,
            "model": self.model_id,
            "model_name": self.model_id,
            "active_model": {"id": self.model_id, "name": self.model_id},
        }

    def shut_down(self) -> None:
        """Record engine shutdown."""
        with self.lock:
            self.shut_down_called += 1


def test_simultaneous_routing_across_openai_responses_and_anthropic(tmp_path) -> None:
    """OpenAI Chat, Completions, Responses and Anthropic Messages route concurrently across co-resident models."""
    eng_qwen = CoResidentStubEngine(
        "Qwen4-35B-A3B-fast",
        answer="qwen-reply",
        token_multiplier=2,
        delay_s=0.12,
        max_context=262144,
        thinking_efforts=("xhigh", "high", "low"),
    )
    eng_mistral = CoResidentStubEngine(
        "Mistral-5-Nano-fast",
        answer="mistral-reply",
        token_multiplier=5,
        delay_s=0.12,
        max_context=65536,
        max_logprobs=0,
        thinking_efforts=("max", "high", "low"),
    )
    router = MultiEngineRouter(
        engines={"Qwen4-35B-A3B-fast": eng_qwen, "Mistral-5-Nano-fast": eng_mistral},
        catalog_models=("Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast", "Qwen3.8-Flash-Next-fast"),
        aliases={"qwen4-fast": "Qwen4-35B-A3B-fast", "nemochonk-fast": "Mistral-5-Nano-fast"},
        auto_load_lru=False,
    )
    registry = Registry(str(tmp_path / "metrics.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            # Verify /v1/models lists all co-resident models with active=True, loaded=True.
            st_models, _, raw_models = http_request(server, "GET", "/v1/models")
            assert st_models == 200
            models_data = json.loads(raw_models)["data"]
            assert [m["id"] for m in models_data] == ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"]
            assert all(m["active"] is True and m["loaded"] is True for m in models_data)

            # Verify /api/state exposes loaded_models and capabilities_by_model dynamically.
            st_state, _, raw_state = http_request(server, "GET", "/api/state")
            assert st_state == 200
            state_json = json.loads(raw_state)
            assert state_json["loaded_models"] == ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"]
            assert set(state_json["capabilities_by_model"]) == {"Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"}
            assert state_json["capabilities_by_model"]["Qwen4-35B-A3B-fast"]["thinking_efforts"] == [
                "xhigh",
                "high",
                "low",
            ]
            assert state_json["capabilities_by_model"]["Mistral-5-Nano-fast"]["thinking_efforts"] == [
                "max",
                "high",
                "low",
            ]
            st_q_state, _, raw_q_state = http_request(server, "GET", "/api/state?model=Mistral-5-Nano-fast")
            assert st_q_state == 200
            assert json.loads(raw_q_state)["capabilities"]["thinking_efforts"] == ["max", "high", "low"]

            # Verify /api/metrics SSE carries loaded_models and capabilities_by_model inside state.
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
            conn.request("GET", "/api/metrics")
            resp = conn.getresponse()
            while not (line := resp.readline().decode()).startswith("data: "):
                pass
            sse_payload = json.loads(line[6:])
            conn.close()
            assert sse_payload["state"]["loaded_models"] == ["Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"]
            assert set(sse_payload["state"]["capabilities_by_model"]) == {"Qwen4-35B-A3B-fast", "Mistral-5-Nano-fast"}

            # Verify /v1/messages/count_tokens resolves per-model tokenizer/engine.
            st_c1, _, raw_c1 = http_request(
                server,
                "POST",
                "/v1/messages/count_tokens",
                body={"model": "Qwen4-35B-A3B-fast", "messages": [{"role": "user", "content": "one two three"}]},
            )
            st_c2, _, raw_c2 = http_request(
                server,
                "POST",
                "/v1/messages/count_tokens",
                body={"model": "Mistral-5-Nano-fast", "messages": [{"role": "user", "content": "one two three"}]},
            )
            assert (st_c1, json.loads(raw_c1)["input_tokens"]) == (200, 6)
            assert (st_c2, json.loads(raw_c2)["input_tokens"]) == (200, 15)

            # Fire 4 simultaneous requests across OpenAI Chat, Legacy Completions, Responses and Anthropic Messages!
            results: dict[str, tuple[int, dict[str, Any]]] = {}
            both_active_observed = threading.Event()

            def monitor_overlap() -> None:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if eng_qwen.active_requests >= 1 and eng_mistral.active_requests >= 1:
                        both_active_observed.set()
                        return
                    time.sleep(0.005)

            def call_route(tag: str, path: str, payload: dict[str, Any]) -> None:
                status, _, data = http_request(server, "POST", path, body=payload)
                results[tag] = (status, json.loads(data))

            watcher = threading.Thread(target=monitor_overlap, daemon=True)
            watcher.start()
            threads = [
                threading.Thread(
                    target=call_route,
                    args=(
                        "openai_chat_qwen",
                        "/v1/chat/completions",
                        {"model": "Qwen4-35B-A3B-fast", "messages": [{"role": "user", "content": "hello qwen"}]},
                    ),
                ),
                threading.Thread(
                    target=call_route,
                    args=(
                        "anthropic_mistral",
                        "/v1/messages",
                        {
                            "model": "Mistral-5-Nano-fast",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "hello mistral"}],
                        },
                    ),
                ),
                threading.Thread(
                    target=call_route,
                    args=(
                        "responses_mistral",
                        "/v1/responses",
                        {"model": "nemochonk-fast", "input": "hello via responses"},
                    ),
                ),
                threading.Thread(
                    target=call_route,
                    args=(
                        "completions_qwen",
                        "/v1/completions",
                        {"model": "qwen4-fast", "prompt": "raw completion prompt"},
                    ),
                ),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)
            watcher.join(timeout=1.0)

            assert both_active_observed.is_set(), "Co-resident engines did not execute simultaneously!"
            assert results["openai_chat_qwen"][0] == 200
            assert results["openai_chat_qwen"][1]["model"] == "Qwen4-35B-A3B-fast"
            assert "[Qwen4-35B-A3B-fast] qwen-reply" in results["openai_chat_qwen"][1]["choices"][0]["message"]["content"]

            assert results["anthropic_mistral"][0] == 200
            assert results["anthropic_mistral"][1]["model"] == "Mistral-5-Nano-fast"
            assert "[Mistral-5-Nano-fast] mistral-reply" in results["anthropic_mistral"][1]["content"][0]["text"]

            assert results["responses_mistral"][0] == 200
            assert results["responses_mistral"][1]["model"] == "Mistral-5-Nano-fast"
            msg_items = [it for it in results["responses_mistral"][1]["output"] if it["type"] == "message"]
            assert "[Mistral-5-Nano-fast] mistral-reply" in msg_items[0]["content"][0]["text"]

            assert results["completions_qwen"][0] == 200
            assert results["completions_qwen"][1]["model"] == "Qwen4-35B-A3B-fast"
            assert "[Qwen4-35B-A3B-fast] qwen-reply" in results["completions_qwen"][1]["choices"][0]["text"]

            # Verify SQLite Registry persisted "model" in extras for every request (both before and after flush).
            registry.flush()
            recorded = registry.requests(limit=10)
            assert len(recorded) == 4
            assert sorted(r["model"] for r in recorded) == [
                "Mistral-5-Nano-fast",
                "Mistral-5-Nano-fast",
                "Qwen4-35B-A3B-fast",
                "Qwen4-35B-A3B-fast",
            ]
            assert len(registry.requests(limit=10, model="Mistral-5-Nano-fast")) == 2
            assert len(registry.requests(limit=10, model="Qwen4-35B-A3B-fast")) == 2
    finally:
        registry.close()


def test_health_aggregates_per_model_and_404_when_auto_load_off(tmp_path) -> None:
    """`/health` reports per-model health and unloaded cataloged models return 404 when `--auto-load-lru` is off."""
    eng_a = CoResidentStubEngine("Model-A")
    eng_b = CoResidentStubEngine("Model-B")
    router = MultiEngineRouter(
        engines={"Model-A": eng_a, "Model-B": eng_b},
        catalog_models=("Model-A", "Model-B", "Model-C"),
        auto_load_lru=False,
    )
    registry = Registry(str(tmp_path / "metrics.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            st_ok, _, raw_ok = http_request(server, "GET", "/health")
            body_ok = json.loads(raw_ok)
            assert st_ok == 200
            assert body_ok["status"] == "ok"
            assert body_ok["models"]["Model-A"]["status"] == "ok"
            assert body_ok["models"]["Model-B"]["status"] == "ok"

            # Put Model-B into error: /health returns 503 while still reporting Model-A ok and Model-B error.
            eng_b.engine_state = "error"
            st_err, _, raw_err = http_request(server, "GET", "/health")
            body_err = json.loads(raw_err)
            assert st_err == 503
            assert body_err["models"]["Model-A"]["status"] == "ok"
            assert body_err["models"]["Model-B"]["status"] == "error"
            assert "Model-B" in body_err["error"]["message"]
            eng_b.engine_state = "idle"

            # Requesting cataloged unloaded Model-C returns clear 404 across all APIs when auto_load_lru=False.
            for path, payload in (
                ("/v1/chat/completions", {"model": "Model-C", "messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/completions", {"model": "Model-C", "prompt": "hi"}),
                ("/v1/responses", {"model": "Model-C", "input": "hi"}),
                ("/v1/messages", {"model": "Model-C", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/messages/count_tokens", {"model": "Model-C", "messages": [{"role": "user", "content": "hi"}]}),
            ):
                status, _, raw = http_request(server, "POST", path, body=payload)
                err_json = json.loads(raw)
                assert status == 404, (path, err_json)
                text = json.dumps(err_json)
                assert "Model-C" in text and "not currently loaded" in text
    finally:
        registry.close()


def test_auto_load_lru_eviction_protects_in_flight_models_and_api_load_unload(tmp_path) -> None:
    """`--auto-load-lru` evicts only idle LRU models (`in_flight == 0`) and never evicts busy (`in_flight > 0`) ones."""
    instances: dict[str, CoResidentStubEngine] = {
        "Model-A": CoResidentStubEngine("Model-A", answer="from-A"),
        "Model-B": CoResidentStubEngine("Model-B", answer="from-B"),
        "Model-C": CoResidentStubEngine("Model-C", answer="from-C"),
        "Model-D": CoResidentStubEngine("Model-D", answer="from-D"),
    }
    evicted_log: list[str] = []

    def load_cb(model_id: str) -> Engine:
        return instances[model_id]

    def unload_cb(model_id: str, _raw: Engine) -> None:
        evicted_log.append(model_id)

    router = MultiEngineRouter(
        engines={"Model-A": instances["Model-A"], "Model-B": instances["Model-B"]},
        catalog_models=("Model-A", "Model-B", "Model-C", "Model-D"),
        auto_load_lru=True,
        max_loaded_models=2,
        loader=load_cb,
        unloader=unload_cb,
    )
    registry = Registry(str(tmp_path / "metrics.sqlite"), automatic_writes=False)
    local_headers = {"X-Local-Request": "1"}
    try:
        with running_server(router, registry) as server:
            # Touch Model-B so Model-A becomes the oldest in LRU order.
            st_b, _, _ = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-B", "messages": [{"role": "user", "content": "touch B"}]},
            )
            assert st_b == 200

            # Hold an active in-flight generation on Model-A (the oldest LRU model: in_flight == 1!).
            gate_a = threading.Event()
            instances["Model-A"].release_decode_event = gate_a
            instances["Model-A"].in_decode_event.clear()
            result_a: dict[str, Any] = {}

            def run_long_a() -> None:
                st, _, data = http_request(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "Model-A", "messages": [{"role": "user", "content": "keep A busy"}]},
                )
                result_a["status"] = st
                result_a["body"] = json.loads(data)

            thread_a = threading.Thread(target=run_long_a)
            thread_a.start()
            assert instances["Model-A"].in_decode_event.wait(timeout=5.0)

            # POST /api/model/unload on busy Model-A MUST be refused with 409!
            st_un_busy, _, raw_un_busy = http_request(
                server, "POST", "/api/model/unload", body={"model": "Model-A"}, headers=local_headers
            )
            assert st_un_busy == 409
            assert "in flight" in json.loads(raw_un_busy)["error"]

            # Now request unloaded Model-C! Model-A is oldest LRU, BUT has in_flight == 1 (PROTECTED!).
            # Router MUST evict idle Model-B instead, hot-load Model-C, and keep Model-A streaming undisturbed!
            st_c, _, raw_c = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-C", "messages": [{"role": "user", "content": "auto load C"}]},
            )
            assert st_c == 200
            assert "[Model-C] from-C" in json.loads(raw_c)["choices"][0]["message"]["content"]
            assert evicted_log == ["Model-B"]
            assert instances["Model-B"].shut_down_called == 1
            assert instances["Model-A"].shut_down_called == 0
            assert router.loaded_models == ["Model-A", "Model-C"]

            # Now hold Model-C in-flight too so BOTH loaded models (Model-A and Model-C) have in_flight == 1!
            gate_c = threading.Event()
            instances["Model-C"].release_decode_event = gate_c
            instances["Model-C"].in_decode_event.clear()
            result_c2: dict[str, Any] = {}

            def run_long_c() -> None:
                st, _, data = http_request(
                    server,
                    "POST",
                    "/v1/messages",
                    body={"model": "Model-C", "max_tokens": 32, "messages": [{"role": "user", "content": "keep C busy"}]},
                )
                result_c2["status"] = st
                result_c2["body"] = json.loads(data)

            thread_c = threading.Thread(target=run_long_c)
            thread_c.start()
            assert instances["Model-C"].in_decode_event.wait(timeout=5.0)

            # Requesting Model-D when ALL co-resident models have in_flight > 0 MUST protect all of them (503 / 529)!
            st_d_oai, _, raw_d_oai = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-D", "messages": [{"role": "user", "content": "try D"}]},
            )
            assert st_d_oai == 503
            assert "protected from LRU eviction" in json.loads(raw_d_oai)["error"]["message"]

            st_d_ant, _, raw_d_ant = http_request(
                server,
                "POST",
                "/v1/messages",
                body={"model": "Model-D", "max_tokens": 16, "messages": [{"role": "user", "content": "try D"}]},
            )
            assert st_d_ant == 529
            assert json.loads(raw_d_ant)["error"]["type"] == "overloaded_error"
            assert router.loaded_models == ["Model-A", "Model-C"]

            # Release both active requests and confirm both finish 200 without loss!
            gate_a.set()
            gate_c.set()
            thread_a.join(timeout=5.0)
            thread_c.join(timeout=5.0)
            instances["Model-A"].release_decode_event = None
            instances["Model-C"].release_decode_event = None
            assert result_a["status"] == 200
            assert "[Model-A] from-A" in result_a["body"]["choices"][0]["message"]["content"]
            assert result_c2["status"] == 200
            assert "[Model-C] from-C" in result_c2["body"]["content"][0]["text"]

            # Test explicit POST /api/model/unload and POST /api/model/load (including CSRF guard).
            assert http_request(server, "POST", "/api/model/unload", body={"model": "Model-A"})[0] == 403
            st_un_a, _, raw_un_a = http_request(
                server, "POST", "/api/model/unload", body={"model": "Model-A"}, headers=local_headers
            )
            assert st_un_a == 200
            assert json.loads(raw_un_a) == {"unloaded": True, "model": "Model-A", "loaded_models": ["Model-C"]}

            st_ld_d, _, raw_ld_d = http_request(
                server, "POST", "/api/model/load", body={"model": "Model-D"}, headers=local_headers
            )
            assert st_ld_d == 200
            ld_body = json.loads(raw_ld_d)
            assert ld_body["loaded"] is True
            assert ld_body["loaded_models"] == ["Model-C", "Model-D"]
            assert "capabilities" in ld_body
    finally:
        registry.close()


def test_gpu_execution_arbiter_round_robin_fairness() -> None:
    """`ArbitroExecucaoGPU` interleaves multi-chunk prefills across distinct models without starving siblings."""
    assert ArbitroExecucaoGPU is GPUExecutionArbiter
    arbiter = GPUExecutionArbiter(max_concurrent_prefills=1)
    slice_order: list[tuple[str, int]] = []
    order_lock = threading.Lock()
    m1_started_chunk1 = threading.Event()
    m2_queued = threading.Event()

    def fake_prefill_m1() -> Iterator[dict[str, Any]]:
        yield {"type": "start", "id": "r1", "prompt_tokens": 8192, "reused_tokens": 0}
        with order_lock:
            slice_order.append(("M1", 1))
        yield {"type": "phase", "phase": "reading", "progress": 0.33}
        m1_started_chunk1.set()
        m2_queued.wait(timeout=3.0)
        time.sleep(0.02)
        with order_lock:
            slice_order.append(("M1", 2))
        yield {"type": "phase", "phase": "reading", "progress": 0.66}
        with order_lock:
            slice_order.append(("M1", 3))
        yield {"type": "phase", "phase": "generating"}
        yield {"type": "text", "delta": "done1"}
        yield {"type": "end", "reason": "end_turn", "output_tokens": 1, "metrics": {}}

    def fake_prefill_m2() -> Iterator[dict[str, Any]]:
        yield {"type": "start", "id": "r2", "prompt_tokens": 4096, "reused_tokens": 0}
        with order_lock:
            slice_order.append(("M2", 1))
        yield {"type": "phase", "phase": "reading", "progress": 0.5}
        yield {"type": "phase", "phase": "generating"}
        yield {"type": "text", "delta": "done2"}
        yield {"type": "end", "reason": "end_turn", "output_tokens": 1, "metrics": {}}

    def run_m1() -> None:
        for _ in arbiter.wrap_generation("M1", fake_prefill_m1):
            pass

    def run_m2() -> None:
        m1_started_chunk1.wait(timeout=3.0)
        m2_queued.set()
        for _ in arbiter.wrap_generation("M2", fake_prefill_m2):
            pass

    t1 = threading.Thread(target=run_m1)
    t2 = threading.Thread(target=run_m2)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    # M1 yields at chunk 2 checkpoint so M2 gets its fair prefill slice before M1 finishes all remaining chunks!
    models_seen = [m for m, _ in slice_order]
    assert "M2" in models_seen
    assert models_seen.index("M2") < len(models_seen) - 1
    st = arbiter.state()
    assert st["active_prefills"] == 0 and st["active_decodes"] == 0
    assert st["models"]["M1"]["prefill_slices"] >= 2
    assert st["models"]["M2"]["prefill_slices"] >= 1


def test_router_direct_error_contracts() -> None:
    """Direct unit checks for `ModelNotLoadedError` and `ModelLoadError`."""
    router = MultiEngineRouter()
    with pytest.raises(ModelNotLoadedError):
        router.resolve_engine("Missing")
    with pytest.raises(ModelLoadError) as exc:
        router.unload_model("Missing")
    assert exc.value.status == 404


def test_a1_leases_protect_count_tokens_check_request_prepare_media_and_state(tmp_path) -> None:
    """Active leases protect `count_tokens`, `check_request` and `prepare_media` from eviction, and `state()` is safe."""
    in_count = threading.Event()
    release_count = threading.Event()

    class SlowCountEngine(CoResidentStubEngine):
        """Engine that blocks inside `count_tokens` until `release_count` is set."""

        def count_tokens(self, request: dict[str, Any]) -> int:
            """Signal entry and wait before returning token count."""
            in_count.set()
            release_count.wait(timeout=5.0)
            return super().count_tokens(request)

    eng_a = SlowCountEngine("Model-A", token_multiplier=3)
    eng_c = CoResidentStubEngine("Model-C", answer="from-C")
    router = MultiEngineRouter(
        engines={"Model-A": eng_a},
        catalog_models=("Model-A", "Model-C"),
        auto_load_lru=True,
        max_loaded_models=1,
        loader=lambda mid: eng_c if mid == "Model-C" else eng_a,
    )

    # Direct MultiplexedQueue lease check on prepare_media and check_request.
    queue_a = router.loaded_queues()["Model-A"]
    assert queue_a.try_acquire_lease() is True
    assert queue_a.reserve_switch() is False
    queue_a.release_lease()

    registry = Registry(str(tmp_path / "a1.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            count_result: dict[str, Any] = {}

            def run_count() -> None:
                st, _, data = http_request(
                    server,
                    "POST",
                    "/v1/messages/count_tokens",
                    body={"model": "Model-A", "messages": [{"role": "user", "content": "one two"}]},
                )
                count_result["status"] = st
                count_result["body"] = json.loads(data)

            t_count = threading.Thread(target=run_count)
            t_count.start()
            assert in_count.wait(timeout=5.0)
            assert queue_a.in_flight == 0
            assert queue_a.active_leases >= 1

            # Eviction via auto-load of Model-C and explicit unload of Model-A must both be blocked while counting!
            st_c, _, raw_c = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-C", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_c == 503
            assert eng_a.shut_down_called == 0

            st_un, _, _ = http_request(
                server,
                "POST",
                "/api/model/unload",
                body={"model": "Model-A"},
                headers={"X-Local-Request": "1"},
            )
            assert st_un == 409

            release_count.set()
            t_count.join(timeout=5.0)
            assert count_result == {"status": 200, "body": {"input_tokens": 6}}
            assert queue_a.active_leases == 0

            # Disposing a queue makes its state() raise ServerStopping; router.state() skips disposed victims cleanly.
            st_un_ok, _, _ = http_request(
                server,
                "POST",
                "/api/model/unload",
                body={"model": "Model-A"},
                headers={"X-Local-Request": "1"},
            )
            assert st_un_ok == 200
            with pytest.raises(ServerStopping):
                queue_a.state()
            assert router.state()["loaded_models"] == []
    finally:
        registry.close()


def test_a2_and_a3_resolution_lease_prevents_pre_admit_and_post_load_eviction(tmp_path) -> None:
    """`LeasedQueueProxy` holds a lease from `resolve_engine` (and inside `load_model`) until `admit()`."""
    in_check = threading.Event()
    release_check = threading.Event()

    class SlowCheckEngine(CoResidentStubEngine):
        """Engine that pauses inside `check_request` before `admit()`."""

        def check_request(self, request: dict[str, Any]) -> None:
            """Pause inside `check_request` to widen the pre-admit race window."""
            in_check.set()
            release_check.wait(timeout=5.0)

    eng_a = SlowCheckEngine("Model-A", answer="A-ok")
    eng_b = CoResidentStubEngine("Model-B", answer="B-ok")
    eng_c = CoResidentStubEngine("Model-C", answer="C-ok")
    eng_d = CoResidentStubEngine("Model-D", answer="D-ok")
    c_loaded = threading.Event()
    allow_c_return = threading.Event()

    def loader(mid: str) -> Engine:
        if mid == "Model-C":
            c_loaded.set()
            allow_c_return.wait(timeout=5.0)
            return eng_c
        return {"Model-A": eng_a, "Model-B": eng_b, "Model-D": eng_d}[mid]

    router = MultiEngineRouter(
        engines={"Model-A": eng_a},
        catalog_models=("Model-A", "Model-B", "Model-C", "Model-D"),
        auto_load_lru=True,
        max_loaded_models=1,
        loader=loader,
    )
    registry = Registry(str(tmp_path / "a2_a3.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            # A2: R1 resolves Model-A and pauses in check_request (before admit); R2 asks for Model-B and cannot evict A!
            res_a: dict[str, Any] = {}

            def run_r1() -> None:
                st, _, raw = http_request(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "Model-A", "messages": [{"role": "user", "content": "r1"}]},
                )
                res_a["status"] = st
                res_a["body"] = json.loads(raw)

            t1 = threading.Thread(target=run_r1)
            t1.start()
            assert in_check.wait(timeout=5.0)

            st_b, _, _ = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-B", "messages": [{"role": "user", "content": "r2"}]},
            )
            assert st_b == 503
            release_check.set()
            t1.join(timeout=5.0)
            assert res_a["status"] == 200
            assert "[Model-A] A-ok" in res_a["body"]["choices"][0]["message"]["content"]

            # A3: Concurrent auto-load of Model-C and Model-D with max_loaded_models=1 acquires lease before releasing
            # _lifecycle_lock, so T_C never gets a false 500 "Loader completed without registering a queue"!
            res_c: dict[str, Any] = {}
            res_d: dict[str, Any] = {}

            def req_c() -> None:
                st, _, raw = http_request(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "Model-C", "messages": [{"role": "user", "content": "c"}]},
                )
                res_c["status"] = st
                res_c["body"] = json.loads(raw)

            def req_d() -> None:
                assert c_loaded.wait(timeout=5.0)
                st, _, raw = http_request(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "Model-D", "messages": [{"role": "user", "content": "d"}]},
                )
                res_d["status"] = st
                res_d["body"] = json.loads(raw)

            tc = threading.Thread(target=req_c)
            td = threading.Thread(target=req_d)
            tc.start()
            td.start()
            assert c_loaded.wait(timeout=5.0)
            time.sleep(0.03)
            allow_c_return.set()
            tc.join(timeout=5.0)
            td.join(timeout=5.0)

            assert res_c["status"] == 200
            assert res_d["status"] in (200, 503)
            assert res_c["status"] != 500 and res_d["status"] != 500
    finally:
        registry.close()


def test_a4_and_a5_shutdown_during_load_and_router_reserve_switch() -> None:
    """`load_model` disposes engines loaded after `close_entry()` / `reserve_switch()`, and `reserve_switch()` blocks loads."""
    in_loader = threading.Event()
    finish_loader = threading.Event()
    unloaded: list[str] = []
    eng_late = CoResidentStubEngine("Model-Late")

    def slow_loader(mid: str) -> Engine:
        in_loader.set()
        finish_loader.wait(timeout=5.0)
        return eng_late

    # A5 first: reserve_switch on an empty router blocks subsequent auto-loads until release_switch().
    router_switch = MultiEngineRouter(
        catalog_models=("Model-Late",),
        auto_load_lru=True,
        loader=lambda _mid: CoResidentStubEngine("Model-Late"),
    )
    assert router_switch.reserve_switch() is True
    assert router_switch.reserve_switch() is False
    with pytest.raises(ModelSwitchInProgress):
        router_switch.resolve_engine("Model-Late")
    with pytest.raises(ModelLoadError) as exc_sw:
        router_switch.load_model("Model-Late")
    assert exc_sw.value.status == 503
    router_switch.release_switch()
    resolved = router_switch.resolve_engine("Model-Late")
    assert resolved.model_metadata()["model"] == "Model-Late"

    # A4: close_entry() while loader is running disposes the newly created engine and raises ServerStopping!
    router_stop = MultiEngineRouter(
        catalog_models=("Model-Late",),
        auto_load_lru=True,
        loader=slow_loader,
        unloader=lambda mid, _raw: unloaded.append(mid),
    )
    load_exc: list[BaseException] = []

    def bg_load() -> None:
        try:
            router_stop.load_model("Model-Late")
        except BaseException as err:
            load_exc.append(err)

    thread = threading.Thread(target=bg_load)
    thread.start()
    assert in_loader.wait(timeout=5.0)
    # While a load is active, reserve_switch() returns False because the router is not idle.
    assert router_stop.reserve_switch() is False
    router_stop.close_entry()
    finish_loader.set()
    thread.join(timeout=5.0)

    assert len(load_exc) == 1 and isinstance(load_exc[0], ServerStopping)
    assert router_stop.loaded_models == []
    assert eng_late.shut_down_called == 1
    assert unloaded == ["Model-Late"]


def test_nao_inicia_carga_se_entrada_fecha_durante_descarga() -> None:
    residente = CoResidentStubEngine("Resident")
    liberado = threading.Event()
    concluir_descarga = threading.Event()
    cargas: list[str] = []

    def descarregar(modelo: str, motor: Engine) -> None:
        assert modelo == "Resident" and motor is residente
        liberado.set()
        assert concluir_descarga.wait(timeout=5)

    def carregar(modelo: str) -> Engine:
        cargas.append(modelo)
        return CoResidentStubEngine(modelo)

    roteador = MultiEngineRouter(
        engines={"Resident": residente}, max_loaded_models=1, loader=carregar, unloader=descarregar,
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        futuro = executor.submit(roteador.load_model, "Incoming")
        try:
            assert liberado.wait(timeout=5)
            roteador.close_entry()
        finally:
            concluir_descarga.set()
        with pytest.raises(ServerStopping):
            futuro.result(timeout=5)

    assert cargas == []
    assert roteador.loaded_models == []
    assert residente.shut_down_called == 1


def test_carga_automatica_nao_reaplica_apelido_ao_destino() -> None:
    roteador = MultiEngineRouter(
        engines={"Family": CoResidentStubEngine("Family")},
        catalog_models=("Family", "Family-Fast", "Other"),
        aliases={"family": "Family-Fast", "family-fast": "Other"},
        auto_load_lru=True,
        loader=CoResidentStubEngine,
    )
    assert roteador.resolve_engine(" FAMILY ").model_metadata()["model"] == "Family"
    roteador.unload_model("Family")
    assert roteador.resolve_engine("family").model_metadata()["model"] == "Family-Fast"
    assert roteador.loaded_models == ["Family-Fast"]
    roteador.unload_model("family")
    assert roteador.load_model("family")["model"] == "Family-Fast"
    assert roteador.resolve_engine("family").model_metadata()["model"] == "Family-Fast"


def test_consulta_de_memoria_libera_roteamento_e_revalida_vitima() -> None:
    primeiro = CoResidentStubEngine("First")
    segundo = CoResidentStubEngine("Second")
    consultando = threading.Event()
    concluir_consulta = threading.Event()
    consultas: list[tuple[str, ...]] = []

    def cabe(modelo: str, residentes: list[str]) -> bool:
        assert modelo == "Incoming"
        consultas.append(tuple(residentes))
        if residentes == ["Second"]:
            consultando.set()
            assert concluir_consulta.wait(timeout=5)
        return len(residentes) < 2

    roteador = MultiEngineRouter(
        engines={"First": primeiro, "Second": segundo},
        loader=CoResidentStubEngine,
        memory_fits=cabe,
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        futuro = executor.submit(roteador.load_model, "Incoming")
        try:
            assert consultando.wait(timeout=5)
            assert roteador.state()["loaded_models"] == ["First", "Second"]
            with roteador.resolve_leased_engine("First"):
                concluir_consulta.set()
                assert futuro.result(timeout=5)["evicted"] == ["Second"]
        finally:
            concluir_consulta.set()

    assert consultas == [(), ("First", "Second"), ("Second",), ("First",)]
    assert roteador.loaded_models == ["First", "Incoming"]
    assert primeiro.shut_down_called == 0
    assert segundo.shut_down_called == 1


def test_padrao_canonico_nao_vira_apelido_apos_descarga() -> None:
    roteador = MultiEngineRouter(
        engines={"Family": CoResidentStubEngine("Family"), "Family-Fast": CoResidentStubEngine("Family-Fast")},
        default_model="Family",
        aliases={"family": "Family-Fast"},
        catalog_models=iter(("Family", "Family-Fast")),
        loader=CoResidentStubEngine,
    )
    roteador.unload_model("Family")
    assert roteador.primary_queue() is None
    with pytest.raises(ModelNotLoadedError, match="Family"):
        roteador.resolve_engine()
    assert roteador.resolve_engine("family").model_metadata()["model"] == "Family-Fast"
    assert roteador.state()["catalog_models"] == ["Family", "Family-Fast"]
    roteador.set_auto_load_lru(True)
    assert roteador.resolve_engine().model_metadata()["model"] == "Family"
    assert roteador.state()["catalog_models"] == ["Family", "Family-Fast"]


def test_parada_nao_desliga_motor_enquanto_geracao_esta_nele() -> None:
    encerrado = threading.Event()
    concluir_geracao = threading.Event()

    class MotorBloqueado(CoResidentStubEngine):
        def shut_down(self) -> None:
            super().shut_down()
            encerrado.set()

    motor = MotorBloqueado("Model")
    motor.release_decode_event = concluir_geracao
    roteador = MultiEngineRouter(engines={"Model": motor})
    with ThreadPoolExecutor(max_workers=2) as executor:
        geracao = executor.submit(list, roteador.generate({"id": "request", "messages": []}))
        try:
            assert motor.in_decode_event.wait(timeout=5)
            executor.submit(roteador.shut_down).result(timeout=2)
            assert not encerrado.is_set()
            assert motor.active_requests == 1
        finally:
            concluir_geracao.set()
        geracao.result(timeout=5)
    assert encerrado.wait(timeout=5)
    assert motor.active_requests == 0
    assert motor.shut_down_called == 1


def test_run_encerra_motor_avulso_pela_fila(monkeypatch) -> None:
    encerrado = threading.Event()
    liberar_geracao = threading.Event()

    class MotorAvulso(CoResidentStubEngine):
        def shut_down(self) -> None:
            super().shut_down()
            encerrado.set()

    class Registro(FakeRegistry):
        def close(self) -> None:
            pass

    motor = MotorAvulso("Model")
    motor.release_decode_event = liberar_geracao
    with ThreadPoolExecutor(max_workers=1) as executor:
        class ServidorInerte:
            server_address = ("127.0.0.1", 0)
            exit_code = 0

            def __init__(self, *_endereco, engine: MultiplexedQueue, **_opcoes) -> None:
                self.engine = engine

            def serve_forever(self) -> None:
                executor.submit(list, self.engine.generate({"id": "request", "messages": []}))
                assert motor.in_decode_event.wait(timeout=5)

            def server_close(self) -> None:
                pass

        monkeypatch.setattr(app, "Registry", lambda _: Registro())
        monkeypatch.setattr(app, "SystemCollector", lambda *_: SimpleNamespace(
            start=lambda: None, stop=lambda: None, sources=dict,
        ))
        monkeypatch.setattr("llm_http_server.core.server.InferenceServer", ServidorInerte)
        monkeypatch.delenv(BRAND.token_variables[0], raising=False)
        try:
            assert app.run(Composition(BRAND, motor), app.ServerOptions(port=0)) == 0
            assert motor.in_decode_event.is_set()
            assert not encerrado.is_set()
        finally:
            liberar_geracao.set()
    assert encerrado.wait(timeout=5)
    assert motor.shut_down_called == 1


def test_apelido_explicito_nao_cai_nos_metadados_de_outro_motor() -> None:
    motor = CoResidentStubEngine("Shared")
    roteador = MultiEngineRouter(
        engines={"A": motor}, aliases={"shared": "B"}, catalog_models=("A", "B"), loader=CoResidentStubEngine,
    )
    with pytest.raises(ModelNotLoadedError):
        roteador.resolve_engine(" SHARED ")
    with pytest.raises(ModelNotLoadedError):
        roteador.estado_publico("shared")
    with pytest.raises(ModelLoadError) as erro:
        roteador.unload_model("shared")
    assert erro.value.status == 404
    assert roteador.loaded_models == ["A"]
    assert motor.shut_down_called == 0
    roteador.set_auto_load_lru(True)
    assert roteador.resolve_engine("shared").model_metadata()["model"] == "B"
    assert roteador.loaded_models == ["A", "B"]


def test_motor_compartilhado_nao_ganha_outra_rota_nem_e_descartado() -> None:
    motor = CoResidentStubEngine("A", slots=1)
    segunda_fila = MultiplexedQueue(motor, FakeRegistry())
    with pytest.raises(ValueError, match="share the same engine instance"):
        MultiEngineRouter(engines={"A": motor, "B": segunda_fila})
    assert segunda_fila.underlying_engine is motor
    descarregados: list[str] = []
    roteador = MultiEngineRouter(
        engines={"A": motor}, loader=lambda _: segunda_fila, unloader=lambda modelo, _: descarregados.append(modelo),
    )
    with roteador.resolve_leased_engine("A"):
        with pytest.raises(ModelLoadError, match="already used by 'A'") as erro:
            roteador.load_model("B")
        assert erro.value.status == 500
    assert roteador.loaded_models == ["A"]
    assert roteador.resolve_engine("A").model_metadata()["model"] == "A"
    assert motor.shut_down_called == 0
    assert descarregados == []

    roteador.max_loaded_models = 1
    with pytest.raises(ModelLoadError, match="returned the disposed engine of 'A'"):
        roteador.load_model("B")
    assert roteador.loaded_models == []
    assert motor.shut_down_called == 1
    assert descarregados == ["A"]


def test_carga_invalida_descarta_motor_sem_publica_lo() -> None:
    class MotorInvalido(CoResidentStubEngine):
        def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
            raise ValueError("invalid sampling configuration")

    motor = MotorInvalido("Broken")
    descarregados: list[tuple[str, Engine]] = []
    roteador = MultiEngineRouter(
        loader=lambda _: motor,
        unloader=lambda modelo, engine: descarregados.append((modelo, engine)),
    )
    with pytest.raises(ModelLoadError, match="invalid sampling configuration") as erro:
        roteador.load_model("Broken", start_session=True)
    assert erro.value.status == 500
    assert roteador.loaded_models == []
    assert roteador.state()["models_state"] == {}
    assert motor.shut_down_called == 1
    assert descarregados == [("Broken", motor)]


def test_estado_publico_nao_mistura_instancias_apos_recarga() -> None:
    iniciou_leitura = threading.Event()
    concluir_leitura = threading.Event()

    class MotorLento(CoResidentStubEngine):
        def model_metadata(self) -> dict[str, Any]:
            return {"model": self.model_id}

        def state(self) -> dict[str, Any]:
            iniciou_leitura.set()
            assert concluir_leitura.wait(timeout=5)
            return super().state()

    class MotorDescartavel(CoResidentStubEngine):
        def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
            assert self.shut_down_called == 0
            return super().sampling_defaults(thinking)

    antigo = MotorDescartavel("Shared", slots=2, thinking_efforts=("high",))
    novo = CoResidentStubEngine("Shared", slots=4, thinking_efforts=("low",))
    roteador = MultiEngineRouter(
        engines={"A": MotorLento("Shared", slots=1), "B": antigo}, loader=lambda _: novo,
        aliases={"b-alias": "B"},
    )
    rotas = APIRoutes(roteador)
    perfil = NoSwitch()
    contexto = {"engine": roteador, "switch": perfil}
    with ThreadPoolExecutor(max_workers=1) as executor:
        leitura = executor.submit(rotas._public_state, contexto)
        try:
            assert iniciou_leitura.wait(timeout=5)
            roteador.unload_model("B")
            roteador.load_model("B")
        finally:
            concluir_leitura.set()
        estado = leitura.result(timeout=5)
    assert antigo.shut_down_called == 1
    assert estado["loaded_models"] == list(estado["models_state"]) == list(estado["capabilities_by_model"]) == ["A"]
    assert estado["state"] == "idle"
    assert estado["total_slots"] == estado["active_profile"]["slots"] == 1
    atual = rotas._public_state({**contexto, "query": {"model": "b-alias"}})
    assert atual["loaded_models"] == list(atual["models_state"]) == list(atual["capabilities_by_model"]) == ["A", "B"]
    assert atual["capabilities"]["thinking_efforts"] == ["low"]
    assert atual["total_slots"] == 5
    assert [modelo["id"] for modelo in perfil.catalog(atual)] == ["A", "B"]
    assert [modelo["id"] for modelo in perfil.openai_models(atual)] == ["A", "B"]


def test_a6_configured_default_model_never_silently_reassigned(tmp_path) -> None:
    """An explicit `default_model` is never overwritten on eviction and never falls back to another loaded model."""
    instances = {
        "Model-A": CoResidentStubEngine("Model-A", answer="ans-A"),
        "Model-B": CoResidentStubEngine("Model-B", answer="ans-B"),
        "Model-C": CoResidentStubEngine("Model-C", answer="ans-C"),
    }
    router = MultiEngineRouter(
        engines={"Model-A": instances["Model-A"], "Model-B": instances["Model-B"]},
        default_model="Model-A",
        catalog_models=("Model-A", "Model-B", "Model-C"),
        auto_load_lru=False,
        max_loaded_models=2,
        loader=lambda mid: instances[mid],
    )
    # Touch Model-B so Model-A is LRU and gets evicted when loading Model-C.
    router.resolve_engine("Model-B")
    router.load_model("Model-C", evict_lru=True)
    assert router.loaded_models == ["Model-B", "Model-C"]
    assert router.configured_default_model == "Model-A"
    assert router.primary_queue() is None

    # With auto_load_lru=False, omitting `model` fails loud with 404 naming Model-A instead of serving Model-B!
    with pytest.raises(ModelNotLoadedError) as exc_info:
        router.resolve_engine(None)
    assert "Model-A" in str(exc_info.value)

    registry = Registry(str(tmp_path / "a6.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            st_404, _, raw_404 = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"messages": [{"role": "user", "content": "default please"}]},
            )
            assert st_404 == 404
            assert "Model-A" in json.loads(raw_404)["error"]["message"]

            # Enable auto_load_lru=True: omitting `model` automatically reloads Model-A!
            router.set_auto_load_lru(True)
            st_200, _, raw_200 = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"messages": [{"role": "user", "content": "reload default"}]},
            )
            assert st_200 == 200
            payload = json.loads(raw_200)
            assert payload["model"] == "Model-A"
            assert "[Model-A] ans-A" in payload["choices"][0]["message"]["content"]
    finally:
        registry.close()


def test_a7_and_a8_arbiter_same_model_batching_and_instant_cancellation() -> None:
    """Same-model requests share the model's prefill slot (A7), and arbiter waits cancel/interrupt immediately (A8)."""
    arbiter = GPUExecutionArbiter(max_concurrent_prefills=1, max_concurrent_decodes=1)
    r1_in_prefill = threading.Event()
    r2_entered_while_r1_in_prefill = threading.Event()
    release_r1 = threading.Event()

    def gen_r1() -> Iterator[dict[str, Any]]:
        yield {"type": "start", "id": "r1", "prompt_tokens": 1000, "reused_tokens": 0}
        r1_in_prefill.set()
        release_r1.wait(timeout=5.0)
        yield {"type": "phase", "phase": "reading", "progress": 1.0}
        yield {"type": "phase", "phase": "generating"}
        yield {"type": "text", "delta": "r1"}
        yield {"type": "end", "reason": "end_turn", "output_tokens": 1, "metrics": {}}

    def gen_r2_same_model() -> Iterator[dict[str, Any]]:
        if not release_r1.is_set():
            r2_entered_while_r1_in_prefill.set()
        yield {"type": "start", "id": "r2", "prompt_tokens": 50, "reused_tokens": 0}
        yield {"type": "phase", "phase": "generating"}
        yield {"type": "text", "delta": "r2"}
        yield {"type": "end", "reason": "end_turn", "output_tokens": 1, "metrics": {}}

    t_r1 = threading.Thread(target=lambda: list(arbiter.wrap_generation("Model-A", gen_r1)))
    t_r1.start()
    assert r1_in_prefill.wait(timeout=5.0)

    # A7: R2 on the SAME Model-A enters prefill immediately while R1 is still holding Model-A's prefill slice!
    t_r2 = threading.Thread(target=lambda: list(arbiter.wrap_generation("Model-A", gen_r2_same_model)))
    t_r2.start()
    assert r2_entered_while_r1_in_prefill.wait(timeout=2.0)
    assert arbiter.state()["active_prefills"] == 1

    # A8: Model-B queues behind Model-A's prefill via MultiplexedQueue + GenerationStream, then disconnects!
    model_b_entered = threading.Event()

    class GuardedEngineB(CoResidentStubEngine):
        """Engine that records if `generate` is ever entered after client cancellation."""

        def generate(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
            model_b_entered.set()
            return super().generate(request)

    eng_b = GuardedEngineB("Model-B")
    router = MultiEngineRouter(engines={"Model-B": eng_b}, arbiter=arbiter)
    queue_b = router.loaded_queues()["Model-B"]
    admitted = queue_b.admit({"id": "cancel-b", "model": "Model-B", "messages": [{"role": "user", "content": "hi"}]})
    stream = GenerationStream((f"data: {ev.get('type')}\n\n" for ev in admitted), admitted, interval_s=0.05)
    # First keep-alive comment proves the background thread started and is waiting on Model-A's prefill slice.
    first_chunk = next(stream)
    assert first_chunk.startswith(":")
    t0 = time.monotonic()
    stream.close()
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"GenerationStream.close() blocked for {elapsed:.2f}s waiting on sibling prefill!"
    assert queue_b.in_flight == 0

    release_r1.set()
    t_r1.join(timeout=5.0)
    t_r2.join(timeout=5.0)
    assert not model_b_entered.is_set(), "Cancelled Model-B request must never enter engine.generate!"

    # Also verify `arbiter.interrupt()` wakes any thread waiting in `acquire_prefill` with ServerStopping.
    arb2 = GPUExecutionArbiter(max_concurrent_prefills=1)
    held = threading.Event()
    release_held = threading.Event()

    def hold_prefill() -> None:
        with arb2.prefill_slice("M1"):
            held.set()
            release_held.wait(timeout=5.0)

    th = threading.Thread(target=hold_prefill)
    th.start()
    assert held.wait(timeout=5.0)
    waiter_err: list[BaseException] = []

    def waiting_m2() -> None:
        try:
            with arb2.prefill_slice("M2"):
                pass
        except BaseException as err:
            waiter_err.append(err)

    tw = threading.Thread(target=waiting_m2)
    tw.start()
    time.sleep(0.03)
    arb2.interrupt()
    tw.join(timeout=2.0)
    release_held.set()
    th.join(timeout=2.0)
    assert len(waiter_err) == 1 and isinstance(waiter_err[0], ServerStopping)


def test_a9_preflight_and_memory_fits_never_evict_residents_before_validation(tmp_path) -> None:
    """Oversized or preflight-invalid models are refused BEFORE evicting any co-resident active/idle models."""
    eng_a = CoResidentStubEngine("Model-A")
    eng_b = CoResidentStubEngine("Model-B")
    sizes = {"Model-A": 40, "Model-B": 40, "Model-Huge": 120, "Model-Medium": 70}
    total_vram = 100
    loader_calls: list[str] = []

    router = MultiEngineRouter(
        engines={"Model-A": eng_a, "Model-B": eng_b},
        catalog_models=("Model-A", "Model-B", "Model-Huge", "Model-Medium", "Model-BadWeights"),
        auto_load_lru=True,
        memory_fits=lambda target, residents: sizes.get(target, 50) + sum(sizes[r] for r in residents) <= total_vram,
        preflight_check=lambda target: (
            (_ for _ in ()).throw(FileNotFoundError("missing weights.safetensors"))
            if target == "Model-BadWeights"
            else None
        ),
        loader=lambda mid: (loader_calls.append(mid), CoResidentStubEngine(mid))[1],
    )
    registry = Registry(str(tmp_path / "a9.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            # 1) Model-Huge (120 > 100 total_vram) cannot fit even with [] residents -> 507, ZERO evictions!
            st_huge, _, raw_huge = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-Huge", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_huge == 507
            assert router.loaded_models == ["Model-A", "Model-B"]
            assert eng_a.shut_down_called == 0 and eng_b.shut_down_called == 0
            assert loader_calls == []

            # 2) Model-BadWeights fails preflight_check -> 500 with real message, ZERO evictions!
            st_bad, _, raw_bad = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-BadWeights", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_bad == 500
            assert "missing weights.safetensors" in json.loads(raw_bad)["error"]["message"]
            assert router.loaded_models == ["Model-A", "Model-B"]

            # 3) Partial-busy rollback: Model-A is busy (40), Model-B is idle (40); Model-Medium needs 70 (40+70=110>100).
            # Evicting idle Model-B alone would NOT fit Model-Medium, so Model-B MUST NOT be evicted!
            gate_a = threading.Event()
            eng_a.release_decode_event = gate_a
            eng_a.in_decode_event.clear()
            t_busy = threading.Thread(
                target=lambda: http_request(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "Model-A", "messages": [{"role": "user", "content": "hold A"}]},
                )
            )
            t_busy.start()
            assert eng_a.in_decode_event.wait(timeout=5.0)

            st_med, _, _ = http_request(
                server,
                "POST",
                "/v1/chat/completions",
                body={"model": "Model-Medium", "messages": [{"role": "user", "content": "try medium"}]},
            )
            assert st_med == 503
            assert router.loaded_models == ["Model-A", "Model-B"]
            assert eng_b.shut_down_called == 0

            gate_a.set()
            t_busy.join(timeout=5.0)
            eng_a.release_decode_event = None
    finally:
        registry.close()


def test_a10_translators_preserve_model_load_error_status_and_message(tmp_path) -> None:
    """OpenAI, Responses and Anthropic routes surface `ModelLoadError` status and descriptive message cleanly."""

    def failing_loader(mid: str) -> Engine:
        if mid == "Model-NoVRAM":
            raise ModelLoadError(507, "insufficient GPU memory for Model-NoVRAM")
        raise RuntimeError("weights file missing on disk")

    router = MultiEngineRouter(
        engines={"Model-A": CoResidentStubEngine("Model-A")},
        catalog_models=("Model-A", "Model-Broken", "Model-NoVRAM"),
        auto_load_lru=True,
        loader=failing_loader,
    )
    registry = Registry(str(tmp_path / "a10.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            for path, payload_fn in (
                ("/v1/chat/completions", lambda m: {"model": m, "messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/completions", lambda m: {"model": m, "prompt": "hi"}),
                ("/v1/responses", lambda m: {"model": m, "input": "hi"}),
                ("/v1/messages", lambda m: {"model": m, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
                ("/v1/messages/count_tokens", lambda m: {"model": m, "messages": [{"role": "user", "content": "hi"}]}),
            ):
                st_500, _, raw_500 = http_request(server, "POST", path, body=payload_fn("Model-Broken"))
                assert st_500 == 500, (path, raw_500)
                assert "weights file missing on disk" in raw_500.decode()

                st_507, _, raw_507 = http_request(server, "POST", path, body=payload_fn("Model-NoVRAM"))
                assert st_507 == 507, (path, raw_507)
                assert "insufficient GPU memory for Model-NoVRAM" in raw_507.decode()
    finally:
        registry.close()


def test_a11_isolated_shutdown_and_dispose_victim_errors(tmp_path) -> None:
    """One engine failing in `shut_down()` never blocks sibling engines or `unloader`, and `/api/model/unload` reports 500."""

    class FailingShutdownEngine(CoResidentStubEngine):
        """Engine whose `shut_down()` raises an exception."""

        def shut_down(self) -> None:
            super().shut_down()
            raise RuntimeError("native context teardown failed")

    eng_fail = FailingShutdownEngine("Model-Fail")
    eng_ok1 = CoResidentStubEngine("Model-OK1")
    eng_ok2 = CoResidentStubEngine("Model-OK2")
    unloaded_calls: list[str] = []

    router = MultiEngineRouter(
        engines={"Model-Fail": eng_fail, "Model-OK1": eng_ok1, "Model-OK2": eng_ok2},
        unloader=lambda mid, _raw: unloaded_calls.append(mid),
    )
    registry = Registry(str(tmp_path / "a11.sqlite"), automatic_writes=False)
    try:
        with running_server(router, registry) as server:
            st_un, _, raw_un = http_request(
                server,
                "POST",
                "/api/model/unload",
                body={"model": "Model-Fail"},
                headers={"X-Local-Request": "1"},
            )
            assert st_un == 500
            err_msg = json.loads(raw_un)["error"]
            assert "Model-Fail" in err_msg and "native context teardown failed" in err_msg
            # Unloader STILL ran even though shut_down() threw!
            assert unloaded_calls == ["Model-Fail"]

        # Install another failing engine to verify router.shut_down() isolates failures across siblings.
        eng_fail2 = FailingShutdownEngine("Model-Fail2")
        router2 = MultiEngineRouter(engines={"Model-Fail2": eng_fail2, "Model-OK1": eng_ok1, "Model-OK2": eng_ok2})
        router2.shut_down()
        assert eng_fail2.shut_down_called == 1
        assert eng_ok1.shut_down_called == 1
        assert eng_ok2.shut_down_called == 1
    finally:
        registry.close()


def test_a12_a13_a14_a16_a19_server_api_contracts(tmp_path) -> None:
    """Verify `/api/engine/start` statuses (A12), `/api/model/load` `start_session` (A13/A14), `/api/state?model=` (A16), and `auto_load_lru` fail-loud validation (A19)."""
    # A19: fail-loud when auto_load_lru=True without MultiEngineRouter or without loader.
    with pytest.raises(ValueError, match="loader"):
        MultiEngineRouter(auto_load_lru=True)
    router_no_loader = MultiEngineRouter(engines={"Model-A": CoResidentStubEngine("Model-A")})
    with pytest.raises(ValueError, match="loader"):
        router_no_loader.set_auto_load_lru(True)
    with pytest.raises(ValueError, match="MultiEngineRouter"):
        create_server(
            "127.0.0.1",
            0,
            engine=FakeEngine(),
            registry=FakeRegistry(),
            switch=NoSwitch(),
            brand=BRAND,
            policy=Policy.create("127.0.0.1"),
            auto_load_lru=True,
        )

    class FailingStartEngine(CoResidentStubEngine):
        """Engine whose `start_engine()` returns a failed phase."""

        def start_engine(self) -> dict[str, Any]:
            return {"phase": "failed", "error": "warmup kernel compilation failed"}

    eng_a = CoResidentStubEngine("Model-A", thinking_efforts=("xhigh", "low"))
    eng_b = CoResidentStubEngine("Model-B", thinking_efforts=("max", "medium"))
    eng_bad_start = FailingStartEngine("Model-BadStart")

    def loader(mid: str) -> Engine:
        if mid == "Model-BadStart":
            return eng_bad_start
        if mid == "Model-Load507":
            raise ModelLoadError(507, "out of VRAM during engine/start")
        return eng_b

    router = MultiEngineRouter(
        engines={"Model-A": eng_a, "Model-B": eng_b},
        catalog_models=("Model-A", "Model-B", "Model-BadStart", "Model-Load507", "Model-Unloaded"),
        aliases={"alias-b": "Model-B"},
        auto_load_lru=False,
        loader=loader,
    )
    registry = Registry(str(tmp_path / "a12_19.sqlite"), automatic_writes=False)
    local_headers = {"X-Local-Request": "1"}
    try:
        with running_server(router, registry) as server:
            # A16: GET /api/state?model=alias-b resolves alias; GET /api/state?model=Missing returns 404!
            st_alias, _, raw_alias = http_request(server, "GET", "/api/state?model=alias-b")
            assert st_alias == 200
            assert json.loads(raw_alias)["capabilities"]["thinking_efforts"] == ["max", "medium"]

            st_missing, _, raw_missing = http_request(server, "GET", "/api/state?model=Model-Unloaded")
            assert st_missing == 404
            assert "Model-Unloaded" in json.loads(raw_missing)["error"]

            # A12: POST /api/engine/start maps 404 (not loaded), 503 (reserved/busy), and 507 (ModelLoadError).
            st_s404, _, _ = http_request(
                server, "POST", "/api/engine/start", body={"model": "Model-Unloaded"}, headers=local_headers
            )
            assert st_s404 == 404

            router.set_auto_load_lru(True)
            st_s507, _, raw_s507 = http_request(
                server, "POST", "/api/engine/start", body={"model": "Model-Load507"}, headers=local_headers
            )
            assert st_s507 == 507
            assert "out of VRAM" in json.loads(raw_s507)["error"]

            assert router.reserve_switch() is True
            st_s503, _, _ = http_request(
                server, "POST", "/api/engine/start", body={"model": "Model-A"}, headers=local_headers
            )
            assert st_s503 == 503
            router.release_switch()

            # A13 & A14: POST /api/model/load with start_session=True returns 500 when start_engine fails!
            st_l500, _, raw_l500 = http_request(
                server,
                "POST",
                "/api/model/load",
                body={"model": "Model-BadStart", "start_session": True},
                headers=local_headers,
            )
            body_l500 = json.loads(raw_l500)
            assert st_l500 == 500
            assert body_l500["loaded"] is True
            assert body_l500["session_started"] is False
            assert "warmup kernel compilation failed" in body_l500["error"]
            assert "capabilities" in body_l500

            st_l200, _, raw_l200 = http_request(
                server,
                "POST",
                "/api/model/load",
                body={"model": "Model-A", "start_session": True},
                headers=local_headers,
            )
            body_l200 = json.loads(raw_l200)
            assert st_l200 == 200
            assert body_l200["session_started"] is True
            assert "capabilities" in body_l200
    finally:
        registry.close()


def test_a15_a17_a18_a20_metrics_state_throughput_and_authenticated_health(tmp_path) -> None:
    """Verify canonical Registry model ID on Anthropic aliases (A15), aggregated `state()` totals (A17), 1:1 `ThroughputSampler` slot prefixing (A18), and token-gated `/health` model redaction (A20)."""

    class BatchSlotEngine(CoResidentStubEngine):
        """Engine reporting `current_request`, `sequences` on slot 0, and `batch.slot=0` on `end`."""

        def __init__(self, model_id: str, *, slots: int, max_context: int, active_req: dict[str, Any] | None = None):
            super().__init__(model_id, slots=slots, max_context=max_context)
            self.custom_request = active_req
            self.custom_sequences: list[dict[str, Any]] | None = None

        def generate(self, request: dict[str, Any]) -> Iterator[dict[str, Any]]:
            yield {"type": "start", "id": request["id"], "prompt_tokens": 20, "reused_tokens": 0}
            yield {"type": "phase", "phase": "generating"}
            yield {"type": "text", "delta": f"hello from {self.model_id}"}
            yield {
                "type": "end",
                "reason": "end_turn",
                "output_tokens": 4,
                "batch": {"slot": 0},
                "metrics": {"decode_tok_s": 120.0, "prefill_tok_s": 900.0, "ttft_ms": 5.0, "duration_ms": 20.0},
            }

        def state(self) -> dict[str, Any]:
            st = super().state()
            if self.custom_request is not None:
                st["state"] = "generating"
                st["context_used"] = 200000
                st["current_request"] = dict(self.custom_request)
            if self.custom_sequences is not None:
                st["sequences"] = list(self.custom_sequences)
            return st

    eng_a = BatchSlotEngine("Model-A", slots=2, max_context=65536)
    eng_b = BatchSlotEngine("Model-B", slots=4, max_context=262144, active_req={"id": "req-live-b"})
    router = MultiEngineRouter(
        engines={"Model-A": eng_a, "Model-B": eng_b},
        default_model="Model-A",
        aliases={"alias-b": "Model-B"},
    )

    # A17: aggregated state sums slots and max_context while keeping primary_slots/primary_max_context and active current_request.
    agg = router.state()
    assert agg["slots"] == 6 and agg["total_slots"] == 6 and agg["primary_slots"] == 2
    assert agg["max_context"] == 65536 + 262144
    assert agg["primary_max_context"] == 65536
    assert agg["state"] == "generating"
    assert agg["current_request"]["id"] == "req-live-b"
    eng_b.custom_request = None

    # A18: ThroughputSampler matches `Model-B:0` between `sequences` and `record_finish` without duplicates or int() crash.
    clock_now = [1000.0]
    mono_now = [100.0]
    sampler = ThroughputSampler(router.state, clock=lambda: clock_now[0], monotonic=lambda: mono_now[0])
    router.set_on_finish(sampler.record_finish)

    eng_b.custom_sequences = [{"id": "req-seq-1", "slot": 0, "state": "generating", "consumed": 20, "base": 0, "output_tokens": 2}]
    sampler.register(router.state(), clock_now[0], mono_now[0])
    # Sequence leaves state before record_finish arrives:
    eng_b.custom_sequences = []
    clock_now[0] += 1.0
    mono_now[0] += 1.0
    sampler.register(router.state(), clock_now[0], mono_now[0])
    # Now finish event fires on Model-B's queue with numeric slot=0 -> router wraps as "Model-B:0"!
    list(router.generate({"id": "req-seq-1", "model": "Model-B", "messages": [{"role": "user", "content": "x"}]}))
    # Also run a short request never seen in `register` before `record_finish`, followed by a stale reading:
    list(router.generate({"id": "req-short-2", "model": "Model-A", "messages": [{"role": "user", "content": "y"}]}))
    eng_a.custom_sequences = [{"id": "req-short-2", "slot": 0, "state": "generating", "output_tokens": 1}]
    clock_now[0] += 0.5
    mono_now[0] += 0.5
    sampler.register(router.state(), clock_now[0], mono_now[0])
    eng_a.custom_sequences = None

    snap_reqs = sampler.snapshot_view()["requests"]
    ids = [r["id"] for r in snap_reqs]
    assert ids.count("req-seq-1") == 1, snap_reqs
    assert ids.count("req-short-2") == 1, snap_reqs
    by_id = {r["id"]: r for r in snap_reqs}
    assert by_id["req-seq-1"]["slot"] == "Model-B:0"
    assert by_id["req-short-2"]["slot"] == "Model-A:0" and by_id["req-short-2"]["active"] is False

    # A15 & A20: verify Anthropic alias records canonical model in Registry, and token-protected /health hides models!
    registry = Registry(str(tmp_path / "a15_20.sqlite"), automatic_writes=False)
    auth_headers = {"Authorization": "Bearer secret-tok-123"}
    policy = Policy.create("127.0.0.1", token="secret-tok-123")
    try:
        with running_server(router, registry, policy=policy) as server:
            # Unauthenticated /health omits loaded_models and models!
            st_h_anon, _, raw_h_anon = http_request(server, "GET", "/health")
            body_h_anon = json.loads(raw_h_anon)
            assert st_h_anon == 200
            assert set(body_h_anon.keys()) == {"status", "engine", "queue"}
            assert "Model-A" not in raw_h_anon.decode() and "Model-B" not in raw_h_anon.decode()

            # Even on 503 error, unauthenticated /health must not leak model names!
            eng_b.engine_state = "error"
            st_he_anon, _, raw_he_anon = http_request(server, "GET", "/health")
            assert st_he_anon == 503
            assert "Model-B" not in raw_he_anon.decode() and "models" not in json.loads(raw_he_anon)
            eng_b.engine_state = "idle"

            # Authenticated /health includes loaded_models and per-model breakdown!
            st_h_auth, _, raw_h_auth = http_request(server, "GET", "/health", headers=auth_headers)
            body_h_auth = json.loads(raw_h_auth)
            assert st_h_auth == 200
            assert body_h_auth["loaded_models"] == ["Model-A", "Model-B"]
            assert set(body_h_auth["models"]) == {"Model-A", "Model-B"}

            # A15: POST /v1/messages using alias "alias-b" echoes "alias-b" in HTTP response, but records canonical "Model-B" in Registry!
            st_ant, _, raw_ant = http_request(
                server,
                "POST",
                "/v1/messages",
                headers=auth_headers,
                body={"model": "alias-b", "max_tokens": 32, "messages": [{"role": "user", "content": "hello"}]},
            )
            assert st_ant == 200
            assert json.loads(raw_ant)["model"] == "alias-b"
            registry.flush()
            rows_b = registry.requests(limit=10, model="Model-B")
            assert len(rows_b) == 1 and rows_b[0]["model"] == "Model-B"
            assert registry.requests(limit=10, model="alias-b") == []

            # A24: active_profile in /api/state and /api/models reflects primary model (2x65536), NOT summed (6x327680)!
            st_state, _, raw_state = http_request(server, "GET", "/api/state", headers=auth_headers)
            assert st_state == 200
            body_state = json.loads(raw_state)
            assert body_state["slots"] == 6 and body_state["max_context"] == 65536 + 262144
            assert body_state["active_profile"]["id"] == "2x65536"
            assert body_state["active_profile"]["slots"] == 2
            assert body_state["active_profile"]["context"] == 65536

            st_models, _, raw_models = http_request(server, "GET", "/api/models", headers=auth_headers)
            assert st_models == 200
            body_models = json.loads(raw_models)
            assert body_models["active_profile"]["id"] == "2x65536"
    finally:
        registry.close()


def test_a9_memory_fits_contract_and_a21_a22_a23_concurrency_invariants() -> None:
    """Verify 2-arg `memory_fits` contract (`A9`/`A25`), multi-slot drain fairness (`A21`), cancel wakeup (`A22`), and lock-free `start_engine` (`A23`)."""
    # 1) A9 & A25: 1-arg `memory_fits` is rejected fail-loud with ValueError; 2-arg `memory_fits` never evicts idle co-residents before validation!
    with pytest.raises(ValueError, match="two arguments"):
        MultiEngineRouter(
            catalog_models=("Model-A",),
            auto_load_lru=True,
            memory_fits=lambda target: True,  # type: ignore[arg-type]
            loader=lambda mid: CoResidentStubEngine(mid),
        )

    eng_a = CoResidentStubEngine("Model-A")
    eng_b = CoResidentStubEngine("Model-B")
    sizes = {"Model-A": 45, "Model-B": 45, "Model-Impossible": 120, "Model-Large": 80}

    router_2arg = MultiEngineRouter(
        engines={"Model-A": eng_a, "Model-B": eng_b},
        catalog_models=tuple(sizes.keys()),
        auto_load_lru=True,
        memory_fits=lambda target, residents: sum(sizes[m] for m in residents) + sizes[target] <= 100,
        loader=lambda mid: CoResidentStubEngine(mid),
    )
    with pytest.raises(ModelLoadError) as exc_507:
        router_2arg.load_model("Model-Impossible")
    assert exc_507.value.status == 507
    assert router_2arg.loaded_models == ["Model-A", "Model-B"]
    assert eng_a.shut_down_called == 0 and eng_b.shut_down_called == 0

    # Hold a lease on Model-A so Model-Large (needs both A and B evicted: 80 + 45 > 100) cannot fit -> 503 WITHOUT evicting idle Model-B!
    queue_a = router_2arg.loaded_queues()["Model-A"]
    queue_a.acquire_lease()
    try:
        with pytest.raises(ModelLoadError) as exc_503:
            router_2arg.load_model("Model-Large")
        assert exc_503.value.status == 503
        assert router_2arg.loaded_models == ["Model-A", "Model-B"]
        assert eng_b.shut_down_called == 0
    finally:
        queue_a.release_lease()

    # 2) A21: 3 concurrent prefills on Model-A MUST drain to 0 at their slice boundary and grant waiting Model-B (zero starvation).
    arb = GPUExecutionArbiter(max_concurrent_prefills=1)
    t_a1 = arb.new_ticket("Model-A")
    t_a2 = arb.new_ticket("Model-A")
    t_a3 = arb.new_ticket("Model-A")
    arb.acquire_prefill(t_a1)
    arb.acquire_prefill(t_a2)
    arb.acquire_prefill(t_a3)

    b_entered = threading.Event()
    b_finish = threading.Event()

    def worker_b() -> None:
        tb = arb.new_ticket("Model-B")
        try:
            arb.acquire_prefill(tb)
            b_entered.set()
            b_finish.wait(timeout=3.0)
        finally:
            arb.release(tb)

    tb_thread = threading.Thread(target=worker_b)
    tb_thread.start()
    time.sleep(0.03)
    assert not b_entered.is_set()

    # Checkpoint R1, R2, R3 of Model-A on background threads: none of them may re-enter before Model-B gets its turn!
    a_reentered = threading.Event()

    def checkpoint_worker(tk: Any) -> None:
        arb.checkpoint_prefill_slice(tk)
        a_reentered.set()
        arb.release(tk)

    ta_threads = [threading.Thread(target=checkpoint_worker, args=(tk,)) for tk in (t_a1, t_a2, t_a3)]
    for th in ta_threads:
        th.start()

    assert b_entered.wait(timeout=2.0), "Model-B was starved by 3 concurrent Model-A prefills!"
    assert not a_reentered.is_set()
    b_finish.set()
    tb_thread.join(timeout=2.0)
    for th in ta_threads:
        th.join(timeout=2.0)
    assert a_reentered.is_set()

    # 3) A22: cancelling waiting Model-B immediately unblocks waiting R2 of Model-A so it shares R1's active prefill!
    arb2 = GPUExecutionArbiter(max_concurrent_prefills=1)
    r1 = arb2.new_ticket("Model-A")
    arb2.acquire_prefill(r1)
    tb_cancel = arb2.new_ticket("Model-B")
    r2_shared = threading.Event()

    def wait_b_cancel() -> None:
        with pytest.raises(GenerationCancelledError):
            arb2.acquire_prefill(tb_cancel)

    def wait_a_r2() -> None:
        r2 = arb2.new_ticket("Model-A")
        try:
            arb2.acquire_prefill(r2)
            r2_shared.set()
        finally:
            arb2.release(r2)

    th_bc = threading.Thread(target=wait_b_cancel)
    th_bc.start()
    time.sleep(0.02)
    th_r2 = threading.Thread(target=wait_a_r2)
    th_r2.start()
    time.sleep(0.02)
    assert not r2_shared.is_set()
    arb2.cancel_ticket(tb_cancel)
    assert r2_shared.wait(timeout=1.0), "Cancelling Model-B did not immediately grant waiting same-model R2!"
    th_bc.join(timeout=2.0)
    th_r2.join(timeout=2.0)
    arb2.release(r1)

    # 4) A23: load_model(..., start_session=True) waiting inside start_engine() does NOT hold _lifecycle_lock!
    in_start = threading.Event()
    release_start = threading.Event()

    class SlowStartEngine(CoResidentStubEngine):
        def start_engine(self) -> dict[str, Any]:
            in_start.set()
            release_start.wait(timeout=5.0)
            return {"phase": "ready"}

    slow_a = SlowStartEngine("Model-A")
    idle_b = CoResidentStubEngine("Model-B")
    router_lock = MultiEngineRouter(
        engines={"Model-A": slow_a, "Model-B": idle_b},
        catalog_models=("Model-A", "Model-B", "Model-D"),
        auto_load_lru=True,
        loader=lambda mid: CoResidentStubEngine(mid),
    )
    start_done = threading.Event()

    def call_start_a() -> None:
        res = router_lock.load_model("Model-A", start_session=True)
        assert res["engine_start"]["phase"] == "ready"
        start_done.set()

    th_start = threading.Thread(target=call_start_a)
    th_start.start()
    assert in_start.wait(timeout=2.0)

    # While Model-A is blocked in start_engine(), loading Model-D and unloading Model-B succeed immediately (while unloading Model-A is refused 409 by its lease)!
    res_d = router_lock.load_model("Model-D")
    assert res_d["loaded"] is True
    res_un_b = router_lock.unload_model("Model-B")
    assert res_un_b["unloaded"] is True
    with pytest.raises(ModelLoadError) as exc_409:
        router_lock.unload_model("Model-A")
    assert exc_409.value.status == 409

    release_start.set()
    th_start.join(timeout=2.0)
    assert start_done.is_set()
