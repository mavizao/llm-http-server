"""Multi-model co-residency router and fair GPU execution slice arbiter.

Responsibilities:
- Orchestrate `dict[str, MultiplexedQueue]` on a single HTTP port (`MultiEngineRouter`), routing requests by `"model"`
  while tracking per-model LRU usage timestamps and active pre-admission usage leases (`LeasedQueueProxy`).
- Enforce fair GPU prefill/decode slice scheduling across co-resident models (`GPUExecutionArbiter` /
  `ArbitroExecucaoGPU`) so concurrent decode streams are not starved by heavy prefill bursts on sibling models while
  allowing same-model slots to batch prefills together.
- Support in-process hot-loading and unloading (`load_model`, `unload_model`) and optional `--auto-load-lru`
  on-demand loading with strict protection of any model that has `in_flight > 0`, waiting requests, or active leases.

@package llm_http_server.core.router_engine
"""

from __future__ import annotations

import collections
from contextlib import contextmanager
from copy import deepcopy
import inspect
import sys
import threading
import time
import traceback
from typing import Any, Callable, Iterable, Iterator, Mapping

from .. import __version__
from ..contract import (MEDIA_TYPES, Capabilities, Engine, Event, Media, MediaBudget, ModelSwitchInProgress, Request,
                        ServerStopping, State)
from ..recovery import Tentativa
from .queue import STOPPING_MESSAGE, SWITCH_MESSAGE, AdmittedGeneration, GenerationCancelledError, MultiplexedQueue


def format_public_capabilities(engine: Engine) -> dict[str, Any]:
    """Describe the engine capabilities for the web pages and API clients.

    @param engine Engine or queue exposing `capabilities` and `sampling_defaults`.
    @return Public `capabilities` dictionary.
    @throws ValueError Invalid sampling configuration of the engine (`sampling_defaults`).
    """
    capabilities = engine.capabilities
    return {
        "media": ["images" if kind == "image" else kind for kind in MEDIA_TYPES if kind in capabilities.media],
        "parameters": sorted(capabilities.parameters),
        "default_thinking": capabilities.default_thinking,
        "thinking_efforts": list(capabilities.thinking_efforts),
        "thinking_effort_labels": dict(capabilities.thinking_effort_labels),
        "default_max_tokens": capabilities.default_max_tokens,
        "max_output_tokens": capabilities.max_output_tokens,
        "default_sampling": {
            "thinking": engine.sampling_defaults(True),
            "non_thinking": engine.sampling_defaults(False),
        },
    }


class ModelNotLoadedError(LookupError):
    """Requested model is not currently loaded on this server (answered as HTTP 404)."""

    status = 404

    def __init__(self, model: str, loaded_models: Iterable[str], *, cataloged: bool = False,
                 auto_load_enabled: bool = False) -> None:
        """Build a descriptive 404 refusal naming the requested model and the loaded ones.

        @param model Requested model identifier.
        @param loaded_models Currently loaded co-resident model identifiers.
        @param cataloged True when the model exists in the server catalog.
        @param auto_load_enabled True when `--auto-load-lru` is enabled.
        """
        self.model = model
        self.loaded_models = tuple(loaded_models)
        self.cataloged = cataloged
        loaded_list = ", ".join(self.loaded_models) if self.loaded_models else "none"
        if not model:
            message = f"model: no model is currently loaded on this server (loaded models: {loaded_list})."
        elif cataloged and not auto_load_enabled:
            message = (f"model: '{model}' is cataloged on this server but is not currently loaded "
                       f"(loaded models: {loaded_list}). Load it via POST /api/model/load or enable --auto-load-lru.")
        else:
            message = (f"model: '{model}' is not loaded on this server "
                       f"(loaded models: {loaded_list}; see GET /v1/models).")
        super().__init__(message)


class ModelLoadError(RuntimeError):
    """In-process model load or unload request failed or was refused."""

    def __init__(self, status: int, message: str) -> None:
        """Store the HTTP status and the English error message.

        @param status HTTP status code (400, 404, 409, 500, 501, 503, 507).
        @param message English error message.
        """
        super().__init__(message)
        self.status = int(status)
        self.message = message


class _NoOpRegistry:
    """Fallback metrics sink used before `create_server` binds a live `Registry`."""

    def publish(self, name: str, value: float, instant: float | None = None) -> None:
        """Discard metric samples when no registry is bound."""

    def record_request(self, row: dict[str, Any]) -> None:
        """Discard request rows when no registry is bound."""


class _SliceTicket:
    """Active GPU execution slice state for one running generation."""

    __slots__ = ("model_id", "phase", "released", "cancelled", "waiter")

    def __init__(self, model_id: str) -> None:
        """Start unbound before entering prefill.

        @param model_id Model identifier owning this ticket.
        """
        self.model_id = model_id
        self.phase: str | None = None
        self.released = False
        self.cancelled = False
        self.waiter: _WaitEntry | None = None


class _WaitEntry:
    """One request waiting for a prefill slice in the fair arbiter."""

    __slots__ = ("model_id", "arrival_seq", "granted", "cancelled")

    def __init__(self, model_id: str, arrival_seq: int) -> None:
        """Store the model and arrival order.

        @param model_id Model requesting prefill.
        @param arrival_seq Monotonic arrival sequence number.
        """
        self.model_id = model_id
        self.arrival_seq = arrival_seq
        self.granted = False
        self.cancelled = False


class GPUExecutionArbiter:
    """Fair GPU execution slice scheduler across co-resident models.

    @llmdoc Limits concurrent heavy prefill phases across distinct models (`max_concurrent_prefills`, default 1) using
            round-robin model turn ordering so a burst of prefills on one model cannot starve another model, while
            allowing multiple slots of the SAME model to batch prefills together and allowing decode phases across all
            co-resident models to execute simultaneously without blocking on prefill.
    """

    def __init__(self, max_concurrent_prefills: int = 1, max_concurrent_decodes: int | None = None) -> None:
        """Configure the arbiter limits.

        @param max_concurrent_prefills Maximum distinct models executing prefill slices simultaneously (>= 1).
        @param max_concurrent_decodes Optional cap on concurrent decode requests across models (None = unlimited).
        @throws ValueError Invalid concurrency limits.
        """
        if (
            isinstance(max_concurrent_prefills, bool)
            or not isinstance(max_concurrent_prefills, int)
            or max_concurrent_prefills < 1
        ):
            raise ValueError(f"max_concurrent_prefills must be an integer >= 1, got {max_concurrent_prefills!r}")
        if max_concurrent_decodes is not None and (
            isinstance(max_concurrent_decodes, bool)
            or not isinstance(max_concurrent_decodes, int)
            or max_concurrent_decodes < 1
        ):
            raise ValueError(f"max_concurrent_decodes must be None or an integer >= 1, got {max_concurrent_decodes!r}")
        self.max_concurrent_prefills = max_concurrent_prefills
        self.max_concurrent_decodes = max_concurrent_decodes
        self._condition = threading.Condition()
        self._active_prefills = 0
        """Distinct models currently holding a prefill slice."""
        self._active_prefill_requests = 0
        """Total requests currently inside prefill across all models."""
        self._active_decodes = 0
        self._turn_counter = 0
        self._arrival_counter = 0
        self._interrupted = False
        self._waiters: list[_WaitEntry] = []
        self._stats: dict[str, dict[str, int]] = {}

    def _model_stats(self, model_id: str) -> dict[str, int]:
        """Return or initialize the per-model counter dictionary (caller holds `_condition`)."""
        stats = self._stats.get(model_id)
        if stats is None:
            stats = {
                "active_prefills": 0,
                "active_decodes": 0,
                "prefill_slices": 0,
                "decode_slices": 0,
                "prefill_waits": 0,
                "last_turn": 0,
            }
            self._stats[model_id] = stats
        return stats

    def _decrement_model_prefill_locked(self, model_id: str) -> None:
        """Decrement active prefill counters for `model_id`, freeing the model slot when its count hits zero."""
        st = self._model_stats(model_id)
        if st["active_prefills"] > 0:
            st["active_prefills"] -= 1
            self._active_prefill_requests = max(0, self._active_prefill_requests - 1)
            if st["active_prefills"] == 0:
                self._active_prefills = max(0, self._active_prefills - 1)

    def _other_model_waiting_locked(self, model_id: str) -> bool:
        """Return True when at least one uncancelled waiting entry belongs to a model other than `model_id`."""
        return any(not w.cancelled and not w.granted and w.model_id != model_id for w in self._waiters)

    def _grant_next_prefill_locked(self) -> None:
        """Wake waiting requests for the highest-priority model (oldest `last_turn`, then earliest `arrival_seq`)."""
        if self._interrupted:
            self._condition.notify_all()
            return
        self._waiters = [w for w in self._waiters if not w.cancelled]
        while self._waiters:
            # Allow a waiter belonging to an already-active prefill model ONLY when no other model is waiting in queue,
            # or select a new model when `_active_prefills < max_concurrent_prefills` (forcing active concurrent prefills
            # of one model to drain to zero at their next slice boundary before re-admitting when a sibling model waits).
            eligible_indices = [
                idx for idx, w in enumerate(self._waiters)
                if self._active_prefills < self.max_concurrent_prefills
                or (
                    self._model_stats(w.model_id)["active_prefills"] > 0
                    and not self._other_model_waiting_locked(w.model_id)
                )
            ]
            if not eligible_indices:
                break
            best_idx = min(
                eligible_indices,
                key=lambda idx: (
                    self._model_stats(self._waiters[idx].model_id)["last_turn"],
                    self._waiters[idx].arrival_seq,
                ),
            )
            chosen_model = self._waiters[best_idx].model_id
            st = self._model_stats(chosen_model)
            if st["active_prefills"] == 0:
                self._active_prefills += 1
                self._turn_counter += 1
                st["last_turn"] = self._turn_counter
            remaining: list[_WaitEntry] = []
            for waiter in self._waiters:
                if waiter.model_id == chosen_model:
                    waiter.granted = True
                    self._active_prefill_requests += 1
                    st["active_prefills"] += 1
                    st["prefill_slices"] += 1
                else:
                    remaining.append(waiter)
            self._waiters = remaining
        self._condition.notify_all()

    def new_ticket(self, model_id: str) -> _SliceTicket:
        """Create an unbound execution slice ticket for `model_id`."""
        return _SliceTicket(model_id)

    def cancel_ticket(self, ticket: _SliceTicket) -> None:
        """Cancel any pending prefill or decode wait for `ticket`, re-evaluating waiters immediately.

        @param ticket Ticket to cancel.
        """
        with self._condition:
            ticket.cancelled = True
            w = ticket.waiter
            if w is not None:
                w.cancelled = True
                if not w.granted and w in self._waiters:
                    self._waiters.remove(w)
                    ticket.waiter = None
                    self._grant_next_prefill_locked()
                    return
            self._condition.notify_all()

    def interrupt(self) -> None:
        """Interrupt all threads currently waiting in the arbiter because the server is stopping."""
        with self._condition:
            self._interrupted = True
            self._condition.notify_all()

    def acquire_prefill(self, ticket: _SliceTicket, *,
                        should_cancel: Callable[[], bool] | None = None) -> None:
        """Acquire a fair prefill slice for `ticket`, sharing the model slot with same-model requests.

        @param ticket Ticket entering prefill.
        @param should_cancel Optional predicate polled while waiting to abort if the client disconnected.
        @throws ServerStopping The arbiter was interrupted for server shutdown.
        @throws GenerationCancelledError The ticket or client cancelled while waiting.
        """
        if should_cancel is not None and should_cancel():
            self.cancel_ticket(ticket)
        with self._condition:
            if self._interrupted:
                raise ServerStopping(STOPPING_MESSAGE)
            if ticket.cancelled:
                raise GenerationCancelledError("Generation cancelled before acquiring prefill slice.")
            if ticket.phase == "prefill":
                return
            st = self._model_stats(ticket.model_id)
            other_waiting = self._other_model_waiting_locked(ticket.model_id)
            if st["active_prefills"] > 0 and not other_waiting:
                self._active_prefill_requests += 1
                st["active_prefills"] += 1
                st["prefill_slices"] += 1
                ticket.phase = "prefill"
                return
            if st["active_prefills"] == 0 and self._active_prefills < self.max_concurrent_prefills and not self._waiters:
                self._active_prefills += 1
                self._active_prefill_requests += 1
                self._turn_counter += 1
                st["active_prefills"] += 1
                st["prefill_slices"] += 1
                st["last_turn"] = self._turn_counter
                ticket.phase = "prefill"
                return
            self._arrival_counter += 1
            waiter = _WaitEntry(ticket.model_id, self._arrival_counter)
            ticket.waiter = waiter
            self._waiters.append(waiter)
            st["prefill_waits"] += 1

        poll_s = 0.1 if should_cancel is not None else None
        try:
            while True:
                with self._condition:
                    ready = self._condition.wait_for(
                        lambda: waiter.granted or waiter.cancelled or ticket.cancelled or self._interrupted,
                        timeout=poll_s,
                    )
                    if ready:
                        ticket.waiter = None
                        if self._interrupted or ticket.cancelled or waiter.cancelled:
                            if waiter.granted:
                                self._decrement_model_prefill_locked(ticket.model_id)
                                waiter.granted = False
                                waiter.cancelled = True
                                self._grant_next_prefill_locked()
                            elif waiter in self._waiters:
                                self._waiters.remove(waiter)
                                waiter.cancelled = True
                                self._grant_next_prefill_locked()
                            else:
                                waiter.cancelled = True
                            if self._interrupted:
                                raise ServerStopping(STOPPING_MESSAGE)
                            raise GenerationCancelledError("Generation cancelled while waiting for prefill slice.")
                        ticket.phase = "prefill"
                        return
                if should_cancel is not None and should_cancel():
                    self.cancel_ticket(ticket)
        except BaseException:
            with self._condition:
                if ticket.phase != "prefill":
                    ticket.waiter = None
                    if waiter.granted:
                        self._decrement_model_prefill_locked(ticket.model_id)
                        waiter.granted = False
                        waiter.cancelled = True
                        self._grant_next_prefill_locked()
                    elif waiter in self._waiters:
                        self._waiters.remove(waiter)
                        waiter.cancelled = True
                        self._grant_next_prefill_locked()
                    else:
                        waiter.cancelled = True
            raise

    def checkpoint_prefill_slice(self, ticket: _SliceTicket, *,
                                 should_cancel: Callable[[], bool] | None = None) -> None:
        """Yield and re-acquire the prefill slice at a chunk boundary only when a different model is waiting.

        @param ticket Ticket currently in `prefill` phase.
        @param should_cancel Optional cancellation predicate forwarded to `acquire_prefill`.
        """
        with self._condition:
            if self._interrupted:
                raise ServerStopping(STOPPING_MESSAGE)
            if ticket.cancelled:
                raise GenerationCancelledError("Generation cancelled at prefill slice boundary.")
            if ticket.phase != "prefill":
                return
            other_waiting = self._other_model_waiting_locked(ticket.model_id)
            if not other_waiting:
                self._model_stats(ticket.model_id)["prefill_slices"] += 1
                return
            self._decrement_model_prefill_locked(ticket.model_id)
            ticket.phase = None
            self._grant_next_prefill_locked()
        self.acquire_prefill(ticket, should_cancel=should_cancel)

    def transition_to_decode(self, ticket: _SliceTicket, *,
                             should_cancel: Callable[[], bool] | None = None) -> None:
        """Release any held prefill slice and enter concurrent decode.

        @param ticket Ticket transitioning to `decode`.
        @param should_cancel Optional predicate polled while waiting on `max_concurrent_decodes`.
        @throws ServerStopping The arbiter was interrupted for server shutdown.
        @throws GenerationCancelledError The ticket or client cancelled while waiting for a decode slot.
        """
        if should_cancel is not None and should_cancel():
            self.cancel_ticket(ticket)
        with self._condition:
            if ticket.phase == "decode":
                if self._interrupted:
                    raise ServerStopping(STOPPING_MESSAGE)
                if ticket.cancelled:
                    raise GenerationCancelledError("Generation cancelled during decode.")
                self._model_stats(ticket.model_id)["decode_slices"] += 1
                return
            if ticket.phase == "prefill":
                self._decrement_model_prefill_locked(ticket.model_id)
                ticket.phase = None
                self._grant_next_prefill_locked()
            if self._interrupted:
                raise ServerStopping(STOPPING_MESSAGE)
            if ticket.cancelled:
                raise GenerationCancelledError("Generation cancelled before entering decode.")
            if self.max_concurrent_decodes is None or self._active_decodes < self.max_concurrent_decodes:
                st = self._model_stats(ticket.model_id)
                self._active_decodes += 1
                st["active_decodes"] += 1
                st["decode_slices"] += 1
                ticket.phase = "decode"
                return

        poll_s = 0.1 if should_cancel is not None else None
        while True:
            with self._condition:
                ready = self._condition.wait_for(
                    lambda: (
                        self._active_decodes < (self.max_concurrent_decodes or 1)
                        or ticket.cancelled
                        or self._interrupted
                    ),
                    timeout=poll_s,
                )
                if ready:
                    if self._interrupted:
                        raise ServerStopping(STOPPING_MESSAGE)
                    if ticket.cancelled:
                        raise GenerationCancelledError("Generation cancelled while waiting for decode slice.")
                    st = self._model_stats(ticket.model_id)
                    self._active_decodes += 1
                    st["active_decodes"] += 1
                    st["decode_slices"] += 1
                    ticket.phase = "decode"
                    return
            if should_cancel is not None and should_cancel():
                self.cancel_ticket(ticket)

    def release(self, ticket: _SliceTicket) -> None:
        """Release whichever slice `ticket` currently holds. Idempotent.

        @param ticket Ticket finishing or aborting.
        """
        with self._condition:
            if ticket.released:
                return
            ticket.released = True
            st = self._model_stats(ticket.model_id)
            if ticket.phase == "prefill":
                self._decrement_model_prefill_locked(ticket.model_id)
                ticket.phase = None
                self._grant_next_prefill_locked()
            elif ticket.phase == "decode":
                self._active_decodes = max(0, self._active_decodes - 1)
                st["active_decodes"] = max(0, st["active_decodes"] - 1)
                ticket.phase = None
                self._condition.notify_all()

    @contextmanager
    def prefill_slice(self, model_id: str) -> Iterator[None]:
        """Context manager acquiring and releasing one fair prefill slice for `model_id`."""
        ticket = _SliceTicket(model_id)
        self.acquire_prefill(ticket)
        try:
            yield
        finally:
            self.release(ticket)

    @contextmanager
    def decode_slice(self, model_id: str) -> Iterator[None]:
        """Context manager acquiring and releasing a concurrent decode slice for `model_id`."""
        ticket = _SliceTicket(model_id)
        self.transition_to_decode(ticket)
        try:
            yield
        finally:
            self.release(ticket)

    def wrap_generation(
        self,
        model_id: str,
        open_events: Callable[[], Iterator[Event]],
        *,
        should_cancel: Callable[[], bool] | None = None,
        bind_wake: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> Iterator[Event]:
        """Wrap an engine generation stream with fair prefill/decode slice transitions and instant cancellation.

        @param model_id Model identifier running the generation.
        @param open_events Zero-argument callable returning the underlying engine event iterator.
        @param should_cancel Optional cancellation predicate from `MultiplexedQueue`.
        @param bind_wake Optional hook binder so `AdmittedGeneration.cancel()` immediately wakes arbiter waits.
        @return Yielded contract events.
        """
        ticket = _SliceTicket(model_id)
        events: Iterator[Event] | None = None
        reading_chunks = 0
        if bind_wake is not None:
            bind_wake(lambda: self.cancel_ticket(ticket))
        try:
            self.acquire_prefill(ticket, should_cancel=should_cancel)
            events = open_events()
            for event in events:
                kind = event.get("type")
                if kind == "phase":
                    if event.get("phase") == "reading":
                        reading_chunks += 1
                        if reading_chunks > 1:
                            self.checkpoint_prefill_slice(ticket, should_cancel=should_cancel)
                    elif event.get("phase") == "generating":
                        self.transition_to_decode(ticket, should_cancel=should_cancel)
                elif kind in ("thinking", "text", "tool_call", "logprobs"):
                    if ticket.phase != "decode":
                        self.transition_to_decode(ticket, should_cancel=should_cancel)
                elif kind in ("end", "error"):
                    self.release(ticket)
                yield event
        finally:
            if bind_wake is not None:
                bind_wake(None)
            try:
                close = getattr(events, "close", None)
                if close is not None:
                    close()
            finally:
                self.release(ticket)

    def state(self) -> dict[str, Any]:
        """Return a thread-safe telemetry snapshot of the GPU arbiter."""
        with self._condition:
            return {
                "max_concurrent_prefills": self.max_concurrent_prefills,
                "max_concurrent_decodes": self.max_concurrent_decodes,
                "active_prefills": self._active_prefills,
                "active_prefill_requests": self._active_prefill_requests,
                "active_decodes": self._active_decodes,
                "waiting_prefills": len(self._waiters),
                "models": {mid: dict(st) for mid, st in self._stats.items()},
            }


ArbitroExecucaoGPU = GPUExecutionArbiter


class _ArbitratedEngine(Engine):
    """Thin `Engine` proxy routing `generate()` through `GPUExecutionArbiter`."""

    def __init__(self, model_id: str, engine: Engine, arbiter: GPUExecutionArbiter) -> None:
        """Bind `engine` to `model_id` and `arbiter`.

        @param model_id Canonical model identifier.
        @param engine Raw engine instance.
        @param arbiter Shared GPU execution arbiter.
        """
        self._model_id = model_id
        self._engine = engine
        self._arbiter = arbiter

    @property
    def raw_engine(self) -> Engine:
        """Return the underlying unwrapped engine."""
        return self._engine

    @property
    def capabilities(self) -> Capabilities:  # type: ignore[override]
        """Delegate capabilities to the underlying engine."""
        return self._engine.capabilities

    def check_request(self, request: Request) -> None:
        """Delegate request validation."""
        self._engine.check_request(request)

    def count_tokens(self, request: Request) -> int:
        """Delegate prompt token counting."""
        return self._engine.count_tokens(request)

    def generate(self, request: Request) -> Iterator[Event]:
        """Run `engine.generate` under `GPUExecutionArbiter` slice scheduling."""
        return self._arbiter.wrap_generation(self._model_id, lambda: self._engine.generate(request))

    def generate_cancellable(
        self,
        request: Request,
        *,
        should_cancel: Callable[[], bool] | None = None,
        bind_wake: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> Iterator[Event]:
        """Run `engine.generate` under `GPUExecutionArbiter` with cancellation hooks bound to the queue place."""
        aguardando = isinstance(request, Tentativa)

        def cancelar() -> bool:
            if should_cancel is not None and should_cancel():
                return True
            if aguardando:
                request.verificar()
            return False

        def abrir() -> Iterator[Event]:
            nonlocal aguardando
            if aguardando:
                request.verificar()  # The arbiter may have waited past the retry deadline.
                aguardando = False
            return self._engine.generate(request)

        return self._arbiter.wrap_generation(
            self._model_id,
            abrir,
            should_cancel=cancelar if aguardando else should_cancel,
            bind_wake=bind_wake,
        )

    def state(self) -> State:
        """Delegate state snapshot."""
        return self._engine.state()

    def model_metadata(self) -> State:
        """Delegate fast model metadata lookup."""
        return self._engine.model_metadata()

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Delegate sampling defaults."""
        return self._engine.sampling_defaults(thinking)

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> object:
        """Delegate media preparation."""
        return self._engine.prepare_media(media_item, budget)

    def start_engine(self) -> dict[str, Any]:
        """Delegate session warm-up."""
        return self._engine.start_engine()

    def shut_down(self) -> None:
        """Delegate engine shutdown."""
        self._engine.shut_down()


class LeasedQueueProxy(Engine):
    """Lightweight `Engine` proxy holding one active usage lease on a resolved `MultiplexedQueue`.

    @llmdoc Prevents LRU eviction or `unload_model` from shutting down the resolved queue between `resolve_engine` and
            `admit()` / `generate()` (or `count_tokens`, media preparation, and `check_request`). Once `admit()` or
            `generate()` atomically claims a `_Place` in the queue (`_running` or `_waiting`), the temporary pre-admit
            lease is transferred/released seamlessly without leaving any unprotected gap.
    """

    def __init__(self, queue: MultiplexedQueue) -> None:
        """Wrap `queue` whose active lease has already been incremented.

        @param queue Leased `MultiplexedQueue`.
        """
        self._queue = queue
        self._lease_lock = threading.Lock()
        self._released = False

    @property
    def queue(self) -> MultiplexedQueue:
        """Return the underlying `MultiplexedQueue`."""
        return self._queue

    @property
    def underlying_engine(self) -> Engine:
        """Return the engine wrapped by the underlying `MultiplexedQueue`."""
        return self._queue.underlying_engine

    @property
    def slots(self) -> int:
        """Return the slot count of the underlying queue."""
        return self._queue.slots

    @property
    def in_flight(self) -> int:
        """Return the number of running requests in the underlying queue."""
        return self._queue.in_flight

    @property
    def waiting_count(self) -> int:
        """Return the number of waiting requests in the underlying queue."""
        return self._queue.waiting_count

    @property
    def active_leases(self) -> int:
        """Return the number of active leases on the underlying queue."""
        return self._queue.active_leases

    @property
    def capabilities(self) -> Capabilities:  # type: ignore[override]
        """Delegate capabilities to the underlying queue."""
        return self._queue.capabilities

    def release_lease(self) -> None:
        """Idempotently release the held pre-admission lease on the underlying queue."""
        with self._lease_lock:
            if self._released:
                return
            self._released = True
        self._queue.release_lease()

    def close(self) -> None:
        """Alias for `release_lease`."""
        self.release_lease()

    def __enter__(self) -> "LeasedQueueProxy":
        """Enter context manager."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release the lease on context exit."""
        self.release_lease()

    def __del__(self) -> None:
        """Safety-net cleanup if a caller drops the proxy without calling `admit()` or `release_lease()`."""
        try:
            self.release_lease()
        except Exception:
            pass

    def check_request(self, request: Request) -> None:
        """Delegate request validation while keeping the pre-admission lease active."""
        self._queue.check_request(request)

    def count_tokens(self, request: Request) -> int:
        """Delegate token counting while keeping the lease active."""
        return self._queue.count_tokens(request)

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Delegate sampling defaults."""
        return self._queue.sampling_defaults(thinking)

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> object:
        """Delegate media preparation while keeping the lease active."""
        return self._queue.prepare_media(media_item, budget)

    def admit(self, request: Request, gave_up: Callable[[], bool] | None = None) -> AdmittedGeneration:
        """Atomically admit `request` into the queue before releasing the pre-admission lease."""
        try:
            return self._queue.admit(request, gave_up)
        finally:
            self.release_lease()

    def generate(self, request: Request) -> Iterator[Event]:
        """Atomically admit `request` into the queue before releasing the pre-admission lease, returning its events."""
        try:
            generation = self._queue.admit(request)
        except ModelSwitchInProgress as error:
            self.release_lease()
            return iter((MultiplexedQueue._blocked_event(error),))
        except BaseException:
            self.release_lease()
            raise
        self.release_lease()
        return generation

    def state(self) -> State:
        """Delegate state snapshot."""
        return self._queue.state()

    def model_metadata(self) -> State:
        """Delegate fast model metadata lookup."""
        return self._queue.model_metadata()

    def start_engine(self) -> dict[str, Any]:
        """Delegate session warm-up while keeping the lease active until completion."""
        return self._queue.start_engine()

    def shut_down(self) -> None:
        """Release any held lease and delegate shutdown."""
        self.release_lease()
        self._queue.shut_down()


def _memory_fits_arity(callback: Callable[..., bool]) -> int:
    """Determine whether `memory_fits` accepts `(model_id, resident_models)` (2) or `(model_id,)` (1)."""
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return 1
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 2
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    return 2 if positional >= 2 else 1


class MultiEngineRouter(Engine):
    """Co-resident multi-model router managing `dict[str, MultiplexedQueue]` on a single HTTP port.

    @llmdoc Each loaded model owns an isolated `MultiplexedQueue` with its own slots and `Capabilities`, while sharing
            a fair `GPUExecutionArbiter` and a single metrics `Registry`. Supports hot-load/unload via `/api/model/load`
            and `/api/model/unload`, as well as optional `--auto-load-lru` on-demand loading that evicts only idle LRU
            models (`in_flight == 0`, `queue == 0`, and `active_leases == 0`, atomically verified with
            `MultiplexedQueue.reserve_switch()`).
    """

    def __init__(
        self,
        engines: Mapping[str, Engine] | None = None,
        registry: Any = None,
        *,
        default_model: str | None = None,
        auto_load_lru: bool = False,
        max_loaded_models: int | None = None,
        loader: Callable[[str], Engine] | None = None,
        unloader: Callable[[str, Engine], None] | None = None,
        catalog_models: Iterable[str] | Callable[[], Iterable[str]] | None = None,
        aliases: Mapping[str, str] | None = None,
        memory_fits: Callable[[str, list[str]], bool] | None = None,
        preflight_check: Callable[[str], None] | None = None,
        arbiter: GPUExecutionArbiter | None = None,
    ) -> None:
        """Initialize the router with co-resident engines and optional LRU hot-loader hooks.

        @param engines Initial mapping of `model_id -> Engine | MultiplexedQueue`.
        @param registry Metrics registry (may be bound later via `bind_registry`).
        @param default_model Explicit default model ID used when a request omits `"model"`. Never silently overwritten.
        @param auto_load_lru True to automatically hot-load cataloged unloaded models on demand (requires `loader`).
        @param max_loaded_models Optional cap on co-resident models before LRU eviction triggers.
        @param loader Callback `loader(canonical_model_id) -> Engine | MultiplexedQueue` for hot-loading.
        @param unloader Optional callback `unloader(canonical_model_id, raw_engine) -> None` invoked on eviction/unload.
        @param catalog_models Known cataloged model IDs (iterable or callable returning iterable).
        @param aliases Optional mapping of case-insensitive alias -> canonical model ID.
        @param memory_fits Optional 2-argument predicate `memory_fits(canonical_model_id, simulated_resident_ids) -> bool`
               evaluating predictive fit against any candidate resident subset (validated with `[]` before evicting any
               resident model; 1-argument live probes are rejected with `ValueError`).
        @param preflight_check Optional validation callback `preflight_check(canonical_model_id) -> None` invoked
               before evicting any resident model.
        @param arbiter Optional `GPUExecutionArbiter` instance (created automatically when None).
        @throws ValueError Invalid `max_loaded_models`, `auto_load_lru=True` without `loader`, or 1-arg `memory_fits`.
        """
        if max_loaded_models is not None and (
            isinstance(max_loaded_models, bool) or not isinstance(max_loaded_models, int) or max_loaded_models < 1
        ):
            raise ValueError(f"max_loaded_models must be None or an integer >= 1, got {max_loaded_models!r}")
        if auto_load_lru and loader is None:
            raise ValueError("auto_load_lru=True requires a `loader` callback to be configured on MultiEngineRouter.")
        if memory_fits is not None and (not callable(memory_fits) or _memory_fits_arity(memory_fits) < 2):
            raise ValueError(
                "memory_fits must accept two arguments (canonical_model_id, simulated_resident_ids) so dry-run "
                "eviction planning can validate fit before unloading any resident model."
            )
        self._registry = registry if registry is not None else _NoOpRegistry()
        self.arbiter = arbiter if arbiter is not None else GPUExecutionArbiter()
        self.auto_load_lru = bool(auto_load_lru)
        self.max_loaded_models = max_loaded_models
        self._loader = loader
        self._unloader = unloader
        self._catalog_source = catalog_models if catalog_models is None or callable(catalog_models) else tuple(catalog_models)
        self._memory_fits = memory_fits
        self._has_real_registry = registry is not None
        self._preflight_check = preflight_check
        self._aliases: dict[str, str] = {
            str(alias).strip().lower(): str(target).strip()
            for alias, target in (aliases or {}).items()
            if str(alias).strip() and str(target).strip()
        }
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._queues: collections.OrderedDict[str, MultiplexedQueue] = collections.OrderedDict()
        self._raw_engines: dict[str, Engine] = {}
        self._capacidades_publicas: dict[str, dict[str, Any]] = {}
        self._lru_seq = 0
        self._last_used_seq: dict[str, int] = {}
        self._last_used_at: dict[str, float] = {}
        self._context_hint: Callable[[State, int], str] | None = None
        self._on_finish: Callable[..., None] | None = None
        self._closed = False
        self._switch_reserved = False
        self._active_loads = 0
        self._configured_default_model: str | None = None

        iniciais = [(str(model_id).strip(), engine) for model_id, engine in (engines or {}).items()]
        por_motor: dict[int, str] = {}
        for modelo, motor in iniciais:
            identidade = id(self._motor_real(motor))
            if identidade in por_motor:
                raise ValueError(f"Models '{por_motor[identidade]}' and '{modelo}' share the same engine instance.")
            por_motor[identidade] = modelo
        for modelo, motor in iniciais:
            self._install_locked(modelo, motor, format_public_capabilities(motor))
        if default_model is not None and str(default_model).strip():
            cleaned_default = str(default_model).strip()
            matched_default = self._match_loaded_locked(cleaned_default)
            if matched_default is not None:
                self._configured_default_model = matched_default
            else:
                canonical_default, _ = self._canonical_catalog_id(cleaned_default)
                self._configured_default_model = canonical_default

    @property
    def configured_default_model(self) -> str | None:
        """Return the explicitly configured default model identifier, or None when none was configured."""
        return self._configured_default_model

    # ------------------------------------------------------------------ wiring & configuration

    def set_auto_load_lru(self, enabled: bool) -> None:
        """Enable or disable `--auto-load-lru` on-demand hot-loading.

        @param enabled Boolean flag.
        @throws ValueError When enabling `auto_load_lru` without a configured `loader`.
        """
        with self._lock:
            if enabled and self._loader is None:
                raise ValueError(
                    "Cannot enable auto_load_lru without a `loader` callback configured on MultiEngineRouter."
                )
            self.auto_load_lru = bool(enabled)

    def register_aliases(self, aliases: Mapping[str, str]) -> None:
        """Add or update case-insensitive model aliases.

        @param aliases Mapping `alias -> canonical_model_id`.
        """
        with self._lock:
            for alias, target in aliases.items():
                if str(alias).strip() and str(target).strip():
                    self._aliases[str(alias).strip().lower()] = str(target).strip()

    def bind_registry(self, registry: Any) -> None:
        """Bind the server metrics `Registry` to all current and future per-model queues.

        @param registry Live `Registry` instance.
        """
        if registry is None:
            return
        with self._lock:
            self._registry = registry
            self._has_real_registry = True
            for queue in self._queues.values():
                queue.bind_registry(registry)

    def set_context_hint(self, hint: Callable[[State, int], str] | None) -> None:
        """Set the context-refusal hint callback on all current and future queues."""
        with self._lock:
            self._context_hint = hint
            for queue in self._queues.values():
                queue.set_context_hint(hint)

    def _bind_queue_on_finish(self, model_id: str, queue: MultiplexedQueue) -> None:
        """Attach a model-prefixed `on_finish` callback so `ThroughputSampler` slot keys match `state()`."""
        callback = self._on_finish
        if callback is None:
            queue.set_on_finish(None)
            return

        def wrapped_on_finish(request_id: str | None, *, slot: int | str | None = None, **kwargs: Any) -> None:
            """Prefix `slot` with `model_id:` to match `MultiEngineRouter.state()["sequences"]` 1:1."""
            if isinstance(slot, str) and slot.startswith(f"{model_id}:"):
                prefixed_slot: str = slot
            else:
                prefixed_slot = f"{model_id}:{0 if slot is None else slot}"
            callback(request_id, slot=prefixed_slot, **kwargs)

        queue.set_on_finish(wrapped_on_finish)

    def set_on_finish(self, on_finish: Callable[..., None] | None) -> None:
        """Set the live-throughput finish callback on all current and future queues."""
        with self._lock:
            self._on_finish = on_finish
            for model_id, queue in self._queues.items():
                self._bind_queue_on_finish(model_id, queue)

    @staticmethod
    def _motor_real(engine: Engine) -> Engine:
        """Identify an engine through the queue and arbiter wrappers owned by this package."""
        while isinstance(engine, (MultiplexedQueue, LeasedQueueProxy, _ArbitratedEngine)):
            engine = engine.raw_engine if isinstance(engine, _ArbitratedEngine) else engine.underlying_engine
        return engine

    def _verificar_motor_novo_locked(
        self, modelo: str, engine: Engine, vitimas: list[tuple[str, MultiplexedQueue, Engine]],
    ) -> None:
        """Reject a loader result whose engine is resident or was already disposed in this load."""
        motor = self._motor_real(engine)
        for residente, instalado in self._raw_engines.items():
            if self._motor_real(instalado) is motor:
                raise ModelLoadError(
                    500, f"Loader for model '{modelo}' returned the engine already used by '{residente}'.",
                )
        for removido, _, descartado in vitimas:
            if self._motor_real(descartado) is motor:
                raise ModelLoadError(500, f"Loader for model '{modelo}' returned the disposed engine of '{removido}'.")

    def _wrap_queue(self, model_id: str, engine: Engine) -> tuple[MultiplexedQueue, Engine]:
        """Wrap `engine` with `GPUExecutionArbiter` and `MultiplexedQueue`."""
        if isinstance(engine, MultiplexedQueue):
            inner = engine.underlying_engine
            if not isinstance(inner, _ArbitratedEngine):
                raw = inner
                engine._engine = _ArbitratedEngine(model_id, raw, self.arbiter)
            else:
                raw = inner.raw_engine
            if engine._model_id is None:
                engine._model_id = model_id
            if self._has_real_registry:
                engine.bind_registry(self._registry)
            queue = engine
        else:
            raw = engine.raw_engine if isinstance(engine, _ArbitratedEngine) else engine
            arbitrated = _ArbitratedEngine(model_id, raw, self.arbiter)
            queue = MultiplexedQueue(arbitrated, self._registry, model_id=model_id)
        queue.set_context_hint(self._context_hint)
        self._bind_queue_on_finish(model_id, queue)
        return queue, raw

    def _touch_locked(self, model_id: str) -> None:
        """Mark `model_id` as most-recently-used (caller holds `_lock`)."""
        self._lru_seq += 1
        self._last_used_seq[model_id] = self._lru_seq
        self._last_used_at[model_id] = time.time()

    def _install_locked(self, model_id: str, engine: Engine, capacidades: dict[str, Any]) -> MultiplexedQueue:
        """Insert a wrapped queue into `_queues` and touch its LRU clock (caller holds `_lock`)."""
        if not model_id:
            raise ValueError("model_id must be a non-empty string")
        queue, raw = self._wrap_queue(model_id, engine)
        self._queues[model_id] = queue
        self._raw_engines[model_id] = raw
        self._capacidades_publicas[model_id] = deepcopy(capacidades)
        self._touch_locked(model_id)
        return queue

    # ------------------------------------------------------------------ catalog & lookup

    def _catalog_list(self, residentes: Iterable[str] | None = None) -> list[str]:
        """Return the known cataloged model identifiers, preserving order."""
        source = self._catalog_source
        if source is None:
            items: list[str] = []
        elif callable(source):
            items = [str(m).strip() for m in source() if str(m).strip()]
        else:
            items = [str(m).strip() for m in source if str(m).strip()]
        seen = {m.lower() for m in items}
        if residentes is None:
            residentes = self.loaded_models
        for loaded_id in residentes:
            if loaded_id.lower() not in seen:
                items.append(loaded_id)
                seen.add(loaded_id.lower())
        return items

    def _canonical_catalog_id(self, requested: str, *, usar_apelido: bool = True) -> tuple[str, bool]:
        """Resolve `requested` against aliases and `catalog_models`.

        @param requested Non-empty model name from the client.
        @return `(canonical_id, is_cataloged)`.
        """
        cleaned = requested.strip()
        lower = cleaned.lower()
        with self._lock:
            alias_target = self._aliases.get(lower) if usar_apelido else None
        target = alias_target or cleaned
        target_lower = target.lower()
        catalog = self._catalog_list()
        for item in catalog:
            if item.lower() == target_lower:
                return item, True
        if alias_target is not None:
            return alias_target, True
        return cleaned, False

    def _match_loaded_locked(self, requested: str, *, somente_id: bool = False) -> str | None:
        """Find a loaded model matching `requested` by exact case-insensitive ID or alias (caller holds `_lock`)."""
        key = requested.strip().lower()
        if not key:
            return None
        for loaded_id in self._queues:
            if loaded_id.lower() == key:
                return loaded_id
        if somente_id:
            return None
        aliased = self._aliases.get(key)
        if aliased is not None:
            aliased_lower = aliased.lower()
            for loaded_id in self._queues:
                if loaded_id.lower() == aliased_lower:
                    return loaded_id
            # An explicit alias must never fall through to another engine's metadata.
            return None
        for loaded_id, queue in self._queues.items():
            try:
                meta_model = str(queue.model_metadata().get("model") or "").strip().lower()
            except Exception:
                continue
            if meta_model and meta_model == key:
                return loaded_id
        return None

    def match_loaded_model(self, requested: str) -> str | None:
        """Resolve `requested` (by ID, alias, or metadata ID) against currently loaded models without auto-loading.

        @param requested Requested model name or alias.
        @return Canonical loaded model ID, or None if not currently loaded.
        """
        if not isinstance(requested, str) or not requested.strip():
            return None
        with self._lock:
            return self._match_loaded_locked(requested)

    @property
    def loaded_models(self) -> list[str]:
        """Return currently loaded co-resident model IDs."""
        with self._lock:
            return list(self._queues.keys())

    def loaded_queues(self) -> dict[str, MultiplexedQueue]:
        """Return a shallow snapshot mapping `model_id -> MultiplexedQueue`."""
        with self._lock:
            return dict(self._queues)

    def primary_queue(self) -> MultiplexedQueue | None:
        """Return the primary loaded queue, or None when empty or when an explicit `default_model` is not loaded."""
        with self._lock:
            if self._configured_default_model is not None:
                matched = self._match_loaded_locked(self._configured_default_model, somente_id=True)
                return self._queues[matched] if matched is not None else None
            return next(iter(self._queues.values()), None)

    # ------------------------------------------------------------------ resolution, hot-load & LRU eviction

    def resolve_leased_engine(self, model: str | None = None, *, auto_load: bool = True) -> LeasedQueueProxy:
        """Resolve the target model's queue and atomically return a `LeasedQueueProxy` holding one active lease.

        @param model Requested model ID or None for the default model.
        @param auto_load True to allow `--auto-load-lru` on-demand loading when enabled.
        @return `LeasedQueueProxy` protecting the queue from LRU eviction until `admit()` or `release_lease()`.
        """
        resolved = self.resolve_engine(model, acquire_lease=True, auto_load=auto_load)
        assert isinstance(resolved, LeasedQueueProxy)
        return resolved

    def resolve_engine(
        self,
        model: str | None = None,
        *,
        acquire_lease: bool = False,
        auto_load: bool = True,
    ) -> MultiplexedQueue | LeasedQueueProxy:
        """Resolve the per-model queue for `model`, updating LRU order or hot-loading when configured.

        @param model Requested model ID from the request body, or None for the default model.
        @param acquire_lease True to atomically acquire a usage lease and return a `LeasedQueueProxy`.
        @param auto_load True to allow `--auto-load-lru` hot-loading when the target model is not currently loaded.
        @return Resolved `MultiplexedQueue` (or `LeasedQueueProxy` when `acquire_lease=True`).
        @throws ServerStopping 503 when the server is shutting down.
        @throws ModelSwitchInProgress 503/529 when a model switch is active or all co-resident models are busy.
        @throws ModelNotLoadedError 404 when no model is loaded or the model is not loaded and auto-load is off.
        """
        with self._lock:
            if self._closed:
                raise ServerStopping(STOPPING_MESSAGE)
            if self._switch_reserved:
                raise ModelSwitchInProgress(SWITCH_MESSAGE)
            effective_model = model.strip() if isinstance(model, str) and model.strip() else None
            padrao_canonico = effective_model is None and self._configured_default_model is not None
            if effective_model is None:
                if self._configured_default_model is not None:
                    effective_model = self._configured_default_model
                else:
                    if not self._queues:
                        raise ModelNotLoadedError("", (), cataloged=False, auto_load_enabled=self.auto_load_lru)
                    first_id = next(iter(self._queues))
                    queue = self._queues[first_id]
                    if acquire_lease:
                        queue.acquire_lease()
                        self._touch_locked(first_id)
                        return LeasedQueueProxy(queue)
                    self._touch_locked(first_id)
                    return queue
            matched = self._match_loaded_locked(effective_model, somente_id=padrao_canonico)
            if matched is not None:
                queue = self._queues[matched]
                if acquire_lease:
                    queue.acquire_lease()
                    self._touch_locked(matched)
                    return LeasedQueueProxy(queue)
                self._touch_locked(matched)
                return queue
            should_auto_load = bool(auto_load and self.auto_load_lru)
            has_loader = self._loader is not None
            has_explicit_catalog = self._catalog_source is not None
            loaded_snapshot = tuple(self._queues.keys())

        assert effective_model is not None
        canonical_id, is_cataloged = self._canonical_catalog_id(effective_model, usar_apelido=not padrao_canonico)
        if canonical_id.strip().lower() == "mk395":
            raise ModelNotLoadedError(effective_model, loaded_snapshot, cataloged=False,
                                      auto_load_enabled=self.auto_load_lru)
        can_auto_load = should_auto_load and has_loader and (is_cataloged or not has_explicit_catalog)
        if not can_auto_load:
            raise ModelNotLoadedError(canonical_id, loaded_snapshot, cataloged=is_cataloged,
                                      auto_load_enabled=self.auto_load_lru)
        try:
            # Resolve the original name again under the lifecycle lock, never an alias's canonical target.
            _, queue, leased_proxy = self._load_model_internal(
                effective_model,
                evict_lru=True,
                start_session=False,
                acquire_lease=acquire_lease,
                somente_id=padrao_canonico,
            )
        except ServerStopping:
            raise
        except ModelSwitchInProgress:
            raise
        except ModelLoadError as error:
            if error.status in (409, 503):
                raise ModelSwitchInProgress(error.message) from error
            if error.status == 404:
                raise ModelNotLoadedError(canonical_id, self.loaded_models, cataloged=is_cataloged,
                                          auto_load_enabled=self.auto_load_lru) from error
            raise
        if acquire_lease:
            if leased_proxy is None:
                raise ModelSwitchInProgress(
                    f"Model '{canonical_id}' was evicted concurrently before admission; retry the request."
                )
            return leased_proxy
        return queue

    def _reservar_e_remover_vitimas(
        self, canonical_id: str, evict_lru: bool,
    ) -> list[tuple[str, MultiplexedQueue, Engine]]:
        """Plan against current LRU order and reserve all victims before removing any (lifecycle lock held)."""
        resultados: dict[tuple[str, ...], bool] = {} if self._memory_fits is not None else {(): True}
        while True:
            with self._lock:
                if self._closed:
                    raise ServerStopping(STOPPING_MESSAGE)
                if self._switch_reserved:
                    raise ModelLoadError(503, SWITCH_MESSAGE)
                if () not in resultados:
                    consulta: tuple[str, ...] = ()
                elif not resultados[()]:
                    raise ModelLoadError(
                        507,
                        f"Cannot load model '{canonical_id}': model does not fit in available memory even with "
                        "zero co-resident models loaded.",
                    )
                else:
                    residentes = list(self._queues)
                    candidatos = sorted(residentes, key=self._last_used_seq.__getitem__)
                    reservadas: list[tuple[str, MultiplexedQueue]] = []
                    try:
                        while True:
                            consulta = tuple(residentes)
                            limite_atingido = (
                                self.max_loaded_models is not None and len(residentes) >= self.max_loaded_models
                            )
                            if not limite_atingido:
                                if self._memory_fits is not None and consulta not in resultados:
                                    break
                                if self._memory_fits is None or resultados[consulta]:
                                    vitimas = []
                                    for modelo, fila in reservadas:
                                        vitimas.append((modelo, fila, self._raw_engines.pop(modelo)))
                                        del self._queues[modelo]
                                        del self._capacidades_publicas[modelo]
                                        del self._last_used_seq[modelo]
                                        del self._last_used_at[modelo]
                                    reservadas.clear()
                                    return vitimas
                            if not evict_lru:
                                raise ModelLoadError(
                                    409,
                                    f"Cannot load '{canonical_id}' without eviction (loaded: {', '.join(self._queues)}).",
                                )
                            for modelo in candidatos:
                                if modelo in residentes and self._queues[modelo].reserve_switch():
                                    reservadas.append((modelo, self._queues[modelo]))
                                    residentes.remove(modelo)
                                    break
                            else:
                                detalhes = ", ".join(
                                    f"{mid} (in_flight={q.in_flight}, queue={q.waiting_count}, leases={q.active_leases})"
                                    for mid, q in self._queues.items()
                                )
                                raise ModelLoadError(
                                    503,
                                    f"Cannot load model '{canonical_id}': all co-resident models currently have requests "
                                    f"in flight and are protected from LRU eviction ({detalhes}).",
                                )
                    finally:
                        for _, fila in reservadas:
                            fila.release_switch()

            # Probe without blocking routing or holding tentative reservations. Replay the plan with fresh LRU and
            # queue activity after each probe, reusing predictions only for the same resident subset in this load.
            assert self._memory_fits is not None
            resultados[consulta] = bool(self._memory_fits(canonical_id, list(consulta)))

    def _dispose_uninstalled_engine(self, model_id: str, loaded_engine: Engine) -> None:
        """Cleanly shut down and unload a newly created engine that cannot be installed (server stopping/switching)."""
        with self._lock:
            motor = self._motor_real(loaded_engine)
            if any(self._motor_real(instalado) is motor for instalado in self._raw_engines.values()):
                return
        raw = loaded_engine.underlying_engine if isinstance(loaded_engine, MultiplexedQueue) else loaded_engine
        if isinstance(raw, _ArbitratedEngine):
            raw = raw.raw_engine
        try:
            loaded_engine.shut_down()
        except Exception:
            traceback.print_exc(file=sys.stderr)
        if self._unloader is not None:
            try:
                self._unloader(model_id, raw)
            except Exception:
                traceback.print_exc(file=sys.stderr)

    def _dispose_victim(self, victim_id: str, queue: MultiplexedQueue, raw: Engine) -> None:
        """Shut down an evicted or unloaded model outside `_lock`, attempting both `shut_down()` and `unloader`.

        @param victim_id Canonical model identifier being disposed.
        @param queue Evicted/unloaded `MultiplexedQueue` (already removed from `_queues`).
        @param raw Raw unwrapped `Engine` passed to `unloader`.
        @throws ModelLoadError 500 if `shut_down()` or `unloader` raises an exception.
        """
        errors: list[str] = []
        try:
            queue.shut_down(adiar_ocupado=False)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            errors.append(f"shut_down failed ({type(error).__name__}: {error})")
        if self._unloader is not None:
            try:
                self._unloader(victim_id, raw)
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                errors.append(f"unloader failed ({type(error).__name__}: {error})")
        if errors:
            raise ModelLoadError(500, f"Failed while releasing model '{victim_id}': {'; '.join(errors)}.")

    def _load_model_internal(
        self,
        model: str,
        *,
        evict_lru: bool,
        start_session: bool,
        acquire_lease: bool,
        somente_id: bool = False,
    ) -> tuple[dict[str, Any], MultiplexedQueue, LeasedQueueProxy | None]:
        """Internal hot-load implementation holding `_lifecycle_lock` until any requested lease is acquired."""
        if not isinstance(model, str) or not model.strip() or model.strip().lower() == "mk395":
            raise ModelLoadError(400, f"Invalid model identifier: {model!r}.")
        result_out: dict[str, Any]
        queue_out: MultiplexedQueue
        leased_out: LeasedQueueProxy | None = None
        with self._lifecycle_lock:
            with self._lock:
                if self._closed:
                    raise ServerStopping(STOPPING_MESSAGE)
                if self._switch_reserved:
                    raise ModelLoadError(503, SWITCH_MESSAGE)
                existing = self._match_loaded_locked(model, somente_id=somente_id)
                if existing is not None:
                    queue_out = self._queues[existing]
                    if acquire_lease or start_session:
                        queue_out.acquire_lease()
                        leased_out = LeasedQueueProxy(queue_out)
                    self._touch_locked(existing)
                    loaded_now = list(self._queues.keys())
                    caps = deepcopy(self._capacidades_publicas[existing])
                    result_out = {
                        "loaded": True,
                        "already_loaded": True,
                        "model": existing,
                        "evicted": [],
                        "loaded_models": loaded_now,
                        "capabilities": caps,
                    }
                else:
                    if self._loader is None:
                        raise ModelLoadError(501, "In-process model hot-loading is not configured on this server.")
                    has_explicit_catalog = self._catalog_source is not None
                    self._active_loads += 1

            if existing is None:
                try:
                    canonical_id, is_cataloged = self._canonical_catalog_id(model, usar_apelido=not somente_id)
                    if has_explicit_catalog and not is_cataloged:
                        raise ModelLoadError(
                            404,
                            f"Unknown model '{model}': not present in the server catalog "
                            f"({', '.join(self._catalog_list())}).",
                        )

                    # Preflight check BEFORE evicting any resident model.
                    if self._preflight_check is not None:
                        try:
                            self._preflight_check(canonical_id)
                        except ModelLoadError:
                            raise
                        except Exception as error:
                            raise ModelLoadError(
                                500, f"Preflight validation failed for model '{canonical_id}': {error}"
                            ) from error

                    victims_to_dispose = self._reservar_e_remover_vitimas(canonical_id, evict_lru)

                    evicted: list[str] = []
                    disposal_errors: list[ModelLoadError] = []
                    for victim_id, victim_queue, victim_raw in victims_to_dispose:
                        evicted.append(victim_id)
                        try:
                            self._dispose_victim(victim_id, victim_queue, victim_raw)
                        except ModelLoadError as error:
                            disposal_errors.append(error)
                    if disposal_errors:
                        raise disposal_errors[0]

                    # Disposal may have blocked while the server closed entry. Do not start a new resident then.
                    with self._lock:
                        if self._closed:
                            raise ServerStopping(STOPPING_MESSAGE)
                    try:
                        loaded_engine = self._loader(canonical_id)
                    except ModelLoadError:
                        raise
                    except Exception as error:
                        raise ModelLoadError(500, f"Failed to load model '{canonical_id}': {error}") from error

                    with self._lock:
                        self._verificar_motor_novo_locked(canonical_id, loaded_engine, victims_to_dispose)
                        fechando = self._closed
                    if fechando:
                        self._dispose_uninstalled_engine(canonical_id, loaded_engine)
                        raise ServerStopping(STOPPING_MESSAGE)
                    try:
                        capacidades = format_public_capabilities(loaded_engine)
                    except Exception as erro:
                        self._dispose_uninstalled_engine(canonical_id, loaded_engine)
                        raise ModelLoadError(500, f"Invalid capabilities for model '{canonical_id}': {erro}") from erro

                    abort_exc: Exception | None = None
                    with self._lock:
                        if self._closed:
                            abort_exc = ServerStopping(STOPPING_MESSAGE)
                        elif self._switch_reserved:
                            abort_exc = ModelLoadError(503, SWITCH_MESSAGE)
                        else:
                            self._verificar_motor_novo_locked(canonical_id, loaded_engine, victims_to_dispose)
                            queue_out = self._install_locked(canonical_id, loaded_engine, capacidades)
                            if acquire_lease or start_session:
                                queue_out.acquire_lease()
                                leased_out = LeasedQueueProxy(queue_out)
                            loaded_now = list(self._queues.keys())
                            caps = deepcopy(capacidades)

                    if abort_exc is not None:
                        self._dispose_uninstalled_engine(canonical_id, loaded_engine)
                        raise abort_exc

                    result_out = {
                        "loaded": True,
                        "already_loaded": False,
                        "model": canonical_id,
                        "evicted": evicted,
                        "loaded_models": loaded_now,
                        "capabilities": caps,
                    }
                finally:
                    with self._lock:
                        self._active_loads = max(0, self._active_loads - 1)

        # Execute `start_engine()` OUTSIDE `_lifecycle_lock` while holding `leased_out`, so waiting on a busy model's
        # session slot never blocks concurrent loads or unloads of sibling models.
        if start_session:
            assert leased_out is not None
            try:
                result_out["engine_start"] = queue_out.start_engine()
            finally:
                if not acquire_lease:
                    leased_out.release_lease()
                    leased_out = None
        return result_out, queue_out, leased_out

    def load_model(self, model: str, *, evict_lru: bool = True, start_session: bool = False) -> dict[str, Any]:
        """Hot-load a model into the router in-process, evicting idle LRU models (`in_flight == 0`) when needed.

        @param model Model identifier or alias to load.
        @param evict_lru True to allow evicting idle (`in_flight == 0` and `active_leases == 0`) LRU models.
        @param start_session True to also call `queue.start_engine()` after loading while holding a protection lease.
        @return Summary dictionary `{"loaded", "already_loaded", "model", "evicted", "loaded_models", "capabilities"}`.
        @throws ServerStopping 503 when the server is shutting down.
        @throws ModelLoadError 400/404/409/501/503/507/500 on invalid model, insufficient memory, busy models, or failure.
        """
        result, _, _ = self._load_model_internal(
            model,
            evict_lru=evict_lru,
            start_session=start_session,
            acquire_lease=False,
        )
        return result

    def unload_model(self, model: str) -> dict[str, Any]:
        """Unload a currently loaded model in-process, refusing if `in_flight > 0`, waiting > 0, or leased.

        @param model Loaded model identifier or alias.
        @return Summary dictionary `{"unloaded": True, "model": canonical_id, "loaded_models": [...]}`.
        @throws ModelLoadError 400 on invalid name, 404 when not loaded, 409 when busy/leased, 500 on disposal error.
        """
        if not isinstance(model, str) or not model.strip():
            raise ModelLoadError(400, "Model identifier must be a non-empty string.")
        with self._lifecycle_lock:
            with self._lock:
                if self._closed:
                    raise ModelLoadError(503, STOPPING_MESSAGE)
                target_id = self._match_loaded_locked(model)
                if target_id is None:
                    raise ModelLoadError(
                        404,
                        f"Model '{model}' is not currently loaded (loaded models: {', '.join(self._queues) or 'none'}).",
                    )
                queue = self._queues[target_id]
                if not queue.reserve_switch():
                    raise ModelLoadError(
                        409,
                        f"Cannot unload model '{target_id}': {queue.in_flight} request(s) in flight, "
                        f"{queue.waiting_count} waiting in queue, and {queue.active_leases} active lease(s).",
                    )
                raw = self._raw_engines.pop(target_id)
                del self._queues[target_id]
                del self._capacidades_publicas[target_id]
                self._last_used_seq.pop(target_id, None)
                self._last_used_at.pop(target_id, None)
                remaining = list(self._queues.keys())
            self._dispose_victim(target_id, queue, raw)
            return {"unloaded": True, "model": target_id, "loaded_models": remaining}

    # ------------------------------------------------------------------ Engine / Queue contract

    @property
    def capabilities(self) -> Capabilities:  # type: ignore[override]
        """Return the capabilities of the primary loaded engine (or a minimal placeholder when unavailable)."""
        primary = self.primary_queue()
        if primary is not None:
            return primary.capabilities
        with self._lock:
            first = next(iter(self._queues.values()), None)
        if first is not None:
            return first.capabilities
        return Capabilities(slots=1, max_context=65536)

    def check_request(self, request: Request) -> None:
        """Route `check_request` to the target model's queue under a protection lease."""
        with self.resolve_leased_engine(request.get("model")) as leased:
            leased.check_request(request)

    def count_tokens(self, request: Request) -> int:
        """Route `count_tokens` to the target model's queue under a protection lease."""
        with self.resolve_leased_engine(request.get("model")) as leased:
            return leased.count_tokens(request)

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Return sampling defaults of the primary loaded model."""
        primary = self.primary_queue()
        if primary is not None:
            return primary.sampling_defaults(thinking)
        with self._lock:
            first = next(iter(self._queues.values()), None)
        return first.sampling_defaults(thinking) if first is not None else {"temperature": 0.7}

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> object:
        """Delegate media preparation to the default model under a protection lease when called directly."""
        with self.resolve_leased_engine(None) as leased:
            return leased.prepare_media(media_item, budget)

    def admit(self, request: Request, gave_up: Callable[[], bool] | None = None) -> AdmittedGeneration:
        """Admit a generation directly into the resolved model's `MultiplexedQueue` with seamless lease transfer."""
        leased = self.resolve_leased_engine(request.get("model"))
        return leased.admit(request, gave_up)

    def generate(self, request: Request) -> Iterator[Event]:
        """Route `generate` to the target model's `MultiplexedQueue` with seamless lease transfer."""
        try:
            leased = self.resolve_leased_engine(request.get("model"))
        except ModelSwitchInProgress as error:
            return iter((MultiplexedQueue._blocked_event(error),))
        return leased.generate(request)

    def start_engine(self) -> dict[str, Any]:
        """Warm up sessions across all loaded co-resident engines."""
        queues = self.loaded_queues()
        if not queues:
            return {"phase": "not_applicable", "models": {}}
        per_model = {mid: q.start_engine() for mid, q in queues.items()}
        phases = [res.get("phase") for res in per_model.values()]
        if any(p == "failed" for p in phases):
            errors = "; ".join(
                f"{mid}: {res.get('error') or res.get('phase')}"
                for mid, res in per_model.items()
                if res.get("phase") == "failed"
            )
            return {"phase": "failed", "error": errors, "models": per_model}
        if any(p == "switch_in_progress" for p in phases):
            return {"phase": "switch_in_progress", "reason": "A model switch is in progress.", "models": per_model}
        if any(p == "deferred" for p in phases):
            reasons = "; ".join(
                f"{mid}: {res.get('reason')}" for mid, res in per_model.items() if res.get("phase") == "deferred"
            )
            return {"phase": "deferred", "reason": reasons, "models": per_model}
        return {"phase": "ready", "models": per_model}

    def shut_down(self) -> None:
        """Release all loaded co-resident engines, isolating failures so every engine receives `shut_down()`."""
        with self._lock:
            self._closed = True
            queues = list(self._queues.values())
        self.arbiter.interrupt()
        for queue in queues:
            try:
                queue.shut_down()
            except Exception:
                traceback.print_exc(file=sys.stderr)

    def reserve_switch(self) -> bool:
        """Reserve the router and all loaded queues atomically when idle and no hot-load is in progress."""
        with self._lock:
            if self._closed or self._switch_reserved or self._active_loads > 0:
                return False
            reserved: list[MultiplexedQueue] = []
            for queue in self._queues.values():
                if not queue.reserve_switch():
                    for prev in reserved:
                        prev.release_switch()
                    return False
                reserved.append(queue)
            self._switch_reserved = True
            return True

    def release_switch(self) -> None:
        """Clear the router switch reservation and release switch reservations on all loaded queues."""
        with self._lock:
            self._switch_reserved = False
            for queue in self._queues.values():
                queue.release_switch()

    def close_entry(self) -> None:
        """Close entry on the router and on every loaded queue."""
        with self._lock:
            self._closed = True
            queues = list(self._queues.values())
        for queue in queues:
            queue.close_entry()

    def interrupt(self) -> None:
        """Interrupt active and waiting generations across the arbiter and all loaded queues."""
        with self._lock:
            self._closed = True
            queues = list(self._queues.values())
        self.arbiter.interrupt()
        for queue in queues:
            queue.interrupt()

    def model_metadata(self) -> State:
        """Return model metadata for the primary model enriched with `multi_engine` and `loaded_models`."""
        with self._lock:
            loaded_ids = list(self._queues.keys())
            auto_load = self.auto_load_lru
            configured_default = self._configured_default_model
            primary = self.primary_queue()
        meta: State | None = None
        if primary is not None:
            try:
                meta = dict(primary.model_metadata())
            except Exception:
                meta = None
        base: State = (
            meta
            if meta is not None
            else {
                "model": configured_default,
                "model_name": configured_default,
                "active_model": {"id": configured_default, "name": configured_default},
                "max_context": 0,
            }
        )
        base["multi_engine"] = True
        base["auto_load_lru"] = auto_load
        base["loaded_models"] = loaded_ids
        base["configured_default_model"] = configured_default
        return base

    def state(self) -> State:
        """Aggregate state across all co-resident loaded queues for `/api/state`, `/api/metrics` and `/health`."""
        estado, _, _ = self._agregar_estado(publico=False)
        return estado

    def _agregar_estado(
        self, *, publico: bool,
    ) -> tuple[State, dict[str, dict[str, Any]], dict[str, str]]:
        with self._lock:
            queues = list(self._queues.items())
            capacidades = dict(self._capacidades_publicas) if publico else {}
            apelidos = dict(self._aliases) if publico else {}
            configured_default = self._configured_default_model
            auto_load = self.auto_load_lru
            lru_seq_snapshot = dict(self._last_used_seq)
            last_used_at = dict(self._last_used_at)

        models_state: dict[str, State] = {}
        all_sequences: list[dict[str, Any]] = []
        total_queue = 0
        total_in_flight = 0
        total_slots = 0
        total_context_used = 0
        total_max_context = 0
        first_active_request: dict[str, Any] | None = None

        for mid, queue in queues:
            try:
                st = queue.state()
            except Exception as error:
                with self._lock:
                    still_loaded = self._queues.get(mid) is queue and not self._closed
                if not still_loaded:
                    continue
                st = {
                    "state": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "server_version": __version__,
                    "queue": queue.waiting_count,
                    "in_flight": queue.in_flight,
                    "slots": queue.slots,
                    "context_used": 0,
                    "max_context": queue.capabilities.max_context,
                    "current_request": None,
                    "model": mid,
                    "model_name": mid,
                    "active_model": {
                        "id": mid,
                        "name": mid,
                        "slots": queue.slots,
                        "max_context": queue.capabilities.max_context,
                    },
                }
            models_state[mid] = st
            total_queue += int(st.get("queue") or 0)
            total_in_flight += int(st.get("in_flight") or 0)
            total_slots += int(st.get("slots") or 0)
            total_context_used += int(st.get("context_used") or 0)
            total_max_context += int(st.get("max_context") or 0)

            curr_req = st.get("current_request")
            if first_active_request is None and isinstance(curr_req, dict):
                first_active_request = {**curr_req, "model": curr_req.get("model") or mid}

            seqs = st.get("sequences")
            if isinstance(seqs, list):
                for seq in seqs:
                    raw_slot = seq.get("slot")
                    prefixed_slot = f"{mid}:{0 if raw_slot is None else raw_slot}"
                    all_sequences.append({**seq, "model": mid, "slot": prefixed_slot})
            elif isinstance(curr_req, dict) and curr_req.get("id") is not None:
                raw_slot = curr_req.get("slot")
                prefixed_slot = f"{mid}:{0 if raw_slot is None else raw_slot}"
                all_sequences.append({
                    **curr_req,
                    "model": mid,
                    "slot": prefixed_slot,
                    "state": st.get("state"),
                })

        live_loaded_ids = list(models_state.keys())
        lru_order = sorted(live_loaded_ids, key=lambda mid: lru_seq_snapshot.get(mid, 0))
        live_last_used = {mid: last_used_at[mid] for mid in live_loaded_ids if mid in last_used_at}

        if not models_state:
            agg_state = "idle" if auto_load else "error"
            primary_slots = 0
            primary_max_context = 0
            primary_state: State = {
                "state": agg_state,
                "server_version": __version__,
                "context_used": 0,
                "max_context": 0,
                "slots": 0,
                "current_request": None,
                "model": configured_default,
                "model_name": configured_default,
                "active_model": {"id": configured_default, "name": configured_default, "slots": 0, "max_context": 0},
            }
        else:
            matched_default: str | None = None
            if configured_default is not None:
                cfg_low = configured_default.lower()
                matched_default = next((mid for mid in models_state if mid.lower() == cfg_low), None)
            chosen_id = matched_default if matched_default is not None else next(iter(models_state))
            primary_state = dict(models_state[chosen_id])
            primary_slots = int(primary_state.get("slots") or 0)
            primary_max_context = int(primary_state.get("max_context") or 0)
            if primary_state.get("current_request") is None and first_active_request is not None:
                primary_state["current_request"] = first_active_request
            per_states = [st.get("state") for st in models_state.values()]
            if "error" in per_states:
                agg_state = "error"
            elif "generating" in per_states:
                agg_state = "generating"
            elif "reading" in per_states:
                agg_state = "reading"
            elif "queued" in per_states or total_queue > 0:
                agg_state = "queued"
            else:
                agg_state = "idle"
            primary_state["state"] = agg_state

        primary_state.update({
            "multi_engine": True,
            "auto_load_lru": auto_load,
            "configured_default_model": configured_default,
            "loaded_models": live_loaded_ids,
            "lru_order": lru_order,
            "last_used_at": live_last_used,
            "catalog_models": self._catalog_list(live_loaded_ids),
            "models_state": models_state,
            "queue": total_queue,
            "in_flight": total_in_flight,
            "slots": total_slots,
            "total_slots": total_slots,
            "primary_slots": primary_slots,
            "context_used": total_context_used,
            "max_context": total_max_context,
            "total_max_context": total_max_context,
            "primary_max_context": primary_max_context,
            "sequences": all_sequences,
            "gpu_arbiter": self.arbiter.state(),
        })
        return primary_state, capacidades, apelidos

    def estado_publico(self, modelo: str | None, *, estrito: bool = True) -> State:
        """Attach capabilities and resolve the selected model from the same snapshot as the state."""
        estado, capacidades, apelidos = self._agregar_estado(publico=True)
        carregados = estado["loaded_models"]
        por_modelo = {mid: deepcopy(capacidades[mid]) for mid in carregados}
        padrao = str(estado["configured_default_model"] or "").lower()
        selecionado = next((mid for mid in carregados if mid.lower() == padrao), next(iter(carregados), None))
        if isinstance(modelo, str) and modelo.strip():
            chave = modelo.strip().lower()
            destino = apelidos.get(chave, "").lower()
            encontrado = next((mid for mid in carregados if mid.lower() == chave), None)
            if encontrado is None and destino:
                encontrado = next((mid for mid in carregados if mid.lower() == destino), None)
            elif encontrado is None:
                encontrado = next((mid for mid in carregados
                                   if str(estado["models_state"][mid].get("model") or "").strip().lower() == chave), None)
            if encontrado is not None:
                selecionado = encontrado
            elif estrito:
                raise ModelNotLoadedError(
                    modelo.strip(), carregados,
                    cataloged=bool(destino) or any(mid.lower() == chave for mid in estado["catalog_models"]),
                    auto_load_enabled=estado["auto_load_lru"],
                )
        estado["capabilities"] = por_modelo[selecionado] if selecionado is not None else {}
        estado["capabilities_by_model"] = por_modelo
        return estado


def release_context_leases(context: dict[str, Any]) -> None:
    """Release any active `LeasedQueueProxy` objects stored in `context["_engine_leases"]`."""
    leases = context.pop("_engine_leases", None)
    if not isinstance(leases, list):
        return
    for proxy in leases:
        release = getattr(proxy, "release_lease", None)
        if callable(release):
            release()


def resolve_context_engine(context: dict[str, Any], model: str | None) -> Engine:
    """Resolve and install `context["engine"]` for `model`, acquiring a queue lease when routed by `MultiEngineRouter`.

    @param context Route context dictionary (updated in place with the resolved `"engine"` and `"_engine_leases"`).
    @param model Requested `"model"` string from the body, or None when omitted.
    @return Resolved `Engine` (`LeasedQueueProxy` when backed by `MultiEngineRouter`).
    @throws ModelNotLoadedError 404 when `MultiEngineRouter` refuses an unloaded model.
    @throws ModelSwitchInProgress 503/529 when a switch is active or `--auto-load-lru` is blocked by busy models.
    @throws ModelLoadError On hot-load failures (`400`, `500`, `501`, `507`).
    """
    root = context.setdefault("_root_engine", context["engine"])
    resolver = context.get("resolve_engine")
    if isinstance(root, MultiEngineRouter):
        engine: Engine = root.resolve_leased_engine(model)
    elif callable(resolver):
        try:
            engine = resolver(model, acquire_lease=True)
        except TypeError:
            engine = resolver(model)
    else:
        resolve_method = getattr(root, "resolve_engine", None)
        if callable(resolve_method):
            try:
                engine = resolve_method(model, acquire_lease=True)
            except TypeError:
                engine = resolve_method(model)
        else:
            engine = root
    if isinstance(engine, LeasedQueueProxy):
        context.setdefault("_engine_leases", []).append(engine)
    context["engine"] = engine
    return engine
