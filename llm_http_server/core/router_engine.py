"""Multi-model co-residency router and fair GPU execution slice arbiter.

Responsibilities:
- Orchestrate `dict[str, MultiplexedQueue]` on a single HTTP port (`MultiEngineRouter`), routing requests by `"model"`
  while tracking active pre-admission usage leases (`LeasedQueueProxy`).
- Enforce fair GPU prefill/decode slice scheduling across co-resident models (`GPUExecutionArbiter` /
  `ArbitroExecucaoGPU`) so concurrent decode streams are not starved by heavy prefill bursts on sibling models while
  allowing same-model slots to batch prefills together.
- Load, replace, resize and unload models in-process (`load_model`, `unload_model`) only when a person asks: a request never
  loads or unloads a model, and a model with `in_flight > 0`, waiting requests or active leases is never unloaded.

@package llm_http_server.core.router_engine
"""

from __future__ import annotations

import collections
from contextlib import contextmanager
from copy import deepcopy
import inspect
import sys
import threading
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
        "parameters": sorted(capabilities.parametros_http),
        "default_thinking": capabilities.default_thinking,
        "thinking_history": capabilities.thinking_history,
        "preserve_thinking": capabilities.thinking_history,
        "http_features": sorted(capabilities.recursos_http),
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

    def __init__(self, model: str, loaded_models: Iterable[str], *, cataloged: bool = False) -> None:
        """Build a descriptive 404 refusal naming the requested model and the loaded ones.

        @param model Requested model identifier.
        @param loaded_models Currently loaded co-resident model identifiers.
        @param cataloged True when the model exists in the server catalog.
        """
        self.model = model
        self.loaded_models = tuple(loaded_models)
        self.cataloged = cataloged
        loaded_list = ", ".join(self.loaded_models) if self.loaded_models else "none"
        if not model:
            message = f"model: no model is currently loaded on this server (loaded models: {loaded_list})."
        elif cataloged:
            message = (f"model: '{model}' is cataloged on this server but is not currently loaded "
                       f"(loaded models: {loaded_list}). Load it on the dashboard or via POST /api/model/load.")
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

    @llmdoc Prevents a replacement or `unload_model` from shutting down the resolved queue between `resolve_engine` and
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


def _positional_arity(callback: Callable[..., Any]) -> int:
    """Count the positional arguments a hook accepts, so optional ones are only passed to the hooks that take them."""
    try:
        parameters = inspect.signature(callback).parameters.values()
    except (TypeError, ValueError):
        return 1
    if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in parameters):
        return sys.maxsize
    return sum(param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
               for param in parameters)


class MultiEngineRouter(Engine):
    """Co-resident multi-model router managing `dict[str, MultiplexedQueue]` on a single HTTP port.

    @llmdoc Each loaded model owns an isolated `MultiplexedQueue` with its own slots and `Capabilities`, while sharing
            a fair `GPUExecutionArbiter` and a single metrics `Registry`. `/api/model/load` and `/api/model/unload` change
            the loaded models; only an idle one (`MultiplexedQueue.reserve_switch()`) can be replaced or unloaded.
    """

    def __init__(
        self,
        engines: Mapping[str, Engine] | None = None,
        registry: Any = None,
        *,
        default_model: str | None = None,
        max_loaded_models: int | None = None,
        loader: Callable[..., Engine] | None = None,
        unloader: Callable[[str, Engine], None] | None = None,
        catalog_models: Iterable[str] | Callable[[], Iterable[str]] | None = None,
        aliases: Mapping[str, str] | None = None,
        memory_fits: Callable[..., bool] | None = None,
        preflight_check: Callable[..., None] | None = None,
        conflicts: Callable[[str, str], bool] | None = None,
        arbiter: GPUExecutionArbiter | None = None,
    ) -> None:
        """Initialize the router with co-resident engines and the optional hooks that load and unload models.

        @param engines Initial mapping of `model_id -> Engine | MultiplexedQueue`.
        @param registry Metrics registry (may be bound later via `bind_registry`).
        @param default_model Explicit default model ID used when a request omits `"model"`. Never silently overwritten.
        @param max_loaded_models Optional cap on co-resident models.
        @param loader Callback `loader(canonical_model_id) -> Engine | MultiplexedQueue`, called as
               `loader(canonical_model_id, profile)` when the load names a profile (`"<slots>x<context>"`), or to bring a
               model back with the profile it had, if it takes two arguments.
        @param unloader Optional callback `unloader(canonical_model_id, raw_engine) -> None` that frees the weights.
        @param catalog_models Known cataloged model IDs (iterable or callable returning iterable).
        @param aliases Optional mapping of case-insensitive alias -> canonical model ID.
        @param memory_fits Optional predicate `memory_fits(canonical_model_id, kept_model_ids) -> bool` that tells, before
               anything is unloaded, whether the model fits next to the ones that stay loaded. When it takes a third
               argument, it also gets the profile that the load names, or None.
        @param preflight_check Optional validation callback `preflight_check(canonical_model_id) -> None`, called as
               `preflight_check(canonical_model_id, profile)` when the load names a profile, also before anything is unloaded.
        @param conflicts Optional predicate `conflicts(canonical_model_id, loaded_model_id) -> bool` for models that
               cannot be loaded together whatever the memory (two modes of the same weights).
        @param arbiter Optional `GPUExecutionArbiter` instance (created automatically when None).
        @throws ValueError Invalid `max_loaded_models` or 1-arg `memory_fits`.
        """
        if max_loaded_models is not None and (
            isinstance(max_loaded_models, bool) or not isinstance(max_loaded_models, int) or max_loaded_models < 1
        ):
            raise ValueError(f"max_loaded_models must be None or an integer >= 1, got {max_loaded_models!r}")
        if memory_fits is not None and (not callable(memory_fits) or _positional_arity(memory_fits) < 2):
            raise ValueError(
                "memory_fits must accept two arguments (canonical_model_id, kept_model_ids), so the fit is known "
                "before any loaded model is unloaded."
            )
        self._registry = registry if registry is not None else _NoOpRegistry()
        self.arbiter = arbiter if arbiter is not None else GPUExecutionArbiter()
        self.max_loaded_models = max_loaded_models
        self._loader = loader
        self._unloader = unloader
        self._catalog_source = catalog_models if catalog_models is None or callable(catalog_models) else tuple(catalog_models)
        self._memory_fits = memory_fits
        self._has_real_registry = registry is not None
        self._preflight_check = preflight_check
        self._conflicts = conflicts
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
        self._loading: frozenset[str] = frozenset()
        self._taken_out: str | None = None
        self._changing: str | None = None
        self._change_ended = threading.Condition(self._lock)
        self._loads_stopped = False
        self._context_hint: Callable[[State, int], str] | None = None
        self._on_finish: Callable[..., None] | None = None
        self._closed = False
        self._switch_reserved = False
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

    def _install_locked(self, model_id: str, engine: Engine, capacidades: dict[str, Any]) -> MultiplexedQueue:
        """Insert a wrapped queue into `_queues` (caller holds `_lock`)."""
        if not model_id:
            raise ValueError("model_id must be a non-empty string")
        queue, raw = self._wrap_queue(model_id, engine)
        self._queues[model_id] = queue
        self._raw_engines[model_id] = raw
        self._capacidades_publicas[model_id] = deepcopy(capacidades)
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

    def _is_exact_catalog_id(self, requested: str) -> bool:
        """Tell whether `requested` is spelled exactly like a cataloged ID, so no alias applies to its load.

        An alias may point a family name to the mode that is loaded and differ from the ID of another mode only in case.
        """
        return requested.strip() in self._catalog_list()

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
        """Resolve `requested` (by ID, alias, or metadata ID) against currently loaded models.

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

    # ------------------------------------------------------------------ resolution, load, replacement & unload

    def resolve_leased_engine(self, model: str | None = None) -> LeasedQueueProxy:
        """Resolve the target model's queue and atomically return a `LeasedQueueProxy` holding one active lease.

        @param model Requested model ID or None for the default model.
        @return `LeasedQueueProxy` that keeps the model loaded until `admit()` or `release_lease()`.
        """
        resolved = self.resolve_engine(model, acquire_lease=True)
        assert isinstance(resolved, LeasedQueueProxy)
        return resolved

    def resolve_engine(
        self, model: str | None = None, *, acquire_lease: bool = False,
    ) -> MultiplexedQueue | LeasedQueueProxy:
        """Resolve the per-model queue for `model` among the loaded ones. Never loads nor unloads a model.

        @param model Requested model ID from the request body, or None for the default model.
        @param acquire_lease True to atomically acquire a usage lease and return a `LeasedQueueProxy`.
        @return Resolved `MultiplexedQueue` (or `LeasedQueueProxy` when `acquire_lease=True`).
        @throws ServerStopping 503 when the server is shutting down.
        @throws ModelSwitchInProgress 503/529 when a switch is active or the model is being loaded or replaced.
        @throws ModelNotLoadedError 404 when the model is not loaded.
        @llmdoc With an explicit catalog and only one model loaded, a name outside the catalog goes to that model, as in a
                server of a single engine: clients send names of their own. A cataloged name never goes to another model.
        """
        with self._lock:
            if self._closed:
                raise ServerStopping(STOPPING_MESSAGE)
            if self._switch_reserved:
                raise ModelSwitchInProgress(SWITCH_MESSAGE)
            requested = model.strip() if isinstance(model, str) and model.strip() else None
            name = requested or self._configured_default_model
            if name is None:
                if not self._queues:
                    raise ModelNotLoadedError("", ())
                matched: str | None = next(iter(self._queues))
            else:
                matched = self._match_loaded_locked(name, somente_id=requested is None)
            if matched is None:
                assert name is not None
                canonical_id, is_cataloged = self._canonical_catalog_id(name, usar_apelido=requested is not None)
                legacy = canonical_id.lower() == "mk395"
                foreign = self._catalog_source is not None and not is_cataloged and not legacy
                if canonical_id in self._loading or (foreign and self._taken_out is not None):
                    raise ModelSwitchInProgress(f"Model '{self._taken_out if foreign else canonical_id}' is being loaded or "
                                                "replaced; retry the request.")
                if not foreign or len(self._queues) != 1:
                    raise ModelNotLoadedError(name if legacy else canonical_id, self._queues,
                                              cataloged=is_cataloged and not legacy)
                matched = next(iter(self._queues))
            queue = self._queues[matched]
            if acquire_lease:
                queue.acquire_lease()
                return LeasedQueueProxy(queue)
            return queue

    def _take_out_locked(self, model_id: str, action: str) -> tuple[MultiplexedQueue, Engine]:
        """Take an idle model out of routing (caller holds `_lock`).

        @param model_id Loaded model ID.
        @param action Verb of the refusal (`unload`, `replace`, `resize`).
        @return Its queue, reserved, and its raw engine.
        @throws ModelLoadError 409 when the model has requests in flight, waiting or about to enter, while its session opens,
                and, for `resize`, while it finishes a cancelled request.
        @llmdoc Shutting down an engine whose session is opening would leave that session open with no owner. A cancelled
                request only matters to `resize`, which keeps the weights: the other actions unload them.
        """
        queue = self._queues[model_id]
        if not queue.reserve_switch():
            raise ModelLoadError(
                409,
                f"Cannot {action} model '{model_id}': {queue.in_flight} request(s) in flight, "
                f"{queue.waiting_count} waiting in queue, and {queue.active_leases} active lease(s).",
            )
        pending = self._raw_engines[model_id].pending_work()
        if pending == "starting" or (pending is not None and action == "resize"):
            queue.release_switch()
            doing = "starting" if pending == "starting" else "finishing its last request"
            raise ModelLoadError(409, f"Cannot {action} model '{model_id}': it is still {doing}. Try again in a moment.")
        raw = self._raw_engines.pop(model_id)
        del self._queues[model_id]
        del self._capacidades_publicas[model_id]
        return queue, raw

    def _check_room(self, canonical_id: str, kept: list[str], profile: str | None) -> None:
        """Refuse a load that cannot live next to the models that stay loaded, before anything is unloaded.

        @param canonical_id Model to load.
        @param kept Models that stay loaded.
        @param profile Profile that the load names, or None.
        @throws ModelLoadError 409 for a conflicting model or the cap of loaded models, 507 without memory.
        """
        together = ", ".join(kept)
        if self._conflicts is not None:
            conflicting = [model_id for model_id in kept if self._conflicts(canonical_id, model_id)]
            if conflicting:
                raise ModelLoadError(409, f"Cannot load '{canonical_id}' alongside '{conflicting[0]}': they use the same "
                                          f"weights in different modes. Replace '{conflicting[0]}' instead.")
        if self.max_loaded_models is not None and len(kept) >= self.max_loaded_models:
            raise ModelLoadError(409, f"Cannot load '{canonical_id}': this server keeps at most {self.max_loaded_models} "
                                      f"model(s) loaded ({together}). Replace or unload one of them.")
        if self._memory_fits is not None and not self._memory_fits(
                *(canonical_id, kept, profile)[:_positional_arity(self._memory_fits)]):
            raise ModelLoadError(507, f"Not enough memory to load '{canonical_id}' alongside {together}. Nothing was "
                                      "unloaded: replace or unload a model, or give the loaded ones a smaller context."
                                 if kept else f"Cannot load model '{canonical_id}': it does not fit in the memory of this "
                                              "machine, even with no other model loaded.")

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
        """Shut down a replaced or unloaded model outside `_lock`, attempting both `shut_down()` and `unloader`.

        @param victim_id Canonical model identifier being disposed.
        @param queue Its `MultiplexedQueue` (already removed from `_queues`).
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

    def _start_loader(self, model_id: str, profile: str | None, discarded: Engine | None) -> LeasedQueueProxy:
        """Call `loader`, validate the engine and put it in routing (lifecycle lock held).

        @param model_id Canonical ID of the model.
        @param profile Profile `"<slots>x<context>"`, or None for the choice of the loader.
        @param discarded Raw engine shut down in this same load, which the loader must not return again.
        @return Proxy with a lease, so the model cannot be unloaded before the caller releases it.
        @throws ServerStopping Entry closed meanwhile; ModelLoadError any failure of the loader or of its engine.
        """
        assert self._loader is not None
        try:
            engine = self._loader(model_id) if profile is None else self._loader(model_id, profile)
        except ModelLoadError:
            raise
        except Exception as error:
            raise ModelLoadError(500, f"Failed to load model '{model_id}': {error}") from error
        with self._lock:
            motor = self._motor_real(engine)
            for resident, installed in self._raw_engines.items():
                if self._motor_real(installed) is motor:
                    raise ModelLoadError(
                        500, f"Loader for model '{model_id}' returned the engine already used by '{resident}'.")
            if discarded is not None and self._motor_real(discarded) is motor:
                raise ModelLoadError(500, f"Loader for model '{model_id}' returned an engine that was already shut down.")
        try:
            capabilities = format_public_capabilities(engine)
        except Exception as error:
            self._dispose_uninstalled_engine(model_id, engine)
            raise ModelLoadError(500, f"Invalid capabilities for model '{model_id}': {error}") from error
        with self._lock:
            refusal = (ServerStopping(STOPPING_MESSAGE) if self._closed
                       else ModelLoadError(503, SWITCH_MESSAGE) if self._switch_reserved else None)
            if refusal is None:
                queue = self._install_locked(model_id, engine, capabilities)
                queue.acquire_lease()
                return LeasedQueueProxy(queue)
        self._dispose_uninstalled_engine(model_id, engine)
        raise refusal

    def _begin_change_locked(self, model_id: str) -> None:
        """Mark a change of the loaded models as running (caller holds `_lock`)."""
        if self._closed or self._loads_stopped:
            raise ServerStopping(STOPPING_MESSAGE)
        if self._switch_reserved:
            raise ModelLoadError(503, SWITCH_MESSAGE)
        self._changing = model_id

    def _end_change(self) -> None:
        """Mark the change as ended and wake the sessions that wait for it."""
        with self._lock:
            self._loading, self._taken_out, self._changing = frozenset(), None, None
            self._change_ended.notify_all()

    def wait_for_change(self, model_id: str, timeout: float | None = None) -> bool:
        """Wait while another model is being loaded, replaced or unloaded.

        @param model_id Model about to open a session. The model that is changing never waits for itself.
        @param timeout Longest wait in seconds, or None for no limit.
        @return False when the change is still running at the end of `timeout`.
        @llmdoc For a loader that sizes the sessions by the free memory, which is not settled during a change.
        """
        with self._lock:
            return self._change_ended.wait_for(lambda: self._changing in (None, model_id), timeout)

    def stop_loads(self) -> bool:
        """Refuse the loads from now on, for a stop that must not leave one halfway.

        @return False, and nothing changes, while a load is running.
        """
        with self._lock:
            if self._loading:
                return False
            self._loads_stopped = True
            return True

    def load_model(self, model: str, *, replace: str | None = None, profile: str | None = None,
                   start_session: bool = False) -> dict[str, Any]:
        """Load a model next to the loaded ones, in place of one of them, or again with another profile.

        @param model Model identifier or alias to load. An exact cataloged ID never resolves to an alias.
        @param replace Loaded model to unload first, or None to keep every loaded model.
        @param profile Slots and context (`"<slots>x<context>"`), or None for the choice of the loader. For a model that is
               already loaded with another profile, its engine starts again and the weights stay in memory.
        @param start_session True to also open the engine session. When a model is replaced, or changes its profile, a session
               that does not open is a failure of the load.
        @return `{"loaded", "already_loaded", "model", "replaced", "loaded_models", "capabilities"}`.
        @throws ServerStopping 503 when the server is shutting down.
        @throws ModelLoadError 400/404/409/501/503/507/500 on invalid model, no room, busy models, or failure.
        @llmdoc Every check runs before anything is unloaded. When the load fails after that, the model that was taken out
                is loaded again with the profile it had, or with what fits when that one no longer does, and the error says
                how it ended. The replacement of the default model becomes the default.
        """
        if not isinstance(model, str) or not model.strip() or model.strip().lower() == "mk395":
            raise ModelLoadError(400, f"Invalid model identifier: {model!r}.")
        only_id = self._is_exact_catalog_id(model)
        with self._lifecycle_lock:
            with self._lock:
                if self._closed or self._loads_stopped:
                    raise ServerStopping(STOPPING_MESSAGE)
                if self._switch_reserved:
                    raise ModelLoadError(503, SWITCH_MESSAGE)
                existing = self._match_loaded_locked(model, somente_id=only_id)
                if existing is not None and replace is not None:
                    raise ModelLoadError(400, f"'{existing}' is already loaded: there is nothing to replace.")
                same_profile = profile is None
                if existing is not None and profile is not None:
                    current = self._queues[existing].capabilities
                    same_profile = profile.strip().lower() == f"{current.slots}x{current.max_context}"
                lease = None
                if existing is not None and same_profile:
                    self._queues[existing].acquire_lease()
                    lease = LeasedQueueProxy(self._queues[existing])
                out = self._match_loaded_locked(replace) if replace is not None else None
                kept = [model_id for model_id in self._queues if model_id != out]
            already_loaded = lease is not None
            started: dict[str, Any] | None = None
            if lease is None:
                if self._loader is None:
                    raise ModelLoadError(501, "In-process model hot-loading is not configured on this server.")
                canonical_id, is_cataloged = self._canonical_catalog_id(model, usar_apelido=not only_id)
                if self._catalog_source is not None and not is_cataloged:
                    raise ModelLoadError(404, f"Unknown model '{model}': not present in the server catalog "
                                              f"({', '.join(self._catalog_list())}).")
                if existing is not None:
                    canonical_id, out = existing, existing
                elif replace is not None and out is None:
                    raise ModelLoadError(404, f"Cannot replace '{replace}': it is not loaded.")
                with self._lock:
                    self._begin_change_locked(canonical_id)
                    self._loading = frozenset((canonical_id,))
                try:
                    if self._preflight_check is not None:
                        try:
                            self._preflight_check(*((canonical_id,) if profile is None else (canonical_id, profile)))
                        except ModelLoadError:
                            raise
                        except Exception as error:
                            raise ModelLoadError(
                                500, f"Preflight validation failed for model '{canonical_id}': {error}") from error
                    if existing is None:
                        self._check_room(canonical_id, kept, profile)
                    lease, started = self._load_in_place(canonical_id, profile, out, start_session)
                finally:
                    self._end_change()
            with self._lock:
                model_id = next(m for m, queue in self._queues.items() if queue is lease.queue)
                result = {
                    "loaded": True, "already_loaded": already_loaded, "model": model_id,
                    "replaced": out if not already_loaded and out != model_id else None,
                    "loaded_models": list(self._queues), "capabilities": deepcopy(self._capacidades_publicas[model_id]),
                }
        # Outside `_lifecycle_lock`: a session that took no model's place never blocks loads or unloads while it opens.
        try:
            if start_session:
                result["engine_start"] = started if started is not None else lease.queue.start_engine()
        finally:
            lease.release_lease()
        return result

    def _load_in_place(self, model_id: str, profile: str | None, out: str | None,
                       start_session: bool) -> tuple[LeasedQueueProxy, dict[str, Any] | None]:
        """Take `out` out, load `model_id`, and bring `out` back when the load fails (lifecycle lock held).

        @param model_id Canonical ID of the model to load.
        @param profile Profile of the load, or None.
        @param out Loaded model to take out first, or None. The same as `model_id` when only the profile changes: then its
               weights stay in memory.
        @param start_session True to open the session before `out` is given up.
        @return Proxy with a lease on the loaded model, and the result of its session when it was opened here.
        @throws ServerStopping, ModelLoadError The failure of the load, with how the return of `out` ended.
        """
        with self._lock:
            # The server may have started to stop during the checks: do not start a new resident then.
            if self._closed or self._loads_stopped:
                raise ServerStopping(STOPPING_MESSAGE)
            if out is not None:
                live = self._queues[out].capabilities
                previous = f"{live.slots}x{live.max_context}"
                queue_out, raw_out = self._take_out_locked(out, "resize" if out == model_id else "replace")
                self._taken_out = out
                self._loading = frozenset((model_id, out))
        if out is None:
            return self._start_loader(model_id, profile, None), None
        started: dict[str, Any] | None = None
        try:
            self._release_taken_out(out, queue_out, raw_out, keep_weights=out == model_id)
            with self._lock:
                if self._closed:
                    raise ServerStopping(STOPPING_MESSAGE)
            lease = self._start_loader(model_id, profile, raw_out)
            if start_session:
                started = lease.queue.start_engine()
                if started.get("phase") == "failed" and self._discard_loaded(model_id, lease, keep_weights=out == model_id):
                    raise ModelLoadError(500, f"The session of '{model_id}' did not start: {started.get('error')}.")
        except ModelLoadError as error:
            raise ModelLoadError(error.status, f"{error.message} {self._bring_back(out, previous, raw_out)}") from error
        if out == self._configured_default_model:
            self._configured_default_model = model_id
        return lease, started

    def _release_taken_out(self, model_id: str, queue: MultiplexedQueue, raw: Engine, *, keep_weights: bool) -> None:
        """Stop the engine of a model that is out of routing and, unless its weights stay, unload it.

        @param model_id Model taken out. @param queue Its queue. @param raw Its raw engine.
        @param keep_weights True when the same model is loaded again with another profile.
        @throws ModelLoadError 500 when it could not be released.
        @llmdoc An engine that fails to stop leaves its weights in an unknown state, so they are unloaded too.
        """
        if keep_weights:
            try:
                queue.shut_down(adiar_ocupado=False)
                return
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                if self._unloader is None:
                    raise ModelLoadError(500, f"Failed to stop the engine of '{model_id}': {error}.") from error
            try:
                self._unloader(model_id, raw)
            except Exception as error:
                raise ModelLoadError(500, f"Failed while releasing model '{model_id}': {error}.") from error
            return
        self._dispose_victim(model_id, queue, raw)

    def _discard_loaded(self, model_id: str, lease: LeasedQueueProxy, *, keep_weights: bool) -> bool:
        """Release a model just loaded whose session did not open.

        @param model_id Its ID. @param lease Lease of the load, released here when the model leaves.
        @param keep_weights True when the weights serve the model that comes back.
        @return False when a request already entered it: then it stays loaded, with the lease.
        @throws ModelLoadError 500 when it could not be released.
        """
        with self._lock:
            lease.queue.release_lease()
            try:
                queue, raw = self._take_out_locked(model_id, "replace")
            except ModelLoadError:
                lease.queue.acquire_lease()
                return False
        self._release_taken_out(model_id, queue, raw, keep_weights=keep_weights)
        return True

    def _bring_back(self, model_id: str, profile: str, discarded: Engine) -> str:
        """Load again the model that a failed load took out.

        @param model_id Model taken out.
        @param profile Slots and context it had.
        @param discarded Its old raw engine, already shut down.
        @return English sentence that says how it ended.
        """
        assert self._loader is not None
        reason = ""
        for choice in ((profile, None) if _positional_arity(self._loader) >= 2 else (None,)):
            try:
                lease = self._start_loader(model_id, choice, discarded)
            except (ModelLoadError, ServerStopping) as error:
                reason = getattr(error, "message", str(error))
                if isinstance(error, ServerStopping):
                    break
                continue
            live = lease.queue.capabilities
            lease.release_lease()
            now = f"{live.slots}x{live.max_context}"
            return f"'{model_id}' was loaded again" + ("." if now == profile else f" as {now}; it was {profile}.")
        return f"'{model_id}' could not be loaded again: {reason}"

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
                queue, raw = self._take_out_locked(target_id, "unload")
                self._changing = target_id
                remaining = list(self._queues.keys())
            try:
                self._dispose_victim(target_id, queue, raw)
            finally:
                self._end_change()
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
            if self._closed or self._switch_reserved or self._loading:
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
            loading = sorted(self._loading)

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

        if not models_state:
            agg_state = "idle" if self._loader is not None else "error"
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
            "configured_default_model": configured_default,
            "loaded_models": live_loaded_ids,
            "loading_models": loading,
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
    @throws ModelSwitchInProgress 503/529 when a switch is active or the model is being loaded or replaced.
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
    if isinstance(engine, MultiplexedQueue) and (context.get('headers') or {}).get('x-exact-model') == '1':
        # Pin a single-engine target between the identity check and admission too.
        engine.acquire_lease()
        engine = LeasedQueueProxy(engine)
    if isinstance(engine, LeasedQueueProxy):
        context.setdefault("_engine_leases", []).append(engine)
    context["engine"] = engine
    return engine
