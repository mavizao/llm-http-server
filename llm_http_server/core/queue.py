"""FIFO queue in front of the engine, with one generation per slot.

Responsibilities:
- Admit up to `capabilities.slots` simultaneous generations; the others wait in arrival order and are never refused.
- Publish the `queue` metric and complete the engine state with the queue, the slots and the engine start.
- Record one registry line per request, also when it fails (500), is refused by the engine (400), is blocked by a
  model switch (503) or is cancelled by the client (499), and publish the metrics of the `end` event.
- Pass request checks and token counts to the engine without taking a slot.
- Add to a context refusal the hint of the switch controller about a profile that would fit.
- Block new generations while a model switch is being started, and for good when the server stops.

@package llm_http_server.core.queue
@llmdoc A streamed generation takes its place with `admit`, before the HTTP status is sent, so a refusal still has its
        own status. `generate` takes it on the first `next()`. Closing either one closes the generator of the engine and
        gives the place back, also while it waits.
"""

from __future__ import annotations

import collections
import sys
import threading
import time
import traceback
from typing import Any, Callable, Iterator

from .. import __version__
from ..contract import (REFUSAL_CONTEXT_EXCEEDED, Capabilities, ServerStopping, ModelSwitchInProgress,
                        State, Event, Media, Engine, MediaBudget, InvalidRequest, Request, resolve_prompt_tokens)

STATUS_OK = 200
STATUS_ERROR = 500
STATUS_INVALID_REQUEST = 400
CANCELLED_STATUS = 499
STATUS_MODEL_SWITCH = 503
SWITCH_MESSAGE = "A model switch is in progress; new generations are blocked until it finishes."
STOPPING_MESSAGE = "The server is shutting down."
CLIENT_CHECK_INTERVAL_S = 1.0
"""Time between checks of the connection of a request without a stream."""
RECORDED_PARAMETERS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
OPTIONAL_ROW_METRICS = ("prefill_tok_s", "engram_misses", "engram_wait_ms", "time_per_token_ms", "setup_ms",
                        "ttft_with_setup_ms")


def _empty_summary(request: Request) -> dict[str, Any]:
    """Start the summary of a request for the registry line.

    @param request Request.
    @return Identifier, sampling values and zeroed counters.
    """
    return {"id": request.get("id"), "prompt_tokens": 0, "reused_tokens": 0,
            "sampling": {key: request[key] for key in RECORDED_PARAMETERS if request.get(key) is not None}}


def _integer(value: Any) -> int | None:
    """Return an integer, or None for anything else (booleans included)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class _Place:
    """Place of one generation: waiting in the queue, or holding a slot (`admitted`).

    @llmdoc `waited` stays true after the wait.
    """

    __slots__ = ("admitted", "cancelled", "returned", "waited")

    def __init__(self) -> None:
        """Start as a waiting place."""
        self.admitted = self.cancelled = self.returned = self.waited = False


class AdmittedGeneration:
    """Events of a generation that already has its place in the queue.

    @llmdoc Whoever receives it must close it, even without reading any event: a generator that never started would not
            run its `finally`, and the place would be lost.
    """

    def __init__(self, queue: "MultiplexedQueue", request: Request, place: _Place, events: Iterator[Event]) -> None:
        """Bind the events to the place.

        @param queue Queue that gave the place.
        @param request Request of the generation.
        @param place Place of the generation.
        @param events Generator that waits for the slot and runs the engine.
        """
        self._queue = queue
        self._request = request
        self._place = place
        self._events = events
        self._admitted_at = time.time()
        self._started = False

    def __iter__(self) -> "AdmittedGeneration":
        """Return the object itself."""
        return self

    def __next__(self) -> Event:
        """Return the next event, waiting for the slot before the first one."""
        self._started = True
        return next(self._events)

    def cancel(self) -> None:
        """Leave the queue if still waiting. May be called from any thread."""
        self._queue._cancel(self._place)

    def close(self) -> None:
        """End the generation and give the place back. Never call it while another thread reads the events.

        @llmdoc A generator that never started does not record its own cancellation, so it is recorded here.
        """
        try:
            self._events.close()
            if not self._started:
                self._started = True
                self._queue._record_row(CANCELLED_STATUS, "cancelled", _empty_summary(self._request), {}, 0,
                                        self._admitted_at)
        finally:
            self._queue._leave(self._place)


class MultiplexedQueue(Engine):
    """Engine wrapper handed to the routes: same interface, with the queue in front of `generate`."""

    def __init__(self, engine: Engine, registry) -> None:
        """Store the engine and the registry.

        @param engine Engine.
        @param registry Metrics registry.
        """
        self._engine = engine
        self._registry = registry
        self.slots = engine.capabilities.slots
        self._condition = threading.Condition()
        self._running = 0
        self._waiting: collections.deque[_Place] = collections.deque()
        self._reserved = False
        self._closed = False
        self._interrupted = False
        self._engine_start: dict[str, Any] | None = None
        self._context_hint: Callable[[State, int], str] | None = None
        self._on_finish: Callable[..., None] | None = None

    @property
    def capabilities(self) -> Capabilities:  # type: ignore[override]
        """Capabilities of the engine."""
        return self._engine.capabilities

    def set_context_hint(self, hint: Callable[[State, int], str] | None) -> None:
        """Set the function that explains a context refusal.

        @param hint `(state, tokens needed) -> English text`, or None.
        """
        self._context_hint = hint

    def set_on_finish(self, on_finish: Callable[..., None] | None) -> None:
        """Set the function told about each finished request.

        @param on_finish `ThroughputSampler.record_finish`, or None.
        """
        self._on_finish = on_finish

    # Engine start.

    def start_engine(self) -> dict[str, Any]:
        """Start the engine session taking one turn in the queue, so requests that arrive meanwhile wait behind it.

        @return Result of `Engine.start_engine`; `switch_in_progress` when the queue is reserved; `failed` with the
                message when the engine raises.
        @llmdoc The phase is published in `state()["engine_start"]`, `starting` included.
        """
        self._engine_start = {"phase": "starting", "timestamp": time.time()}
        try:
            place = self._take_place()
        except ModelSwitchInProgress as error:
            result = {"phase": "switch_in_progress", "reason": str(error)}
        else:
            try:
                result = (dict(self._engine.start_engine()) if self._wait(place)
                          else {"phase": "failed", "error": STOPPING_MESSAGE})
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                result = {"phase": "failed", "error": f"{type(error).__name__}: {error}"}
            finally:
                self._leave(place)
        self._engine_start = dict(result, timestamp=time.time())
        return result

    def shut_down(self) -> None:
        """Release the engine."""
        self._engine.shut_down()

    # Model switch and stop.

    def reserve_switch(self) -> bool:
        """Block new generations, atomically, when the queue is idle.

        @return True when reserved; False when a request is running or waiting, the queue is already reserved or the
                server is stopping.
        """
        with self._condition:
            if self._closed or self._running > 0 or self._waiting or self._reserved:
                return False
            self._reserved = True
            return True

    def release_switch(self) -> None:
        """Accept generations again."""
        with self._condition:
            self._reserved = False

    def close_entry(self) -> None:
        """Refuse new generations for good, because the server is stopping. The accepted ones go on."""
        with self._condition:
            self._closed = True

    def interrupt(self) -> None:
        """End the accepted generations: the waiting ones now, the running ones at their next event."""
        with self._condition:
            self._closed = self._interrupted = True
            self._condition.notify_all()

    # Places.

    def _publish_queue(self) -> None:
        """Publish the number of waiting requests. A registry failure goes to stderr and never stops the queue."""
        try:
            self._registry.publish("queue", float(len(self._waiting)))
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def _check_entry(self) -> None:
        """Refuse a new generation when the queue is closed or reserved. Called with the condition held.

        @throws ServerStopping The server is stopping. ModelSwitchInProgress A switch is being started.
        """
        if self._closed:
            raise ServerStopping(STOPPING_MESSAGE)
        if self._reserved:
            raise ModelSwitchInProgress(SWITCH_MESSAGE)

    def _take_place(self) -> _Place:
        """Take a slot, or a place at the end of the queue, without waiting.

        @return Place, to give back with `_leave`.
        @throws ServerStopping or ModelSwitchInProgress, as in `_check_entry`.
        """
        with self._condition:
            self._check_entry()
            place = _Place()
            if self._running < self.slots and not self._waiting:
                place.admitted = True
                self._running += 1
            else:
                place.waited = True
                self._waiting.append(place)
                self._publish_queue()
            return place

    def _wait(self, place: _Place, gave_up: Callable[[], bool] | None = None) -> bool:
        """Wait for the slot of a place.

        @param place Place taken with `_take_place`.
        @param gave_up Says whether the client has left; None when someone else calls `_cancel`.
        @return True with the slot; False when the wait was cancelled, the client left or the server is stopping.
        @llmdoc `gave_up` runs without the lock. It is asked once more when the slot arrives, so a client that has just
                left does not reach the engine.
        """
        interval = None if gave_up is None else CLIENT_CHECK_INTERVAL_S
        while True:
            with self._condition:
                ready = self._condition.wait_for(
                    lambda: place.admitted or place.cancelled or self._interrupted, timeout=interval)
            if ready:
                break
            if gave_up():
                self._cancel(place)
        if place.admitted and place.waited and gave_up is not None and gave_up():
            place.cancelled = True
        with self._condition:
            return place.admitted and not place.cancelled and not self._interrupted

    def _cancel(self, place: _Place) -> None:
        """Take a waiting place out of the queue and wake its thread. A place with a slot is left alone.

        @param place Place taken with `_take_place`.
        """
        with self._condition:
            if place in self._waiting:
                place.cancelled = True
                self._waiting.remove(place)
                self._publish_queue()
                self._condition.notify_all()

    def _leave(self, place: _Place) -> None:
        """Give a place back, passing its slot to the next in line. Safe to call twice.

        @param place Place taken with `_take_place`.
        """
        with self._condition:
            if place.returned:
                return
            place.returned = True
            if place.admitted:
                self._running -= 1
            elif place in self._waiting:
                self._waiting.remove(place)
                self._publish_queue()
            called = 0
            while self._waiting and self._running < self.slots and not self._interrupted:
                self._waiting.popleft().admitted = True
                self._running += 1
                called += 1
            if called:
                self._publish_queue()
                self._condition.notify_all()

    # Requests.

    def _explain_refusal(self, message: str, tokens: Any) -> str:
        """Add the hint of the switch controller to a context refusal.

        @param message Message of the engine.
        @param tokens Context the request needs, or None.
        @return Message with the hint, or the original one. A hint that fails goes to stderr.
        """
        if self._context_hint is None or _integer(tokens) is None:
            return message
        try:
            hint = self._context_hint(self.state(), tokens)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return message
        return f"{message}. {hint}" if hint else message

    def check_request(self, request: Request) -> None:
        """Check a request in the engine without waiting for a turn, recording a refusal.

        @param request Request.
        @throws ModelSwitchInProgress The queue is reserved or closed. InvalidRequest and ValueError come from the
                engine.
        """
        try:
            with self._condition:
                self._check_entry()
            self._engine.check_request(request)
        except ModelSwitchInProgress:
            self._record_row(STATUS_MODEL_SWITCH, "error", _empty_summary(request), {}, 0, time.time())
            raise
        except ValueError as refusal:
            self._record_row(STATUS_INVALID_REQUEST, "error", _empty_summary(request), {}, 0, time.time())
            if not isinstance(refusal, InvalidRequest) or refusal.refusal != REFUSAL_CONTEXT_EXCEEDED:
                raise
            raise InvalidRequest(refusal.refusal, self._explain_refusal(str(refusal), refusal.tokens_needed),
                                 refusal.tokens_needed) from refusal

    def count_tokens(self, request: Request) -> int:
        """Count the prompt tokens without waiting for a turn."""
        return self._engine.count_tokens(request)

    def sampling_defaults(self, thinking: bool) -> dict[str, float | int]:
        """Return the sampling defaults of the engine."""
        return self._engine.sampling_defaults(thinking)

    def prepare_media(self, media_item: Media, budget: MediaBudget) -> object:
        """Prepare a media item in the engine."""
        return self._engine.prepare_media(media_item, budget)

    def admit(self, request: Request, gave_up: Callable[[], bool] | None = None) -> AdmittedGeneration:
        """Take the place of a request now, so a refusal comes before the HTTP response is opened.

        @param request Checked request.
        @param gave_up As in `_wait`.
        @return Events of the generation, to be closed by the caller.
        @throws ModelSwitchInProgress The queue is reserved or closed.
        """
        try:
            place = self._take_place()
        except ModelSwitchInProgress:
            self._record_row(STATUS_MODEL_SWITCH, "error", _empty_summary(request), {}, 0, time.time())
            raise
        return AdmittedGeneration(self, request, place, self._generate_in_place(request, place, gave_up))

    def generate(self, request: Request) -> Iterator[Event]:
        """Generate the events of a request when it gets a slot.

        @param request Request.
        @return Events of the engine; a context refusal gets the hint added to its message.
        @llmdoc With the queue reserved or closed, the only event is an `error` with `model_switch` true (503).
        """
        try:
            generation = self.admit(request)
        except ModelSwitchInProgress as error:
            yield self._blocked_event(error)
            return
        try:
            yield from generation
        finally:
            generation.close()

    @staticmethod
    def _blocked_event(error: ModelSwitchInProgress) -> Event:
        """Build the `error` event of a generation blocked by a switch or by the stop of the server."""
        return {"type": "error", "message": str(error), "model_switch": True,
                "closing": isinstance(error, ServerStopping)}

    def _generate_in_place(self, request: Request, place: _Place, gave_up: Callable[[], bool] | None) -> Iterator[Event]:
        """Wait for the slot of a place and run the engine.

        @param request Request.
        @param place Place already taken; given back at the end.
        @param gave_up As in `_wait`.
        @return Events of the engine. A generation cut by the stop of the server ends with an `error` event; one whose
                client has left ends without `end`.
        @llmdoc `gave_up` is asked between two events of the engine, at most once per CLIENT_CHECK_INTERVAL_S. A result
                that is already complete is recorded as such.
        """
        summary = _empty_summary(request)
        start_time = time.time()
        closed = False
        generator = None
        try:
            if not self._wait(place, gave_up):
                self._record_row(CANCELLED_STATUS, "cancelled", summary, {}, 0, start_time)
                closed = True
                if not place.cancelled:
                    yield self._blocked_event(ServerStopping(STOPPING_MESSAGE))
                return
            start_time = time.time()
            next_check = time.monotonic() + CLIENT_CHECK_INTERVAL_S
            generator = self._engine.generate(request)
            for event in generator:
                kind = event.get("type")
                if gave_up is not None and kind not in ("end", "error") and time.monotonic() >= next_check:
                    if gave_up():
                        self._record_row(CANCELLED_STATUS, "cancelled", summary, {}, 0, start_time)
                        closed = True
                        return
                    next_check = time.monotonic() + CLIENT_CHECK_INTERVAL_S
                if self._interrupted and kind not in ("end", "error"):
                    self._record_row(CANCELLED_STATUS, "cancelled", summary, {}, 0, start_time)
                    closed = True
                    yield self._blocked_event(ServerStopping(STOPPING_MESSAGE))
                    return
                if kind == "start":
                    summary["prompt_tokens"] = event.get("prompt_tokens", 0)
                    summary["reused_tokens"] = event.get("reused_tokens", 0)
                elif kind == "end":
                    self._finish(summary, event, start_time)
                    closed = True
                elif kind == "error":
                    if event.get("refusal") == REFUSAL_CONTEXT_EXCEEDED:
                        event = dict(event, message=self._explain_refusal(event.get("message", ""),
                                                                          event.get("tokens_needed")))
                    status = STATUS_INVALID_REQUEST if event.get("invalid_request") is True else STATUS_ERROR
                    self._record_row(status, "error", summary, {}, 0, start_time)
                    closed = True
                yield event
        except GeneratorExit:
            if not closed:
                self._record_row(CANCELLED_STATUS, "cancelled", summary, {}, 0, start_time)
            raise
        except Exception:
            if not closed:
                self._record_row(STATUS_ERROR, "error", summary, {}, 0, start_time)
            raise
        finally:
            try:
                close = getattr(generator, "close", None)
                if close is not None:
                    close()
            finally:
                self._leave(place)

    def _finish(self, summary: dict[str, Any], event: Event, start_time: float) -> None:
        """Publish the metrics of an `end` event and record the request.

        @param summary Summary of the request.
        @param event `end` event.
        @param start_time Instant (epoch) the request got its slot.
        @llmdoc Only numbers that are present are published: a missing metric never becomes zero. The reused tokens of
                the line are the effective ones when the engine reports them, since `start` only has the estimate.
                A registry failure goes to stderr and does not break the answer.
        """
        metrics = dict(event.get("metrics") or {})
        detail = event.get("real_engine") or {}
        prompt, reused = resolve_prompt_tokens(summary["prompt_tokens"], summary["reused_tokens"], event)
        summary = dict(summary, prompt_tokens=prompt, reused_tokens=reused)
        for name in ("setup_ms", "ttft_with_setup_ms"):
            if detail.get(name) is not None:
                metrics[name] = detail[name]
        batch = event.get("batch") or {}
        extras = {name: batch[name] for name in ("slot", "entry_wait_ms") if batch.get(name) is not None}
        if event.get("tool_diagnostics"):
            extras["tool_diagnostics"] = event["tool_diagnostics"]
        if detail.get("engram_prewarm") is not None:
            extras["engram_prewarm"] = detail["engram_prewarm"]
        now = time.time()
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                try:
                    self._registry.publish(name, float(value), now)
                except Exception:
                    traceback.print_exc(file=sys.stderr)
        self._record_row(STATUS_OK, event.get("reason", "end_turn"), summary, metrics,
                         event.get("output_tokens", 0), start_time, extras)
        if self._on_finish is None:
            return
        prompt, reused = _integer(summary["prompt_tokens"]), _integer(summary["reused_tokens"])
        computed = max(0, prompt - reused) if prompt is not None and reused is not None else None
        try:
            self._on_finish(summary["id"], slot=batch.get("slot"), start_time=start_time, end=now, prefill_tokens=computed,
                            decode_tokens=event.get("output_tokens"), prefill_tok_s=metrics.get("prefill_tok_s"),
                            decode_tok_s=metrics.get("decode_tok_s"))
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def _record_row(self, status: int, reason: str, summary: dict[str, Any], metrics: dict[str, Any], output: int,
                    start_time: float, extras: dict[str, Any] | None = None) -> None:
        """Write the registry line of a request.

        @param status HTTP-like status.
        @param reason End reason, `error` or `cancelled`.
        @param summary Summary of the request.
        @param metrics Metrics of the `end` event; empty otherwise.
        @param output Generated tokens.
        @param start_time Instant (epoch) the request got its slot.
        @param extras Extra fields of the line, or None.
        @llmdoc Without `duration_ms` from the engine, the wall time measured here is used.
        """
        duration = metrics.get("duration_ms")
        if duration is None:
            duration = (time.time() - start_time) * 1000.0
        try:
            self._registry.record_request({
                "time": start_time, "status": status, "prompt": summary["prompt_tokens"],
                "reused": summary["reused_tokens"], "output": output,
                "tok_s": metrics.get("decode_tok_s"), "duration_ms": duration, "ttft_ms": metrics.get("ttft_ms"),
                "mtp_acceptance": metrics.get("mtp_acceptance"),
                **{name: metrics[name] for name in OPTIONAL_ROW_METRICS if metrics.get(name) is not None},
                **summary["sampling"], **(extras or {}), "id": summary["id"], "reason": reason,
            })
        except Exception:
            traceback.print_exc(file=sys.stderr)

    # State.

    def state(self) -> State:
        """Return the engine state with the queue.

        @return State with `server_version`, `queue`, `in_flight`, `slots` and `engine_start`, and the model fields always
                filled.
        """
        state = dict(self._engine.state())
        state["server_version"] = __version__
        with self._condition:
            state["queue"] = len(self._waiting)
            state["in_flight"] = self._running
        state["engine_start"] = dict(self._engine_start) if self._engine_start is not None else None
        return self._fill_model(state)

    def model_metadata(self) -> State:
        """Return the model fields of `state()`, without building the whole state."""
        return self._fill_model(dict(self._engine.model_metadata()))

    def _fill_model(self, state: State) -> State:
        """Fill `slots`, `max_context`, `model_name` and `active_model` when the engine left them out.

        @param state Copy of the engine state; changed in place.
        @return The same dictionary.
        """
        state["slots"] = self.slots
        if state.get("max_context") is None:
            state["max_context"] = self.capabilities.max_context
        active = state.get("active_model")
        active = dict(active) if isinstance(active, dict) else {}
        state["model"] = state.get("model") or active.get("id")
        state["model_name"] = state.get("model_name") or active.get("name") or state["model"]
        for key, value in (("id", state["model"]), ("name", state["model_name"]), ("slots", self.slots),
                           ("max_context", state["max_context"])):
            if active.get(key) is None:
                active[key] = value
        state["active_model"] = active
        return state
