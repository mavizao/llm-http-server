"""Translators between the public HTTP APIs and the engine contract.

Responsibilities:
- Host one module per API (`openai`, `anthropic`), each with `register_routes(routes)`, and the media reader they share
  (`media`).
- Validate the sampling parameters both APIs accept and fill the omitted ones with the defaults of the engine
  (`read_sampling`).
- Open a generation, taking its place in the queue before the response starts (`open_generation`).

@package llm_http_server.translators
@llmdoc A shared reader raises an error without the format of any API; each translator writes it in its own.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator

from ..contract import Event, Engine, Request

TOP_K_MAX = 0xFFFFFFFF
FIELDS_WITH_DEFAULT = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
                       "presence_penalty": "presence_penalty"}
"""Body fields the engine may fill when omitted, mapped to the request field."""


def open_generation(engine: Engine, request: Request, gave_up: Callable[[], bool] | None = None) -> Iterator[Event]:
    """Open a generation.

    @param engine Engine of the route: the queue, or an engine used directly.
    @param request Checked request.
    @param gave_up Says whether the client has left, asked while the request waits and generates. None for a
           stream, whose writes already tell.
    @return Events. The caller must close them, even without reading any.
    @throws ModelSwitchInProgress The queue is reserved for a switch, or the server is stopping.
    """
    admit = getattr(engine, "admit", None)
    return engine.generate(request) if admit is None else admit(request, gave_up)


class InvalidParameter(Exception):
    """A sampling parameter of the body is out of the accepted type or range.

    @llmdoc `rule` completes the sentence that starts with the name of the parameter ("must be ...").
    """

    def __init__(self, parameter: str, rule: str, type_error: bool = False) -> None:
        """Store the parameter and the rule.

        @param parameter Name in the body.
        @param rule Rule it breaks, in English.
        @param type_error True when the type is wrong, False when the value is.
        """
        super().__init__(f"{parameter} {rule}")
        self.parameter = parameter
        self.rule = rule
        self.type_error = type_error


class EngineDefaultsError(Exception):
    """The engine has an invalid sampling configuration. It is a server error, not a client one."""


def _number(body: dict, name: str, minimum: float, maximum: float) -> float | None:
    """Read an optional finite number.

    @param body Request body.
    @param name Parameter.
    @param minimum Lowest accepted value.
    @param maximum Highest accepted value.
    @return Value, or None when absent or null. A negative zero becomes zero.
    @throws InvalidParameter Not a finite number in the range. A huge integer that overflows a float is also refused.
    """
    value = body.get(name)
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if math.isfinite(number) and minimum <= number <= maximum:
            return number + 0.0
    raise InvalidParameter(name, f"must be a number between {minimum:g} and {maximum:g}")


def _integer(value: Any) -> bool:
    """Say whether a JSON value is an integer.

    @param value Value of the body.
    @return True for int, False for bool and everything else.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def read_sampling(body: dict, engine: Engine, thinking: bool, max_temperature: float) -> dict[str, Any]:
    """Validate the sampling parameters of a body and build the fields of the request.

    @param body Request body.
    @param engine Engine, which gives the defaults and declares the parameters it supports.
    @param thinking True when the request starts with thinking on.
    @param max_temperature Highest temperature of the API.
    @return Fields to add to the request. A field given neither by the client nor by the engine stays out, and so does a
            parameter outside `capabilities.parameters` (`temperature` is always supported).
    @throws InvalidParameter Invalid value, even for a parameter the engine does not support.
    @throws EngineDefaultsError The engine cannot give its defaults.
    """
    fields: dict[str, Any] = {
        "temperature": _number(body, "temperature", 0, max_temperature),
        "top_p": _number(body, "top_p", 0, 1),
        "top_k": body.get("top_k"),
        "min_p": _number(body, "min_p", 0, 1),
        "seed": body.get("seed"),
        "presence_penalty": _number(body, "presence_penalty", -2, 2),
        "thinking_budget": body.get("thinking_budget"),
        "anti_loop": body.get("anti_loop"),
        "ignore_eos": body.get("ignore_eos"),
        "cache_prompt": body.get("cache_prompt"),
    }
    if fields["top_k"] is not None and not (_integer(fields["top_k"]) and 0 <= fields["top_k"] <= TOP_K_MAX):
        raise InvalidParameter("top_k", f"must be an integer between 0 and {TOP_K_MAX}")
    if fields["seed"] is not None and not _integer(fields["seed"]):
        raise InvalidParameter("seed", "must be an integer", type_error=True)
    if fields["thinking_budget"] is not None and not (_integer(fields["thinking_budget"])
                                                      and fields["thinking_budget"] > 0):
        raise InvalidParameter("thinking_budget", "must be an integer greater than zero")
    for name in ("anti_loop", "ignore_eos", "cache_prompt"):
        if fields[name] is not None and not isinstance(fields[name], bool):
            raise InvalidParameter(name, "must be a boolean", type_error=True)

    if any(body.get(name) is None for name in FIELDS_WITH_DEFAULT):
        try:
            defaults = engine.sampling_defaults(thinking)
        except ValueError as error:
            raise EngineDefaultsError(str(error)) from error
        for field in FIELDS_WITH_DEFAULT.values():
            if fields[field] is None:
                fields[field] = defaults.get(field)
    accepted = engine.capabilities.parameters | {"temperature"}
    return {field: value for field, value in fields.items() if value is not None and field in accepted}
