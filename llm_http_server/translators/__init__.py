"""Translators between the public HTTP APIs and the engine contract.

Responsibilities:
- Host one module per API (`openai`, `anthropic`), each with `register_routes(routes)`, and the media reader they share
  (`media`).
- Validate the sampling parameters both APIs accept and fill the omitted ones with the defaults of the engine
  (`read_sampling`).
- Validate the structured output formats (`structured_output`) and pick the thinking effort of the engine
  (`closest_effort`).
- Name in the answer the parameters the engine does not declare (`ignored_headers`).
- Open a generation, taking its place in the queue before the response starts (`open_generation`).

@package llm_http_server.translators
@llmdoc A shared reader raises an error without the format of any API; each translator writes it in its own. The readers
        take `ignored`, a list made by the route, and add to it the names of the parameters that will have no effect. An
        engine that declares nothing of version 1.3.0 (`Capabilities.extended`) accepts what it accepted before: the
        parameters added since then are not even validated for it, only named.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterator

from ..contract import (EXTENDED_PARAMETERS, IGNORED_HEADER, OPTIONAL_PARAMETERS, STRUCTURED_OUTPUTS, Capabilities, Event,
                        Engine, Request)

TOP_K_MAX = 0xFFFFFFFF
SEED_MIN, SEED_MAX = -2 ** 63, 2 ** 63 - 1
LOGIT_BIAS_LIMIT = 100
TOKEN_ID_DIGITS = 10
"""Most digits of a token id in `logit_bias`."""
FIELDS_WITH_DEFAULT = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
                       "presence_penalty": "presence_penalty"}
"""Body fields the engine may fill when omitted, mapped to the request field."""

NEUTRAL_VALUES = {"frequency_penalty": 0, "repetition_penalty": 1, "logit_bias": {}}
"""Values of EXTENDED_PARAMETERS that change nothing, the same as an absent field."""

OPENAI_EFFORTS = {"minimal": ("low",), "low": ("low",), "medium": ("medium", "high"), "high": ("high", "xhigh"),
                  "xhigh": ("xhigh", "max"), "max": ("max", "xhigh")}
"""Effort of the APIs to the efforts of the chat template, best first: the request takes the first one the engine has. The
templates know three efforts, `low`, `medium` and `xhigh` or `low`, `high` and `max`."""


_SUBSTITUTO_UNICODE = re.compile(r"[\ud800-\udfff]")


def corrigir_unicode_textual(texto: str) -> str:
    """Replace only lone surrogates left by the JSON decoder in prompt text."""
    return _SUBSTITUTO_UNICODE.sub("\ufffd", texto)


def validar_unicode(valor: Any) -> None:
    """Reject lone surrogates in structured JSON without changing keys or values."""
    if isinstance(valor, str):
        if _SUBSTITUTO_UNICODE.search(valor):
            raise UnicodeError("invalid Unicode: unpaired surrogate in structured data")
    elif isinstance(valor, dict):
        for chave, item in valor.items():
            validar_unicode(chave)
            validar_unicode(item)
    elif isinstance(valor, list):
        for item in valor:
            validar_unicode(item)


def preparar_historico(mensagens: list[dict], variaveis: dict, capacidades: Capabilities) -> None:
    """Normalize private contract messages, never the caller's wire body.

    Only a complete, contiguous run with validated IDs can be reordered. A late
    system message must not become a new human turn when adapting a template.
    """
    if capacidades.positional_tool_results:
        ordem = {}
        inicio = 0
        for i, mensagem in enumerate(mensagens):
            papel = mensagem['role']
            if papel == 'assistant':
                ordem = {c['id']: j for j, c in enumerate(mensagem.get('tool_calls') or [])}
            # validate_history binds results to the last assistant, even after a user preamble.
            elif papel == 'tool' and ordem:
                if i == 0 or mensagens[i - 1]['role'] != 'tool':
                    inicio = i
                if i + 1 - inicio == len(ordem):
                    lote = mensagens[inicio:i + 1]
                    mensagens[inicio:i + 1] = sorted(lote, key=lambda m: ordem[m['tool_call_id']])
                    ordem = {}
    if 'template_history_scope' not in capacidades.recursos_http:
        if variaveis.pop('preserve_thinking', None) is False:
            ultimo = next((i for i in range(len(mensagens) - 1, -1, -1) if mensagens[i]['role'] == 'user'), 0)
            for mensagem in mensagens[:ultimo]:
                mensagem.pop('thinking', None)


def ignored_headers(ignored: list[str]) -> dict[str, str]:
    """Build the header that names the ignored parameters.

    @param ignored Names, in the form the client wrote them, possibly repeated.
    @return `{IGNORED_HEADER: "a, b"}`, or an empty dictionary without names.
    """
    return {IGNORED_HEADER: ", ".join(dict.fromkeys(ignored))} if ignored else {}


def closest_effort(effort: str, engine_efforts: tuple[str, ...]) -> str | None:
    """Pick the effort of the engine nearest to the one the client asked for.

    @param effort Key of OPENAI_EFFORTS.
    @param engine_efforts Efforts of the engine (`Capabilities.thinking_efforts`).
    @return The first candidate of OPENAI_EFFORTS the engine has; without one, the nearest level, the higher of two at the
            same distance. None for an engine without known efforts.
    """
    for candidate in OPENAI_EFFORTS[effort]:
        if candidate in engine_efforts:
            return candidate
    order = list(OPENAI_EFFORTS)
    known = [candidate for candidate in engine_efforts if candidate in order]
    return min(known, key=lambda item: (abs(order.index(item) - order.index(effort)), -order.index(item)), default=None)


def open_generation(engine: Engine, request: Request, gave_up: Callable[[], bool] | None = None) -> Iterator[Event]:
    """Open a generation.

    @param engine Engine of the route: the queue, or an engine used directly.
    @param request Checked request.
    @param gave_up Says whether the client has left, asked while the request waits and generates, including streams.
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


def _logit_bias(value: Any) -> dict[int, float]:
    """Read `logit_bias`.

    @param value Value of the body: object of token id, in text, to bias.
    @return Token id to bias, without the null biases.
    @throws InvalidParameter Not an object, a key that is not a token id, or a bias out of range.
    """
    if not isinstance(value, dict):
        raise InvalidParameter("logit_bias", "must be an object that maps token ids to numbers", type_error=True)
    output = {}
    for key, bias in value.items():
        if not (key.isascii() and key.isdigit() and len(key) <= TOKEN_ID_DIGITS):
            raise InvalidParameter("logit_bias", "must have token ids as keys")
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not abs(bias) <= LOGIT_BIAS_LIMIT:
            raise InvalidParameter("logit_bias", f"must have values between -{LOGIT_BIAS_LIMIT} and {LOGIT_BIAS_LIMIT}")
        if bias:
            output[int(key)] = float(bias)
    return output


def _extended_sampling(body: dict) -> dict[str, Any]:
    """Validate the parameters of EXTENDED_PARAMETERS.

    @param body Request body.
    @return Fields given by the client, without the ones at their neutral value.
    @throws InvalidParameter Invalid value.
    """
    fields: dict[str, Any] = {"frequency_penalty": _number(body, "frequency_penalty", -2, 2),
                              # A tiny factor overflows the logits to infinity.
                              "repetition_penalty": _number(body, "repetition_penalty", 0.01, 2)}
    if body.get("logit_bias") is not None:
        fields["logit_bias"] = _logit_bias(body["logit_bias"])
    return {name: value for name, value in fields.items() if value is not None and value != NEUTRAL_VALUES[name]}


def structured_output(value: Any, parameter: str, capabilities: Capabilities, ignored: list[str] | None = None,
                      default_name: str | None = None) -> dict[str, Any] | None:
    """Validate a structured output format, in the flat form of the contract.

    @param value `{"type": "text"}`, `{"type": "json_object"}` or `{"type": "json_schema", "name", "schema", "strict"?}`;
           other fields are dropped. None counts as `text`.
    @param parameter Path of the field in the body, for the messages and for `ignored`.
    @param capabilities Capabilities of the engine.
    @param ignored List that receives the name of a format the engine does not obey.
    @param default_name Name of a schema without one; None makes the name mandatory.
    @return `response_format` of the contract, or None for `text` and for a format the engine does not obey.
    @throws InvalidParameter Unknown type, or a schema without a valid name or without an object in `schema`.
    """
    if value is None:
        return None
    kind = value.get("type") if isinstance(value, dict) else None
    if kind == "text":
        return None
    if not capabilities.extended:
        if ignored is not None:
            ignored.append(parameter)
        return None
    if not isinstance(value, dict):
        raise InvalidParameter(parameter, "must be an object with `type`", type_error=True)
    if kind not in STRUCTURED_OUTPUTS:
        raise InvalidParameter(f"{parameter}.type", "must be `text`, `json_object` or `json_schema`")
    output: dict[str, Any] = {"type": kind}
    if kind == "json_schema":
        name, strict = value.get("name", default_name), value.get("strict")
        if not isinstance(name, str) or not name.strip():
            raise InvalidParameter(f"{parameter}.name", "must be a non-empty string")
        if not isinstance(value.get("schema"), dict):
            raise InvalidParameter(f"{parameter}.schema", "must be a JSON Schema object")
        if strict is not None and not isinstance(strict, bool):
            raise InvalidParameter(f"{parameter}.strict", "must be a boolean", type_error=True)
        output.update(name=name, schema=value["schema"], strict=bool(strict))
    if kind not in capabilities.structured_output:
        if ignored is not None:
            ignored.append(parameter)
        return None
    return output


def validar_orcamento(valor: Any, capacidades: Capabilities) -> None:
    """Legacy adapters can interpret a forwarded zero as an unlimited budget."""
    zero = ('thinking_budget' in capacidades.recursos_http or capacidades.extended
            or capacidades.http_features is not None)
    if valor is not None and not (_integer(valor) and valor >= (0 if zero else 1)):
        raise InvalidParameter('thinking_budget', 'must be an integer greater than or equal to zero' if zero
                               else 'must be an integer greater than zero')


def read_sampling(body: dict, engine: Engine, thinking: bool, max_temperature: float,
                  ignored: list[str] | None = None) -> dict[str, Any]:
    """Validate the sampling parameters of a body and build the fields of the request.

    @param body Request body.
    @param engine Engine, which gives the defaults and declares the parameters it supports.
    @param thinking True when the request starts with thinking on.
    @param max_temperature Highest temperature of the API.
    @param ignored List that receives the names of the parameters the client gave and the engine does not support.
    @return Fields to add to the request. A field given neither by the client nor by the engine stays out, and so does a
            parameter outside `capabilities.parameters` (`temperature` is always supported).
    @throws InvalidParameter Invalid value, even for a parameter the engine does not support. The rules of version 1.3.0
            (EXTENDED_PARAMETERS, the range of `seed`, `thinking_budget` 0) only apply to an engine that is `extended`.
    @throws EngineDefaultsError The engine cannot give its defaults.
    """
    extended = engine.capabilities.extended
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
    if extended and fields["seed"] is not None and not SEED_MIN <= fields["seed"] <= SEED_MAX:
        raise InvalidParameter("seed", "must fit in a signed 64-bit integer")
    validar_orcamento(fields['thinking_budget'], engine.capabilities)
    parametros = engine.capabilities.parametros_http
    for name in ("anti_loop", "ignore_eos", "cache_prompt"):
        if fields[name] is not None and not isinstance(fields[name], bool):
            raise InvalidParameter(name, "must be a boolean", type_error=True)
    if extended:
        fields.update(_extended_sampling(body))
    if ignored is not None:
        given = {name for name in OPTIONAL_PARAMETERS if body.get(name) is not None}
        given -= {name for name in EXTENDED_PARAMETERS if body.get(name) == NEUTRAL_VALUES[name]}
        ignored.extend(name for name in OPTIONAL_PARAMETERS if name in given - parametros)

    if any(body.get(name) is None for name in FIELDS_WITH_DEFAULT):
        try:
            defaults = engine.sampling_defaults(thinking)
        except ValueError as error:
            raise EngineDefaultsError(str(error)) from error
        for field in FIELDS_WITH_DEFAULT.values():
            if fields[field] is None:
                fields[field] = defaults.get(field)
    accepted = parametros | {"temperature"}
    return {field: value for field, value in fields.items() if value is not None and field in accepted}
