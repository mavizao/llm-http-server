"""Translators between the public HTTP APIs and the engine contract.

Responsibilities:
- Host one module per API (`openai`, `anthropic`), each with `registrar_rotas(rotas)`, and the media reader they share
  (`media`).
- Validate the sampling parameters both APIs accept and fill the omitted ones with the defaults of the engine
  (`ler_amostragem`).
- Open a generation, taking its place in the queue before the response starts (`abrir_geracao`).

@package llm_http_server.translators
@llmdoc A shared reader raises an error without the format of any API; each translator writes it in its own.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator

from ..contract import Evento, Motor, Pedido

TOP_K_MAX = 0xFFFFFFFF
CAMPOS_COM_PADRAO = {"temperature": "temperatura", "top_p": "top_p", "top_k": "top_k",
                     "presence_penalty": "presence_penalty"}
"""Body fields the engine may fill when omitted, mapped to the request field."""


def abrir_geracao(motor: Motor, pedido: Pedido, desistiu: Callable[[], bool] | None = None) -> Iterator[Evento]:
    """Open a generation.

    @param motor Engine of the route: the queue, or an engine used directly.
    @param pedido Checked request.
    @param desistiu Says whether the client has left, asked while the request waits. None for a stream, whose writes
           already tell.
    @return Events. The caller must close them, even without reading any.
    @throws ErroTrocaModeloEmAndamento The queue is reserved for a switch, or the server is stopping.
    """
    admitir = getattr(motor, "admitir", None)
    return motor.gerar(pedido) if admitir is None else admitir(pedido, desistiu)


class ParametroInvalido(Exception):
    """A sampling parameter of the body is out of the accepted type or range.

    @llmdoc `regra` completes the sentence that starts with the name of the parameter ("must be ...").
    """

    def __init__(self, parametro: str, regra: str, erro_de_tipo: bool = False) -> None:
        """Store the parameter and the rule.

        @param parametro Name in the body.
        @param regra Rule it breaks, in English.
        @param erro_de_tipo True when the type is wrong, False when the value is.
        """
        super().__init__(f"{parametro} {regra}")
        self.parametro = parametro
        self.regra = regra
        self.erro_de_tipo = erro_de_tipo


class ErroPadroesMotor(Exception):
    """The engine has an invalid sampling configuration. It is a server error, not a client one."""


def _numero(corpo: dict, nome: str, minimo: float, maximo: float) -> float | None:
    """Read an optional finite number.

    @param corpo Request body.
    @param nome Parameter.
    @param minimo Lowest accepted value.
    @param maximo Highest accepted value.
    @return Value, or None when absent or null. A negative zero becomes zero.
    @throws ParametroInvalido Not a finite number in the range. A huge integer that overflows a float is also refused.
    """
    valor = corpo.get(nome)
    if valor is None:
        return None
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        try:
            numero = float(valor)
        except OverflowError:
            numero = math.inf
        if math.isfinite(numero) and minimo <= numero <= maximo:
            return numero + 0.0
    raise ParametroInvalido(nome, f"must be a number between {minimo:g} and {maximo:g}")


def _inteiro(valor: Any) -> bool:
    """Say whether a JSON value is an integer.

    @param valor Value of the body.
    @return True for int, False for bool and everything else.
    """
    return isinstance(valor, int) and not isinstance(valor, bool)


def ler_amostragem(corpo: dict, motor: Motor, raciocinio: bool, temperatura_max: float) -> dict[str, Any]:
    """Validate the sampling parameters of a body and build the fields of the request.

    @param corpo Request body.
    @param motor Engine, which gives the defaults and declares the parameters it supports.
    @param raciocinio True when the request starts with thinking on.
    @param temperatura_max Highest temperature of the API.
    @return Fields to add to the request. A field given neither by the client nor by the engine stays out, and so does a
            parameter outside `capacidades.parametros` (`temperatura` is always supported).
    @throws ParametroInvalido Invalid value, even for a parameter the engine does not support.
    @throws ErroPadroesMotor The engine cannot give its defaults.
    """
    campos: dict[str, Any] = {
        "temperatura": _numero(corpo, "temperature", 0, temperatura_max),
        "top_p": _numero(corpo, "top_p", 0, 1),
        "top_k": corpo.get("top_k"),
        "seed": corpo.get("seed"),
        "presence_penalty": _numero(corpo, "presence_penalty", -2, 2),
        "thinking_budget": corpo.get("thinking_budget"),
        "anti_loop": corpo.get("anti_loop"),
    }
    if campos["top_k"] is not None and not (_inteiro(campos["top_k"]) and 0 <= campos["top_k"] <= TOP_K_MAX):
        raise ParametroInvalido("top_k", f"must be an integer between 0 and {TOP_K_MAX}")
    if campos["seed"] is not None and not _inteiro(campos["seed"]):
        raise ParametroInvalido("seed", "must be an integer", erro_de_tipo=True)
    if campos["thinking_budget"] is not None and not (_inteiro(campos["thinking_budget"])
                                                      and campos["thinking_budget"] > 0):
        raise ParametroInvalido("thinking_budget", "must be an integer greater than zero")
    if campos["anti_loop"] is not None and not isinstance(campos["anti_loop"], bool):
        raise ParametroInvalido("anti_loop", "must be a boolean", erro_de_tipo=True)

    if any(corpo.get(nome) is None for nome in CAMPOS_COM_PADRAO):
        try:
            padroes = motor.padroes_amostragem(raciocinio)
        except ValueError as erro:
            raise ErroPadroesMotor(str(erro)) from erro
        for campo in CAMPOS_COM_PADRAO.values():
            if campos[campo] is None:
                campos[campo] = padroes.get(campo)
    aceitos = motor.capacidades.parametros | {"temperatura"}
    return {campo: valor for campo, valor in campos.items() if valor is not None and campo in aceitos}
