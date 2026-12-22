"""FIFO queue in front of the engine, with one generation per slot.

Responsibilities:
- Admit up to `capacidades.vagas` simultaneous generations; the others wait in arrival order and are never refused.
- Publish the `fila` metric and complete the engine state with the queue, the slots and the engine start.
- Record one registry line per request, also when it fails (500), is refused by the engine (400), is blocked by a
  model switch (503) or is cancelled by the client (499), and publish the metrics of the `fim` event.
- Pass request checks and token counts to the engine without taking a slot.
- Add to a context refusal the hint of the switch controller about a profile that would fit.
- Block new generations while a model switch is being started, and for good when the server stops.

@package llm_http_server.core.queue
@llmdoc A streamed generation takes its place with `admitir`, before the HTTP status is sent, so a refusal still has its
        own status. `gerar` takes it on the first `next()`. Closing either one closes the generator of the engine and
        gives the place back, also while it waits.
"""

from __future__ import annotations

import collections
import sys
import threading
import time
import traceback
from typing import Any, Callable, Iterator

from ..contract import (RECUSA_CONTEXTO_EXCEDIDO, Capacidades, ErroServidorEncerrando, ErroTrocaModeloEmAndamento,
                        Estado, Evento, Midia, Motor, OrcamentoMidia, PedidoInvalido, Pedido, tokens_do_prompt)

STATUS_OK = 200
STATUS_ERRO = 500
STATUS_PEDIDO_INVALIDO = 400
STATUS_CANCELADA = 499
STATUS_TROCA_MODELO = 503
MENSAGEM_TROCA = "A model switch is in progress; new generations are blocked until it finishes."
MENSAGEM_ENCERRANDO = "The server is shutting down."
INTERVALO_CONFERENCIA_CLIENTE_S = 1.0
"""Time between checks of the connection of a request without a stream, while it waits."""
PARAMETROS_REGISTRADOS = ("temperatura", "top_p", "top_k", "presence_penalty")
METRICAS_OPCIONAIS_LINHA = ("prefill_tok_s", "engram_faltas", "engram_espera_ms", "tempo_por_token_ms", "preparo_ms",
                            "ttft_com_preparo_ms")


def _resumo_vazio(pedido: Pedido) -> dict[str, Any]:
    """Start the summary of a request for the registry line.

    @param pedido Request.
    @return Identifier, sampling values and zeroed counters.
    """
    return {"id": pedido.get("id"), "tokens_prompt": 0, "tokens_reaproveitados": 0,
            "amostragem": {chave: pedido[chave] for chave in PARAMETROS_REGISTRADOS if pedido.get(chave) is not None}}


def _inteiro(valor: Any) -> int | None:
    """Return an integer, or None for anything else (booleans included)."""
    return valor if isinstance(valor, int) and not isinstance(valor, bool) else None


class _Lugar:
    """Place of one generation: waiting in the queue, or holding a slot (`admitido`).

    @llmdoc `esperou` stays true after the wait.
    """

    __slots__ = ("admitido", "cancelado", "devolvido", "esperou")

    def __init__(self) -> None:
        """Start as a waiting place."""
        self.admitido = self.cancelado = self.devolvido = self.esperou = False


class GeracaoAdmitida:
    """Events of a generation that already has its place in the queue.

    @llmdoc Whoever receives it must close it, even without reading any event: a generator that never started would not
            run its `finally`, and the place would be lost.
    """

    def __init__(self, fila: "FilaMultiplexada", lugar: _Lugar, eventos: Iterator[Evento]) -> None:
        """Bind the events to the place.

        @param fila Queue that gave the place.
        @param lugar Place of the generation.
        @param eventos Generator that waits for the slot and runs the engine.
        """
        self._fila = fila
        self._lugar = lugar
        self._eventos = eventos

    def __iter__(self) -> "GeracaoAdmitida":
        """Return the object itself."""
        return self

    def __next__(self) -> Evento:
        """Return the next event, waiting for the slot before the first one."""
        return next(self._eventos)

    def cancelar(self) -> None:
        """Leave the queue if still waiting. May be called from any thread."""
        self._fila._cancelar(self._lugar)

    def close(self) -> None:
        """End the generation and give the place back. Never call it while another thread reads the events."""
        try:
            self._eventos.close()
        finally:
            self._fila._deixar(self._lugar)


class FilaMultiplexada(Motor):
    """Engine wrapper handed to the routes: same interface, with the queue in front of `gerar`."""

    def __init__(self, motor: Motor, registro) -> None:
        """Store the engine and the registry.

        @param motor Engine.
        @param registro Metrics registry.
        """
        self._motor = motor
        self._registro = registro
        self.vagas = motor.capacidades.vagas
        self._condicao = threading.Condition()
        self._em_curso = 0
        self._espera: collections.deque[_Lugar] = collections.deque()
        self._reservada = False
        self._fechada = False
        self._interrompida = False
        self._partida: dict[str, Any] | None = None
        self._dica_contexto: Callable[[Estado, int], str] | None = None
        self._ao_concluir: Callable[..., None] | None = None

    @property
    def capacidades(self) -> Capacidades:  # type: ignore[override]
        """Capabilities of the engine."""
        return self._motor.capacidades

    def definir_dica_contexto(self, dica: Callable[[Estado, int], str] | None) -> None:
        """Set the function that explains a context refusal.

        @param dica `(state, tokens needed) -> English text`, or None.
        """
        self._dica_contexto = dica

    def definir_ao_concluir(self, ao_concluir: Callable[..., None] | None) -> None:
        """Set the function told about each finished request.

        @param ao_concluir `AmostradorVazao.registrar_conclusao`, or None.
        """
        self._ao_concluir = ao_concluir

    # Engine start.

    def iniciar_motor(self) -> dict[str, Any]:
        """Start the engine session taking one turn in the queue, so requests that arrive meanwhile wait behind it.

        @return Result of `Motor.iniciar_motor`; `switch_in_progress` when the queue is reserved; `failed` with the
                message when the engine raises.
        @llmdoc The phase is published in `estado()["partida_motor"]`, `starting` included.
        """
        self._partida = {"fase": "starting", "instante": time.time()}
        try:
            lugar = self._tomar_lugar()
        except ErroTrocaModeloEmAndamento as erro:
            resultado = {"fase": "switch_in_progress", "motivo": str(erro)}
        else:
            try:
                resultado = (dict(self._motor.iniciar_motor()) if self._esperar(lugar)
                             else {"fase": "failed", "erro": MENSAGEM_ENCERRANDO})
            except Exception as erro:
                traceback.print_exc(file=sys.stderr)
                resultado = {"fase": "failed", "erro": f"{type(erro).__name__}: {erro}"}
            finally:
                self._deixar(lugar)
        self._partida = dict(resultado, instante=time.time())
        return resultado

    def desligar(self) -> None:
        """Release the engine."""
        self._motor.desligar()

    # Model switch and stop.

    def reservar_troca(self) -> bool:
        """Block new generations, atomically, when the queue is idle.

        @return True when reserved; False when a request is running or waiting, or the queue is already reserved.
        """
        with self._condicao:
            if self._em_curso > 0 or self._espera or self._reservada:
                return False
            self._reservada = True
            return True

    def liberar_troca(self) -> None:
        """Accept generations again."""
        with self._condicao:
            self._reservada = False

    def fechar_entrada(self) -> None:
        """Refuse new generations for good, because the server is stopping. The accepted ones go on."""
        with self._condicao:
            self._fechada = True

    def interromper(self) -> None:
        """End the accepted generations: the waiting ones now, the running ones at their next event."""
        with self._condicao:
            self._fechada = self._interrompida = True
            self._condicao.notify_all()

    # Places.

    def _publicar_fila(self) -> None:
        """Publish the number of waiting requests. A registry failure goes to stderr and never stops the queue."""
        try:
            self._registro.publicar("fila", float(len(self._espera)))
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def _conferir_entrada(self) -> None:
        """Refuse a new generation when the queue is closed or reserved. Called with the condition held.

        @throws ErroServidorEncerrando The server is stopping. ErroTrocaModeloEmAndamento A switch is being started.
        """
        if self._fechada:
            raise ErroServidorEncerrando(MENSAGEM_ENCERRANDO)
        if self._reservada:
            raise ErroTrocaModeloEmAndamento(MENSAGEM_TROCA)

    def _tomar_lugar(self) -> _Lugar:
        """Take a slot, or a place at the end of the queue, without waiting.

        @return Place, to give back with `_deixar`.
        @throws ErroServidorEncerrando or ErroTrocaModeloEmAndamento, as in `_conferir_entrada`.
        """
        with self._condicao:
            self._conferir_entrada()
            lugar = _Lugar()
            if self._em_curso < self.vagas and not self._espera:
                lugar.admitido = True
                self._em_curso += 1
            else:
                lugar.esperou = True
                self._espera.append(lugar)
                self._publicar_fila()
            return lugar

    def _esperar(self, lugar: _Lugar, desistiu: Callable[[], bool] | None = None) -> bool:
        """Wait for the slot of a place.

        @param lugar Place taken with `_tomar_lugar`.
        @param desistiu Says whether the client has left; None when someone else calls `_cancelar`.
        @return True with the slot; False when the wait was cancelled, the client left or the server is stopping.
        @llmdoc `desistiu` runs without the lock. It is asked once more when the slot arrives, so a client that has just
                left does not reach the engine.
        """
        intervalo = None if desistiu is None else INTERVALO_CONFERENCIA_CLIENTE_S
        while True:
            with self._condicao:
                pronto = self._condicao.wait_for(
                    lambda: lugar.admitido or lugar.cancelado or self._interrompida, timeout=intervalo)
            if pronto:
                break
            if desistiu():
                self._cancelar(lugar)
        if lugar.admitido and lugar.esperou and desistiu is not None and desistiu():
            lugar.cancelado = True
        with self._condicao:
            return lugar.admitido and not lugar.cancelado and not self._interrompida

    def _cancelar(self, lugar: _Lugar) -> None:
        """Take a waiting place out of the queue and wake its thread. A place with a slot is left alone.

        @param lugar Place taken with `_tomar_lugar`.
        """
        with self._condicao:
            if lugar in self._espera:
                lugar.cancelado = True
                self._espera.remove(lugar)
                self._publicar_fila()
                self._condicao.notify_all()

    def _deixar(self, lugar: _Lugar) -> None:
        """Give a place back, passing its slot to the next in line. Safe to call twice.

        @param lugar Place taken with `_tomar_lugar`.
        """
        with self._condicao:
            if lugar.devolvido:
                return
            lugar.devolvido = True
            if lugar.admitido:
                self._em_curso -= 1
            elif lugar in self._espera:
                self._espera.remove(lugar)
                self._publicar_fila()
            chamados = 0
            while self._espera and self._em_curso < self.vagas and not self._interrompida:
                self._espera.popleft().admitido = True
                self._em_curso += 1
                chamados += 1
            if chamados:
                self._publicar_fila()
                self._condicao.notify_all()

    # Requests.

    def _explicar_recusa(self, mensagem: str, tokens: Any) -> str:
        """Add the hint of the switch controller to a context refusal.

        @param mensagem Message of the engine.
        @param tokens Context the request needs, or None.
        @return Message with the hint, or the original one. A hint that fails goes to stderr.
        """
        if self._dica_contexto is None or _inteiro(tokens) is None:
            return mensagem
        try:
            dica = self._dica_contexto(self.estado(), tokens)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return mensagem
        return f"{mensagem}. {dica}" if dica else mensagem

    def conferir_pedido(self, pedido: Pedido) -> None:
        """Check a request in the engine without waiting for a turn, recording a refusal.

        @param pedido Request.
        @throws ErroTrocaModeloEmAndamento The queue is reserved or closed. PedidoInvalido and ValueError come from the
                engine.
        """
        try:
            with self._condicao:
                self._conferir_entrada()
            self._motor.conferir_pedido(pedido)
        except ErroTrocaModeloEmAndamento:
            self._registrar_linha(STATUS_TROCA_MODELO, "erro", _resumo_vazio(pedido), {}, 0, time.time())
            raise
        except ValueError as recusa:
            self._registrar_linha(STATUS_PEDIDO_INVALIDO, "erro", _resumo_vazio(pedido), {}, 0, time.time())
            if not isinstance(recusa, PedidoInvalido) or recusa.recusa != RECUSA_CONTEXTO_EXCEDIDO:
                raise
            raise PedidoInvalido(recusa.recusa, self._explicar_recusa(str(recusa), recusa.tokens_necessarios),
                                 recusa.tokens_necessarios) from recusa

    def contar_tokens(self, pedido: Pedido) -> int:
        """Count the prompt tokens without waiting for a turn."""
        return self._motor.contar_tokens(pedido)

    def padroes_amostragem(self, raciocinio: bool) -> dict[str, float | int]:
        """Return the sampling defaults of the engine."""
        return self._motor.padroes_amostragem(raciocinio)

    def preparar_midia(self, midia: Midia, orcamento: OrcamentoMidia) -> object:
        """Prepare a media item in the engine."""
        return self._motor.preparar_midia(midia, orcamento)

    def admitir(self, pedido: Pedido, desistiu: Callable[[], bool] | None = None) -> GeracaoAdmitida:
        """Take the place of a request now, so a refusal comes before the HTTP response is opened.

        @param pedido Checked request.
        @param desistiu As in `_esperar`.
        @return Events of the generation, to be closed by the caller.
        @throws ErroTrocaModeloEmAndamento The queue is reserved or closed.
        """
        try:
            lugar = self._tomar_lugar()
        except ErroTrocaModeloEmAndamento:
            self._registrar_linha(STATUS_TROCA_MODELO, "erro", _resumo_vazio(pedido), {}, 0, time.time())
            raise
        return GeracaoAdmitida(self, lugar, self._gerar_no_lugar(pedido, lugar, desistiu))

    def gerar(self, pedido: Pedido) -> Iterator[Evento]:
        """Generate the events of a request when it gets a slot.

        @param pedido Request.
        @return Events of the engine; a context refusal gets the hint added to its message.
        @llmdoc With the queue reserved or closed, the only event is an `erro` with `troca_modelo` true (503).
        """
        try:
            geracao = self.admitir(pedido)
        except ErroTrocaModeloEmAndamento as erro:
            yield self._evento_bloqueio(erro)
            return
        try:
            yield from geracao
        finally:
            geracao.close()

    @staticmethod
    def _evento_bloqueio(erro: ErroTrocaModeloEmAndamento) -> Evento:
        """Build the `erro` event of a generation blocked by a switch or by the stop of the server."""
        return {"tipo": "erro", "mensagem": str(erro), "troca_modelo": True,
                "encerrando": isinstance(erro, ErroServidorEncerrando)}

    def _gerar_no_lugar(self, pedido: Pedido, lugar: _Lugar, desistiu: Callable[[], bool] | None) -> Iterator[Evento]:
        """Wait for the slot of a place and run the engine.

        @param pedido Request.
        @param lugar Place already taken; given back at the end.
        @param desistiu As in `_esperar`.
        @return Events of the engine. A generation cut by the stop of the server ends with an `erro` event.
        """
        resumo = _resumo_vazio(pedido)
        inicio = time.time()
        fechado = False
        gerador = None
        try:
            if not self._esperar(lugar, desistiu):
                self._registrar_linha(STATUS_CANCELADA, "cancelada", resumo, {}, 0, inicio)
                fechado = True
                if not lugar.cancelado:
                    yield self._evento_bloqueio(ErroServidorEncerrando(MENSAGEM_ENCERRANDO))
                return
            inicio = time.time()
            gerador = self._motor.gerar(pedido)
            for evento in gerador:
                tipo = evento.get("tipo")
                if self._interrompida and tipo not in ("fim", "erro"):
                    self._registrar_linha(STATUS_CANCELADA, "cancelada", resumo, {}, 0, inicio)
                    fechado = True
                    yield self._evento_bloqueio(ErroServidorEncerrando(MENSAGEM_ENCERRANDO))
                    return
                if tipo == "inicio":
                    resumo["tokens_prompt"] = evento.get("tokens_prompt", 0)
                    resumo["tokens_reaproveitados"] = evento.get("tokens_reaproveitados", 0)
                elif tipo == "fim":
                    self._concluir(resumo, evento, inicio)
                    fechado = True
                elif tipo == "erro":
                    if evento.get("recusa") == RECUSA_CONTEXTO_EXCEDIDO:
                        evento = dict(evento, mensagem=self._explicar_recusa(evento.get("mensagem", ""),
                                                                             evento.get("tokens_necessarios")))
                    status = STATUS_PEDIDO_INVALIDO if evento.get("pedido_invalido") is True else STATUS_ERRO
                    self._registrar_linha(status, "erro", resumo, {}, 0, inicio)
                    fechado = True
                yield evento
        except GeneratorExit:
            if not fechado:
                self._registrar_linha(STATUS_CANCELADA, "cancelada", resumo, {}, 0, inicio)
            raise
        except Exception:
            if not fechado:
                self._registrar_linha(STATUS_ERRO, "erro", resumo, {}, 0, inicio)
            raise
        finally:
            try:
                fechar = getattr(gerador, "close", None)
                if fechar is not None:
                    fechar()
            finally:
                self._deixar(lugar)

    def _concluir(self, resumo: dict[str, Any], evento: Evento, inicio: float) -> None:
        """Publish the metrics of a `fim` event and record the request.

        @param resumo Summary of the request.
        @param evento `fim` event.
        @param inicio Instant (epoch) the request got its slot.
        @llmdoc Only numbers that are present are published: a missing metric never becomes zero. The reused tokens of
                the line are the effective ones when the engine reports them, since `inicio` only has the estimate.
                A registry failure goes to stderr and does not break the answer.
        """
        metricas = dict(evento.get("metricas") or {})
        detalhe = evento.get("motor_real") or {}
        prompt, reaproveitados = tokens_do_prompt(resumo["tokens_prompt"], resumo["tokens_reaproveitados"], evento)
        resumo = dict(resumo, tokens_prompt=prompt, tokens_reaproveitados=reaproveitados)
        for nome in ("preparo_ms", "ttft_com_preparo_ms"):
            if detalhe.get(nome) is not None:
                metricas[nome] = detalhe[nome]
        lote = evento.get("lote") or {}
        extras = {nome: lote[nome] for nome in ("vaga", "espera_entrada_ms") if lote.get(nome) is not None}
        if evento.get("diagnostico_ferramentas"):
            extras["diagnostico_ferramentas"] = evento["diagnostico_ferramentas"]
        if detalhe.get("preaquecimento_engram") is not None:
            extras["preaquecimento_engram"] = detalhe["preaquecimento_engram"]
        agora = time.time()
        for nome, valor in metricas.items():
            if isinstance(valor, (int, float)) and not isinstance(valor, bool):
                try:
                    self._registro.publicar(nome, float(valor), agora)
                except Exception:
                    traceback.print_exc(file=sys.stderr)
        self._registrar_linha(STATUS_OK, evento.get("motivo", "fim_turno"), resumo, metricas,
                              evento.get("tokens_saida", 0), inicio, extras)
        if self._ao_concluir is None:
            return
        prompt, reaproveitados = _inteiro(resumo["tokens_prompt"]), _inteiro(resumo["tokens_reaproveitados"])
        calculados = max(0, prompt - reaproveitados) if prompt is not None and reaproveitados is not None else None
        try:
            self._ao_concluir(resumo["id"], vaga=lote.get("vaga"), inicio=inicio, fim=agora, prefill_tokens=calculados,
                              decode_tokens=evento.get("tokens_saida"), prefill_tok_s=metricas.get("prefill_tok_s"),
                              decode_tok_s=metricas.get("decode_tok_s"))
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def _registrar_linha(self, status: int, motivo: str, resumo: dict[str, Any], metricas: dict[str, Any], saida: int,
                         inicio: float, extras: dict[str, Any] | None = None) -> None:
        """Write the registry line of a request.

        @param status HTTP-like status.
        @param motivo End reason, `erro` or `cancelada`.
        @param resumo Summary of the request.
        @param metricas Metrics of the `fim` event; empty otherwise.
        @param saida Generated tokens.
        @param inicio Instant (epoch) the request got its slot.
        @param extras Extra fields of the line, or None.
        @llmdoc Without `duracao_ms` from the engine, the wall time measured here is used.
        """
        duracao = metricas.get("duracao_ms")
        if duracao is None:
            duracao = (time.time() - inicio) * 1000.0
        try:
            self._registro.registrar_requisicao({
                "hora": inicio, "status": status, "prompt": resumo["tokens_prompt"],
                "reaproveitado": resumo["tokens_reaproveitados"], "saida": saida,
                "tok_s": metricas.get("decode_tok_s"), "duracao_ms": duracao, "ttft_ms": metricas.get("ttft_ms"),
                "mtp_aceitacao": metricas.get("mtp_aceitacao"),
                **{nome: metricas[nome] for nome in METRICAS_OPCIONAIS_LINHA if metricas.get(nome) is not None},
                **resumo["amostragem"], **(extras or {}), "id": resumo["id"], "motivo": motivo,
            })
        except Exception:
            traceback.print_exc(file=sys.stderr)

    # State.

    def estado(self) -> Estado:
        """Return the engine state with the queue.

        @return State with `fila`, `em_curso`, `vagas` and `partida_motor`, and the model fields always filled.
        """
        estado = dict(self._motor.estado())
        with self._condicao:
            estado["fila"] = len(self._espera)
            estado["em_curso"] = self._em_curso
        estado["partida_motor"] = dict(self._partida) if self._partida is not None else None
        return self._completar_modelo(estado)

    def metadados_modelo(self) -> Estado:
        """Return the model fields of `estado()`, without building the whole state."""
        return self._completar_modelo(dict(self._motor.metadados_modelo()))

    def _completar_modelo(self, estado: Estado) -> Estado:
        """Fill `vagas`, `contexto_max`, `modelo_nome` and `modelo_ativo` when the engine left them out.

        @param estado Copy of the engine state; changed in place.
        @return The same dictionary.
        """
        estado["vagas"] = self.vagas
        if estado.get("contexto_max") is None:
            estado["contexto_max"] = self.capacidades.contexto_max
        ativo = estado.get("modelo_ativo")
        ativo = dict(ativo) if isinstance(ativo, dict) else {}
        estado["modelo"] = estado.get("modelo") or ativo.get("id")
        estado["modelo_nome"] = estado.get("modelo_nome") or ativo.get("nome") or estado["modelo"]
        for chave, valor in (("id", estado["modelo"]), ("nome", estado["modelo_nome"]), ("vagas", self.vagas),
                             ("contexto_max", estado["contexto_max"])):
            if ativo.get(chave) is None:
                ativo[chave] = valor
        estado["modelo_ativo"] = ativo
        return estado
