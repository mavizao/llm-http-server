"""Simulated engine, to develop, demonstrate and test the server without a GPU.

Responsibilities:
- Implement `Motor` with realistic timing: prefill at `taxa_prefill` tok/s with progress events, and decode at
  `taxa_decode` tok/s with a variation per token.
- Generate deterministic text from the seed and the prompt, or exactly `resposta_fixa` (3 characters per token), which
  lets a test emit `<tool_call>` or `</think>` split between events.
- Run up to `capacidades.vagas` generations at the same time. With more than one slot, `estado()` publishes `sequencias`.
- Keep a prefix cache per slot: the beginning shared with the last context of the slot (prompt and answer) becomes
  `tokens_reaproveitados` and costs no prefill.
- Read the media types declared in `capacidades.midias`, each item counting a fixed number of tokens.
- Interpret thinking and tool calls through `tools.interpretar_eventos`, like a real engine.
- Fail on purpose in a chosen phase, to test the failure path.

Time: every duration is computed in simulated time and the engine really sleeps `duration × escala_tempo`. With 1.0 the
wall clock follows the metrics; with 0.0 the generation is instantaneous and the metrics stay the same.

Tokens: about 4 characters per token over the serialized prompt. It is an approximation, not a tokenizer.

@package llm_http_server.mock
@llmdoc Reference implementation of `contract.Motor`; the core and the translators are tested against it.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator

from .contract import (FASES, PAPEIS, Capacidades, Estado, Evento, Midia, Motor, OrcamentoMidia, Pedido, PedidoInvalido,
                       orcamento_saida, raciocinio_ativo, recusa_midia)
from .tools import PreparoFerramentas, interpretar_eventos, preparar_ferramentas, validar_historico

CAPACIDADES_PADRAO = Capacidades(vagas=1, contexto_max=131072)
MODELO_SIMULADO = "simulated-model"
CARACTERES_POR_TOKEN = 4
CARACTERES_POR_PEDACO_FIXO = 3
TOKENS_POR_MIDIA = 256
FASES_ERRO = ("inicio",) + FASES

FRASES_EXEMPLO = (
    "Sure, I can help with that.",
    "Let's take it step by step to make the explanation clearer.",
    "The first step is to understand what the result should look like.",
    "Next, it is worth checking that the input data is complete.",
    "A good practice is to test with a small example before scaling up.",
    "If something does not work as expected, calmly review the previous step.",
    "The official documentation usually has useful examples.",
    "It also helps to write down each decision made along the way.",
    "That makes the process easier to repeat later.",
    "In short, organize, test, and only then move on.",
    "A small table can summarize the options side by side.",
    "What matters is keeping the main goal in sight.",
    "Remember that each case may need a different adjustment.",
    "When in doubt, start with the simplest option.",
    "After that, just follow the results for a few days.",
    "I hope these ideas are a useful starting point.",
)


@dataclass(frozen=True)
class MidiaSimulada:
    """Media item as the simulated engine wants it inside the message parts.

    @llmdoc `resumo` is the SHA-256 of the data: two different items never share a prompt prefix.
    """

    tipo: str
    resumo: str
    tokens: int


def _texto_do_conteudo(conteudo: str | list[dict]) -> str:
    """Serialize the content of a message.

    @param conteudo Text or the list of parts.
    @return Text in which each media item takes exactly the characters of its tokens, so the count and the prefix cache
            treat text and media alike.
    """
    if isinstance(conteudo, str):
        return conteudo
    partes = []
    for parte in conteudo:
        if parte["tipo"] == "texto":
            partes.append(parte["texto"])
        else:
            midia = parte["midia"]
            tamanho = midia.tokens * CARACTERES_POR_TOKEN
            partes.append((midia.resumo * math.ceil(tamanho / len(midia.resumo)))[:tamanho])
    return "".join(partes)


def serializar_prompt(mensagens: list[dict], sistema: str = "", ferramentas: list | None = None,
                      prefixo: str = "") -> str:
    """Build the continuous text the simulated engine "tokenizes".

    @param mensagens Contract messages.
    @param sistema System text, or empty.
    @param ferramentas `ferramentas` of the request, or None.
    @param prefixo Forced beginning of the answer, or empty.
    @return Prompt with role markers, the forced prefix at the end.
    @llmdoc The answer is appended in the same form as an assistant message, so the next turn of the conversation matches
            the prefix. Generation and counting share this function.
    """
    partes = []
    if ferramentas:
        partes.append("<tools>" + "\n".join(json.dumps(f, ensure_ascii=False) for f in ferramentas) + "</tools>\n")
    if sistema:
        partes.append(f"<system>{sistema}\n")
    for mensagem in mensagens:
        chamadas = "".join(
            "<tool_call>" + json.dumps({"name": c["nome"], "arguments": c["argumentos"]}, ensure_ascii=False)
            + "</tool_call>" for c in mensagem.get("chamadas") or [])
        partes.append(f"<{mensagem['papel']}>{_texto_do_conteudo(mensagem['conteudo'])}{chamadas}\n")
    return "".join(partes) + prefixo


def tokens_de_texto(texto: str) -> int:
    """Approximate the number of tokens of a text.

    @param texto Any text.
    @return Ceiling of len(texto) / 4.
    """
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN)


def _prefixo_comum(a: str, b: str) -> int:
    """Measure the shared beginning of two texts.

    @param a First text.
    @param b Second text.
    @return Number of equal characters from the start.
    """
    limite = min(len(a), len(b))
    i = 0
    while i < limite and a[i] == b[i]:
        i += 1
    return i


class MotorSimulado(Motor):
    """Deterministic engine without a GPU, with realistic timing."""

    def __init__(
        self,
        capacidades: Capacidades = CAPACIDADES_PADRAO,
        taxa_prefill: float = 1500.0,
        taxa_decode: float = 45.0,
        variacao_decode: float = 0.15,
        semente: int = 0,
        escala_tempo: float = 1.0,
        modelo: str = MODELO_SIMULADO,
        mtp_aceitacao: float = 0.69,
        tokens_resposta: tuple[int, int] = (40, 220),
        tokens_midia: int = TOKENS_POR_MIDIA,
        erro_fase: str | None = None,
        erro_mensagem: str = "error injected into the simulated engine",
        resposta_fixa: str | None = None,
    ) -> None:
        """Configure the simulated engine.

        @param capacidades What the engine declares: slots, context, media types, parameters and default thinking.
        @param taxa_prefill Prefill tok/s.
        @param taxa_decode Average decode tok/s of each generation.
        @param variacao_decode Random variation of the interval between tokens (0.15 = ±15%).
        @param semente Seed of the text and of the variations.
        @param escala_tempo Multiplier of the real sleep (1.0 = wall clock, 0.0 = instantaneous).
        @param modelo Model id shown in `estado()`.
        @param mtp_aceitacao Average draft acceptance shown in the metrics.
        @param tokens_resposta Range (minimum, maximum) of the natural answer length, which defines `fim_turno`.
        @param tokens_midia Tokens of each media item.
        @param erro_fase When set (`inicio`, `lendo` or `gerando`), every request fails in that phase.
        @param erro_mensagem Message of the injected error.
        @param resposta_fixa When set, every answer is exactly this text. With an open thinking block it starts inside the
               thinking; with a forced call it continues the forced prefix.
        @throws ValueError Invalid configuration.
        """
        if resposta_fixa is not None and (not isinstance(resposta_fixa, str) or not resposta_fixa):
            raise ValueError("resposta_fixa must be a non-empty string")
        if taxa_prefill <= 0 or taxa_decode <= 0:
            raise ValueError("taxa_prefill and taxa_decode must be positive")
        if escala_tempo < 0:
            raise ValueError("escala_tempo cannot be negative")
        if not 0 <= variacao_decode < 1:
            raise ValueError("variacao_decode must be in [0, 1)")
        if tokens_resposta[0] < 1 or tokens_resposta[1] < tokens_resposta[0]:
            raise ValueError("tokens_resposta must be (minimum >= 1, maximum >= minimum)")
        if tokens_midia < 1:
            raise ValueError("tokens_midia must be >= 1")
        self._validar_fase_erro(erro_fase)
        self.capacidades = capacidades
        self.taxa_prefill = float(taxa_prefill)
        self.taxa_decode = float(taxa_decode)
        self.variacao_decode = float(variacao_decode)
        self.semente = semente
        self.escala_tempo = float(escala_tempo)
        self.modelo = modelo
        self.mtp_aceitacao = float(mtp_aceitacao)
        self.tokens_resposta = tokens_resposta
        self.tokens_midia = tokens_midia
        self.erro_fase = erro_fase
        self.erro_mensagem = erro_mensagem
        self.resposta_fixa = resposta_fixa
        self._erro_unico: tuple[str, str] | None = None
        self._trava = threading.Lock()
        # Under `_trava`: running request of each slot (None = free), its cached text, and whether the last one failed.
        self._sequencias: list[dict[str, Any] | None] = [None] * capacidades.vagas
        self._caches = [""] * capacidades.vagas
        self._ordem = 0
        self._falhou = False

    @staticmethod
    def _validar_fase_erro(fase: str | None) -> None:
        """Check the phase of an injected error.

        @param fase None or one of FASES_ERRO.
        @throws ValueError Unknown phase.
        """
        if fase is not None and fase not in FASES_ERRO:
            raise ValueError(f"unknown error phase: {fase!r} (use {FASES_ERRO})")

    def falhar_proxima(self, fase: str = "inicio", mensagem: str = "error injected into the simulated engine") -> None:
        """Make only the next request fail.

        @param fase `inicio` (before the `inicio` event), `lendo` (middle of the prefill) or `gerando` (middle of the
               decode).
        @param mensagem Message of the `erro` event.
        @throws ValueError Unknown phase.
        """
        self._validar_fase_erro(fase)
        with self._trava:
            self._erro_unico = (fase, mensagem)

    def limpar_cache(self) -> None:
        """Empty the prefix cache of every slot: the next request pays the whole prefill."""
        with self._trava:
            self._caches = [""] * self.capacidades.vagas

    def preparar_midia(self, midia: Midia, orcamento: OrcamentoMidia) -> MidiaSimulada:
        """Accept a media item without decoding it.

        @param midia Validated item.
        @param orcamento Budget of the request.
        @return Item with the fixed number of tokens.
        @throws PedidoInvalido Type not declared in `capacidades.midias`, or above the budget.
        """
        if midia.tipo not in self.capacidades.midias:
            raise recusa_midia(midia.tipo)
        orcamento.reservar(self.tokens_midia)
        return MidiaSimulada(midia.tipo, hashlib.sha256(midia.dados).hexdigest(), self.tokens_midia)

    def contar_tokens(self, pedido: Pedido) -> int:
        """Count the prompt tokens by approximation, through the same path as the generation.

        @param pedido Request; `max_tokens` and `parar` are not read.
        @return Approximate tokens, with media and the forced prefix.
        @throws ValueError Invalid messages, tools or history. PedidoInvalido Media the engine does not read.
        """
        return tokens_de_texto(self._montar_prompt(pedido)[1])

    def conferir_pedido(self, pedido: Pedido) -> None:
        """Check a request without taking a slot.

        @param pedido Request in the contract format.
        @throws ValueError Malformed request. PedidoInvalido Does not fit the context, or media the engine does not read.
        """
        self._conferir(pedido)

    def _conferir(self, pedido: Pedido) -> tuple[PreparoFerramentas, str, int, int]:
        """Validate a request and compute its budget.

        @param pedido Request in the contract format.
        @return Validated tools, serialized prompt, prompt tokens and output limit.
        @throws ValueError or PedidoInvalido, as in `conferir_pedido`.
        """
        preparo, texto = self._montar_prompt(pedido)
        max_tokens = pedido.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
                                       or max_tokens < 1):
            raise ValueError("max_tokens must be a positive integer")
        parar = pedido.get("parar") or []
        if not isinstance(parar, list) or not all(isinstance(p, str) and p for p in parar):
            raise ValueError("stop sequences must be a list of non-empty strings")
        tokens = tokens_de_texto(texto)
        return preparo, texto, tokens, orcamento_saida(tokens, max_tokens, self.capacidades)

    def _montar_prompt(self, pedido: Pedido) -> tuple[PreparoFerramentas, str]:
        """Validate the fields that shape the prompt and serialize it.

        @param pedido Request in the contract format.
        @return Validated tools and serialized prompt.
        @throws ValueError Malformed request. PedidoInvalido Media the engine does not read.
        """
        if not isinstance(pedido, dict):
            raise ValueError("request must be an object")
        mensagens = pedido.get("mensagens")
        if not isinstance(mensagens, list) or not mensagens:
            raise ValueError("request without messages")
        for mensagem in mensagens:
            if not isinstance(mensagem, dict) or mensagem.get("papel") not in PAPEIS:
                raise ValueError(f"message with an invalid role (use {PAPEIS})")
            self._validar_conteudo(mensagem)
        validar_historico(mensagens)
        sistema = pedido.get("sistema") or ""
        if not isinstance(sistema, str):
            raise ValueError("the system prompt must be a string")
        preparo = preparar_ferramentas(pedido)
        return preparo, serializar_prompt(mensagens, sistema, preparo.ferramentas, preparo.prefixo)

    def _validar_conteudo(self, mensagem: dict) -> None:
        """Check the content of a message.

        @param mensagem Contract message.
        @throws ValueError Neither text nor valid parts. PedidoInvalido Media type the engine does not read.
        """
        conteudo = mensagem.get("conteudo")
        if isinstance(conteudo, str):
            return
        if not isinstance(conteudo, list) or mensagem["papel"] not in ("user", "tool"):
            raise ValueError("message without text content")
        for parte in conteudo:
            tipo = parte.get("tipo") if isinstance(parte, dict) else None
            if tipo == "texto" and isinstance(parte.get("texto"), str):
                continue
            if tipo != "midia" or not isinstance(parte.get("midia"), MidiaSimulada):
                raise ValueError("message with an invalid content part")
            if parte["midia"].tipo not in self.capacidades.midias:
                raise recusa_midia(parte["midia"].tipo)

    def estado(self) -> Estado:
        """Return a snapshot of the engine state.

        @return State in the contract format. `contexto_usado` is the context of the running request, or what stayed
                cached when idle, summed over the slots.
        @llmdoc `requisicao_atual` is the oldest running request. `sequencias` only exists with more than one slot.
        """
        with self._trava:
            ativas = sorted((s for s in self._sequencias if s is not None), key=lambda s: s["ordem"])
            sequencias = [{chave: valor for chave, valor in s.items() if chave != "ordem"} for s in ativas]
            usado = sum(tokens_de_texto(cache) if sequencia is None else sequencia["consumidos"] + sequencia["tokens_saida"]
                        for sequencia, cache in zip(self._sequencias, self._caches))
            falhou = self._falhou
        fases = {s["estado"] for s in sequencias}
        situacao = "gerando" if "gerando" in fases else "lendo" if fases else "erro" if falhou else "ocioso"
        estado = {
            "estado": situacao,
            "contexto_usado": usado,
            "contexto_max": self.capacidades.contexto_max,
            "requisicao_atual": self._requisicao_atual(sequencias[0]) if sequencias else None,
            **self.metadados_modelo(),
        }
        if self.capacidades.vagas > 1:
            estado["sequencias"] = sequencias
        return estado

    @staticmethod
    def _requisicao_atual(sequencia: dict) -> dict:
        """Build `requisicao_atual` from a running request.

        @param sequencia Item of `sequencias`.
        @return Dictionary with `tokens_saida` only once the decode has started.
        """
        campos = ["id", "tokens", "progresso", "consumidos", "base"]
        if sequencia["estado"] == "gerando":
            campos.append("tokens_saida")
        return {campo: sequencia[campo] for campo in campos}

    def metadados_modelo(self) -> Estado:
        """Return the model fields of the state.

        @return `modelo`, `modelo_nome`, `modelo_ativo` and `contexto_max`.
        """
        return {"modelo": self.modelo, "modelo_nome": self.modelo,
                "modelo_ativo": {"id": self.modelo, "nome": self.modelo}, "contexto_max": self.capacidades.contexto_max}

    def _dormir(self, segundos_simulados: float) -> None:
        """Sleep a simulated duration, scaled by `escala_tempo`.

        @param segundos_simulados Duration in simulated time.
        """
        if self.escala_tempo > 0 and segundos_simulados > 0:
            time.sleep(segundos_simulados * self.escala_tempo)

    def _entrar(self, id_requisicao: str, texto_prompt: str, tokens_prompt: int) -> int | None:
        """Take the free slot whose cache shares the longest beginning with the prompt.

        @param id_requisicao Request id.
        @param texto_prompt Serialized prompt.
        @param tokens_prompt Prompt tokens.
        @return Slot, or None when all are busy.
        """
        with self._trava:
            livres = [vaga for vaga, sequencia in enumerate(self._sequencias) if sequencia is None]
            if not livres:
                return None
            vaga = max(livres, key=lambda v: _prefixo_comum(texto_prompt, self._caches[v]))
            # At least one token is always computed.
            base = min(_prefixo_comum(texto_prompt, self._caches[vaga]) // CARACTERES_POR_TOKEN, tokens_prompt - 1)
            self._ordem += 1
            self._falhou = False
            self._sequencias[vaga] = {
                "ordem": self._ordem, "id": id_requisicao, "vaga": vaga, "estado": "lendo", "tokens": tokens_prompt,
                "tokens_prompt": tokens_prompt, "consumidos": base, "base": base, "progresso": 0.0, "tokens_saida": 0,
            }
            return vaga

    def _atualizar(self, vaga: int, **campos: Any) -> None:
        """Update the running request of a slot.

        @param vaga Slot.
        @param campos Fields of the request.
        """
        with self._trava:
            self._sequencias[vaga].update(campos)

    def _erro(self, mensagem: str) -> Evento:
        """Record a failure and build its event.

        @param mensagem Message of the error.
        @return `erro` event. An idle engine reports `erro` until the next request takes a slot.
        """
        with self._trava:
            self._falhou = True
        return {"tipo": "erro", "mensagem": mensagem}

    def gerar(self, pedido: Pedido) -> Iterator[Evento]:
        """Simulate a whole generation.

        @param pedido Request in the contract format.
        @return Contract events. Invalid request, busy engine and injected error become an `erro` event.
        @llmdoc A `PedidoInvalido` leaves the engine idle; other failures put it in `erro`.
        """
        with self._trava:
            erro_injetado = self._erro_unico or ((self.erro_fase, self.erro_mensagem) if self.erro_fase else None)
            self._erro_unico = None
        try:
            preparo, texto_prompt, tokens_prompt, max_tokens = self._conferir(pedido)
        except PedidoInvalido as recusa:
            yield recusa.evento()
            return
        except ValueError as problema:
            yield self._erro(str(problema))
            return
        if erro_injetado and erro_injetado[0] == "inicio":
            yield self._erro(erro_injetado[1])
            return
        id_requisicao = str(pedido.get("id") or "req_simulated")
        vaga = self._entrar(id_requisicao, texto_prompt, tokens_prompt)
        if vaga is None:
            yield {"tipo": "erro", "mensagem": "engine busy: the server core must queue requests"}
            return
        try:
            yield from interpretar_eventos(
                self._simular(pedido, vaga, texto_prompt, tokens_prompt, max_tokens, erro_injetado), preparo,
                raciocinio_ativo(pedido, self.capacidades))
        finally:
            with self._trava:
                self._sequencias[vaga] = None

    def _simular(self, pedido: Pedido, vaga: int, texto_prompt: str, tokens_prompt: int, max_tokens: int,
                 erro_injetado: tuple[str, str] | None) -> Iterator[Evento]:
        """Simulate prefill and decode in a slot already taken.

        @param pedido Validated request.
        @param vaga Slot.
        @param texto_prompt Serialized prompt, with the forced prefix at the end.
        @param tokens_prompt Prompt tokens.
        @param max_tokens Output limit.
        @param erro_injetado (phase, message) of the error to inject, or None.
        @return `inicio`, `fase`, raw `texto` and `fim` events; the wrapper splits thinking and calls.
        """
        parar = pedido.get("parar") or []
        with self._trava:
            sequencia = self._sequencias[vaga]
            id_requisicao, reaproveitados = sequencia["id"], sequencia["base"]
        novos = tokens_prompt - reaproveitados
        yield {"tipo": "inicio", "id": id_requisicao, "tokens_prompt": tokens_prompt,
               "tokens_reaproveitados": reaproveitados}

        # Prefill in steps of up to 512 tokens, with at most 20 progress events after the initial 0.0.
        duracao_prefill = novos / self.taxa_prefill
        passos = max(1, min(20, math.ceil(novos / 512)))
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.0}
        for passo in range(1, passos + 1):
            self._dormir(duracao_prefill / passos)
            progresso = passo / passos
            if erro_injetado and erro_injetado[0] == "lendo" and progresso >= 0.5:
                yield self._erro(erro_injetado[1])
                return
            self._atualizar(vaga, progresso=progresso, consumidos=reaproveitados + round(novos * progresso))
            yield {"tipo": "fase", "fase": "lendo", "progresso": progresso}

        sorteio = random.Random(hashlib.sha256(f"{self.semente}\0{texto_prompt}".encode("utf-8")).hexdigest())
        if self.resposta_fixa is not None:
            fixos = [self.resposta_fixa[i:i + CARACTERES_POR_PEDACO_FIXO]
                     for i in range(0, len(self.resposta_fixa), CARACTERES_POR_PEDACO_FIXO)]
            tamanho_natural, pedacos = len(fixos), iter(fixos)
        else:
            tamanho_natural, pedacos = sorteio.randint(*self.tokens_resposta), self._pedacos(sorteio)
        self._atualizar(vaga, estado="gerando", progresso=0.0)
        yield {"tipo": "fase", "fase": "gerando"}

        acumulado = ""
        emitido = 0
        tokens_saida = 0
        tempo_decode = 0.0
        primeiro_token = 0.0
        motivo = "fim_turno"
        maior_parada = max((len(p) for p in parar), default=0)
        while True:
            intervalo = (1.0 / self.taxa_decode) * (1.0 + sorteio.uniform(-self.variacao_decode, self.variacao_decode))
            self._dormir(intervalo)
            tempo_decode += intervalo
            if tokens_saida == 0:
                primeiro_token = intervalo
            acumulado += next(pedacos)
            tokens_saida += 1
            if erro_injetado and erro_injetado[0] == "gerando" and tokens_saida * 2 >= min(tamanho_natural, max_tokens):
                yield self._erro(erro_injetado[1])
                return
            self._atualizar(vaga, progresso=min(1.0, tokens_saida / max_tokens), tokens_saida=tokens_saida)

            achada = self._achar_parada(acumulado, parar, max(0, emitido - maior_parada))
            if achada is not None:
                posicao_parada, sequencia_parada = achada
                if posicao_parada > emitido:
                    yield {"tipo": "texto", "delta": acumulado[emitido:posicao_parada]}
                acumulado = acumulado[:posicao_parada]
                emitido = posicao_parada
                motivo = "parada"
                break
            seguro = len(acumulado) - max(0, maior_parada - 1)
            if seguro > emitido:
                yield {"tipo": "texto", "delta": acumulado[emitido:seguro]}
                emitido = seguro
            if tokens_saida >= max_tokens:
                motivo = "max_tokens"
                break
            if tokens_saida >= tamanho_natural:
                break
        if emitido < len(acumulado):
            yield {"tipo": "texto", "delta": acumulado[emitido:]}

        with self._trava:
            self._caches[vaga] = texto_prompt + f"<assistant>{acumulado}\n"
        yield {"tipo": "fim", "motivo": motivo, "tokens_saida": tokens_saida, "metricas": {
            "prefill_tok_s": round(novos / duracao_prefill, 3),
            "decode_tok_s": round(tokens_saida / tempo_decode, 3),
            "ttft_ms": round((duracao_prefill + primeiro_token) * 1000.0, 3),
            "tempo_por_token_ms": round(tempo_decode * 1000.0 / tokens_saida, 3),
            "mtp_aceitacao": round(min(1.0, max(0.0, self.mtp_aceitacao + sorteio.uniform(-0.05, 0.05))), 4),
            "engram_faltas": sorteio.randint(0, 40) * tokens_saida,
            "engram_espera_ms": 0.0,
            "duracao_ms": round((duracao_prefill + tempo_decode) * 1000.0, 3),
        }, **({"sequencia_parada": sequencia_parada} if motivo == "parada" else {})}

    @staticmethod
    def _pedacos(sorteio: random.Random) -> Iterator[str]:
        """Generate, without end, the pieces of text emitted as tokens.

        @param sorteio Generator seeded by the prompt.
        @return Words of FRASES_EXEMPLO, each with its leading space.
        """
        primeiro = True
        while True:
            for palavra in sorteio.choice(FRASES_EXEMPLO).split(" "):
                yield palavra if primeiro else " " + palavra
                primeiro = False

    @staticmethod
    def _achar_parada(texto: str, parar: list[str], inicio: int) -> tuple[int, str] | None:
        """Find the leftmost stop sequence.

        @param texto Text generated so far.
        @param parar Stop sequences.
        @param inicio Position to search from; what comes before was already checked.
        @return (position, sequence), or None. At the same position, the first of the list wins.
        """
        achadas = [(posicao, seq) for seq in parar if (posicao := texto.find(seq, inicio)) >= 0]
        return min(achadas, key=lambda achada: achada[0]) if achadas else None
