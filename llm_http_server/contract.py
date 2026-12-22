"""Contract between the HTTP server package and the inference engines that plug into it.

Responsibilities:
- Define the abstract engine (`Motor`) and what it declares about itself (`Capacidades`).
- Define the neutral media item (`Midia`) and the per-request media token budget (`OrcamentoMidia`).
- Define the model switch controller (`ControladorTroca`), the handle it receives from the server
  (`ControleServidor`) and the default for servers that hold a single model (`SemTroca`).
- Define the metrics reader (`LeitorMetricas`), the brand (`Marca`) and the composition (`Composicao`).
- Hold the vocabulary shared by engines and translators: event types, phases, end reasons, states, roles and refusals.

Dependency rule: this package never imports an engine. An engine imports this module, implements the classes and hands
a `Composicao` to `llm_http_server.app.executar`.

Naming rule: identifiers and internal dictionary keys are kept in Portuguese, as in the engines that implement the
contract. Everything that leaves the process (JSON keys, enumerated values, messages, logs, command line options and
documentation) is in English; the translation of keys and values happens once, in `llm_http_server.core.public_api`.

Request (`Pedido`)::

    {"id": "req_01", "modelo": "model id", "sistema": "optional text",
     "mensagens": [{"papel": "system|user|assistant|tool", "conteudo": "text or parts"}],
     "max_tokens": 1024,                      # absent = engine default
     "temperatura": 0.7, "parar": ["</end>"],
     "top_p", "top_k", "seed", "presence_penalty", "thinking_budget", "anti_loop",   # only the ones declared in
                                                                                     # Capacidades.parametros
     "ferramentas": [{"type": "function", "function": {"name", "description", "parameters"}}],
     "escolha_ferramenta": {"tipo": "auto|obrigatoria|especifica", "nome": "only for especifica"},
     "chamada_unica": false,
     "variaveis_template": {"enable_thinking": true, "reasoning_effort": "medium"}}

- `conteudo` is text or, in `user` and `tool` messages that carry media, the ordered list of parts
  `{"tipo": "texto", "texto": str}` and `{"tipo": "midia", "midia": object}`. `object` is whatever
  `Motor.preparar_midia` returned for that item.
- A `system` message inside `mensagens` is a late system message: it keeps its chronological position, so the prefix
  before it stays identical between turns. The engine adapter renders it in the form its chat template accepts.
- An `assistant` message may carry `chamadas` (`[{"id", "nome", "argumentos": dict}]`); a `tool` message carries
  `id_chamada`.

Events yielded by `Motor.gerar`, in order::

    {"tipo": "inicio", "id", "tokens_prompt", "tokens_reaproveitados"}
    {"tipo": "fase", "fase": "lendo", "progresso": 0.0..1.0}
    {"tipo": "fase", "fase": "gerando"}
    {"tipo": "raciocinio", "delta"} | {"tipo": "texto", "delta"} | {"tipo": "chamada", "id", "nome", "argumentos"}
    {"tipo": "fim", "motivo": one of MOTIVOS_FIM, "tokens_saida", "metricas": {...}}
    {"tipo": "erro", "mensagem", "pedido_invalido"?: true, "recusa"?: str, "tokens_necessarios"?: int}

`fim` may also carry `motor_real`, `lote`, `uso`, `sequencia_parada` and `diagnostico_ferramentas`.

State returned by `Motor.estado()` (required keys)::

    {"estado": one of ESTADOS, "contexto_usado": int, "contexto_max": int, "requisicao_atual": dict | None,
     "modelo": "real model id", "modelo_nome": "display name", "modelo_ativo": {"id": "real model id", "nome": ...}}

Optional keys: `sequencias`, `cache_prefixo`, `motor_real` and `lote`. Engine specific telemetry may be added under
English keys, which pass through unchanged.

@package llm_http_server.contract
@llmdoc Pure definitions: no I/O, no global state, standard library only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, runtime_checkable

Pedido = dict[str, Any]
"""Request in the contract format (see the module documentation)."""
Evento = dict[str, Any]
"""Generation event in the contract format (see the module documentation)."""
Estado = dict[str, Any]
"""Engine state in the contract format (see the module documentation)."""

TIPOS_EVENTO = ("inicio", "fase", "raciocinio", "texto", "chamada", "fim", "erro")
FASES = ("lendo", "gerando")
MOTIVOS_FIM = ("fim_turno", "max_tokens", "parada", "chamada")
ESTADOS = ("ocioso", "lendo", "gerando", "fila", "erro")
PAPEIS = ("system", "user", "assistant", "tool")
CHAVES_METRICAS = ("prefill_tok_s", "decode_tok_s", "ttft_ms", "tempo_por_token_ms", "mtp_aceitacao", "engram_faltas",
                   "engram_espera_ms", "duracao_ms")
TIPOS_MIDIA = ("imagem", "video", "pdf")
PARAMETROS_OPCIONAIS = ("top_p", "top_k", "seed", "presence_penalty", "thinking_budget", "anti_loop")
"""Request parameters an engine may support. One that is not in `Capacidades.parametros` is accepted from the client,
validated and ignored."""

MAX_TOKENS_PADRAO = 16384
SAIDA_MAXIMA = 32000

RECUSA_CONTEXTO_EXCEDIDO = "contexto_excedido"
RECUSA_MOTOR = "recusa_motor"
RECUSA_VISAO_AUSENTE = "visao_ausente"
RECUSA_IMAGEM_EXCEDIDA = "imagem_excedida"
RECUSA_CONTEUDO_INVALIDO = "conteudo_invalido"
RECUSAS = (RECUSA_CONTEXTO_EXCEDIDO, RECUSA_MOTOR, RECUSA_VISAO_AUSENTE, RECUSA_IMAGEM_EXCEDIDA,
           RECUSA_CONTEUDO_INVALIDO)

NOMES_MIDIA_EN = {"imagem": "images", "video": "video", "pdf": "scanned PDF files"}
"""Media type names used in messages to the client."""


class PedidoInvalido(ValueError):
    """The engine refuses the request because of its content or size, before generating.

    @llmdoc `recusa` is one of RECUSAS and decides the error code of each API. `tokens_necessarios` is the context the
            request would need, when the refusal is about context; the queue uses it to suggest a larger profile.
    """

    def __init__(self, recusa: str, mensagem: str, tokens_necessarios: int | None = None) -> None:
        """Store the refusal.

        @param recusa One of RECUSAS.
        @param mensagem English message for the client.
        @param tokens_necessarios Context tokens the request needs, or None.
        @throws ValueError Unknown refusal.
        """
        if recusa not in RECUSAS:
            raise ValueError(f"unknown refusal: {recusa!r}")
        super().__init__(mensagem)
        self.recusa = recusa
        self.tokens_necessarios = tokens_necessarios

    def evento(self) -> Evento:
        """Build the `erro` event equivalent to this refusal.

        @return Event with `pedido_invalido` true, `recusa` and, when known, `tokens_necessarios`.
        """
        evento = {"tipo": "erro", "mensagem": str(self), "pedido_invalido": True, "recusa": self.recusa}
        if self.tokens_necessarios is not None:
            evento["tokens_necessarios"] = self.tokens_necessarios
        return evento


class ErroMidia(ValueError):
    """A media item is malformed or cannot be decoded. The translators answer 400 with the message."""


class ErroTrocaModelo(RuntimeError):
    """A model switch request was refused or failed to start.

    @llmdoc `status` is the HTTP status of `POST /api/modelo/trocar` and `mensagem` the English text of the answer.
    """

    def __init__(self, status: int, mensagem: str) -> None:
        """Store the HTTP status and the message.

        @param status HTTP status (400, 409, 500, 501, 503).
        @param mensagem English message.
        """
        super().__init__(mensagem)
        self.status = int(status)
        self.mensagem = mensagem


class ErroTrocaModeloEmAndamento(RuntimeError):
    """New generations are blocked because the queue is reserved for a model switch.

    @llmdoc The OpenAI API answers 503; the Anthropic API answers 529 `overloaded_error`, which its clients retry.
    """


class ErroServidorEncerrando(ErroTrocaModeloEmAndamento):
    """New generations are blocked because the server is stopping. Answered with the same status as a model switch."""


@dataclass(frozen=True)
class Midia:
    """Media item already validated by the server: inline data, accepted MIME type and size within the limits.

    @llmdoc `dados` holds the decoded bytes. The server never fetches a URL, so an item always comes from the request
            body. A PDF only gets here when it has no usable text layer; one with text is converted to text before.
    """

    tipo: str
    mime: str
    dados: bytes
    nome: str | None = None


@dataclass(frozen=True)
class Capacidades:
    """What the loaded engine supports. Fixed for the life of the process.

    @llmdoc `contexto_max` is per slot. `tokens_midia_max` limits the media tokens of one request (None = only the
            context limits them). The chat page enables its attachment buttons from `midias`. `rotulos_esforco` maps an
            effort of `esforcos_raciocinio` to the name the pages show, for a model that calls its levels something
            else; the API keeps the values of `esforcos_raciocinio`.
    """

    vagas: int
    contexto_max: int
    midias: frozenset[str] = frozenset()
    parametros: frozenset[str] = frozenset()
    raciocinio_padrao: bool = False
    esforcos_raciocinio: tuple[str, ...] = ("xhigh", "medium", "low")
    max_tokens_padrao: int = MAX_TOKENS_PADRAO
    saida_maxima: int = SAIDA_MAXIMA
    tokens_midia_max: int | None = None
    rotulos_esforco: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the declaration, so a wrong adapter fails at startup.

        @throws ValueError Non positive numbers, unknown media type or parameter, or a label of an effort not declared.
        """
        for nome in ("vagas", "contexto_max", "max_tokens_padrao", "saida_maxima"):
            valor = getattr(self, nome)
            if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
                raise ValueError(f"engine capabilities: {nome} must be an integer >= 1, got {valor!r}")
        if self.tokens_midia_max is not None and self.tokens_midia_max < 1:
            raise ValueError(f"engine capabilities: tokens_midia_max must be >= 1, got {self.tokens_midia_max!r}")
        for nome, aceitos in (("midias", TIPOS_MIDIA), ("parametros", PARAMETROS_OPCIONAIS),
                              ("rotulos_esforco", self.esforcos_raciocinio)):
            estranhos = sorted(set(getattr(self, nome)) - set(aceitos))
            if estranhos:
                raise ValueError(f"engine capabilities: unknown {nome}: {', '.join(estranhos)}")


class OrcamentoMidia:
    """Media tokens of one request, checked item by item while the translator reads the body.

    @llmdoc The engine calls `reservar` as soon as it knows the token count of an item (from the header, before
            decoding pixels), so an oversized request is refused before the expensive work. With `so_contagem` the
            engine may skip building the tensors: only the count is wanted.
    """

    def __init__(self, capacidades: Capacidades, so_contagem: bool = False) -> None:
        """Start an empty budget.

        @param capacidades Capabilities of the engine.
        @param so_contagem True on the token counting route.
        """
        self.capacidades = capacidades
        self.so_contagem = so_contagem
        self.tokens = 0
        self.itens = 0

    def reservar(self, tokens: int) -> None:
        """Add the tokens of one more item.

        @param tokens Tokens of the item, without its start and end markers.
        @throws PedidoInvalido `imagem_excedida` above the per-request limit; `contexto_excedido` when the media alone
                fills the context (two marker tokens per item included).
        """
        self.tokens += tokens
        self.itens += 1
        limite = self.capacidades.tokens_midia_max
        if limite is not None and self.tokens > limite:
            raise PedidoInvalido(RECUSA_IMAGEM_EXCEDIDA,
                                 f"the first {self.itens} media items of this request already take {self.tokens} "
                                 f"tokens, above the engine limit of {limite} media tokens per request; send fewer or "
                                 "smaller items")
        ocupados = self.tokens + 2 * self.itens
        if ocupados >= self.capacidades.contexto_max:
            raise PedidoInvalido(RECUSA_CONTEXTO_EXCEDIDO,
                                 f"the first {self.itens} media items of this request already take {ocupados} tokens "
                                 f"and leave no room in the context of {self.capacidades.contexto_max} tokens; send "
                                 "fewer or smaller items")


def orcamento_saida(tokens_prompt: int, max_tokens: int | None, capacidades: Capacidades) -> int:
    """Resolve the output limit of a request.

    @param tokens_prompt Prompt size in tokens.
    @param max_tokens Limit asked by the client, or None for the engine default.
    @param capacidades Capabilities of the engine.
    @return Output tokens the generation may use.
    @throws PedidoInvalido `contexto_excedido` when prompt and output do not fit the context.
    @llmdoc A limit above `saida_maxima` is reduced to it, never refused: coding clients routinely ask for more. Without
            a limit, the default is reduced to the free context, and only a prompt that leaves no room is refused.
    """
    contexto = capacidades.contexto_max
    if max_tokens is None:
        livre = contexto - tokens_prompt
        if livre < 1:
            raise PedidoInvalido(RECUSA_CONTEXTO_EXCEDIDO,
                                 f"prompt of {tokens_prompt} tokens leaves no room for output in the context of "
                                 f"{contexto} tokens; shorten the prompt", tokens_necessarios=tokens_prompt + 1)
        return min(capacidades.max_tokens_padrao, capacidades.saida_maxima, livre)
    efetivo = min(max_tokens, capacidades.saida_maxima)
    soma = tokens_prompt + efetivo
    if soma > contexto:
        raise PedidoInvalido(RECUSA_CONTEXTO_EXCEDIDO,
                             f"prompt of {tokens_prompt} tokens + max_tokens {efetivo} = {soma} tokens, above the "
                             f"context of {contexto} tokens; shorten the prompt or lower max_tokens",
                             tokens_necessarios=soma)
    return efetivo


def tokens_do_prompt(tokens_prompt: int, reaproveitados: int, fim: Evento) -> tuple[int, int]:
    """Resolve the prompt tokens of a finished generation and how many came from the cache.

    @param tokens_prompt Value of the `inicio` event.
    @param reaproveitados Value of the `inicio` event, which is only an estimate.
    @param fim `fim` event. `motor_real.tokens_reaproveitados`, then `uso`, replace the estimate when present.
    @return (prompt tokens, reused tokens).
    """
    uso, detalhe = fim.get("uso") or {}, fim.get("motor_real") or {}
    for valor in (uso.get("tokens_reaproveitados"), detalhe.get("tokens_reaproveitados")):
        if isinstance(valor, int) and not isinstance(valor, bool):
            reaproveitados = valor
    entrada = uso.get("tokens_entrada")
    if isinstance(entrada, int) and not isinstance(entrada, bool):
        tokens_prompt = entrada
    return tokens_prompt, reaproveitados


def raciocinio_ativo(pedido: Pedido, capacidades: Capacidades) -> bool:
    """Say whether a request starts with thinking on.

    @param pedido Request (or just its `escolha_ferramenta` and `variaveis_template`).
    @param capacidades Capabilities of the engine.
    @return False for a forced tool call or `enable_thinking: false`; True for `enable_thinking: true` or any effort;
            the engine default otherwise.
    @llmdoc Single rule used by both translators to pick the sampling defaults and by the engines to open the prompt.
    """
    escolha = pedido.get("escolha_ferramenta")
    if isinstance(escolha, dict) and escolha.get("tipo") in ("obrigatoria", "especifica"):
        return False
    variaveis = pedido.get("variaveis_template") or {}
    if variaveis.get("enable_thinking") is False:
        return False
    if variaveis.get("enable_thinking") is True or "reasoning_effort" in variaveis:
        return True
    return capacidades.raciocinio_padrao


class Motor(ABC):
    """Inference engine as the server sees it.

    @llmdoc Called from several threads: one per HTTP connection. The server admits at most `capacidades.vagas`
            simultaneous `gerar` calls; the other methods may run at any time.
    """

    capacidades: Capacidades

    @abstractmethod
    def conferir_pedido(self, pedido: Pedido) -> None:
        """Check a request without generating, before the HTTP response is opened.

        @param pedido Request in the contract format.
        @throws PedidoInvalido The request does not fit this engine. ValueError The request is malformed.
        """

    @abstractmethod
    def contar_tokens(self, pedido: Pedido) -> int:
        """Count the prompt tokens of a request, by the same path the generation uses.

        @param pedido Request; only the fields that shape the prompt are read.
        @return Prompt tokens, media and forced tool prefix included.
        @throws PedidoInvalido or ValueError, as in `conferir_pedido`.
        """

    @abstractmethod
    def gerar(self, pedido: Pedido) -> Iterator[Evento]:
        """Generate the events of a request.

        @param pedido Request in the contract format.
        @return Iterator of events; closing it cancels the generation and releases the slot.
        """

    @abstractmethod
    def estado(self) -> Estado:
        """Return a snapshot of the engine state, safe to call from any thread.

        @return State in the contract format, as a dictionary the caller may change.
        """

    def metadados_modelo(self) -> Estado:
        """Return only the model fields of `estado()`: `modelo`, `modelo_nome`, `modelo_ativo` and `contexto_max`.

        @return Dictionary with the model fields.
        @llmdoc Read on every request. Override it when building the whole state is expensive.
        """
        estado = self.estado()
        return {chave: estado.get(chave) for chave in ("modelo", "modelo_nome", "modelo_ativo", "contexto_max")}

    def padroes_amostragem(self, raciocinio: bool) -> dict[str, float | int]:
        """Return the sampling values used for the fields the client omits.

        @param raciocinio True when the request starts with thinking on.
        @return Dictionary with `temperatura` and, when the engine wants them filled, `top_p`, `top_k` and
                `presence_penalty`. A field left out reaches the engine as absent.
        @throws ValueError Invalid configuration of the engine; answered as a server error.
        """
        return {"temperatura": 0.7}

    def preparar_midia(self, midia: Midia, orcamento: OrcamentoMidia) -> object:
        """Turn a media item into the object the engine wants inside the message parts.

        @param midia Validated item, of a type declared in `capacidades.midias`.
        @param orcamento Budget of the request; the engine reserves the tokens of the item in it.
        @return Object stored in the `midia` part.
        @throws ErroMidia Undecodable item. PedidoInvalido Item above the limits.
        """
        raise recusa_midia(midia.tipo)

    def iniciar_motor(self) -> dict[str, Any]:
        """Open the engine session before the first request.

        @return `{"fase": "ready" | "deferred" | "failed" | "not_applicable", "motivo"?, "erro"?}`.
        """
        return {"fase": "ready"}

    def desligar(self) -> None:
        """Release what the engine holds. Called once, when the server stops."""


def recusa_midia(tipo: str) -> PedidoInvalido:
    """Build the refusal of a media type the loaded engine does not read.

    @param tipo One of TIPOS_MIDIA.
    @return Exception ready to raise.
    """
    return PedidoInvalido(RECUSA_VISAO_AUSENTE, f"{NOMES_MIDIA_EN.get(tipo, tipo)} are not supported by the loaded model"
                          if tipo != "video" else "video is not supported by the loaded model")


class ControleServidor(Protocol):
    """Handle the server gives to the switch controller."""

    def estado(self) -> Estado:
        """Return the engine state completed by the queue (`fila`, `em_curso`, `vagas`)."""

    def reservar_troca(self) -> bool:
        """Block new generations for a switch. False when a request is running or waiting, or already reserved."""

    def liberar_troca(self) -> None:
        """Undo `reservar_troca` after a switch that failed or ended without restarting the process."""

    def encerrar(self, codigo_saida: int) -> None:
        """Stop the server after the current response, making `executar` return `codigo_saida`."""


@runtime_checkable
class ControladorTroca(Protocol):
    """Model catalog and model switch of an engine. Each engine has its own.

    @llmdoc Profiles are `{"id", "vagas", "contexto", "rotulo", "producao", "catalogado"}`. The switch state is
            `{"em_andamento", "fase", "modelo", "perfil", "perfil_rotulo", "producao", "rotulo", "erro",
            "atualizado_em"}`. Keys and phases are internal; the server translates them on the way out.
    """

    habilitada: bool
    prazo_s: float

    def vincular(self, controle: ControleServidor) -> None:
        """Receive the server handle, once, before the server accepts connections."""

    def recusar_modelo(self, modelo: str, estado: Estado) -> str | None:
        """Return the English refusal of a `model` this server does not serve, or None to accept it (answered 404)."""

    def perfil_ativo(self, estado: Estado) -> dict[str, Any]:
        """Return the profile the live engine is running."""

    def catalogo(self, estado: Estado) -> list[dict[str, Any]]:
        """Return the models of `GET /api/modelos`, each with its `perfis`."""

    def modelos_openai(self, estado: Estado) -> list[dict[str, Any]]:
        """Return the entries of `GET /v1/models`, the active model first."""

    def estado_troca(self, estado: Estado) -> dict[str, Any]:
        """Return the current switch, reconciled with the live engine."""

    def dica_contexto(self, estado: Estado, tokens: int) -> str:
        """Return the English hint added to a context refusal, or an empty string."""

    def solicitar(self, corpo: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Start a switch. Return `(200, body)` when already active or `(202, body)`; raise ErroTrocaModelo."""


class SemTroca:
    """Switch controller of a server that holds a single model.

    @llmdoc The catalog has only the live model and its live profile, and every switch request answers 501.
    """

    habilitada = False
    prazo_s = 300.0

    def __init__(self, owned_by: str = "local") -> None:
        """Store the owner shown in `GET /v1/models`.

        @param owned_by Value of `owned_by`.
        """
        self._owned_by = owned_by

    def vincular(self, controle: ControleServidor) -> None:
        """Ignore the server handle: nothing is ever switched."""

    def recusar_modelo(self, modelo: str, estado: Estado) -> str | None:
        """Accept any model name: the live model answers it."""
        return None

    def perfil_ativo(self, estado: Estado) -> dict[str, Any]:
        """Describe the live profile from the state."""
        vagas, contexto = estado.get("vagas"), estado.get("contexto_max")
        if not isinstance(vagas, int) or not isinstance(contexto, int):
            return {"id": None, "vagas": None, "contexto": None, "rotulo": None, "producao": None, "catalogado": False}
        return {"id": f"{vagas}x{contexto}", "vagas": vagas, "contexto": contexto,
                "rotulo": rotulo_perfil(vagas, contexto), "producao": None, "catalogado": True}

    def catalogo(self, estado: Estado) -> list[dict[str, Any]]:
        """Return the live model as the only entry."""
        perfil = self.perfil_ativo(estado)
        ativo = estado.get("modelo_ativo") or {}
        return [{"id": ativo.get("id") or estado.get("modelo"), "nome": ativo.get("nome") or estado.get("modelo_nome"),
                 "owned_by": self._owned_by, "ativo": True, "disponivel": True,
                 "contexto_max": estado.get("contexto_max"), "vagas": estado.get("vagas"),
                 "perfis": [dict(perfil, trocavel=False, em_prova=False, padrao=True, ativo=True)],
                 "perfil_ativo": perfil["id"]}]

    def modelos_openai(self, estado: Estado) -> list[dict[str, Any]]:
        """Return the live model as the only entry."""
        return [{"id": estado.get("modelo"), "object": "model", "created": 0, "owned_by": self._owned_by,
                 "ativo": True}]

    def estado_troca(self, estado: Estado) -> dict[str, Any]:
        """Return the idle switch state."""
        return {"em_andamento": False, "fase": "ocioso", "modelo": None, "perfil": None, "perfil_rotulo": None,
                "producao": None, "rotulo": None, "erro": None, "atualizado_em": None}

    def dica_contexto(self, estado: Estado, tokens: int) -> str:
        """Return no hint: there is no other profile to suggest."""
        return ""

    def solicitar(self, corpo: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Refuse the switch.

        @throws ErroTrocaModelo Always, with status 501.
        """
        raise ErroTrocaModelo(501, "Model switching is not available on this server.")


def rotulo_perfil(vagas: int, contexto: int) -> str:
    """Format the display label of a profile.

    @param vagas Slots.
    @param contexto Context tokens per slot.
    @return For example `4 slots × 65,536 tokens`.
    """
    return f"{vagas} {'slot' if vagas == 1 else 'slots'} × {contexto:,} tokens"


class LeitorMetricas(Protocol):
    """Source of system metrics (GPU, CPU, memory, disk). The collector polls every reader once per interval."""

    def iniciar(self) -> None:
        """Open the source. A source that is missing reports it in `fontes`, it does not raise."""

    def amostrar(self) -> dict[str, float]:
        """Return the metrics available now, by internal metric name (`METRICAS_SISTEMA`)."""

    def fontes(self) -> dict[str, dict[str, Any]]:
        """Describe each metric the reader covers: `{name: {"fonte": str, "disponivel": bool, "motivo": str}}`."""

    def parar(self) -> None:
        """Close the source."""


@dataclass(frozen=True)
class Marca:
    """Product identity shown by the server.

    @llmdoc `prefixo_armazenamento` prefixes the browser storage keys, so a product keeps the conversations saved before
            it adopted this package. `chave_extensao` names the metrics extension of the OpenAI usage chunk.
    """

    nome: str
    letra: str
    prefixo_armazenamento: str
    chave_extensao: str
    variaveis_token: tuple[str, ...] = field(default=("HTTP_SERVE_API_TOKEN",))


@dataclass(frozen=True)
class Composicao:
    """Everything an engine hands to `llm_http_server.app.executar`."""

    marca: Marca
    motor: Motor
    troca: ControladorTroca = field(default_factory=SemTroca)
    leitores: tuple[LeitorMetricas, ...] = ()
