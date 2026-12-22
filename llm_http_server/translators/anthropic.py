"""Translator of the Anthropic Messages API.

Responsibilities:
- `POST /v1/messages`: translate the body into a contract request and answer a message, as JSON or as SSE
  (`message_start`, `ping`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`,
  `message_stop`).
- `POST /v1/messages/count_tokens`: count the prompt of the same body, through the same conversion.
- Errors always as `{"type": "error", "error": {"type", "message"}}`.

Messages:
- `system` messages before the conversation join the `system` field. Later ones, such as the context a coding client adds
  in the middle of a session, keep their chronological position, so the prefix before them does not change between turns.
- `tool_use` blocks become `chamadas`; each `tool_result` becomes a `tool` message, in block order, and the user text after
  it a `user` message. The templates have no error field, so `is_error` puts PREFIXO_ERRO_FERRAMENTA before the result.
- `thinking` and `redacted_thinking` of the history are dropped: the templates do not render them. The text of a
  `compaction` block stays in the assistant message.
- `search_result`, in a user message or in a `tool_result`, becomes text. `tool_reference`, in a `tool_result`, becomes a
  text mark with the name of the tool: every tool of `tools` is already in the prompt.

Media, in user messages and in `tool_result`, always inline: `image` in base64 and `document` as base64 PDF, text or
content blocks. A PDF with a text layer becomes text in any engine; images and scanned files need the type in
`Capacidades.midias`. Consecutive texts are joined by a line break, and nothing goes between a text and a media item.

Tools:
- `tools` becomes `ferramentas`; tools run by Anthropic are refused. The list is validated even with `tool_choice`
  `none`, which then drops it. `any` and `tool` force the call; `disable_parallel_tool_use` keeps only the first one.
- A `tool_addition` block of a `system` message adds a tool after those of `tools`. The templates have a single list, at
  the beginning of the prompt, so a new tool changes the prompt from there on, a definition cannot be replaced and
  `tool_removal` is refused.

Thinking: `disabled` turns it off, `enabled` and `adaptive` turn it on, and an absent field keeps the default of the engine.
`budget_tokens` is only validated. Thinking on with a forced call is a 400. In the answer it is a `thinking` block with an
empty signature.

Sampling: an omitted field takes the default of the engine for the thinking mode of the request; a parameter the engine
does not support is validated and ignored. `max_tokens` above the engine limit is reduced by the engine, not refused.

The answer echoes the requested model name. Version, beta and authentication headers are ignored here. A refusal found by
`Motor.conferir_pedido` is a JSON 400 even with `stream: true`; one that comes after the start is an `error` event.

@package llm_http_server.translators.anthropic
@llmdoc Streams go through `core.keepalive.FluxoGeracao`: the `ping` depends on an event of the engine, and
        `message_start` only leaves after the queue.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterator

from ..contract import (ErroMidia, ErroTrocaModeloEmAndamento, Motor, Pedido, PedidoInvalido, raciocinio_ativo,
                        tokens_do_prompt)
from ..core.keepalive import FluxoGeracao
from ..tools import (ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_ferramentas,
                     validar_historico)
from . import ErroPadroesMotor, ParametroInvalido, abrir_geracao, ler_amostragem
from .media import (RECUSA_AUDIO, RECUSA_URL, LeitorMidia, Pedaco, conferir_mime, decodificar_base64, juntar_partes,
                    nome_de_arquivo)

MOTIVOS = {"fim_turno": "end_turn", "max_tokens": "max_tokens", "parada": "stop_sequence", "chamada": "tool_use"}
"""End reason of the engine to `stop_reason`."""

STATUS_ERRO = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}
"""HTTP status of each error type."""

TEMPERATURA_MAX = 1.0

PREFIXO_ID_FERRAMENTA = "toolu_"
"""Prefix of the emitted `tool_use` ids; the engine generates the rest."""

PREFIXO_ERRO_FERRAMENTA = "[tool error]\n"

ESCOLHAS = {"auto": None, "any": {"tipo": "obrigatoria"}}
"""`tool_choice.type` to `escolha_ferramenta`; `tool` and `none` are handled apart."""

BLOCOS_DE_DELTA = {"texto": "text", "raciocinio": "thinking"}
"""Event of the engine to block type, which is also the name of the content field."""

DELTAS_SSE = {"text": "text_delta", "thinking": "thinking_delta"}
"""Block type to the `delta` type of a stream."""


class ErroAnthropic(Exception):
    """Error answered in the format of the Anthropic API."""

    def __init__(self, tipo: str, mensagem: str) -> None:
        """Store the type and the message.

        @param tipo Key of STATUS_ERRO.
        @param mensagem English message.
        @throws ValueError Unknown type.
        """
        super().__init__(mensagem)
        if tipo not in STATUS_ERRO:
            raise ValueError(f"unknown Anthropic error type: {tipo}")
        self.tipo = tipo
        self.mensagem = mensagem


def _invalido(mensagem: str) -> ErroAnthropic:
    """Build the error of an invalid request.

    @param mensagem English message, starting with the path of the field.
    @return `invalid_request_error`.
    """
    return ErroAnthropic("invalid_request_error", mensagem)


def registrar_rotas(rotas: Any) -> None:
    """Register the routes of the Anthropic API.

    @param rotas Router with `registrar(metodo, caminho, funcao)`.
    """
    rotas.registrar("POST", "/v1/messages", tratar_mensagens)
    rotas.registrar("POST", "/v1/messages/count_tokens", tratar_contagem)


def resposta_erro(tipo: str, mensagem: str) -> dict:
    """Build the route response of an error.

    @param tipo Key of STATUS_ERRO.
    @param mensagem English message.
    @return Response in the format of the core.
    """
    return {"status": STATUS_ERRO[tipo], "cabecalhos": {"Content-Type": "application/json"},
            "json": {"type": "error", "error": {"type": tipo, "message": mensagem}}}


def _bloco_sse(evento: str, dados: dict) -> str:
    """Format a complete SSE block.

    @param evento Event name.
    @param dados Data of the event.
    @return `event:` and `data:` lines ended by an empty line.
    """
    return f"event: {evento}\ndata: {json.dumps(dados, ensure_ascii=False)}\n\n"


def _tipo_do_bloco(bloco: Any, onde: str) -> Any:
    """Read the `type` of a block.

    @param bloco Content block.
    @param onde Path of the field, for the message.
    @return Value of `type`.
    @throws ErroAnthropic Not an object.
    """
    if not isinstance(bloco, dict):
        raise _invalido(f"{onde}: block must be an object")
    return bloco.get("type")


def _texto_do_bloco(bloco: dict, onde: str) -> str:
    """Read the text of a `text` block.

    @param bloco `text` block.
    @param onde Path of the field, for the message.
    @return Text.
    @throws ErroAnthropic No text.
    """
    if not isinstance(bloco.get("text"), str):
        raise _invalido(f"{onde}: text block without a text field")
    return bloco["text"]


def _recusa_de_bloco(tipo: Any, onde: str) -> ErroAnthropic:
    """Build the refusal of a block that is not accepted there.

    @param tipo `type` of the block.
    @param onde Path of the field, for the message.
    @return Error ready to raise.
    """
    if tipo in ("audio", "input_audio"):
        return _invalido(f"{onde}: {RECUSA_AUDIO}")
    if tipo in ("image", "document"):
        return _invalido(f"{onde}: '{tipo}' blocks are only accepted in user messages and inside tool_result")
    return _invalido(f"{onde}: unsupported block type: {tipo}")


def _textos(conteudo: Any, onde: str) -> str:
    """Read content that only accepts text.

    @param conteudo String, list of `text` blocks or None.
    @param onde Path of the field, for the message.
    @return Texts joined by a line break; empty for None.
    @throws ErroAnthropic Another block type or an invalid format.
    """
    if conteudo is None:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list):
        raise _invalido(f"{onde}: expected text or a list of blocks")
    partes = []
    for bloco in conteudo:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo != "text":
            raise _recusa_de_bloco(tipo, onde)
        partes.append(_texto_do_bloco(bloco, onde))
    return "\n".join(partes)


def _fonte(bloco: dict, onde: str) -> dict:
    """Read the `source` of an `image` or `document` block.

    @param bloco Block.
    @param onde Path of the block, for the message.
    @return Source object.
    @throws ErroAnthropic Missing, or a URL.
    """
    fonte = bloco.get("source")
    if not isinstance(fonte, dict):
        raise _invalido(f"{onde}.source: required field (object)")
    if fonte.get("type") == "url":
        raise _invalido(f"{onde}.source: {RECUSA_URL}")
    return fonte


def _ler_imagem(bloco: dict, onde: str, leitor: LeitorMidia) -> Pedaco:
    """Read an `image` block.

    @param bloco `image` block.
    @param onde Path of the block, for the message.
    @param leitor Media of the request.
    @return `midia` part.
    @throws ErroAnthropic Source that is not base64. RecusaMidia, ErroMidia or PedidoInvalido From the reader.
    """
    fonte = _fonte(bloco, onde)
    if fonte.get("type") != "base64":
        raise _invalido(f"{onde}.source.type: only 'base64' image sources are supported (got {fonte.get('type')!r})")
    return leitor.em_base64(fonte.get("data"), fonte.get("media_type"), "imagem")


def _ler_documento(bloco: dict, onde: str, leitor: LeitorMidia) -> list[Pedaco]:
    """Read a `document` block.

    @param bloco `document` block, with a `base64` PDF, `text` or `content` source.
    @param onde Path of the block, for the message.
    @param leitor Media of the request.
    @return Texts and `midia` parts, in order. A titled text starts with `[Document: title]`.
    @throws ErroAnthropic Invalid source. RecusaMidia, ErroMidia or PedidoInvalido From the reader.
    """
    fonte = _fonte(bloco, onde)
    titulo = nome_de_arquivo(bloco.get("title"))
    tipo = fonte.get("type")
    if tipo == "base64":
        mime = conferir_mime(fonte.get("media_type"), "pdf")
        return [leitor.pdf(mime, decodificar_base64(fonte.get("data")), titulo, "Document")]
    if tipo == "text":
        if not isinstance(fonte.get("data"), str):
            raise _invalido(f"{onde}.source.data: text document requires a string")
        pedacos: list[Pedaco] = [fonte["data"]]
    elif tipo == "content":
        conteudo = fonte.get("content")
        onde = f"{onde}.source.content"
        if isinstance(conteudo, str):
            pedacos = [conteudo]
        elif isinstance(conteudo, list):
            pedacos = []
            for posicao, subbloco in enumerate(conteudo):
                subtipo = _tipo_do_bloco(subbloco, onde)
                if subtipo == "text":
                    pedacos.append(_texto_do_bloco(subbloco, onde))
                elif subtipo == "image":
                    pedacos.append(_ler_imagem(subbloco, f"{onde}.{posicao}", leitor))
                else:
                    raise _recusa_de_bloco(subtipo, onde)
        else:
            raise _invalido(f"{onde}: content document requires a string or a list of blocks")
    else:
        raise _invalido(f"{onde}.source.type: expected 'base64', 'text' or 'content'")
    return [f"[Document: {titulo}]", *pedacos] if titulo else pedacos


def _ler_midia(bloco: dict, onde: str, leitor: LeitorMidia) -> list[Pedaco]:
    """Read an `image` or `document` block, turning its refusals into errors of the API.

    @param bloco Block.
    @param onde Path of the block, for the message.
    @param leitor Media of the request.
    @return Texts and `midia` parts, in order.
    @throws ErroAnthropic `invalid_request_error` for a refusal, `api_error` when the engine fails to prepare the item.
    """
    try:
        return [_ler_imagem(bloco, onde, leitor)] if bloco["type"] == "image" else _ler_documento(bloco, onde, leitor)
    except ErroAnthropic:
        raise
    except ErroMidia as erro:
        raise _invalido(f"{onde}: {erro}") from erro
    except PedidoInvalido as recusa:
        raise _invalido(f"engine: {onde}: {recusa}") from recusa
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: failure while preparing media: {type(erro).__name__}: "
                                         f"{erro}") from erro


def _ler_resultado_busca(bloco: dict, onde: str) -> str:
    """Turn a `search_result` block into text. Only the inline data is read; nothing is fetched.

    @param bloco `search_result` block.
    @param onde Path of the field, for the message.
    @return Text, after a `[Search Result: title (source)]` line when either is given.
    @throws ErroAnthropic Wrong type of `title`, `source` or `content`.
    """
    for campo in ("title", "source"):
        if bloco.get(campo) is not None and not isinstance(bloco[campo], str):
            raise _invalido(f"{onde}.{campo}: must be a string")
    titulo, fonte = (bloco.get("title") or "").strip(), (bloco.get("source") or "").strip()
    texto = _textos(bloco.get("content"), f"{onde}.content")
    cabecalho = " ".join(parte for parte in (titulo, f"({fonte})" if fonte else "") if parte)
    if not cabecalho:
        return texto
    return f"[Search Result: {cabecalho}]\n{texto}" if texto else f"[Search Result: {cabecalho}]"


def _ler_referencia_ferramenta(bloco: dict, onde: str) -> str:
    """Turn a `tool_reference` block of a `tool_result` into a text mark.

    @param bloco Block with `tool_name` (or `name`).
    @param onde Path of the field, for the message.
    @return `[tool_reference: name]`.
    @throws ErroAnthropic No name.
    """
    nome = bloco.get("tool_name") if bloco.get("tool_name") is not None else bloco.get("name")
    if not isinstance(nome, str) or not nome.strip():
        raise _invalido(f"{onde}: tool_reference block requires a non-empty tool_name")
    return f"[tool_reference: {nome.strip()}]"


def _ler_bloco_usuario(bloco: dict, tipo: Any, onde: str, posicao: int, leitor: LeitorMidia) -> list[Pedaco]:
    """Read a block accepted both in a user message and in a `tool_result`.

    @param bloco Block.
    @param tipo `type` of the block.
    @param onde Path of the list, for the message.
    @param posicao Position in the list.
    @param leitor Media of the request.
    @return Texts and `midia` parts, in order.
    @throws ErroAnthropic Block not accepted, or invalid.
    """
    if tipo == "text":
        return [_texto_do_bloco(bloco, onde)]
    if tipo in ("image", "document"):
        return _ler_midia(bloco, f"{onde}.{posicao}", leitor)
    if tipo == "search_result":
        return [_ler_resultado_busca(bloco, onde)]
    raise _recusa_de_bloco(tipo, onde)


def _ler_tool_result(bloco: dict, onde: str, leitor: LeitorMidia) -> str | list[dict]:
    """Read the content of a `tool_result` block.

    @param bloco `tool_result` block.
    @param onde Path of the field, for the message.
    @param leitor Media of the request.
    @return Content of the `tool` message, starting with PREFIXO_ERRO_FERRAMENTA when `is_error`.
    @throws ErroAnthropic Invalid format or block.
    """
    if not isinstance(bloco.get("is_error"), (bool, type(None))):
        raise _invalido(f"{onde}: is_error must be a boolean")
    conteudo = bloco.get("content")
    pedacos: list[Pedaco] = []
    if isinstance(conteudo, str):
        pedacos.append(conteudo)
    elif isinstance(conteudo, list):
        for posicao, subbloco in enumerate(conteudo):
            tipo = _tipo_do_bloco(subbloco, onde)
            if tipo == "tool_reference":
                pedacos.append(_ler_referencia_ferramenta(subbloco, onde))
            else:
                pedacos.extend(_ler_bloco_usuario(subbloco, tipo, onde, posicao, leitor))
    elif conteudo is not None:
        raise _invalido(f"{onde}: expected text or a list of blocks")
    if bloco.get("is_error"):
        if pedacos and isinstance(pedacos[0], str):
            pedacos[0] = PREFIXO_ERRO_FERRAMENTA + pedacos[0]
        else:
            pedacos.insert(0, PREFIXO_ERRO_FERRAMENTA)
    return juntar_partes(pedacos, "\n")


def _mensagens_usuario(blocos: list, onde: str, leitor: LeitorMidia) -> list[dict]:
    """Translate the blocks of a user message.

    @param blocos List of blocks.
    @param onde Path of the field, for the message.
    @param leitor Media of the request.
    @return One `tool` message per `tool_result` and one `user` message per run of other blocks, in order. No block at all
            gives an empty `user` message.
    @throws ErroAnthropic Invalid block.
    """
    saida: list[dict] = []
    pedacos: list[Pedaco] = []
    for posicao, bloco in enumerate(blocos):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo != "tool_result":
            pedacos.extend(_ler_bloco_usuario(bloco, tipo, onde, posicao, leitor))
            continue
        if pedacos:
            saida.append({"papel": "user", "conteudo": juntar_partes(pedacos, "\n")})
            pedacos = []
        saida.append({"papel": "tool", "conteudo": _ler_tool_result(bloco, f"{onde}.tool_result", leitor),
                      "id_chamada": bloco.get("tool_use_id")})
    if pedacos or not saida:
        saida.append({"papel": "user", "conteudo": juntar_partes(pedacos, "\n")})
    return saida


def _mensagem_assistente(blocos: list, onde: str) -> dict:
    """Translate the blocks of an assistant message.

    @param blocos List of blocks.
    @param onde Path of the field, for the message.
    @return `assistant` message, with `chamadas` when there are `tool_use` blocks. The templates put the calls after the
            text.
    @throws ErroAnthropic Invalid block.
    """
    textos, chamadas = [], []
    for bloco in blocos:
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco(bloco, onde))
        elif tipo == "tool_use":
            if not isinstance(bloco.get("input"), dict):
                raise _invalido(f"{onde}: tool_use block needs an object input")
            chamadas.append({"id": bloco.get("id"), "nome": bloco.get("name"), "argumentos": bloco["input"]})
        elif tipo == "compaction":
            resumo = bloco.get("content")
            if resumo is not None and not isinstance(resumo, str):
                raise _invalido(f"{onde}: compaction block content must be a string or null")
            if resumo:
                textos.append(resumo)
        elif tipo not in ("thinking", "redacted_thinking"):
            raise _recusa_de_bloco(tipo, onde)
    mensagem = {"papel": "assistant", "conteudo": "\n".join(textos)}
    if chamadas:
        mensagem["chamadas"] = chamadas
    return mensagem


def _mensagem_sistema(conteudo: Any, onde: str) -> tuple[str, list[tuple[str, dict]]]:
    """Split a `system` message into its text and its tool additions.

    @param conteudo String or list of blocks.
    @param onde Path of the field, for the message.
    @return Texts joined by a line break, and each `tool_addition` as (path of the block, `tool` object).
    @throws ErroAnthropic Any other block. `tool_removal` is refused because the engine cannot take a tool out of a prompt
            from some point of the conversation on.
    """
    if isinstance(conteudo, str):
        return conteudo, []
    if not isinstance(conteudo, list):
        raise _invalido(f"{onde}: expected text or a list of blocks")
    textos, adicoes = [], []
    for posicao, bloco in enumerate(conteudo):
        tipo = _tipo_do_bloco(bloco, onde)
        if tipo == "text":
            textos.append(_texto_do_bloco(bloco, onde))
        elif tipo == "tool_addition":
            if not isinstance(bloco.get("tool"), dict):
                raise _invalido(f"{onde}.{posicao}.tool: required field (object)")
            adicoes.append((f"{onde}.{posicao}", bloco["tool"]))
        elif tipo == "tool_removal":
            raise _invalido(f"{onde}.{posicao}: tool_removal is not supported; the local engine cannot remove a tool "
                            "mid-conversation")
        else:
            raise _recusa_de_bloco(tipo, onde)
    return "\n".join(textos), adicoes


def converter_mensagens(mensagens: Any, leitor: LeitorMidia) -> tuple[list[dict], list[str], list[tuple[str, dict]]]:
    """Translate `messages`.

    @param mensagens Value of `messages`.
    @param leitor Media of the request.
    @return Contract messages (late `system` ones in place, dropped when blank), texts of the initial `system` messages,
            and the tool additions of all `system` messages, in order.
    @throws ErroAnthropic Empty list, unknown role, invalid block, or a `tool_result` without a pending `tool_use`.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise _invalido("messages: must be a non-empty list")
    convertidas: list[dict] = []
    textos_sistema: list[str] = []
    adicoes: list[tuple[str, dict]] = []
    for indice, mensagem in enumerate(mensagens):
        if not isinstance(mensagem, dict):
            raise _invalido(f"messages.{indice}: must be an object")
        papel, conteudo = mensagem.get("role"), mensagem.get("content")
        onde = f"messages.{indice}.content"
        if papel == "system":
            texto, novas = _mensagem_sistema(conteudo, onde)
            adicoes.extend(novas)
            if not convertidas:
                textos_sistema.append(texto)
            elif texto.strip():
                convertidas.append({"papel": "system", "conteudo": texto})
        elif papel not in ("user", "assistant"):
            raise _invalido(f"messages.{indice}.role: use 'user', 'assistant' or 'system'")
        elif isinstance(conteudo, str):
            convertidas.append({"papel": papel, "conteudo": conteudo})
        elif not isinstance(conteudo, list):
            raise _invalido(f"{onde}: expected text or a list of blocks")
        elif papel == "assistant":
            convertidas.append(_mensagem_assistente(conteudo, onde))
        else:
            convertidas.extend(_mensagens_usuario(conteudo, onde, leitor))
    if not convertidas:
        raise _invalido("messages: needs at least one 'user' or 'assistant' message")
    try:
        validar_historico(convertidas)
    except ValueError as erro:
        raise _invalido(f"messages: {erro}") from erro
    return convertidas, textos_sistema, adicoes


def sistema_do_pedido(corpo: dict, textos_sistema: list[str]) -> str:
    """Build the system prompt.

    @param corpo Request body.
    @param textos_sistema Texts of the initial `system` messages.
    @return The `system` field and those texts, separated by an empty line; blank ones are dropped.
    @throws ErroAnthropic Invalid `system`.
    """
    partes = [_textos(corpo.get("system"), "system"), *textos_sistema]
    return "\n\n".join(parte for parte in partes if parte.strip())


def _ferramenta_do_corpo(ferramenta: Any, onde: str) -> dict:
    """Translate a tool definition.

    @param ferramenta Item of `tools`, or `definition` of a `tool_addition`.
    @param onde Path of the field, for the message.
    @return Tool in the form of `ferramenta_template`. Fields that do not change the prompt (`cache_control`,
            `defer_loading`, `eager_input_streaming`) stay out.
    @throws ErroAnthropic Not an object, a tool run by Anthropic, or no `input_schema`.
    """
    tipo = _tipo_do_bloco(ferramenta, onde)
    if tipo not in (None, "custom"):
        raise _invalido(f"{onde}: '{tipo}' tools (run by Anthropic) are not supported")
    if not isinstance(ferramenta.get("input_schema"), dict):
        raise _invalido(f"{onde}.input_schema: required field (object)")
    return ferramenta_template(ferramenta.get("name"), ferramenta.get("description"), ferramenta["input_schema"])


def _json_canonico(valor: Any) -> str:
    """Serialize a JSON value in a single form, to compare definitions.

    @param valor JSON value.
    @return JSON with sorted keys. Unlike `==`, it tells `true` from `1`, as the prompt does.
    """
    return json.dumps(valor, sort_keys=True, ensure_ascii=False)


def _juntar_adicoes(lista: list[dict], adicoes: list[tuple[str, dict]]) -> None:
    """Add the tools of the `tool_addition` blocks to the list, in order.

    @param lista Tools of `tools`, changed in place.
    @param adicoes Pairs of `converter_mensagens`.
    @throws ErroAnthropic `tool_reference` to a tool outside `tools`, unknown type, invalid definition, or a different
            definition for a name already in the list.
    @llmdoc `tool_reference` only confirms that the name is in `tools`: deferred tools are in the prompt from the start.
            Sending the same definition again changes nothing.
    """
    por_nome = {ferramenta["function"]["name"]: ferramenta for ferramenta in lista
                if isinstance(ferramenta["function"].get("name"), str)}
    declaradas = set(por_nome)
    for onde, ferramenta in adicoes:
        tipo = ferramenta.get("type")
        if tipo == "tool_reference":
            nome = ferramenta.get("name")
            if not isinstance(nome, str) or nome not in declaradas:
                raise _invalido(f"{onde}.tool.name: tool_reference must name a tool declared in tools: {nome!r}")
            continue
        if tipo != "tool_definition":
            raise _invalido(f"{onde}.tool.type: use 'tool_reference' or 'tool_definition' (got {tipo!r})")
        nova = _ferramenta_do_corpo(ferramenta.get("definition"), f"{onde}.tool.definition")
        try:
            validar_ferramentas([nova])
        except ValueError as erro:
            raise _invalido(f"{onde}.tool.definition: {erro}") from erro
        nome = nova["function"]["name"]
        if nome not in por_nome:
            lista.append(nova)
            por_nome[nome] = nova
        elif _json_canonico(por_nome[nome]) != _json_canonico(nova):
            raise _invalido(f"{onde}.tool.definition: tool {nome!r} already exists with a different definition; "
                            "the local engine cannot replace a definition mid-conversation")


def converter_ferramentas(corpo: dict, adicoes: list[tuple[str, dict]]) -> dict[str, Any]:
    """Translate `tools`, the tool additions and `tool_choice`.

    @param corpo Request body.
    @param adicoes Tool additions of `converter_mensagens`.
    @return `ferramentas`, `escolha_ferramenta` and `chamada_unica`, each only when it applies. Empty without tools or
            with `tool_choice` `none`. A null `tool_choice` counts as `auto`.
    @throws ErroAnthropic Malformed tools, addition or choice, or a forced choice of a tool that is not in the list.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise _invalido("tools: must be a list")
    lista = [_ferramenta_do_corpo(ferramenta, f"tools.{indice}") for indice, ferramenta in enumerate(ferramentas or [])]
    _juntar_adicoes(lista, adicoes)
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None:
        escolha_bruta = {"type": "auto"}
    if not isinstance(escolha_bruta, dict) or escolha_bruta.get("type") not in ("auto", "any", "tool", "none"):
        raise _invalido("tool_choice: type must be auto, any, tool or none")
    sem_paralelas = escolha_bruta.get("disable_parallel_tool_use", False)
    if not isinstance(sem_paralelas, bool):
        raise _invalido("tool_choice.disable_parallel_tool_use: must be a boolean")
    campos: dict[str, Any] = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise _invalido(f"tools: {erro}") from erro
    if escolha_bruta["type"] == "none":
        return {}
    if escolha_bruta["type"] == "tool":
        escolha = {"tipo": "especifica", "nome": escolha_bruta.get("name")}
    else:
        escolha = ESCOLHAS[escolha_bruta["type"]]
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
    if lista and sem_paralelas:
        campos["chamada_unica"] = True
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise _invalido(f"tool_choice: {erro}") from erro
    return campos


def converter_raciocinio(thinking: Any, forcada: bool) -> dict[str, Any]:
    """Translate the `thinking` field.

    @param thinking Value of the field, or None.
    @param forcada True when `tool_choice` forces a call.
    @return `{"variaveis_template": {"enable_thinking": bool}}`, or empty to keep the default of the engine.
    @throws ErroAnthropic Malformed field, `enabled` without a `budget_tokens` of at least 1024, or thinking on with a
            forced call, which the official API refuses too.
    """
    if thinking is None:
        return {}
    if not isinstance(thinking, dict):
        raise _invalido("thinking: must be an object with a type field")
    tipo = thinking.get("type")
    if tipo == "disabled":
        return {"variaveis_template": {"enable_thinking": False}}
    if tipo not in ("enabled", "adaptive"):
        raise _invalido("thinking.type: use 'enabled', 'disabled' or 'adaptive'")
    if tipo == "enabled":
        orcamento = thinking.get("budget_tokens")
        if isinstance(orcamento, bool) or not isinstance(orcamento, int) or orcamento < 1024:
            raise _invalido("thinking.budget_tokens: must be an integer greater than or equal to 1024")
    if forcada:
        raise _invalido("thinking: tool_choice any or tool forces the tool call and turns thinking off; "
                        "use thinking disabled or tool_choice auto")
    return {"variaveis_template": {"enable_thinking": True}}


def _conferir_corpo(contexto: dict) -> dict:
    """Read the body and check the requested model, on both routes.

    @param contexto Route context.
    @return Body.
    @throws ErroAnthropic `invalid_request_error` when the body is not an object or has no `model`; `not_found_error` (404)
            when the switch controller refuses the model.
    """
    corpo = contexto.get("corpo")
    if not isinstance(corpo, dict):
        raise _invalido("request body must be a JSON object")
    modelo = corpo.get("model")
    if not isinstance(modelo, str) or not modelo:
        raise _invalido("model: required field")
    recusa = contexto["troca"].recusar_modelo(modelo, contexto["motor"].metadados_modelo())
    if recusa is not None:
        raise ErroAnthropic("not_found_error", recusa)
    return corpo


def converter_prompt(corpo: dict, leitor: LeitorMidia) -> Pedido:
    """Translate the fields that shape the prompt, the same way to generate and to count.

    @param corpo Checked body.
    @param leitor Media of the request.
    @return Request with the model asked by the client, `sistema`, `mensagens`, tools and `variaveis_template`.
    @throws ErroAnthropic Invalid field.
    @llmdoc Messages come before tools, because their `tool_addition` blocks enter the tool list.
    """
    mensagens, textos_sistema, adicoes = converter_mensagens(corpo.get("messages"), leitor)
    ferramentas = converter_ferramentas(corpo, adicoes)
    return {"modelo": corpo["model"], "sistema": sistema_do_pedido(corpo, textos_sistema), "mensagens": mensagens,
            **ferramentas, **converter_raciocinio(corpo.get("thinking"), "escolha_ferramenta" in ferramentas)}


def converter_corpo(corpo: dict, motor: Motor) -> Pedido:
    """Translate the body of `POST /v1/messages`.

    @param corpo Checked body. `metadata` and unknown fields are ignored.
    @param motor Engine of the route.
    @return Complete request.
    @throws ErroAnthropic Invalid field, or `api_error` when the engine cannot give its sampling defaults.
    """
    max_tokens = corpo.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise _invalido("max_tokens: must be an integer greater than zero")
    pedido = converter_prompt(corpo, LeitorMidia(motor))
    try:
        pedido.update(ler_amostragem(corpo, motor, raciocinio_ativo(pedido, motor.capacidades), TEMPERATURA_MAX))
    except ParametroInvalido as erro:
        raise _invalido(f"{erro.parametro}: {erro.regra}") from erro
    except ErroPadroesMotor as erro:
        raise ErroAnthropic("api_error", f"engine: invalid sampling configuration: {erro}") from erro
    parar = [] if corpo.get("stop_sequences") is None else corpo["stop_sequences"]
    if not isinstance(parar, list) or not all(isinstance(item, str) for item in parar):
        raise _invalido("stop_sequences: must be a list of strings")
    pedido.update(id="msg_" + uuid.uuid4().hex[:24], max_tokens=max_tokens, parar=parar)
    return pedido


def _classe_erro(evento: dict) -> str:
    """Choose the error type of an `erro` event.

    @param evento `erro` event.
    @return `invalid_request_error` for a refused request, `overloaded_error` during a model switch (the type clients of
            the API retry), `api_error` otherwise.
    """
    if evento.get("pedido_invalido") is True:
        return "invalid_request_error"
    return "overloaded_error" if evento.get("troca_modelo") is True else "api_error"


def _erro_do_evento(evento: dict) -> ErroAnthropic:
    """Translate an `erro` event.

    @param evento `erro` event.
    @return Error ready to raise.
    """
    return ErroAnthropic(_classe_erro(evento), f"engine: {evento.get('mensagem', 'error without a message')}")


def _erro_da_excecao(erro: Exception) -> ErroAnthropic:
    """Translate an exception of `conferir_pedido` or `contar_tokens`.

    @param erro Exception.
    @return `invalid_request_error` for a refusal or a malformed request, `overloaded_error` during a model switch,
            `api_error` for any other failure.
    """
    if isinstance(erro, ErroTrocaModeloEmAndamento):
        return ErroAnthropic("overloaded_error", f"engine: {erro}")
    if isinstance(erro, ValueError):
        return _invalido(f"engine: {erro}")
    return ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}")


def _primeiro_evento(eventos: Iterator[dict]) -> dict:
    """Read the `inicio` event, needed before `message_start`, which already carries `input_tokens`.

    @param eventos Events of the engine.
    @return `inicio` event.
    @throws ErroAnthropic Error, unexpected event or end before it.
    """
    for evento in eventos:
        tipo = evento.get("tipo")
        if tipo == "inicio":
            return evento
        if tipo == "erro":
            raise _erro_do_evento(evento)
        if tipo != "fase":
            raise ErroAnthropic("api_error", f"engine: unexpected event before the start: {tipo}")
    raise ErroAnthropic("api_error", "engine: ended without a start event")


def _mensagem_base(pedido: Pedido, conteudo: list, uso: dict) -> dict:
    """Build the `message` object of the stream and of the JSON answer.

    @param pedido Request, with the id and the model name asked by the client.
    @param conteudo Content blocks.
    @param uso `usage` object.
    @return Message with a null `stop_reason`.
    """
    return {"id": pedido["id"], "type": "message", "role": "assistant", "model": pedido["modelo"], "content": conteudo,
            "stop_reason": None, "stop_sequence": None, "usage": uso}


def _uso(inicio: dict, fim: dict | None = None) -> dict:
    """Build the `usage` object.

    @param inicio `inicio` event, whose cache reuse is an estimate.
    @param fim `fim` event, with the output tokens and the real cache reuse; None at the start of a stream.
    @return Usage in which, as in the API, `input_tokens` leaves out the tokens read from the cache.
    """
    fim = fim or {}
    prompt, reaproveitados = tokens_do_prompt(int(inicio.get("tokens_prompt", 0)),
                                              int(inicio.get("tokens_reaproveitados", 0)), fim)
    return {"input_tokens": prompt - reaproveitados, "output_tokens": int(fim.get("tokens_saida", 0)),
            "cache_read_input_tokens": reaproveitados}


def _parada(evento_fim: dict, parar: list[str]) -> dict:
    """Build `stop_reason` and `stop_sequence`.

    @param evento_fim `fim` event.
    @param parar Stop sequences of the request.
    @return Both fields. The sequence is the one the engine reports or, without it, the only one of the request.
    @throws ErroAnthropic Unknown reason.
    """
    motivo = evento_fim.get("motivo")
    if motivo not in MOTIVOS:
        raise ErroAnthropic("api_error", f"engine: unknown finish reason: {motivo}")
    sequencia = None
    if motivo == "parada":
        sequencia = evento_fim.get("sequencia_parada")
        if not isinstance(sequencia, str):
            sequencia = parar[0] if len(parar) == 1 else None
    return {"stop_reason": MOTIVOS[motivo], "stop_sequence": sequencia}


def _bloco_tool_use(evento: dict, entrada: dict) -> dict:
    """Build the `tool_use` block of a `chamada` event.

    @param evento `chamada` event.
    @param entrada Value of `input` (empty in the `content_block_start` of a stream).
    @return Block.
    """
    return {"type": "tool_use", "id": PREFIXO_ID_FERRAMENTA + evento["id"], "name": evento["nome"], "input": entrada}


def _bloco_vazio(tipo: str) -> dict:
    """Build an empty `text` or `thinking` block.

    @param tipo Value of BLOCOS_DE_DELTA.
    @return Block; the engine does not sign its thinking, so `signature` is empty.
    """
    if tipo == "thinking":
        return {"type": "thinking", "thinking": "", "signature": ""}
    return {"type": "text", "text": ""}


def tratar_mensagens(contexto: dict) -> dict:
    """Answer `POST /v1/messages`.

    @param contexto Route context.
    @return JSON or SSE response.
    @llmdoc The request is checked in the engine before choosing between JSON and SSE.
    """
    motor = contexto["motor"]
    try:
        corpo = _conferir_corpo(contexto)
        if not isinstance(corpo.get("stream"), (bool, type(None))):
            raise _invalido("stream: must be a boolean")
        pedido = converter_corpo(corpo, motor)
        try:
            motor.conferir_pedido(pedido)
            fluxo = bool(corpo.get("stream"))
            eventos = abrir_geracao(motor, pedido, None if fluxo else contexto.get("cliente_desconectou"))
        except Exception as erro:
            raise _erro_da_excecao(erro) from erro
        if fluxo:
            return {"status": 200, "cabecalhos": {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                    "sse": FluxoGeracao(gerar_fluxo(eventos, pedido), eventos)}
        return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": gerar_resposta(eventos, pedido)}
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)


def gerar_resposta(eventos: Iterator[dict], pedido: Pedido) -> dict:
    """Consume a generation and build the whole message.

    @param eventos Generation opened with `abrir_geracao`; closed at the end.
    @param pedido Checked request.
    @return Message with the `thinking`, `text` and `tool_use` blocks in order; without any content, an empty `text` block.
    @throws ErroAnthropic Failure of the engine, or call arguments with a non-finite number.
    """
    try:
        inicio = _primeiro_evento(eventos)
        conteudo: list[dict] = []
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if not conteudo or conteudo[-1]["type"] != tipo_bloco:
                    conteudo.append(_bloco_vazio(tipo_bloco))
                conteudo[-1][tipo_bloco] += delta
            elif tipo == "chamada":
                # The core serializes `input` with the rest of the body, so non-finite numbers are refused here.
                serializar_argumentos(evento["argumentos"])
                conteudo.append(_bloco_tool_use(evento, evento["argumentos"]))
            elif tipo == "fim":
                mensagem = _mensagem_base(pedido, conteudo or [_bloco_vazio("text")],
                                          _uso(inicio, evento))
                return {**mensagem, **_parada(evento, pedido["parar"])}
            elif tipo == "erro":
                raise _erro_do_evento(evento)
    except ErroAnthropic:
        raise
    except Exception as erro:
        raise ErroAnthropic("api_error", f"engine: {type(erro).__name__}: {erro}") from erro
    finally:
        eventos.close()
    raise ErroAnthropic("api_error", "engine: ended without an end event")


def gerar_fluxo(eventos: Iterator[dict], pedido: Pedido) -> Iterator[str]:
    """Produce the SSE blocks of a message.

    @param eventos Generation opened with `abrir_geracao`.
    @param pedido Checked request.
    @return `message_start`, `ping`, content blocks with increasing indexes, `message_delta` and `message_stop`; a failure
            becomes an `error` event and ends the stream.
    @llmdoc A block opens at its first delta and closes when another type or a call arrives, so there is no empty text
            block before a `tool_use`. Each `fase` event becomes an extra `ping`. `message_delta` repeats the input
            tokens, since the cache reuse of `message_start` is an estimate.
    """
    def bloco(nome: str, **dados: Any) -> str:
        """Format an event whose `type` repeats its name.

        @param nome Event name.
        @param dados Other fields.
        @return SSE block.
        """
        return _bloco_sse(nome, {"type": nome, **dados})

    try:
        inicio = _primeiro_evento(eventos)
        yield bloco("message_start", message=_mensagem_base(pedido, [], _uso(inicio)))
        yield bloco("ping")
        indice, aberto = -1, None
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "fase":
                yield bloco("ping")
            elif tipo in BLOCOS_DE_DELTA:
                delta = evento.get("delta", "")
                if not delta:
                    continue
                tipo_bloco = BLOCOS_DE_DELTA[tipo]
                if aberto != tipo_bloco:
                    if aberto is not None:
                        yield bloco("content_block_stop", index=indice)
                    indice, aberto = indice + 1, tipo_bloco
                    yield bloco("content_block_start", index=indice, content_block=_bloco_vazio(tipo_bloco))
                yield bloco("content_block_delta", index=indice,
                            delta={"type": DELTAS_SSE[tipo_bloco], tipo_bloco: delta})
            elif tipo == "chamada":
                argumentos = serializar_argumentos(evento["argumentos"])
                if aberto is not None:
                    yield bloco("content_block_stop", index=indice)
                    aberto = None
                indice += 1
                yield bloco("content_block_start", index=indice, content_block=_bloco_tool_use(evento, {}))
                yield bloco("content_block_delta", index=indice,
                            delta={"type": "input_json_delta", "partial_json": argumentos})
                yield bloco("content_block_stop", index=indice)
            elif tipo == "fim":
                eventos.close()  # the slot is free before the end of the answer is written
                parada = _parada(evento, pedido["parar"])
                if indice < 0:
                    indice, aberto = 0, "text"
                    yield bloco("content_block_start", index=0, content_block=_bloco_vazio("text"))
                if aberto is not None:
                    yield bloco("content_block_stop", index=indice)
                yield bloco("message_delta", delta=parada, usage=_uso(inicio, evento))
                yield bloco("message_stop")
                return
            elif tipo == "erro":
                raise _erro_do_evento(evento)
        raise ErroAnthropic("api_error", "engine: ended without an end event")
    except ErroAnthropic as erro:
        yield bloco("error", error={"type": erro.tipo, "message": erro.mensagem})
    except Exception as erro:
        yield bloco("error", error={"type": "api_error", "message": f"engine: {type(erro).__name__}: {erro}"})


def tratar_contagem(contexto: dict) -> dict:
    """Answer `POST /v1/messages/count_tokens`.

    @param contexto Route context.
    @return `{"input_tokens": n}`, or an error.
    @llmdoc The body goes through the same `converter_prompt` as the generation, so both agree on the prompt.
    """
    motor = contexto["motor"]
    try:
        pedido = converter_prompt(_conferir_corpo(contexto), LeitorMidia(motor, so_contagem=True))
        try:
            total = int(motor.contar_tokens(pedido))
        except Exception as erro:
            raise _erro_da_excecao(erro) from erro
    except ErroAnthropic as erro:
        return resposta_erro(erro.tipo, erro.mensagem)
    return {"status": 200, "cabecalhos": {"Content-Type": "application/json"}, "json": {"input_tokens": total}}
