"""Translator of the OpenAI API.

Responsibilities:
- `POST /v1/chat/completions`: validate the body, translate `messages` and the parameters into a contract request, and
  answer a `chat.completion` or a stream of `chat.completion.chunk` ended by `data: [DONE]`.
- `POST /v1/completions`: legacy completions, with a text `prompt` only.
- `GET /v1/models`: the models of the switch controller, the active one first.
- `GET /health`: short state of the engine.
- Errors always as `{"error": {"message", "type", "param", "code"}}`.

Messages: `system` and `developer` before the conversation form the system prompt. Later ones keep their chronological
position, so the prefix before them does not change between turns. Consecutive `user` messages are merged, and so are
consecutive `assistant` ones; `tool` and late `system` messages never are.

Media, in `user` and `tool` messages, always inline: `image_url` and `input_image` (images), `video_url` and `video`
(video), `file` and `input_file` (PDF). A PDF with a text layer becomes text in any engine; the rest needs the type in
`Capacidades.midias`.

Tools:
- `tools` becomes `ferramentas` (`strict` is accepted and ignored) and is validated even with `tool_choice: "none"`, which
  then drops it. `required` and a named function force the call, which turns thinking off: combining them with
  `enable_thinking: true` or with an effort is a 400.
- `parallel_tool_calls: false` becomes `chamada_unica`: only the first call leaves and the finish reason is still
  `tool_calls`.
- In a stream each call takes two chunks of `delta.tool_calls`: the first with `index`, `id`, `type` and the name, the
  second with the arguments.

Thinking leaves in `reasoning_content`, never in `content` (in legacy completions, in `choices[0].reasoning_content`).

Sampling: an omitted field takes the default of the engine for the thinking mode of the request. A parameter the engine
does not support is validated and ignored. `max_tokens` above the engine limit is reduced by the engine, not refused.

Refusals: the request goes through `Motor.conferir_pedido` before the response is opened, so a refusal is a JSON 400 even
with `stream: true`. One that only comes after the start is an error block in the stream, without `[DONE]`. During a model
switch the answer is 503 `model_switch_in_progress`.

`user` and unknown fields are accepted and ignored. The `model` of the answer is the active one, whatever name was asked.
The metrics of the engine leave in the last chunk of a chat stream with `stream_options.include_usage`, under the extension
key of the brand; `timings` leaves in every answer that carries `usage`.

@package llm_http_server.translators.openai
@llmdoc Streams go through `core.keepalive.FluxoGeracao`: waiting in the queue or a long prefill does not leave
        the connection silent.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator

from ..contract import (RECUSA_CONTEUDO_INVALIDO, RECUSA_CONTEXTO_EXCEDIDO, RECUSA_IMAGEM_EXCEDIDA, RECUSA_MOTOR,
                        RECUSA_VISAO_AUSENTE, ErroMidia, ErroServidorEncerrando, ErroTrocaModeloEmAndamento, Motor,
                        Pedido, PedidoInvalido, raciocinio_ativo, tokens_do_prompt)
from ..core.keepalive import FluxoGeracao
from ..core.public_api import CAMINHOS_MODELOS_OPENAI, chaves_em_ingles, valor_publico_en, valores_em_ingles
from ..tools import ferramenta_template, preparar_ferramentas, serializar_argumentos, validar_historico
from . import ErroPadroesMotor, ParametroInvalido, abrir_geracao, ler_amostragem
from .media import (RECUSA_AUDIO, RECUSA_URL, LeitorMidia, Pedaco, RecusaMidia, conferir_mime, decodificar_base64,
                    e_data_uri, e_url_bloqueada, juntar_partes, ler_data_uri, nome_de_arquivo, unir_conteudos)

MAX_PARADAS = 4
"""Most sequences accepted in `stop`, as in the OpenAI API."""

TEMPERATURA_MAX = 2.0

PREFIXO_ID_CHAMADA = "call_"
"""Prefix of the emitted `tool_calls` ids; the engine generates the rest."""

ESFORCOS_OPENAI = {"none": None, "minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh",
                   "max": "xhigh"}
"""`reasoning_effort` to the effort of the chat template; None turns thinking off. The templates know three efforts, so
`minimal` takes the shortest, and `high` and `max` the longest."""

CHAVES_KWARGS_TEMPLATE = ("enable_thinking", "reasoning_effort")
"""Keys accepted in `chat_template_kwargs`, with the raw values of the template."""

_MOTIVO_FIM = {"fim_turno": "stop", "parada": "stop", "max_tokens": "length", "chamada": "tool_calls"}
_CODIGO_RECUSA = {RECUSA_CONTEXTO_EXCEDIDO: "context_length_exceeded", RECUSA_MOTOR: "engine_refused_request",
                  RECUSA_VISAO_AUSENTE: "unsupported_content", RECUSA_IMAGEM_EXCEDIDA: "invalid_value",
                  RECUSA_CONTEUDO_INVALIDO: "invalid_value"}
_PAPEIS_ACEITOS = ("system", "developer", "user", "assistant", "tool")
_PARTES_MIDIA = ("image_url", "input_image", "image", "video_url", "video", "file", "input_file")


class ErroOpenAI(Exception):
    """Error answered in the format of the OpenAI API."""

    def __init__(self, status: int, mensagem: str, tipo: str = "invalid_request_error", codigo: str | None = None,
                 parametro: str | None = None) -> None:
        """Store the fields of the error.

        @param status HTTP status.
        @param mensagem English message.
        @param tipo Field `type`.
        @param codigo Field `code`, or None.
        @param parametro Field `param`, or None.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem
        self.tipo = tipo
        self.codigo = codigo
        self.parametro = parametro

    def corpo(self) -> dict:
        """Build the JSON body, used in the JSON answer and in the error block of a stream.

        @return `{"error": {"message", "type", "param", "code"}}`.
        """
        return {"error": {"message": self.mensagem, "type": self.tipo, "param": self.parametro, "code": self.codigo}}


def _erro_motor(mensagem: str) -> ErroOpenAI:
    """Build the error of an engine failure.

    @param mensagem English message.
    @return 500 `engine_error`.
    """
    return ErroOpenAI(500, mensagem, tipo="server_error", codigo="engine_error")


def _erro_recusa(evento: dict, parametro: str | None = None) -> ErroOpenAI:
    """Translate a refusal of the engine, before or during the generation.

    @param evento `erro` event with `pedido_invalido`.
    @param parametro Path of the refused part, when known.
    @return 400 with the code of the refusal, or 500 for an unknown one.
    """
    mensagem = evento.get("mensagem", "no message")
    codigo = _CODIGO_RECUSA.get(evento.get("recusa"))
    if codigo is None:
        return _erro_motor(f"The engine refused the request with an unknown reason `{evento.get('recusa')}`: {mensagem}")
    return ErroOpenAI(400, f"Request refused by the engine: {mensagem}", codigo=codigo, parametro=parametro)


def _resposta_erro(erro: ErroOpenAI) -> dict:
    """Build the route response of an error.

    @param erro Error.
    @return Response in the format of the core.
    """
    return {"status": erro.status, "cabecalhos": {}, "json": erro.corpo()}


def _bloco_sse(dados: Any) -> str:
    """Format a complete SSE block. The OpenAI API uses only `data:` lines.

    @param dados JSON value, or the literal string `[DONE]`.
    @return Block ended by an empty line.
    """
    texto = dados if isinstance(dados, str) else json.dumps(dados, ensure_ascii=False)
    return f"data: {texto}\n\n"


def _ler_corpo(contexto: dict) -> tuple[dict, str]:
    """Read the body and check the requested model.

    @param contexto Route context.
    @return Body and id of the active model.
    @throws ErroOpenAI 400 when the body is not an object or `model` is not a string; 404 `model_not_found` when the switch controller refuses the
            model (with a null `param`, like the official API).
    """
    corpo = contexto.get("corpo")
    if not isinstance(corpo, dict):
        raise ErroOpenAI(400, "The request body must be a JSON object.", codigo="invalid_body")
    estado = contexto["motor"].metadados_modelo()
    modelo = corpo.get("model")
    if modelo is not None and not isinstance(modelo, str):
        raise ErroOpenAI(400, "`model` must be a string.", codigo="invalid_type", parametro="model")
    recusa = contexto["troca"].recusar_modelo(modelo, estado) if modelo is not None else None
    if recusa is not None:
        raise ErroOpenAI(404, recusa, codigo="model_not_found")
    return corpo, estado["modelo"]


def _ler_pdf(parte: dict, leitor: LeitorMidia) -> Pedaco:
    """Read a `file` or `input_file` part, with the fields in it or inside `file`.

    @param parte Content part.
    @param leitor Media of the request.
    @return Text of the PDF, or a `midia` part when it is scanned.
    @throws RecusaMidia, ErroMidia or PedidoInvalido.
    """
    arquivo = parte["file"] if isinstance(parte.get("file"), dict) else parte
    dados = arquivo.get("file_data")
    if arquivo.get("file_url") is not None or arquivo.get("url") is not None or e_url_bloqueada(dados):
        raise RecusaMidia(f"{RECUSA_URL} in `file_data`")
    nome = nome_de_arquivo(arquivo.get("filename"))
    if not isinstance(dados, str) or not dados.strip():
        raise RecusaMidia(f"`{parte['type']}` requires inline base64 `file_data`")
    if e_data_uri(dados):
        mime, bruto = ler_data_uri(dados, "pdf")
    else:
        mime = conferir_mime(arquivo.get("mime_type") or arquivo.get("media_type") or "application/pdf", "pdf")
        bruto = decodificar_base64(dados)
    return leitor.pdf(mime, bruto, nome, "PDF")


def _ler_parte_midia(parte: dict, leitor: LeitorMidia) -> Pedaco:
    """Read an image, video or file part.

    @param parte Content part, with `type` in _PARTES_MIDIA.
    @param leitor Media of the request.
    @return `midia` part, or the text of a PDF.
    @throws RecusaMidia, ErroMidia or PedidoInvalido.
    """
    tipo = parte["type"]
    if tipo in ("file", "input_file"):
        return _ler_pdf(parte, leitor)
    if tipo == "image":
        raise RecusaMidia("use `image_url` or `input_image` for images")
    if tipo in ("video_url", "video"):
        origem = parte["video_url"] if parte.get("video_url") is not None else parte.get("video")
        return leitor.data_uri(origem.get("url") if isinstance(origem, dict) else origem, "video")
    origem = parte.get("image_url")
    if tipo == "input_image" and origem is None:
        dados = parte.get("b64_json")
        if dados is None:
            raise RecusaMidia("`input_image` requires `image_url` or `b64_json`")
        if not (e_data_uri(dados) or e_url_bloqueada(dados)):
            return leitor.em_base64(dados, parte.get("mime_type") or parte.get("media_type") or "image/png", "imagem")
        origem = dados
    return leitor.data_uri(origem.get("url") if isinstance(origem, dict) else origem, "imagem")


def _traduzir_parte_midia(parte: dict, caminho: str, leitor: LeitorMidia) -> Pedaco:
    """Read a media part, turning its refusals into errors of the API.

    @param parte Content part.
    @param caminho Path of the part, for the message.
    @param leitor Media of the request.
    @return `midia` part, or the text of a PDF.
    @throws ErroOpenAI 400 for a refusal, 500 when the engine fails to prepare the item.
    """
    try:
        return _ler_parte_midia(parte, leitor)
    except RecusaMidia as recusa:
        raise ErroOpenAI(400, f"`{caminho}`: {recusa}.", parametro=caminho,
                         codigo="unsupported_content" if recusa.nao_suportado else "invalid_value") from recusa
    except ErroMidia as erro:
        codigo = "invalid_image" if "image" in parte["type"] else "invalid_value"
        raise ErroOpenAI(400, f"`{caminho}`: {erro}.", codigo=codigo, parametro=caminho) from erro
    except PedidoInvalido as recusa:
        raise _erro_recusa(recusa.evento(), caminho) from recusa
    except Exception as erro:
        raise _erro_motor(f"Engine failure while preparing media: {type(erro).__name__}: {erro}") from erro


def _ler_conteudo(conteudo: Any, parametro: str, aceitar_nulo: bool = False,
                  leitor: LeitorMidia | None = None) -> str | list[dict]:
    """Translate the `content` of a message.

    @param conteudo String or list of parts.
    @param parametro Path of the field, for the message.
    @param aceitar_nulo True when null counts as empty text (assistant with `tool_calls`).
    @param leitor Media of the request, or None in the roles that do not accept media.
    @return Text, or the ordered list of parts when there is media. Texts are joined without a separator.
    @throws ErroOpenAI 400 for an invalid or unsupported part.
    """
    if conteudo is None and aceitar_nulo:
        return ""
    if isinstance(conteudo, str):
        return conteudo
    if not isinstance(conteudo, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a string or a list of content parts.", codigo="invalid_type",
                         parametro=parametro)
    pedacos: list[Pedaco] = []
    for indice, parte in enumerate(conteudo):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(parte, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `type`.", codigo="invalid_type",
                             parametro=caminho)
        tipo = parte.get("type")
        if tipo in ("text", "refusal"):
            if not isinstance(parte.get(tipo), str):
                raise ErroOpenAI(400, f"`{caminho}` must carry its text as a string.", codigo="invalid_type",
                                 parametro=caminho)
            pedacos.append(parte[tipo])
        elif tipo in _PARTES_MIDIA:
            if leitor is None:
                raise ErroOpenAI(400, f"`{caminho}`: `{tipo}` parts are only accepted in user and tool messages.",
                                 codigo="unsupported_content", parametro=caminho)
            pedacos.append(_traduzir_parte_midia(parte, caminho, leitor))
        elif tipo in ("input_audio", "audio"):
            raise ErroOpenAI(400, f"`{caminho}`: {RECUSA_AUDIO}.", codigo="unsupported_content", parametro=caminho)
        else:
            raise ErroOpenAI(400, f"`{caminho}`: unknown part type `{tipo}`.", codigo="invalid_value",
                             parametro=caminho)
    return juntar_partes(pedacos, "")


def _chamadas_estruturadas(chamadas: Any, parametro: str) -> list[dict]:
    """Translate the `tool_calls` of an assistant message.

    @param chamadas Value of `tool_calls`.
    @param parametro Path of the field, for the message.
    @return `[{"id", "nome", "argumentos": dict}]`. Absent or empty `arguments` count as an empty object.
    @throws ErroOpenAI 400 for a malformed call, or arguments that are not the JSON of an object.
    @llmdoc `validar_historico` checks ids and names later.
    """
    if not isinstance(chamadas, list):
        raise ErroOpenAI(400, f"`{parametro}` must be a list.", codigo="invalid_type", parametro=parametro)
    saida = []
    for indice, chamada in enumerate(chamadas):
        caminho = f"{parametro}[{indice}]"
        if not isinstance(chamada, dict) or not isinstance(chamada.get("function"), dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object with `function`.", codigo="invalid_type",
                             parametro=caminho)
        argumentos = chamada["function"].get("arguments")
        try:
            argumentos = {} if argumentos is None or argumentos == "" else json.loads(argumentos)
        except (TypeError, ValueError, RecursionError):
            argumentos = None
        if not isinstance(argumentos, dict):
            raise ErroOpenAI(400, f"`{caminho}.function.arguments` must be a JSON string of an object.",
                             codigo="invalid_value", parametro=f"{caminho}.function.arguments")
        saida.append({"id": chamada.get("id"), "nome": chamada["function"].get("name"), "argumentos": argumentos})
    return saida


def _traduzir_mensagens(mensagens: Any, leitor: LeitorMidia) -> tuple[str, list[dict]]:
    """Translate `messages`.

    @param mensagens Value of `messages`.
    @param leitor Media of the request.
    @return System prompt (the initial `system` and `developer` messages, separated by an empty line) and the contract
            messages. An empty late `system` message is dropped.
    @throws ErroOpenAI 400 for an empty list, unknown role, invalid content, or a `tool` message without a pending call.
    """
    if not isinstance(mensagens, list) or not mensagens:
        raise ErroOpenAI(400, "`messages` must be a non-empty list.", codigo="invalid_value", parametro="messages")
    sistema: list[str] = []
    saida: list[dict] = []
    for indice, mensagem in enumerate(mensagens):
        caminho = f"messages[{indice}]"
        if not isinstance(mensagem, dict):
            raise ErroOpenAI(400, f"`{caminho}` must be an object.", codigo="invalid_type", parametro=caminho)
        papel = mensagem.get("role")
        if papel not in _PAPEIS_ACEITOS:
            raise ErroOpenAI(400, f"Invalid `{caminho}.role`: `{papel}`. Accepted: {', '.join(_PAPEIS_ACEITOS)}.",
                             codigo="invalid_value", parametro=f"{caminho}.role")
        conteudo = _ler_conteudo(mensagem.get("content"), f"{caminho}.content", aceitar_nulo=papel == "assistant",
                                 leitor=leitor if papel in ("user", "tool") else None)
        if papel in ("system", "developer"):
            if not saida:
                sistema.append(conteudo)
            elif conteudo.strip():
                saida.append({"papel": "system", "conteudo": conteudo})
            continue
        convertida = {"papel": papel, "conteudo": conteudo}
        if papel == "assistant" and mensagem.get("tool_calls"):
            convertida["chamadas"] = _chamadas_estruturadas(mensagem["tool_calls"], f"{caminho}.tool_calls")
        elif papel == "tool":
            convertida["id_chamada"] = mensagem.get("tool_call_id")
        anterior = saida[-1] if saida else None
        if anterior is not None and papel != "tool" and anterior["papel"] == papel:
            anterior["conteudo"] = unir_conteudos(anterior["conteudo"], conteudo, "\n\n")
            if convertida.get("chamadas"):
                anterior["chamadas"] = anterior.get("chamadas", []) + convertida["chamadas"]
        else:
            saida.append(convertida)
    if not saida:
        raise ErroOpenAI(400, "`messages` needs at least one `user`, `assistant` or `tool` message.",
                         codigo="invalid_value", parametro="messages")
    try:
        validar_historico(saida)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`messages`: {erro}", codigo="invalid_value", parametro="messages") from erro
    return "\n\n".join(sistema), saida


def _ler_inteiro_positivo(corpo: dict, nome: str) -> int | None:
    """Read an optional positive integer.

    @param corpo Request body.
    @param nome Parameter.
    @return Value, or None when absent or null.
    @throws ErroOpenAI 400 for anything else.
    """
    valor = corpo.get(nome)
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        raise ErroOpenAI(400, f"`{nome}` must be an integer greater than zero.", codigo="invalid_value", parametro=nome)
    return valor


def _ler_parametros(corpo: dict, motor: Motor, raciocinio: bool) -> dict[str, Any]:
    """Validate the parameters shared by both generation routes.

    @param corpo Request body.
    @param motor Engine of the route.
    @param raciocinio True when the request starts with thinking on.
    @return Request fields: sampling, `parar` and, when the client gives a limit, `max_tokens`
            (`max_completion_tokens` wins).
    @throws ErroOpenAI 400 for an invalid value, 500 when the engine cannot give its sampling defaults.
    """
    if _ler_inteiro_positivo(corpo, "n") not in (None, 1):
        raise ErroOpenAI(400, "`n` must be 1: the server generates a single choice per request.",
                         codigo="invalid_value", parametro="n")
    max_tokens = _ler_inteiro_positivo(corpo, "max_completion_tokens")
    if max_tokens is None:
        max_tokens = _ler_inteiro_positivo(corpo, "max_tokens")
    try:
        campos = ler_amostragem(corpo, motor, raciocinio, TEMPERATURA_MAX)
    except ParametroInvalido as erro:
        raise ErroOpenAI(400, f"`{erro.parametro}` {erro.regra}.", parametro=erro.parametro,
                         codigo="invalid_type" if erro.erro_de_tipo else "invalid_value") from erro
    except ErroPadroesMotor as erro:
        raise _erro_motor(f"Invalid sampling configuration of the engine: {erro}") from erro
    if max_tokens is not None:
        campos["max_tokens"] = max_tokens
    parar = corpo.get("stop")
    if parar is None:
        parar = []
    elif isinstance(parar, str):
        parar = [parar]
    if not isinstance(parar, list) or not all(isinstance(item, str) and item for item in parar):
        raise ErroOpenAI(400, "`stop` must be a string or a list of non-empty strings.", codigo="invalid_value",
                         parametro="stop")
    if len(parar) > MAX_PARADAS:
        raise ErroOpenAI(400, f"`stop` accepts at most {MAX_PARADAS} sequences.", codigo="invalid_value",
                         parametro="stop")
    campos["parar"] = parar
    return campos


def _ler_fluxo(corpo: dict) -> tuple[bool, bool]:
    """Read `stream` and `stream_options.include_usage`.

    @param corpo Request body.
    @return Whether to stream and whether the stream ends with a usage chunk.
    @throws ErroOpenAI 400 for a wrong type.
    """
    fluxo = corpo.get("stream")
    if fluxo is None:
        fluxo = False
    if not isinstance(fluxo, bool):
        raise ErroOpenAI(400, "`stream` must be a boolean.", codigo="invalid_type", parametro="stream")
    opcoes = corpo.get("stream_options")
    if opcoes is None:
        opcoes = {}
    if not isinstance(opcoes, dict):
        raise ErroOpenAI(400, "`stream_options` must be an object.", codigo="invalid_type", parametro="stream_options")
    incluir_uso = opcoes.get("include_usage", False)
    if not isinstance(incluir_uso, bool):
        raise ErroOpenAI(400, "`stream_options.include_usage` must be a boolean.", codigo="invalid_type",
                         parametro="stream_options.include_usage")
    return fluxo, incluir_uso


def _traduzir_ferramentas(corpo: dict) -> dict[str, Any]:
    """Translate `tools`, `tool_choice` and `parallel_tool_calls`.

    @param corpo Request body.
    @return `ferramentas`, `escolha_ferramenta` and `chamada_unica`, each only when it applies. Empty without tools or
            with `tool_choice: "none"`.
    @throws ErroOpenAI 400 for malformed tools or choice, or a forced choice of a tool that is not in the list.
    """
    ferramentas = corpo.get("tools")
    if ferramentas is not None and not isinstance(ferramentas, list):
        raise ErroOpenAI(400, "`tools` must be a list.", codigo="invalid_type", parametro="tools")
    lista = []
    for indice, ferramenta in enumerate(ferramentas or []):
        if (not isinstance(ferramenta, dict) or ferramenta.get("type") != "function"
                or not isinstance(ferramenta.get("function"), dict)):
            caminho = f"tools[{indice}]"
            raise ErroOpenAI(400, f"`{caminho}` must be `{{\"type\": \"function\", \"function\": {{\"name\": ...}}}}`.",
                             codigo="invalid_value", parametro=caminho)
        funcao = ferramenta["function"]
        lista.append(ferramenta_template(funcao.get("name"), funcao.get("description"), funcao.get("parameters")))
    escolha_bruta = corpo.get("tool_choice")
    if escolha_bruta is None or escolha_bruta in ("auto", "none"):
        escolha = None
    elif escolha_bruta == "required":
        escolha = {"tipo": "obrigatoria"}
    elif (isinstance(escolha_bruta, dict) and escolha_bruta.get("type") == "function"
          and isinstance(escolha_bruta.get("function"), dict)):
        escolha = {"tipo": "especifica", "nome": escolha_bruta["function"].get("name")}
    else:
        raise ErroOpenAI(400, "`tool_choice` accepts `none`, `auto`, `required` or "
                         "`{\"type\": \"function\", \"function\": {\"name\": ...}}`.",
                         codigo="invalid_value", parametro="tool_choice")
    paralelas = corpo.get("parallel_tool_calls")
    if paralelas is not None and not isinstance(paralelas, bool):
        raise ErroOpenAI(400, "`parallel_tool_calls` must be a boolean.", codigo="invalid_type",
                         parametro="parallel_tool_calls")
    campos: dict[str, Any] = {}
    if lista:
        campos["ferramentas"] = lista
    try:
        preparar_ferramentas(campos)
    except ValueError as erro:
        raise ErroOpenAI(400, f"`tools`: {erro}", codigo="invalid_value", parametro="tools") from erro
    if escolha_bruta == "none":
        return {}
    if lista and paralelas is False:
        campos["chamada_unica"] = True
    if escolha is not None:
        campos["escolha_ferramenta"] = escolha
        try:
            preparar_ferramentas(campos)
        except ValueError as erro:
            raise ErroOpenAI(400, f"`tool_choice`: {erro}", codigo="invalid_value", parametro="tool_choice") from erro
    return campos


def _opcoes_raciocinio(corpo: dict, esforcos_motor: tuple[str, ...]) -> dict[str, Any]:
    """Read the thinking options of a chat request.

    @param corpo Request body.
    @param esforcos_motor Efforts of the engine (`Capacidades.esforcos_raciocinio`).
    @return `enable_thinking` and `reasoning_effort` as the template takes them, only the ones given.
    @throws ErroOpenAI 400 for a wrong type, an effort the engine does not have, an unknown key in
            `chat_template_kwargs`, different values for the same option, or an effort with thinking off.
    @llmdoc Two sources: the body, in the vocabulary of the OpenAI API, and `chat_template_kwargs`, with the raw values of
            the template (null counts as absent). An option given in both must agree.
    """
    do_corpo = {nome: esforco for nome, esforco in ESFORCOS_OPENAI.items()
                if esforco is None or esforco in esforcos_motor}
    fontes = [("", corpo, do_corpo)]
    kwargs = corpo.get("chat_template_kwargs")
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            raise ErroOpenAI(400, "`chat_template_kwargs` must be an object.", codigo="invalid_type",
                             parametro="chat_template_kwargs")
        desconhecidas = sorted(set(kwargs) - set(CHAVES_KWARGS_TEMPLATE))
        if desconhecidas:
            raise ErroOpenAI(400, "`chat_template_kwargs` only accepts " + ", ".join(CHAVES_KWARGS_TEMPLATE) + ".",
                             codigo="invalid_value", parametro="chat_template_kwargs." + desconhecidas[0])
        fontes.append(("chat_template_kwargs.", kwargs, {esforco: esforco for esforco in esforcos_motor}))
    opcoes: dict[str, Any] = {}
    for prefixo, fonte, esforcos in fontes:
        parcial: dict[str, Any] = {}
        if "enable_thinking" in fonte:
            if not isinstance(fonte["enable_thinking"], bool):
                raise ErroOpenAI(400, f"`{prefixo}enable_thinking` must be a boolean.", codigo="invalid_type",
                                 parametro=prefixo + "enable_thinking")
            parcial["enable_thinking"] = fonte["enable_thinking"]
        if "reasoning_effort" in fonte:
            esforco = fonte["reasoning_effort"]
            if not isinstance(esforco, str) or esforco not in esforcos:
                raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` accepts " + ", ".join(esforcos) + ".",
                                 codigo="invalid_value", parametro=prefixo + "reasoning_effort")
            if esforcos[esforco] is None:
                if parcial.get("enable_thinking") is True:
                    raise ErroOpenAI(400, f"`{prefixo}reasoning_effort` `none` contradicts `enable_thinking` true.",
                                     codigo="invalid_value", parametro=prefixo + "reasoning_effort")
                parcial["enable_thinking"] = False
            else:
                parcial["reasoning_effort"] = esforcos[esforco]
        for chave, valor in parcial.items():
            if opcoes.get(chave, valor) != valor:
                raise ErroOpenAI(400, f"`{prefixo}{chave}` differs from the value given in the body.",
                                 codigo="invalid_value", parametro=prefixo + chave)
            opcoes[chave] = valor
    if opcoes.get("enable_thinking") is False and "reasoning_effort" in opcoes:
        raise ErroOpenAI(400, "`reasoning_effort` does not apply when `enable_thinking` is false.",
                         codigo="invalid_value", parametro="reasoning_effort")
    return opcoes


def _conferir_no_motor(motor: Motor, pedido: Pedido) -> None:
    """Check the request in the engine before the response is opened.

    @param motor Engine of the route.
    @param pedido Complete request.
    @throws ErroOpenAI 400 for a refusal or a malformed request; 503 `model_switch_in_progress` during a switch; 500 for
            any other failure.
    """
    try:
        motor.conferir_pedido(pedido)
    except PedidoInvalido as recusa:
        raise _erro_recusa(recusa.evento()) from recusa
    except ErroTrocaModeloEmAndamento as troca:
        raise _erro_bloqueio(str(troca), isinstance(troca, ErroServidorEncerrando)) from troca
    except ValueError as erro:
        raise ErroOpenAI(400, f"Invalid request: {erro}", codigo="invalid_value") from erro
    except Exception as erro:
        raise _erro_motor(f"Engine failure: {erro}") from erro


def _erro_bloqueio(mensagem: str, encerrando: bool) -> ErroOpenAI:
    """Build the 503 of a generation blocked by a model switch or by the stop of the server.

    @param mensagem English message.
    @param encerrando True when the server is stopping.
    @return Error.
    """
    return ErroOpenAI(503, mensagem, tipo="server_error",
                      codigo="server_shutting_down" if encerrando else "model_switch_in_progress")


class _Geracao:
    """Consumes the events of a generation and keeps what the answer needs."""

    def __init__(self, contexto: dict, pedido: Pedido, fluxo: bool) -> None:
        """Take the place of the generation in the queue. The engine is only called in `eventos`.

        @param contexto Route context.
        @param pedido Checked request.
        @param fluxo True for a stream.
        @throws ErroOpenAI 503 when it is blocked by a switch or by the stop of the server.
        """
        try:
            self.origem = abrir_geracao(contexto["motor"], pedido,
                                        None if fluxo else contexto.get("cliente_desconectou"))
        except ErroTrocaModeloEmAndamento as erro:
            raise _erro_bloqueio(str(erro), isinstance(erro, ErroServidorEncerrando)) from erro
        self.tokens_prompt = 0
        self.reaproveitados = 0
        self.tokens_saida = 0
        self.metricas: dict[str, Any] = {}
        self.motivo: str | None = None
        self._inicio = 0.0
        self._primeiro_delta: float | None = None
        self._fim = 0.0

    def eventos(self) -> Iterator[dict]:
        """Iterate over the `raciocinio`, `texto` and `chamada` events.

        @return Events in the order of the engine; at the end `motivo` holds the `finish_reason`.
        @throws ErroOpenAI 400 for a refusal after the start, 503 for a model switch, 500 for any other failure or a
                generation without `fim`.
        """
        try:
            self._inicio = time.monotonic()
            for evento in self.origem:
                tipo = evento.get("tipo")
                if tipo == "inicio":
                    self.tokens_prompt = int(evento.get("tokens_prompt", 0))
                    self.reaproveitados = int(evento.get("tokens_reaproveitados", 0))
                elif tipo in ("raciocinio", "texto", "chamada"):
                    if self._primeiro_delta is None:
                        self._primeiro_delta = time.monotonic()
                    yield evento
                elif tipo == "fim":
                    self._concluir(evento)
                    return
                elif tipo == "erro":
                    mensagem = evento.get("mensagem", "no message")
                    if evento.get("pedido_invalido") is True:
                        raise _erro_recusa(evento)
                    if evento.get("troca_modelo") is True:
                        raise _erro_bloqueio(mensagem, evento.get("encerrando") is True)
                    raise _erro_motor(f"Engine error: {mensagem}")
        except ErroOpenAI:
            raise
        except Exception as erro:
            raise _erro_motor(f"Engine failure: {erro}") from erro
        finally:
            self.origem.close()  # the slot is free before the end of the answer is written
        raise _erro_motor("The engine ended the generation without the end event.")

    def _concluir(self, evento: dict) -> None:
        """Keep the result of the `fim` event.

        @param evento `fim` event. `motor_real` adds the setup time to the metrics, and the real cache reuse replaces the
               estimate of `inicio`.
        @throws ErroOpenAI 500 for an unknown reason.
        """
        self._fim = time.monotonic()
        motivo = evento.get("motivo")
        if motivo not in _MOTIVO_FIM:
            raise _erro_motor(f"The engine finished with an unknown reason `{motivo}`.")
        self.motivo = _MOTIVO_FIM[motivo]
        self.tokens_saida = int(evento.get("tokens_saida", 0))
        self.tokens_prompt, self.reaproveitados = tokens_do_prompt(self.tokens_prompt, self.reaproveitados, evento)
        self.metricas = dict(evento.get("metricas") or {})
        detalhe = evento.get("motor_real") or {}
        self.metricas.update({nome: detalhe[nome] for nome in ("preparo_ms", "ttft_com_preparo_ms") if nome in detalhe})

    def uso(self) -> dict:
        """Build the `usage` object.

        @return Prompt, output and total tokens, with the cached ones in `prompt_tokens_details`.
        """
        return {"prompt_tokens": self.tokens_prompt, "completion_tokens": self.tokens_saida,
                "total_tokens": self.tokens_prompt + self.tokens_saida,
                "prompt_tokens_details": {"cached_tokens": self.reaproveitados}}

    def timings(self) -> dict:
        """Build the `timings` object, compatible with the one of llama.cpp.

        @return `prompt_n`, `cache_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
                `predicted_per_second` and `ttft_ms`.
        @llmdoc Uses the metrics of the engine, which leave out queue and setup; the clock of the server only fills what
                the engine does not report.
        """
        metricas = self.metricas
        novos = max(0, self.tokens_prompt - self.reaproveitados)
        ttft_ms = metricas.get("ttft_ms")
        if ttft_ms is None and self._primeiro_delta is not None:
            ttft_ms = (self._primeiro_delta - self._inicio) * 1000.0
        prompt_ms = ttft_ms if ttft_ms is not None else 0.0
        prefill = metricas.get("prefill_tok_s")
        if prefill is None and novos > 0 and prompt_ms > 0:
            prefill = novos / (prompt_ms / 1000.0)
        decode = metricas.get("decode_tok_s")
        if decode and self.tokens_saida > 0:
            saida_ms = self.tokens_saida / decode * 1000.0
        else:
            duracao_ms = metricas.get("duracao_ms")
            if duracao_ms is None:
                duracao_ms = (self._fim - self._inicio) * 1000.0
            saida_ms = max(0.0, duracao_ms - prompt_ms)
            if decode is None and self.tokens_saida > 0 and saida_ms > 0:
                decode = self.tokens_saida / (saida_ms / 1000.0)
        return {
            "prompt_n": novos,
            "cache_n": self.reaproveitados,
            "prompt_ms": round(prompt_ms, 2),
            "predicted_n": self.tokens_saida,
            "predicted_ms": round(saida_ms, 2),
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "prompt_per_second": round(prefill, 2) if prefill is not None else None,
            "predicted_per_second": round(decode, 2) if decode is not None else None,
        }


def _argumentos_ou_erro(evento: dict) -> str:
    """Serialize the arguments of a `chamada` event.

    @param evento `chamada` event.
    @return JSON string.
    @throws ErroOpenAI 500 for a non-finite number, which is not valid JSON.
    """
    try:
        return serializar_argumentos(evento["argumentos"])
    except ValueError as erro:
        raise _erro_motor(f"The arguments of the `{evento['nome']}` call are not valid JSON: {erro}") from erro


def _chamada_openai(evento: dict) -> dict:
    """Translate a `chamada` event into an item of `tool_calls`.

    @param evento `chamada` event.
    @return `{"id", "type": "function", "function": {"name", "arguments"}}`.
    @throws ErroOpenAI 500, as in `_argumentos_ou_erro`.
    """
    return {"id": PREFIXO_ID_CHAMADA + evento["id"], "type": "function",
            "function": {"name": evento["nome"], "arguments": _argumentos_ou_erro(evento)}}


def _juntar(eventos: list[dict], tipo: str) -> str:
    """Concatenate the deltas of one type.

    @param eventos Events of a generation.
    @param tipo `texto` or `raciocinio`.
    @return Concatenated text.
    """
    return "".join(evento["delta"] for evento in eventos if evento["tipo"] == tipo)


def _fluxo_chat(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool, modelo: str,
                chave_extensao: str) -> Iterator[str]:
    """Produce the SSE blocks of a chat stream.

    @param geracao Prepared generation.
    @param identificador Response id.
    @param criado Creation time (Unix seconds).
    @param incluir_uso True to end with a usage chunk and put `usage: null` in the others.
    @param modelo Active model.
    @param chave_extensao Key of the metrics extension.
    @return Role, `reasoning_content`, `content` and `tool_calls` deltas in order, finish reason, usage and `[DONE]`. An
            error becomes an error block and ends the stream without `[DONE]`.
    """
    base = {"id": identificador, "object": "chat.completion.chunk", "created": criado, "model": modelo}

    def chunk(delta: dict, motivo: str | None = None) -> str:
        """Build a chunk with a single choice.

        @param delta Value of `choices[0].delta`.
        @param motivo `finish_reason`, or None before the end.
        @return SSE block.
        """
        corpo = {**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": motivo}]}
        if incluir_uso:
            corpo["usage"] = None
        return _bloco_sse(corpo)

    yield chunk({"role": "assistant", "content": ""})
    try:
        indice = 0
        for evento in geracao.eventos():
            if evento["tipo"] == "chamada":
                chamada = _chamada_openai(evento)
                argumentos = chamada["function"]["arguments"]
                chamada["function"] = {**chamada["function"], "arguments": ""}
                yield chunk({"tool_calls": [{"index": indice, **chamada}]})
                yield chunk({"tool_calls": [{"index": indice, "function": {"arguments": argumentos}}]})
                indice += 1
            elif evento.get("delta"):
                campo = "reasoning_content" if evento["tipo"] == "raciocinio" else "content"
                yield chunk({campo: evento["delta"]})
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield chunk({}, geracao.motivo)
    if incluir_uso:
        fim = {**base, "choices": [], "usage": geracao.uso(), "timings": geracao.timings()}
        if geracao.metricas:
            fim[chave_extensao] = chaves_em_ingles({"metricas": geracao.metricas})
        yield _bloco_sse(fim)
    yield _bloco_sse("[DONE]")


def chat_completions(contexto: dict) -> dict:
    """Answer `POST /v1/chat/completions`.

    @param contexto Route context.
    @return JSON or SSE response.
    @llmdoc Everything is validated before the response is opened, so an invalid request is a JSON 400 even with
            `stream: true`.
    """
    motor = contexto["motor"]
    try:
        corpo, modelo = _ler_corpo(contexto)
        sistema, mensagens = _traduzir_mensagens(corpo.get("messages"), LeitorMidia(motor))
        variaveis = _opcoes_raciocinio(corpo, motor.capacidades.esforcos_raciocinio)
        ferramentas = _traduzir_ferramentas(corpo)
        if "escolha_ferramenta" in ferramentas and (variaveis.get("enable_thinking") is True
                                                    or "reasoning_effort" in variaveis):
            raise ErroOpenAI(400, "A forced `tool_choice` (`required` or a named function) turns thinking off; "
                             "do not combine it with `enable_thinking: true` or with an effort that turns thinking "
                             "on: use `reasoning_effort: \"none\"` or omit the field.",
                             codigo="invalid_value", parametro="tool_choice")
        identificador = f"chatcmpl-{uuid.uuid4().hex}"
        pedido = {"id": identificador, "modelo": modelo, "sistema": sistema, "mensagens": mensagens, **ferramentas}
        if variaveis:
            pedido["variaveis_template"] = variaveis
        pedido.update(_ler_parametros(corpo, motor, raciocinio_ativo(pedido, motor.capacidades)))
        fluxo, incluir_uso = _ler_fluxo(corpo)
        _conferir_no_motor(motor, pedido)
        geracao = _Geracao(contexto, pedido, fluxo)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    if fluxo:
        return {"status": 200, "cabecalhos": {}, "sse": FluxoGeracao(
            _fluxo_chat(geracao, identificador, criado, incluir_uso, modelo, contexto["marca"].chave_extensao),
            geracao.origem)}
    try:
        eventos = list(geracao.eventos())
        chamadas = [_chamada_openai(evento) for evento in eventos if evento["tipo"] == "chamada"]
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    texto = _juntar(eventos, "texto")
    mensagem = {"role": "assistant", "content": None if chamadas and not texto else texto, "refusal": None}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        mensagem["reasoning_content"] = raciocinio
    if chamadas:
        mensagem["tool_calls"] = chamadas
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "chat.completion", "created": criado, "model": modelo,
        "choices": [{"index": 0, "message": mensagem, "logprobs": None, "finish_reason": geracao.motivo}],
        "usage": geracao.uso(), "timings": geracao.timings()}}


def _prompt_legado(corpo: dict) -> str:
    """Read the `prompt` of the legacy completions.

    @param corpo Request body.
    @return Text; a list with a single string is accepted.
    @throws ErroOpenAI 400 for tokens, several prompts or an unsupported option.
    """
    prompt = corpo.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise ErroOpenAI(400, "`prompt` must be a string (or a list with a single string); tokens are not accepted.",
                         codigo="invalid_value", parametro="prompt")
    if corpo.get("echo"):
        raise ErroOpenAI(400, "`echo` is not supported.", codigo="unsupported_value", parametro="echo")
    if corpo.get("suffix"):
        raise ErroOpenAI(400, "`suffix` is not supported.", codigo="unsupported_value", parametro="suffix")
    if corpo.get("logprobs") is not None:
        raise ErroOpenAI(400, "`logprobs` is not supported.", codigo="unsupported_value", parametro="logprobs")
    if corpo.get("best_of") not in (None, 1):
        raise ErroOpenAI(400, "`best_of` must be 1.", codigo="unsupported_value", parametro="best_of")
    return prompt


def _fluxo_legado(geracao: _Geracao, identificador: str, criado: int, incluir_uso: bool, modelo: str) -> Iterator[str]:
    """Produce the SSE blocks of a legacy completions stream.

    @param geracao Prepared generation.
    @param identificador Response id.
    @param criado Creation time (Unix seconds).
    @param incluir_uso True to end with a usage chunk.
    @param modelo Active model.
    @return `text_completion` chunks and `[DONE]`; errors as in the chat stream. A thinking chunk has an empty `text`.
    """
    base = {"id": identificador, "object": "text_completion", "created": criado, "model": modelo}

    def chunk(texto: str, motivo: str | None = None, raciocinio: str = "") -> str:
        """Build a chunk with a single choice.

        @param texto Text.
        @param motivo `finish_reason`, or None before the end.
        @param raciocinio Thinking text; empty adds no field.
        @return SSE block.
        """
        escolha = {"index": 0, "text": texto, "logprobs": None, "finish_reason": motivo}
        if raciocinio:
            escolha["reasoning_content"] = raciocinio
        return _bloco_sse({**base, "choices": [escolha]})

    try:
        for evento in geracao.eventos():
            if evento.get("delta"):
                yield (chunk("", raciocinio=evento["delta"]) if evento["tipo"] == "raciocinio"
                       else chunk(evento["delta"]))
    except ErroOpenAI as erro:
        yield _bloco_sse(erro.corpo())
        return
    yield chunk("", geracao.motivo)
    if incluir_uso:
        yield _bloco_sse({**base, "choices": [], "usage": geracao.uso(), "timings": geracao.timings()})
    yield _bloco_sse("[DONE]")


def completions(contexto: dict) -> dict:
    """Answer `POST /v1/completions`.

    @param contexto Route context.
    @return JSON or SSE response.
    @llmdoc The prompt goes to the engine as a single `user` message, with the default thinking of the engine.
    """
    motor = contexto["motor"]
    try:
        corpo, modelo = _ler_corpo(contexto)
        identificador = f"cmpl-{uuid.uuid4().hex}"
        pedido = {"id": identificador, "modelo": modelo, "sistema": "",
                  "mensagens": [{"papel": "user", "conteudo": _prompt_legado(corpo)}]}
        pedido.update(_ler_parametros(corpo, motor, raciocinio_ativo(pedido, motor.capacidades)))
        fluxo, incluir_uso = _ler_fluxo(corpo)
        _conferir_no_motor(motor, pedido)
        geracao = _Geracao(contexto, pedido, fluxo)
    except ErroOpenAI as erro:
        return _resposta_erro(erro)

    criado = int(time.time())
    if fluxo:
        return {"status": 200, "cabecalhos": {}, "sse": FluxoGeracao(
            _fluxo_legado(geracao, identificador, criado, incluir_uso, modelo), geracao.origem)}
    try:
        eventos = list(geracao.eventos())
    except ErroOpenAI as erro:
        return _resposta_erro(erro)
    escolha = {"index": 0, "text": _juntar(eventos, "texto"), "logprobs": None, "finish_reason": geracao.motivo}
    raciocinio = _juntar(eventos, "raciocinio")
    if raciocinio:
        escolha["reasoning_content"] = raciocinio
    return {"status": 200, "cabecalhos": {}, "json": {
        "id": identificador, "object": "text_completion", "created": criado, "model": modelo, "choices": [escolha],
        "usage": geracao.uso(), "timings": geracao.timings()}}


def modelos(contexto: dict) -> dict:
    """Answer `GET /v1/models`.

    @param contexto Route context.
    @return Models of the switch controller, with the keys and values in English.
    @throws Exception A failure of `estado()`, which the core answers with 500: listing a model as active without knowing
            the engine would be a lie.
    """
    itens = contexto["troca"].modelos_openai(contexto["motor"].estado())
    return {"status": 200, "cabecalhos": {}, "json": {
        "object": "list", "data": chaves_em_ingles(valores_em_ingles(itens, CAMINHOS_MODELOS_OPENAI))}}


def saude(contexto: dict) -> dict:
    """Answer `GET /health`.

    @param contexto Route context.
    @return 200 with `status`, `engine` (state in English) and `queue`; 503 when the engine is in error or cannot tell its
            state.
    """
    try:
        estado = contexto["motor"].estado()
    except Exception as erro:
        return _resposta_erro(ErroOpenAI(503, f"Engine unavailable: {erro}", tipo="server_error",
                                         codigo="engine_unavailable"))
    if estado["estado"] == "erro":
        return _resposta_erro(ErroOpenAI(503, "The engine is in an error state.", tipo="server_error",
                                         codigo="engine_unavailable"))
    return {"status": 200, "cabecalhos": {}, "json": {
        "status": "ok", "engine": valor_publico_en("estado_motor", estado["estado"]), "queue": estado.get("fila")}}


def registrar_rotas(rotas: Any) -> None:
    """Register the routes of the OpenAI API.

    @param rotas Router with `registrar(metodo, caminho, funcao)`.
    """
    rotas.registrar("POST", "/v1/chat/completions", chat_completions)
    rotas.registrar("POST", "/v1/completions", completions)
    rotas.registrar("GET", "/v1/models", modelos)
    rotas.registrar("GET", "/health", saude)
