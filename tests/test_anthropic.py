"""Tests of the Anthropic translator (`llm_http_server.translators.anthropic`).

@package tests.test_anthropic
"""

from __future__ import annotations

import base64
import json

import pytest
from support import RegistroFalso, requisitar, servidor_no_ar
from test_openai import (PADROES, PDF_ESCANEADO, PDF_TEXTO, TODAS, MotorStub, RotasFalsas, chamar, fixo)

from llm_http_server.contract import PARAMETROS_OPCIONAIS, ErroTrocaModeloEmAndamento, PedidoInvalido
from llm_http_server.mock import MotorSimulado
from llm_http_server.translators import anthropic

MENSAGENS = "/v1/messages"
CONTAGEM = "/v1/messages/count_tokens"
CORPO = {"model": "claude-sonnet-4-5", "max_tokens": 1024, "system": [{"type": "text", "text": "Be useful."}],
         "messages": [{"role": "user", "content": "Say hello"}]}
READ = {"name": "Read", "description": "Reads a file", "input_schema": {
    "type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
    "required": ["file_path"]}}
CHAMADA = ("<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/a.txt\n</parameter>\n"
           "<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>")
DUAS = CHAMADA + "\n" + CHAMADA.replace("a.txt", "b.txt")
RACIOCINIO = "Need call Read with file_path /tmp/a.txt."


def mensagem(motor=None, **extra) -> dict:
    """Call the messages route."""
    return chamar(MENSAGENS, {**CORPO, **extra}, motor)


def contagem(motor=None, **extra) -> dict:
    """Call the counting route, whose body has no `max_tokens`."""
    return chamar(CONTAGEM, {k: v for k, v in {**CORPO, **extra}.items() if k != "max_tokens"}, motor)


def usuario(*blocos) -> list[dict]:
    """Build `messages` with a single user message."""
    return [{"role": "user", "content": list(blocos)}]


def eventos(resposta: dict) -> list[tuple[str, dict]]:
    """Read the SSE events of a response."""
    saida = []
    for bloco in resposta["sse"]:
        assert bloco.endswith("\n\n"), bloco
        nome, dados = bloco.strip("\n").split("\n")
        assert nome.startswith("event: ") and dados.startswith("data: "), bloco
        saida.append((nome[7:], json.loads(dados[6:])))
        assert saida[-1][0] == saida[-1][1]["type"]
    return saida


def erro_400(resposta: dict) -> str:
    """Check an `invalid_request_error` in JSON and return its message."""
    assert resposta["status"] == 400 and "sse" not in resposta, resposta
    assert resposta["json"]["type"] == "error" and resposta["json"]["error"]["type"] == "invalid_request_error"
    return resposta["json"]["error"]["message"]


def test_registered_routes() -> None:
    """The two routes of the API."""
    rotas = RotasFalsas()
    anthropic.registrar_rotas(rotas)
    assert set(rotas.mapa) == {("POST", MENSAGENS), ("POST", CONTAGEM)}


def test_json_answer() -> None:
    """The message echoes the requested model, and `input_tokens` leaves out the cached ones."""
    motor = MotorStub()
    corpo = mensagem(motor, metadata={"user_id": "u"})["json"]
    assert corpo.pop("id").startswith("msg_")
    assert corpo == {"type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
                     "content": [{"type": "text", "text": "Hello, world"}], "stop_reason": "end_turn",
                     "stop_sequence": None,
                     "usage": {"input_tokens": 60, "output_tokens": 2, "cache_read_input_tokens": 40}}
    pedido = dict(motor.ultimo_pedido)
    assert pedido.pop("id").startswith("msg_")
    assert pedido == {"modelo": "claude-sonnet-4-5", "sistema": "Be useful.", "max_tokens": 1024, "temperatura": 0.7,
                      "parar": [], "mensagens": [{"papel": "user", "conteudo": "Say hello"}]}


@pytest.mark.parametrize("motivo, fim, esperado", [
    ("fim_turno", {}, ("end_turn", None)), ("max_tokens", {}, ("max_tokens", None)),
    ("parada", {}, ("stop_sequence", None)), ("parada", {"sequencia_parada": "B"}, ("stop_sequence", "B")),
])
def test_stop_reason(motivo, fim, esperado) -> None:
    """The sequence is the one the engine reports, or the only one of the request."""
    corpo = mensagem(MotorStub(motivo=motivo, fim=fim), stop_sequences=["A", "B"])["json"]
    assert (corpo["stop_reason"], corpo["stop_sequence"]) == esperado
    if motivo == "parada" and not fim:
        assert mensagem(MotorStub(motivo=motivo), stop_sequences=["A"])["json"]["stop_sequence"] == "A"


def test_stream() -> None:
    """The exact sequence of the API; each `fase` of the engine is an extra ping."""
    resposta = mensagem(stream=True)
    assert resposta["cabecalhos"]["Content-Type"] == "text/event-stream"
    lidos = eventos(resposta)
    assert [nome for nome, _ in lidos] == [
        "message_start", "ping", "ping", "ping", "content_block_start", "content_block_delta", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop"]
    inicio = lidos[0][1]["message"]
    assert inicio["content"] == [] and inicio["stop_reason"] is None
    assert inicio["usage"] == {"input_tokens": 60, "output_tokens": 0, "cache_read_input_tokens": 40}
    assert lidos[4][1]["content_block"] == {"type": "text", "text": ""}
    assert [d["delta"] for _, d in lidos[5:7]] == [{"type": "text_delta", "text": t} for t in ("Hello", ", world")]
    assert lidos[8][1] == {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                           "usage": {"input_tokens": 60, "output_tokens": 2, "cache_read_input_tokens": 40}}


def test_answer_without_content() -> None:
    """An empty text block, in JSON and in a stream."""
    motor = MotorStub(deltas=())
    assert mensagem(motor)["json"]["content"] == [{"type": "text", "text": ""}]
    assert [n for n, _ in eventos(mensagem(motor, stream=True))][-4:] == [
        "content_block_start", "content_block_stop", "message_delta", "message_stop"]


@pytest.mark.parametrize("erro, status, tipo", [
    ("out of memory", 500, "api_error"),
    ({"mensagem": "refused", "pedido_invalido": True, "recusa": "recusa_motor"}, 400, "invalid_request_error"),
    ({"mensagem": "switching", "troca_modelo": True}, 529, "overloaded_error"),
])
def test_error_during_the_generation(erro, status, tipo) -> None:
    """The type follows the event; in a stream it is an `error` event at the end."""
    resposta = mensagem(MotorStub(erro=erro))
    assert (resposta["status"], resposta["json"]["error"]["type"]) == (status, tipo)
    nome, dados = eventos(mensagem(MotorStub(erro=erro), stream=True))[-1]
    assert (nome, dados["error"]["type"]) == ("error", tipo)


@pytest.mark.parametrize("falha, status, tipo", [
    (PedidoInvalido("contexto_excedido", "does not fit"), 400, "invalid_request_error"),
    (ValueError("bad template variable"), 400, "invalid_request_error"),
    (ErroTrocaModeloEmAndamento("switching"), 529, "overloaded_error"),
    (RuntimeError("breakdown"), 500, "api_error"),
])
def test_refusal_before_the_generation(falha, status, tipo) -> None:
    """Both routes answer in JSON, even for a stream, and nothing is generated."""
    motor = MotorStub(falha=falha)
    for resposta in (mensagem(motor), mensagem(motor, stream=True, tools=[READ]), contagem(motor)):
        assert (resposta["status"], resposta["json"]["error"]["type"]) == (status, tipo)
        assert str(falha) in resposta["json"]["error"]["message"]
    assert motor.ultimo_pedido is None


@pytest.mark.parametrize("extra", [
    {"max_tokens": None}, {"max_tokens": 0}, {"messages": []}, {"messages": [{"role": "system", "content": "x"}]},
    {"messages": [{"role": "tool", "content": "y"}]}, {"messages": [{"role": "user"}]}, {"model": None},
    {"stop_sequences": [1]}, {"system": [{"type": "tool_reference", "tool_name": "Read"}]},
    *({nome: valor} for nome, valores in {
        "temperature": (2, float("nan"), 10**400), "top_p": (True, float("inf"), -0.1, 1.5), "top_k": (True, -1, 20.0, 2**32),
        "seed": ("1",), "presence_penalty": (True, 2.5, 10**400), "thinking_budget": (0,), "anti_loop": ("no",),
    }.items() for valor in valores),
])
def test_validation_errors(extra) -> None:
    """Each invalid field is a 400, even when the engine does not support the parameter."""
    erro_400(mensagem(**extra))


def test_body_that_is_not_an_object() -> None:
    """On both routes."""
    erro_400(chamar(MENSAGENS, None))
    erro_400(chamar(CONTAGEM, []))


@pytest.mark.parametrize("thinking, padrao, pensando", [
    (None, False, False), (None, True, True), ({"type": "disabled"}, True, False),
    ({"type": "enabled", "budget_tokens": 1024}, False, True), ({"type": "adaptive"}, False, True),
])
def test_thinking_field_and_sampling_defaults(thinking, padrao, pensando) -> None:
    """The field becomes `enable_thinking`, on both routes, and chooses the defaults of the engine."""
    motor = MotorStub(padroes=PADROES, parametros=frozenset(PARAMETROS_OPCIONAIS), raciocinio_padrao=padrao)
    assert mensagem(motor, thinking=thinking, temperature=None)["status"] == 200
    assert {campo: motor.ultimo_pedido[campo] for campo in PADROES[pensando]} == PADROES[pensando]
    esperado = None if thinking is None else {"enable_thinking": pensando}
    assert contagem(motor, thinking=thinking)["status"] == 200
    assert motor.ultimo_pedido.get("variaveis_template") == motor.contado.get("variaveis_template") == esperado


def test_sampling_values_of_the_client() -> None:
    """They win over the defaults, and only the parameters the engine supports reach it."""
    enviados = {"top_p": 0.0, "top_k": 0, "seed": 7, "presence_penalty": 0.5}
    motor = MotorStub(padroes=PADROES, parametros=frozenset(PARAMETROS_OPCIONAIS))
    mensagem(motor, **enviados)
    assert {campo: motor.ultimo_pedido[campo] for campo in enviados} == enviados
    basico = MotorStub(padroes=PADROES)
    mensagem(basico, **enviados)
    assert not set(PARAMETROS_OPCIONAIS) & set(basico.ultimo_pedido)
    resposta = mensagem(MotorStub(padroes=ValueError("bad variable")))
    assert (resposta["status"], resposta["json"]["error"]["type"]) == (500, "api_error")


@pytest.mark.parametrize("thinking", [
    "disabled", {"kind": "disabled"}, {"type": "on"}, {"type": "enabled"}, {"type": "enabled", "budget_tokens": 512},
    {"type": "enabled", "budget_tokens": True}, {"type": "enabled", "budget_tokens": "2048"},
])
def test_invalid_thinking(thinking) -> None:
    """Malformed `thinking` is refused on both routes."""
    assert "thinking" in erro_400(mensagem(thinking=thinking, stream=True))
    erro_400(contagem(thinking=thinking))


@pytest.mark.parametrize("escolha", [{"type": "any"}, {"type": "tool", "name": "Read"}])
def test_thinking_with_a_forced_call(escolha) -> None:
    """Turning it on contradicts the forced call; turning it off does not."""
    for thinking in ({"type": "enabled", "budget_tokens": 2048}, {"type": "adaptive"}):
        assert "tool_choice" in erro_400(mensagem(tools=[READ], tool_choice=escolha, thinking=thinking))
    assert mensagem(tools=[READ], tool_choice=escolha, thinking={"type": "disabled"})["status"] == 200


def test_thinking_block() -> None:
    """Thinking is a block of its own, before the text."""
    motor = MotorStub(raciocinio=("Let me", " see."), deltas=("Hello",))
    assert mensagem(motor)["json"]["content"] == [
        {"type": "thinking", "thinking": "Let me see.", "signature": ""}, {"type": "text", "text": "Hello"}]
    blocos = [(n, d["index"]) for n, d in eventos(mensagem(motor, stream=True)) if n.startswith("content_block")]
    assert blocos == [("content_block_start", 0), ("content_block_delta", 0), ("content_block_delta", 0),
                      ("content_block_stop", 0), ("content_block_start", 1), ("content_block_delta", 1),
                      ("content_block_stop", 1)]
    so_texto = mensagem(fixo("Three lines.", pensando=True), thinking={"type": "disabled"})["json"]["content"]
    assert so_texto == [{"type": "text", "text": "Three lines."}]


def test_requested_model() -> None:
    """The controller may refuse a name with 404, on both routes; any other is echoed."""
    for rota in (mensagem, contagem):
        motor = MotorStub()
        resposta = rota(motor, model="other-model")
        assert (resposta["status"], resposta["json"]["error"]["type"]) == (404, "not_found_error")
        assert motor.ultimo_pedido is motor.contado is None
    assert mensagem(model="anything")["json"]["model"] == "anything"


def test_count_tokens() -> None:
    """The engine receives the same prompt as in the generation, forced prefix included."""
    motor = MotorStub()
    assert contagem(motor, tools=[READ])["json"] == {"input_tokens": 5}
    assert contagem(motor, tools=[READ], tool_choice={"type": "none"})["json"] == {"input_tokens": 4}
    forcado = {"tools": [READ], "tool_choice": {"type": "tool", "name": "Read"}}
    mensagem(motor, **forcado)
    contagem(motor, **forcado)
    assert motor.contado == {k: v for k, v in motor.ultimo_pedido.items() if k in motor.contado}
    assert motor.contado["escolha_ferramenta"] == {"tipo": "especifica", "nome": "Read"}
    simulado = MotorSimulado(escala_tempo=0)
    contado = contagem(simulado, **forcado)["json"]["input_tokens"]
    assert contado > contagem(simulado, tools=[READ])["json"]["input_tokens"]
    assert contado == mensagem(simulado, **forcado)["json"]["usage"]["input_tokens"]


# History


def test_structured_history() -> None:
    """Calls, results in order, error prefix, dropped thinking, compaction and text after the results."""
    motor = MotorStub()
    resposta = mensagem(motor, tools=[READ], messages=[
        {"role": "user", "content": [{"type": "text", "text": "read"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "compaction", "content": "Summary."},
            {"type": "compaction", "content": None}, {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/a"}},
            {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "/b"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "content"}]},
            {"type": "tool_result", "tool_use_id": "t2", "content": "gone", "is_error": True},
            {"type": "text", "text": "and now?"}]}])
    assert resposta["status"] == 200, resposta
    assert motor.ultimo_pedido["ferramentas"] == [{"type": "function", "function": {
        "name": "Read", "description": "Reads a file", "parameters": READ["input_schema"]}}]
    assert motor.ultimo_pedido["mensagens"] == [
        {"papel": "user", "conteudo": "read"},
        {"papel": "assistant", "conteudo": "Summary.\nReading.", "chamadas": [
            {"id": "t1", "nome": "Read", "argumentos": {"file_path": "/a"}},
            {"id": "t2", "nome": "Read", "argumentos": {"file_path": "/b"}}]},
        {"papel": "tool", "conteudo": "content", "id_chamada": "t1"},
        {"papel": "tool", "conteudo": "[tool error]\ngone", "id_chamada": "t2"},
        {"papel": "user", "conteudo": "and now?"}]


@pytest.mark.parametrize("extra", [
    {"messages": usuario({"type": "tool_result", "tool_use_id": "x", "content": "r"})},
    {"messages": [{"role": "assistant", "content": [{"type": "compaction", "content": 123}]}]},
    {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read"}]}]},
    {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
    {"tools": [{"name": "Read"}]},
    {"tools": [READ], "tool_choice": {"type": "tool", "name": "Other"}},
    {"tool_choice": {"type": "any"}},
    {"tools": [READ], "tool_choice": {"type": "maybe"}},
    {"tools": [READ], "tool_choice": {"type": "auto", "disable_parallel_tool_use": 1}},
    {"tools": [READ, READ], "tool_choice": {"type": "none"}},
    {"tools": [{**READ, "name": "Read file"}], "tool_choice": {"type": "none"}},
])
def test_invalid_history_and_tools(extra) -> None:
    """Refused on both routes, before the engine; `tools` is validated even with `none`."""
    motor = MotorStub()
    erro_400(mensagem(motor, **extra))
    erro_400(contagem(motor, **extra))
    assert motor.ultimo_pedido is motor.contado is None


def test_system_messages() -> None:
    """The initial ones join the `system` field; the late ones keep their position and the prefix before them."""
    motor = MotorStub()
    nota = {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: linux"}]}
    mensagem(motor, messages=[nota, {"role": "user", "content": "hi"}])
    assert motor.ultimo_pedido["sistema"] == "Be useful.\n\n# Environment\nPlatform: linux"
    assert motor.ultimo_pedido["mensagens"] == [{"papel": "user", "conteudo": "hi"}]
    turno = [{"role": "user", "content": "hi"}, nota, {"role": "assistant", "content": "Ok"}]
    mensagem(motor, messages=turno)
    antes = motor.ultimo_pedido
    assert antes["sistema"] == "Be useful."
    assert antes["mensagens"][1] == {"papel": "system", "conteudo": "# Environment\nPlatform: linux"}
    mensagem(motor, messages=[*turno, {"role": "system", "content": "  "}, {"role": "system", "content": "Late"},
                              {"role": "user", "content": "go"}])
    assert motor.ultimo_pedido["sistema"] == antes["sistema"]
    assert motor.ultimo_pedido["mensagens"] == antes["mensagens"] + [
        {"papel": "system", "conteudo": "Late"}, {"papel": "user", "conteudo": "go"}]
    for conteudo in ([{"type": "image", "source": {}}], None):
        assert "messages.1.content" in erro_400(mensagem(
            messages=[{"role": "user", "content": "hi"}, {"role": "system", "content": conteudo}]))


def test_tool_reference_and_search_result() -> None:
    """Both become text, `tool_reference` only inside a `tool_result`."""
    motor = MotorStub()
    busca = {"type": "search_result", "title": "Guide", "source": "local://doc",
             "content": [{"type": "text", "text": "Found."}]}
    historico = [{"role": "user", "content": [busca, {"type": "text", "text": "use it"}]},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "ToolSearch", "input": {}}]}]
    resultado = [{"type": "tool_reference", "tool_name": "WebFetch"}, {"type": "tool_reference", "name": "Docs"},
                 {**busca, "source": None}]

    def com_resultado(conteudo) -> list[dict]:
        """Add a `tool_result` to the history."""
        return [*historico, *usuario({"type": "tool_result", "tool_use_id": "t", "content": conteudo})]

    assert mensagem(motor, messages=com_resultado(resultado))["status"] == 200
    assert motor.ultimo_pedido["mensagens"][0]["conteudo"] == "[Search Result: Guide (local://doc)]\nFound.\nuse it"
    assert motor.ultimo_pedido["mensagens"][2]["conteudo"] == (
        "[tool_reference: WebFetch]\n[tool_reference: Docs]\n[Search Result: Guide]\nFound.")
    assert "tool_name" in erro_400(mensagem(messages=com_resultado([{"type": "tool_reference"}])))
    assert "title" in erro_400(mensagem(messages=usuario({**busca, "title": 1})))
    erro_400(mensagem(messages=usuario({"type": "tool_reference", "tool_name": "Read"})))


# Media


def fonte(mime: str, dados: bytes) -> dict:
    """Build a base64 source."""
    return {"type": "base64", "media_type": mime, "data": base64.b64encode(dados).decode()}


IMAGEM = {"type": "image", "source": fonte("image/png", b"pixels")}


def test_images_in_order() -> None:
    """Consecutive texts are joined by a line break, and items keep their place, on both routes."""
    motor = MotorStub(midias=TODAS)
    corpo = {"messages": usuario({"type": "text", "text": "a"}, {"type": "text", "text": "b"}, IMAGEM,
                                 {"type": "text", "text": "c"})}
    assert mensagem(motor, **corpo)["status"] == 200
    assert not motor.orcamento.so_contagem
    partes = motor.ultimo_pedido["mensagens"][0]["conteudo"]
    assert (partes[0], partes[2]) == ({"tipo": "texto", "texto": "a\nb"}, {"tipo": "texto", "texto": "c"})
    assert (partes[1]["tipo"], partes[1]["midia"].mime, partes[1]["midia"].dados) == ("midia", "image/png", b"pixels")
    assert contagem(motor, **corpo)["status"] == 200
    assert motor.orcamento.so_contagem
    assert motor.contado["mensagens"] == motor.ultimo_pedido["mensagens"]


@pytest.mark.parametrize("erro, conteudo, tipos, primeiro", [
    (False, [IMAGEM, {"type": "text", "text": "ok"}], ["midia", "texto"], None),
    (True, [IMAGEM, {"type": "text", "text": "ok"}], ["texto", "midia", "texto"], "[tool error]\n"),
    (True, [{"type": "text", "text": "ok"}, IMAGEM], ["texto", "midia"], "[tool error]\nok"),
])
def test_image_in_a_tool_result(erro, conteudo, tipos, primeiro) -> None:
    """The error prefix comes before everything."""
    motor = MotorStub(midias=TODAS)
    mensagem(motor, messages=[
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]},
        *usuario({"type": "tool_result", "tool_use_id": "t", "is_error": erro, "content": conteudo})])
    partes = motor.ultimo_pedido["mensagens"][1]["conteudo"]
    assert [p["tipo"] for p in partes] == tipos
    assert primeiro is None or partes[0]["texto"] == primeiro


def test_documents() -> None:
    """Text, content and a PDF with text work in any engine; images inside and scanned files need the capability."""
    texto = MotorStub()
    blocos = [{"type": "document", "title": "note.txt", "source": {"type": "text", "data": "Plain."}},
              {"type": "document", "source": {"type": "content", "content": "Inline."}},
              {"type": "document", "title": "a.pdf", "source": fonte("application/pdf", PDF_TEXTO)}]
    assert mensagem(texto, messages=usuario(*blocos))["status"] == 200
    conteudo = texto.ultimo_pedido["mensagens"][0]["conteudo"]
    assert conteudo.startswith("[Document: note.txt]\nPlain.\nInline.\n[Document: a.pdf]\n") and "enough text" in conteudo
    misto = {"type": "document", "title": "mix", "source": {"type": "content", "content": [
        {"type": "text", "text": "See:"}, IMAGEM]}}
    escaneado = {"type": "document", "title": "scan.pdf", "source": fonte("application/pdf", PDF_ESCANEADO)}
    assert "images are not supported by the loaded model" in erro_400(mensagem(texto, messages=usuario(misto)))
    assert "scanned PDF files are not supported" in erro_400(mensagem(texto, messages=usuario(escaneado)))
    visao = MotorStub(midias=TODAS)
    assert mensagem(visao, messages=usuario(misto, escaneado))["status"] == 200
    partes = visao.ultimo_pedido["mensagens"][0]["conteudo"]
    assert partes[0] == {"tipo": "texto", "texto": "[Document: mix]\nSee:"}
    assert [(p["midia"].tipo, p["midia"].nome) for p in partes[1:]] == [("imagem", None), ("pdf", "scan.pdf")]


@pytest.mark.parametrize("bloco, trecho", [
    ({"type": "image", "source": {"type": "url", "url": "http://169.254.169.254/latest"}}, "SSRF"),
    ({"type": "document", "source": {"type": "url", "url": "http://example.invalid/a.pdf"}}, "SSRF"),
    ({"type": "document", "source": {"type": "content", "content": [
        {"type": "image", "source": {"type": "url", "url": "http://example.invalid/a.png"}}]}}, "SSRF"),
    ({"type": "image", "source": {"type": "file", "file_id": "f"}}, "only 'base64'"),
    ({"type": "image"}, "source: required"),
    ({"type": "image", "source": {"type": "base64", "data": "AA=="}}, "MIME type is required"),
    ({"type": "image", "source": fonte("image/tiff", b"x")}, "MIME type 'image/tiff'"),
    ({"type": "image", "source": fonte("audio/wav", b"x")}, "audio"),
    ({"type": "image", "source": {**fonte("image/png", b"x"), "data": "@@"}}, "invalid base64"),
    ({"type": "image", "source": fonte("image/png", b"corrupt")}, "cannot decode"),
    ({"type": "document", "source": fonte("application/pdf", b"not a pdf")}, "messages.0.content.0"),
    ({"type": "document", "source": {"type": "file"}}, "expected 'base64', 'text' or 'content'"),
    ({"type": "document", "title": 1, "source": {"type": "text", "data": "x"}}, "must be a string"),
    ({"type": "audio", "source": {}}, "audio"),
    ({"type": "video", "source": {}}, "unsupported block type: video"),
])
def test_refused_blocks(bloco, trecho) -> None:
    """Nothing is fetched, and the refusal is the same on both routes."""
    motor = MotorStub(midias=TODAS)
    for rota in (mensagem, contagem):
        assert trecho in erro_400(rota(motor, messages=usuario(bloco)))
    assert motor.ultimo_pedido is motor.contado is None


def test_media_the_engine_or_the_role_does_not_take() -> None:
    """Text engine, `system`, assistant, and the token limit of the engine."""
    for motor in (MotorStub(), MotorSimulado(escala_tempo=0)):
        for rota in (mensagem, contagem):
            assert "images are not supported by the loaded model" in erro_400(rota(motor, messages=usuario(IMAGEM)))
    visao = MotorStub(midias=TODAS, tokens_midia_max=100)
    for extra in ({"system": [IMAGEM]}, {"messages": [{"role": "assistant", "content": [IMAGEM]}]}):
        assert "only accepted in user messages" in erro_400(mensagem(visao, **extra))
    for rota in (mensagem, contagem):
        assert "above the engine limit of 100" in erro_400(rota(visao, messages=usuario(IMAGEM, IMAGEM)))
    quebrada = {"type": "image", "source": fonte("image/png", b"crash")}
    assert mensagem(visao, messages=usuario(quebrada))["status"] == 500


# Tools, with the simulated engine


def test_text_and_call() -> None:
    """The call becomes a `tool_use` block with the input converted by the schema, in JSON and in a stream."""
    motor = fixo("Reading the file.\n\n" + CHAMADA)
    corpo = mensagem(motor, tools=[READ])["json"]
    texto, uso = corpo["content"]
    assert corpo["stop_reason"] == "tool_use" and texto == {"type": "text", "text": "Reading the file."}
    assert (uso["type"], uso["name"], uso["input"]) == ("tool_use", "Read", {"file_path": "/tmp/a.txt", "limit": 10})
    assert uso["id"].startswith("toolu_")
    lidos = eventos(mensagem(motor, tools=[READ], stream=True))
    assert "".join(d["delta"]["text"] for n, d in lidos if n == "content_block_delta" and d["index"] == 0) == texto["text"]
    inicio, delta, fim = [d for n, d in lidos if n.startswith("content_block") and d["index"] == 1]
    assert (inicio["content_block"]["name"], inicio["content_block"]["input"]) == ("Read", {})
    assert delta["delta"]["type"] == "input_json_delta" and json.loads(delta["delta"]["partial_json"]) == uso["input"]
    assert fim["type"] == "content_block_stop" and lidos[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_two_calls_and_only_one_allowed() -> None:
    """`disable_parallel_tool_use` keeps the first call."""
    for escolha, caminhos in ((None, ["/tmp/a.txt", "/tmp/b.txt"]),
                              ({"type": "auto", "disable_parallel_tool_use": True}, ["/tmp/a.txt"])):
        corpo = mensagem(fixo(DUAS), tools=[READ], tool_choice=escolha)["json"]
        assert [b["input"]["file_path"] for b in corpo["content"]] == caminhos and corpo["stop_reason"] == "tool_use"
        lidos = eventos(mensagem(fixo(DUAS), tools=[READ], tool_choice=escolha, stream=True))
        assert [d["index"] for n, d in lidos if n == "content_block_start"] == list(range(len(caminhos)))


def test_malformed_call_is_text() -> None:
    """The whole answer returns as text."""
    for resposta in (CHAMADA.replace("=Read", "=Write"), CHAMADA.replace("\n10\n", "\nNaN\n"), "Text " + CHAMADA[:-12]):
        corpo = mensagem(fixo(resposta), tools=[READ])["json"]
        assert (corpo["content"], corpo["stop_reason"]) == ([{"type": "text", "text": resposta}], "end_turn")


def test_tool_choice() -> None:
    """`none` hides the tools; `tool` and `any` force the prefix and turn thinking off."""
    assert mensagem(fixo(CHAMADA), tools=[READ], tool_choice={"type": "none"})["json"]["content"][0]["text"] == CHAMADA
    continuacao = "<parameter=file_path>\n/x\n</parameter>\n</function>\n</tool_call>"
    for escolha, resposta in (({"type": "tool", "name": "Read"}, continuacao),
                              ({"type": "any"}, "<function=Read>\n" + continuacao)):
        bloco, = mensagem(fixo(resposta, pensando=True), tools=[READ], tool_choice=escolha)["json"]["content"]
        assert bloco["input"] == {"file_path": "/x"}


def test_history_round_trip() -> None:
    """An answer with a call, sent back with the result, reaches the engine structured."""
    conteudo = mensagem(fixo("Reading.\n" + CHAMADA), tools=[READ])["json"]["content"]
    id_chamada = conteudo[1]["id"]
    historico = [CORPO["messages"][0], {"role": "assistant", "content": conteudo},
                 *usuario({"type": "tool_result", "tool_use_id": id_chamada, "content": "line 1"})]
    assert mensagem(MotorSimulado(escala_tempo=0), tools=[READ], messages=historico)["status"] == 200
    motor = MotorStub()
    mensagem(motor, tools=[READ], messages=historico)
    assert motor.ultimo_pedido["mensagens"][1:] == [
        {"papel": "assistant", "conteudo": "Reading.",
         "chamadas": [{"id": id_chamada, "nome": "Read", "argumentos": {"file_path": "/tmp/a.txt", "limit": 10}}]},
        {"papel": "tool", "conteudo": "line 1", "id_chamada": id_chamada}]


def test_non_finite_arguments() -> None:
    """They are an error, before the block of the call."""
    chamada = {"tipo": "chamada", "id": "ab", "nome": "Read", "argumentos": {"limit": float("nan")}}
    motor = MotorStub(deltas=["Reading", chamada], motivo="chamada")
    assert mensagem(motor, tools=[READ])["status"] == 500
    lidos = eventos(mensagem(motor, tools=[READ], stream=True))
    assert lidos[-1][0] == "error" and [n for n, _ in lidos].count("content_block_start") == 1


@pytest.mark.parametrize("final, segundo", [(CHAMADA, "tool_use"), ("It has 3 lines.", "text")])
def test_thinking_before_the_answer(final, segundo) -> None:
    """With an open thinking block, the mark never leaves and the blocks open and close in order."""
    resposta = f"{RACIOCINIO}\n</think>\n\n{final}"
    conteudo = mensagem(fixo(resposta, pensando=True), tools=[READ])["json"]["content"]
    assert conteudo[0] == {"type": "thinking", "thinking": RACIOCINIO, "signature": ""}
    assert [b["type"] for b in conteudo] == ["thinking", segundo]
    lidos = eventos(mensagem(fixo(resposta, pensando=True), tools=[READ], stream=True))
    assert "</think>" not in json.dumps(lidos)
    assert [d["content_block"]["type"] for n, d in lidos if n == "content_block_start"] == ["thinking", segundo]
    assert [d["index"] for n, d in lidos if n == "content_block_stop"] == [0, 1]


# Tools added by `system` messages

REPORT = {"name": "report", "description": "Reports the state.", "eager_input_streaming": True, "input_schema": {
    "type": "object", "properties": {"state": {"type": "string", "enum": ["ready", "blocked"]}}, "required": ["state"]}}


def definicao(*ferramentas) -> dict:
    """Build a `system` message that adds tools by definition."""
    return {"role": "system", "content": [{"type": "text", "text": "New tools."}, *(
        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": f}} for f in ferramentas)]}


def referencia(nome: str) -> dict:
    """Build a `system` message that refers to a declared tool."""
    return {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "name": nome}}]}


def com_sistema(*sistemas) -> list[dict]:
    """Build `messages` with a user message and `system` messages after it."""
    return [{"role": "user", "content": "hi"}, *sistemas]


def nomes(pedido: dict) -> list[str]:
    """List the tools of a request."""
    return [f["function"]["name"] for f in pedido["ferramentas"]]


def test_added_tools() -> None:
    """They come after those of `tools`, in order, on both routes; the text stays in the history."""
    motor = MotorStub()
    zeta, alfa = ({"name": nome, "input_schema": {"type": "object"}} for nome in ("zeta", "alfa"))
    extra = {"tools": [READ], "messages": com_sistema(definicao(zeta, alfa), {"role": "assistant", "content": "ok"},
                                                      {"role": "user", "content": "go"}, definicao(REPORT))}
    assert mensagem(motor, **extra)["status"] == contagem(motor, **extra)["status"] == 200
    assert nomes(motor.ultimo_pedido) == nomes(motor.contado) == ["Read", "zeta", "alfa", "report"]
    assert motor.ultimo_pedido["sistema"] == "Be useful."
    assert motor.ultimo_pedido["mensagens"][1] == {"papel": "system", "conteudo": "New tools."}
    chamada = "<tool_call>\n<function=report>\n<parameter=state>\nready\n</parameter>\n</function>\n</tool_call>"
    bloco, = mensagem(fixo(chamada), messages=com_sistema(definicao(REPORT)))["json"]["content"]
    assert (bloco["name"], bloco["input"]) == ("report", {"state": "ready"})


def test_repeated_definition_and_reference() -> None:
    """The same definition and a reference to a declared tool change nothing."""
    motor = MotorStub()
    declarada = {**{k: v for k, v in REPORT.items() if k != "eager_input_streaming"}, "defer_loading": True}
    mensagem(motor, tools=[READ, declarada], messages=com_sistema(definicao(REPORT), definicao(REPORT), referencia("report")))
    assert nomes(motor.ultimo_pedido) == ["Read", "report"]


def test_invalid_additions() -> None:
    """Different definition, unknown reference, removal and unsupported forms are refused, even with `none`."""
    def bandeira(padrao) -> dict:
        """Build a tool whose schema has a default, to tell `true` from `1`."""
        return {"name": "flag", "input_schema": {"type": "object", "properties": {"on": {"default": padrao}}}}

    def bloco(dados) -> dict:
        """Build a `system` message with one block."""
        return {"role": "system", "content": [dados]}

    casos = [
        ([READ], definicao({**READ, "description": "Other."}), "different definition"),
        ([bandeira(True)], definicao(bandeira(1)), "different definition"),
        ([READ], referencia("report"), "tool.name"),
        ([READ], bloco({"type": "tool_removal", "tool": {"type": "tool_reference", "name": "Read"}}), "tool_removal"),
        ([READ], bloco({"type": "tool_addition"}), "tool: required"),
        ([READ], bloco({"type": "tool_addition", "tool": {"type": "mcp_toolset_reference"}}), "tool.type"),
        ([READ], definicao({"name": "Bare"}), "input_schema"),
        ([READ], definicao({"type": "mcp_toolset", "mcp_server_name": "calendar"}), "not supported"),
        ([READ], definicao({**REPORT, "name": "with space"}), "without spaces"),
        ([READ], definicao("Read"), "must be an object"),
    ]
    for tools, sistema, trecho in casos:
        for rota in (mensagem, contagem):
            for escolha in (None, {"type": "none"}):
                texto = erro_400(rota(tools=tools, tool_choice=escolha, messages=com_sistema(sistema)))
                assert trecho in texto and "messages.1.content" in texto


# Over HTTP


def test_over_http() -> None:
    """Stream, counting and error arrive whole through the server."""
    with servidor_no_ar(MotorStub(), RegistroFalso()) as servidor:
        cabecalhos = {"anthropic-version": "2023-06-01", "anthropic-beta": "x", "x-api-key": "any"}
        status, _, bruto = requisitar(servidor, "POST", MENSAGENS + "?beta=true", {**CORPO, "stream": True}, cabecalhos)
        lidos = eventos({"sse": [bloco + "\n\n" for bloco in bruto.decode().split("\n\n") if bloco]})
        assert status == 200 and lidos[0][0] == "message_start" and lidos[-1][0] == "message_stop"
        status, _, bruto = requisitar(servidor, "POST", CONTAGEM, CORPO)
        assert (status, json.loads(bruto)) == (200, {"input_tokens": 4})
        status, _, bruto = requisitar(servidor, "POST", MENSAGENS, {**CORPO, "max_tokens": 0})
        assert (status, json.loads(bruto)["error"]["type"]) == (400, "invalid_request_error")


def test_official_sdk() -> None:
    """The official client reads the answer, the stream and the count."""
    sdk = pytest.importorskip("anthropic")
    with servidor_no_ar(MotorStub(), RegistroFalso()) as servidor:
        cliente = sdk.Anthropic(base_url=f"http://127.0.0.1:{servidor.server_address[1]}", api_key="any")
        resposta = cliente.messages.create(**CORPO)
        assert (resposta.content[0].text, resposta.usage.cache_read_input_tokens) == ("Hello, world", 40)
        with cliente.messages.stream(**CORPO) as fluxo:
            assert "".join(fluxo.text_stream) == "Hello, world"
        assert cliente.messages.count_tokens(model=CORPO["model"], messages=CORPO["messages"]).input_tokens == 2
