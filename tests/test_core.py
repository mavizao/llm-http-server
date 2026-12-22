"""Tests of the HTTP core with a fake engine, and of the core with the real translators, registry and simulated engine.

@package tests.test_core
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import threading
import time

import pytest

from llm_http_server.contract import ErroTrocaModeloEmAndamento, PedidoInvalido
from llm_http_server.core.queue import FilaMultiplexada
from llm_http_server.core.streams import BLOCO_FIM_ACOMPANHAMENTO
from llm_http_server.metrics.registry import Registro
from llm_http_server.mock import MotorSimulado
from support import MotorFalso, RegistroFalso, requisitar, servidor_no_ar

ROTA_SSE = "/v1/messages/test"
ROTA_JSON = "/v1/test"


def _rota_sse(contexto: dict) -> dict:
    """Test route that streams the events of a generation, as a translator does."""

    def blocos():
        """Turn each event into an SSE block."""
        geracao = contexto["motor"].gerar({"id": (contexto["corpo"] or {}).get("id", "x"), "mensagens": []})
        try:
            for evento in geracao:
                yield f"event: {evento['tipo']}\ndata: {json.dumps(evento)}\n\n"
        finally:
            geracao.close()

    return {"status": 200, "cabecalhos": {}, "sse": blocos()}


def _rota_json(contexto: dict) -> dict:
    """Test route that consumes a whole generation."""
    identificador = contexto["corpo"]["id"]
    texto = "".join(e.get("delta", "") for e in contexto["motor"].gerar({"id": identificador, "mensagens": []}))
    return {"status": 200, "cabecalhos": {}, "json": {"id": identificador, "texto": texto}}


def _rota_quebrada(contexto: dict) -> dict:
    """Test route that always fails."""
    raise RuntimeError("broke")


@pytest.fixture
def nucleo(tmp_path):
    """Server with a fake engine, test routes and a temporary page folder."""
    ui = tmp_path / "ui"
    for nome, conteudo in {"dashboard/index.html": "<h1>dashboard {{BRAND_NAME}}</h1>", "chat/index.html": "<h1>chat</h1>",
                           "dashboard/app.js": "console.log(1)"}.items():
        arquivo = ui / nome
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_text(conteudo, encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    motor, registro = MotorFalso(), RegistroFalso()
    with servidor_no_ar(motor, registro, pasta_ui=str(ui)) as servidor:
        servidor.rotas.registrar("POST", ROTA_SSE, _rota_sse)
        servidor.rotas.registrar("POST", ROTA_JSON, _rota_json)
        servidor.rotas.registrar("POST", "/v1/broken", _rota_quebrada)
        yield servidor, motor, registro


def test_state_history_and_requests(nucleo):
    """The JSON routes of the dashboard answer, and refuse an invalid window or limit."""
    servidor, _, _ = nucleo
    status, cabecalhos, corpo = requisitar(servidor, "GET", "/api/estado")
    assert status == 200 and cabecalhos["content-type"].startswith("application/json")
    estado = json.loads(corpo)
    assert (estado["queue"], estado["state"], estado["model"]) == (0, "idle", "test-model")
    status, _, corpo = requisitar(servidor, "GET", "/api/historico?janela=6h")
    assert (status, json.loads(corpo)["janela"]) == (200, "6h")
    assert requisitar(servidor, "GET", "/api/historico?janela=2h")[0] == 400
    status, _, corpo = requisitar(servidor, "GET", "/api/requisicoes?limite=5")
    assert (status, json.loads(corpo)) == (200, [])
    assert requisitar(servidor, "GET", "/api/requisicoes?limite=abc")[0] == 400


def test_errors_use_the_format_of_the_api(nucleo):
    """400, 404, 405 and 500 come in the Anthropic, OpenAI and dashboard formats."""
    servidor, _, _ = nucleo
    status, _, corpo = requisitar(servidor, "POST", "/v1/messages", cru=b"{not json")
    assert (status, json.loads(corpo)["type"], json.loads(corpo)["error"]["type"]) == (400, "error",
                                                                                      "invalid_request_error")
    status, cabecalhos, corpo = requisitar(servidor, "GET", ROTA_JSON)
    assert (status, cabecalhos["allow"]) == (405, "POST") and "message" in json.loads(corpo)["error"]
    status, _, corpo = requisitar(servidor, "POST", "/v1/broken", corpo={})
    assert (status, json.loads(corpo)["error"]["type"]) == (500, "server_error")
    status, _, corpo = requisitar(servidor, "GET", "/api/nothing")
    assert (status, list(json.loads(corpo))) == (404, ["error"])


def test_cors_only_for_loopback(nucleo):
    """A loopback origin gets the CORS headers and the preflight; another origin does not."""
    servidor, _, _ = nucleo
    _, cabecalhos, _ = requisitar(servidor, "GET", "/api/estado", cabecalhos={"Origin": "http://localhost:5173"})
    assert cabecalhos["access-control-allow-origin"] == "http://localhost:5173"
    _, cabecalhos, _ = requisitar(servidor, "GET", "/api/estado", cabecalhos={"Origin": "http://example.com"})
    assert "access-control-allow-origin" not in cabecalhos
    status, cabecalhos, _ = requisitar(servidor, "OPTIONS", "/v1/messages", cabecalhos={
        "Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-api-key"})
    assert (status, cabecalhos["access-control-allow-headers"]) == (204, "content-type,x-api-key")
    assert "POST" in cabecalhos["access-control-allow-methods"]


def test_pages_and_static_files(nucleo):
    """Pages carry the brand, scripts carry their MIME type and no path leaves the folder."""
    servidor, _, _ = nucleo
    status, cabecalhos, corpo = requisitar(servidor, "GET", "/")
    assert (status, corpo, cabecalhos["content-type"]) == (200, b"<h1>dashboard TESTBRAND</h1>",
                                                          "text/html; charset=utf-8")
    assert requisitar(servidor, "GET", "/chat")[2] == b"<h1>chat</h1>"
    status, cabecalhos, _ = requisitar(servidor, "GET", "/static/dashboard/app.js")
    assert (status, cabecalhos["content-type"]) == (200, "text/javascript; charset=utf-8")
    for ataque in ("/static/../secret.txt", "/static/%2e%2e/secret.txt", "/static/..%5csecret.txt",
                   "/static/%2e%2e%2fsecret.txt", "/static/dashboard", "/static/none.js"):
        assert requisitar(servidor, "GET", ataque)[0] == 404, ataque


def test_sse_is_sent_event_by_event(nucleo):
    """The first event arrives long before the generation ends, and the request is recorded."""
    servidor, motor, registro = nucleo
    motor.atraso_s = 0.3
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
    inicio = time.monotonic()
    conexao.request("POST", ROTA_SSE, body=json.dumps({"id": "sse1"}))
    resposta = conexao.getresponse()
    assert resposta.getheader("Content-Type") == "text/event-stream; charset=utf-8"
    assert resposta.readline() == b"event: inicio\n"
    assert time.monotonic() - inicio < 0.25
    resto = resposta.read().decode()
    conexao.close()
    assert resto.count("event: texto") == 3 and "event: fim" in resto
    linha = registro.linhas[-1]
    assert (linha["status"], linha["id"], linha["tok_s"]) == (200, "sse1", 45.0)
    assert ("decode_tok_s", 45.0) in registro.publicados


def _abrir_metricas(servidor):
    """Open the metrics stream and return (connection, response, function that reads one event)."""
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
    conexao.request("GET", "/api/metricas")
    resposta = conexao.getresponse()

    def ler_evento() -> dict:
        """Read the data of the next event."""
        while not (linha := resposta.readline().decode()).startswith("data: "):
            pass
        return json.loads(linha[6:])

    return conexao, resposta, ler_evento


def test_metrics_stream(nucleo):
    """The stream sends one event per interval, with the public keys."""
    servidor, _, _ = nucleo
    conexao, _, ler_evento = _abrir_metricas(servidor)
    primeiro, segundo = ler_evento(), ler_evento()
    conexao.close()
    assert set(primeiro) == {"snapshot", "state", "token_ratio", "uptime_s", "live_throughput"}
    assert (primeiro["live_throughput"]["total"], primeiro["live_throughput"]["requests"]) == ([], [])
    assert segundo["uptime_s"] > primeiro["uptime_s"] >= 0
    assert segundo["state"]["queue"] == 0


def test_open_metrics_stream_does_not_hold_the_stop(nucleo):
    """Stopping with the dashboard open sends the last event and ends quickly."""
    servidor, _, _ = nucleo
    conexao, resposta, ler_evento = _abrir_metricas(servidor)
    ler_evento()
    inicio = time.monotonic()
    servidor.parar()
    assert time.monotonic() - inicio < 2.0
    assert resposta.read().decode().endswith(BLOCO_FIM_ACOMPANHAMENTO)
    conexao.close()
    assert servidor.acompanhamentos.abertos() == 0
    threading.Thread(target=servidor.serve_forever, daemon=True).start()  # the fixture stops it again


def test_two_requests_take_turns(nucleo):
    """With one slot, the second request waits for the first and the queue metric follows it."""
    servidor, motor, registro = nucleo
    motor.atraso_s = 0.15
    resultados = {}

    def enviar(identificador: str) -> None:
        """Send a request and keep the answer."""
        resultados[identificador] = requisitar(servidor, "POST", ROTA_JSON, corpo={"id": identificador})

    primeira, segunda = (threading.Thread(target=enviar, args=(nome,)) for nome in "ab")
    primeira.start()
    time.sleep(0.1)
    segunda.start()
    time.sleep(0.1)
    assert json.loads(requisitar(servidor, "GET", "/api/estado")[2])["queue"] == 1
    primeira.join(10)
    segunda.join(10)
    assert (motor.max_ativos, motor.ordem) == (1, ["a", "b"])
    assert json.loads(resultados["b"][2])["texto"] == "t0 t1 t2 "
    assert [valor for nome, valor in registro.publicados if nome == "fila"][-2:] == [1.0, 0.0]
    assert [linha["status"] for linha in registro.linhas] == [200, 200]


def test_disconnection_cancels_the_generation(nucleo):
    """A client that leaves in the middle closes the generation, and the next request is served."""
    servidor, motor, registro = nucleo
    motor.eventos_texto, motor.atraso_s = 200, 0.02
    cliente = socket.create_connection(("127.0.0.1", servidor.server_address[1]), timeout=10)
    corpo = json.dumps({"id": "cancel"}).encode()
    cliente.sendall(f"POST {ROTA_SSE} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(corpo)}\r\n\r\n".encode() + corpo)
    recebido = b""
    while b"event: texto" not in recebido:
        recebido += cliente.recv(4096)
    cliente.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
    cliente.close()
    limite = time.monotonic() + 5
    while not registro.linhas and time.monotonic() < limite:
        time.sleep(0.02)
    assert motor.fechados == ["cancel"]
    assert (registro.linhas[-1]["status"], registro.linhas[-1]["motivo"]) == (499, "cancelada")
    motor.eventos_texto = 1
    status, _, corpo = requisitar(servidor, "POST", ROTA_JSON, corpo={"id": "next"})
    assert (status, json.loads(corpo)["texto"]) == (200, "t0 ")


@pytest.fixture
def integrado(tmp_path):
    """Server with the simulated engine, the translators and a registry on disk."""
    registro = Registro(str(tmp_path / "metrics.sqlite"), gravacao_automatica=False)
    motor = MotorSimulado(escala_tempo=0.0)
    with servidor_no_ar(motor, registro) as servidor:
        yield servidor, motor, registro
    registro.fechar()


def test_translators_through_the_core(integrado):
    """An Anthropic stream and an OpenAI answer go through the core and are recorded."""
    servidor, _, registro = integrado
    mensagens = [{"role": "user", "content": "Hello"}]
    status, _, corpo = requisitar(servidor, "POST", "/v1/messages",
                                  corpo={"model": "m", "max_tokens": 16, "stream": True, "messages": mensagens})
    assert status == 200 and b"event: message_start" in corpo and b"event: message_stop" in corpo
    status, _, corpo = requisitar(servidor, "POST", "/v1/chat/completions",
                                  corpo={"model": "m", "max_tokens": 16, "messages": mensagens})
    assert (status, json.loads(corpo)["object"]) == (200, "chat.completion")
    assert [linha["status"] for linha in registro.requisicoes(10)] == [200, 200]


CHAMADA = "<tool_call>\n<function=read>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
CORPO_FERRAMENTA = {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "Hello"}],
                    "tools": [{"name": "read", "input_schema": {"type": "object",
                                                                "properties": {"n": {"type": "integer"}}}}]}


def _postar(servidor, caminho: str, corpo: dict) -> dict:
    """Post JSON, check the 200 and return the decoded body."""
    status, _, dados = requisitar(servidor, "POST", caminho, corpo=corpo)
    assert status == 200, dados
    return json.loads(dados)


def test_tools_through_the_core(integrado):
    """A valid call, a malformed call and the token count with tools reach the registry with their diagnostics."""
    servidor, motor, registro = integrado
    motor.resposta_fixa = CHAMADA
    assert _postar(servidor, "/v1/messages", CORPO_FERRAMENTA)["stop_reason"] == "tool_use"
    motor.resposta_fixa = CHAMADA.replace("=read", "=other")
    assert _postar(servidor, "/v1/messages", CORPO_FERRAMENTA)["stop_reason"] == "end_turn"
    sem_ferramentas = {k: v for k, v in CORPO_FERRAMENTA.items() if k != "tools"}
    assert (_postar(servidor, "/v1/messages/count_tokens", CORPO_FERRAMENTA)["input_tokens"]
            > _postar(servidor, "/v1/messages/count_tokens", sem_ferramentas)["input_tokens"])
    linhas = registro.requisicoes(10)
    assert [linha["motivo"] for linha in linhas] == ["fim_turno", "chamada"]
    assert "unknown function" in linhas[0]["diagnostico_ferramentas"][0]
    assert "diagnostico_ferramentas" not in linhas[1]


def test_diagnostics_never_have_generated_values(integrado):
    """The recorded diagnostics have names and reasons, never a value the model generated."""
    servidor, motor, registro = integrado
    motor.resposta_fixa = CHAMADA.replace("\n1\n", "\nuser-SECRET\n")
    assert _postar(servidor, "/v1/messages", CORPO_FERRAMENTA)["stop_reason"] == "end_turn"
    motor.resposta_fixa = CHAMADA + "\n" + CHAMADA.replace("\n1\n", "\n2\n")
    resposta = _postar(servidor, "/v1/messages",
                       dict(CORPO_FERRAMENTA, tool_choice={"type": "auto", "disable_parallel_tool_use": True}))
    assert [bloco["type"] for bloco in resposta["content"]] == ["tool_use"]
    linhas = registro.requisicoes(10)
    assert linhas[1]["diagnostico_ferramentas"] == ["parameter 'n' of function 'read': value is not integer"]
    assert "SECRET" not in json.dumps(linhas)
    assert "discarded" in linhas[0]["diagnostico_ferramentas"][0]


@pytest.mark.parametrize("evento, status", [
    ({"tipo": "erro", "mensagem": "limit", "pedido_invalido": True}, 400), ({"tipo": "erro", "mensagem": "down"}, 500)])
def test_queue_records_the_status_of_an_error(evento, status):
    """An `erro` with `pedido_invalido` is recorded as 400, any other as 500."""
    motor, registro = MotorFalso(), RegistroFalso()
    motor.gerar = lambda pedido: iter([evento])
    assert list(FilaMultiplexada(motor, registro).gerar({"id": "r1"})) == [evento]
    assert [(linha["status"], linha["motivo"]) for linha in registro.linhas] == [(status, "erro")]


def test_check_does_not_wait_for_a_turn():
    """The previous check runs with the engine busy; only a refusal is recorded."""
    motor, registro = MotorFalso(), RegistroFalso()
    fila = FilaMultiplexada(motor, registro)
    ocupada = fila.gerar({"id": "r0"})
    next(ocupada)
    fila.conferir_pedido({"id": "r1"})
    motor.recusa_previa = PedidoInvalido("contexto_excedido", "does not fit")
    with pytest.raises(PedidoInvalido):
        fila.conferir_pedido({"id": "r2"})
    ocupada.close()
    assert [(linha["id"], linha["status"], linha["prompt"]) for linha in registro.linhas] == [("r2", 400, 0),
                                                                                             ("r0", 499, 10)]


def test_reserved_queue_blocks_generations():
    """A reserved queue refuses the check and the generation until it is released."""
    fila = FilaMultiplexada(MotorFalso(eventos_texto=0), RegistroFalso())
    assert fila.reservar_troca() and not fila.reservar_troca()
    with pytest.raises(ErroTrocaModeloEmAndamento):
        fila.conferir_pedido({"id": "blocked"})
    eventos = list(fila.gerar({"id": "blocked"}))
    assert [evento["tipo"] for evento in eventos] == ["erro"] and eventos[0]["troca_modelo"] is True
    fila.liberar_troca()
    assert list(fila.gerar({"id": "free"}))[-1]["tipo"] == "fim"
