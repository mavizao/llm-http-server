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

from llm_http_server.contract import ModelSwitchInProgress, InvalidRequest
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.core.security import Policy
from llm_http_server.core.streams import FOLLOW_END_BLOCK
from llm_http_server.metrics.registry import Registry
from llm_http_server.mock import SimulatedEngine
from support import FakeEngine, FakeRegistry, http_request, running_server

SSE_ROUTE = "/v1/messages/test"
JSON_ROUTE = "/v1/test"


def _sse_route(context: dict) -> dict:
    """Test route that streams the events of a generation, as a translator does."""

    def blocks():
        """Turn each event into an SSE block."""
        generation = context["engine"].generate({"id": (context["body"] or {}).get("id", "x"), "messages": []})
        try:
            for event in generation:
                yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        finally:
            generation.close()

    return {"status": 200, "headers": {}, "sse": blocks()}


def _json_route(context: dict) -> dict:
    """Test route that consumes a whole generation."""
    identifier = context["body"]["id"]
    text = "".join(e.get("delta", "") for e in context["engine"].generate({"id": identifier, "messages": []}))
    return {"status": 200, "headers": {}, "json": {"id": identifier, "text": text}}


def _broken_route(context: dict) -> dict:
    """Test route that always fails."""
    raise RuntimeError("broke")


@pytest.fixture
def core(tmp_path):
    """Server with a fake engine, test routes and a temporary page folder."""
    ui = tmp_path / "ui"
    for name, content in {"dashboard/index.html": "<h1>dashboard {{BRAND_NAME}}</h1>", "chat/index.html": "<h1>chat</h1>",
                          "dashboard/app.js": "console.log(1)"}.items():
        file = ui / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    engine, registry = FakeEngine(), FakeRegistry()
    with running_server(engine, registry, ui_folder=str(ui)) as server:
        server.routes.register("POST", SSE_ROUTE, _sse_route)
        server.routes.register("POST", JSON_ROUTE, _json_route)
        server.routes.register("POST", "/v1/broken", _broken_route)
        yield server, engine, registry


def test_state_history_and_requests(core):
    """The JSON routes of the dashboard answer, and refuse an invalid window or limit."""
    server, _, _ = core
    status, headers, body = http_request(server, "GET", "/api/state")
    assert status == 200 and headers["content-type"].startswith("application/json")
    state = json.loads(body)
    assert (state["queue"], state["state"], state["model"]) == (0, "idle", "test-model")
    status, _, body = http_request(server, "GET", "/api/history?window=6h")
    assert (status, json.loads(body)["window"]) == (200, "6h")
    assert http_request(server, "GET", "/api/history?window=2h")[0] == 400
    status, _, body = http_request(server, "GET", "/api/requests?limit=5")
    assert (status, json.loads(body)) == (200, [])
    assert http_request(server, "GET", "/api/requests?limit=abc")[0] == 400


def test_errors_use_the_format_of_the_api(core):
    """400, 404, 405 and 500 come in the Anthropic, OpenAI and dashboard formats."""
    server, _, _ = core
    status, _, body = http_request(server, "POST", "/v1/messages", raw=b"{not json")
    assert (status, json.loads(body)["type"], json.loads(body)["error"]["type"]) == (400, "error",
                                                                                     "invalid_request_error")
    status, headers, body = http_request(server, "GET", JSON_ROUTE)
    assert (status, headers["allow"]) == (405, "POST") and "message" in json.loads(body)["error"]
    status, _, body = http_request(server, "POST", "/v1/broken", body={})
    assert (status, json.loads(body)["error"]["type"]) == (500, "server_error")
    status, _, body = http_request(server, "GET", "/api/nothing")
    assert (status, list(json.loads(body))) == (404, ["error"])


def test_cors_only_for_loopback(core):
    """A loopback origin gets the CORS headers and the preflight; another origin does not."""
    server, _, _ = core
    _, headers, _ = http_request(server, "GET", "/api/state", headers={"Origin": "http://localhost:5173"})
    assert headers["access-control-allow-origin"] == "http://localhost:5173"
    _, headers, _ = http_request(server, "GET", "/api/state", headers={"Origin": "http://example.com"})
    assert "access-control-allow-origin" not in headers
    status, headers, _ = http_request(server, "OPTIONS", "/v1/messages", headers={
        "Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-api-key"})
    assert (status, headers["access-control-allow-headers"]) == (204, "content-type,x-api-key")
    assert "POST" in headers["access-control-allow-methods"]


def test_pages_and_static_files(core):
    """Pages carry the brand, scripts carry their MIME type and no path leaves the folder."""
    server, _, _ = core
    status, headers, body = http_request(server, "GET", "/")
    assert (status, body, headers["content-type"]) == (200, b"<h1>dashboard TESTBRAND</h1>",
                                                       "text/html; charset=utf-8")
    assert http_request(server, "GET", "/chat")[2] == b"<h1>chat</h1>"
    status, headers, _ = http_request(server, "GET", "/static/dashboard/app.js")
    assert (status, headers["content-type"]) == (200, "text/javascript; charset=utf-8")
    for attack in ("/static/../secret.txt", "/static/%2e%2e/secret.txt", "/static/..%5csecret.txt",
                   "/static/%2e%2e%2fsecret.txt", "/static/dashboard", "/static/none.js"):
        assert http_request(server, "GET", attack)[0] == 404, attack


def test_sse_is_sent_event_by_event(core):
    """The first event arrives long before the generation ends, and the request is recorded."""
    server, engine, registry = core
    engine.delay_s = 0.3
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    start_time = time.monotonic()
    connection.request("POST", SSE_ROUTE, body=json.dumps({"id": "sse1"}))
    response = connection.getresponse()
    assert response.getheader("Content-Type") == "text/event-stream; charset=utf-8"
    assert response.readline() == b"event: start\n"
    assert time.monotonic() - start_time < 0.25
    rest = response.read().decode()
    connection.close()
    assert rest.count("event: text") == 3 and "event: end" in rest
    row = registry.rows[-1]
    assert (row["status"], row["id"], row["tok_s"]) == (200, "sse1", 45.0)
    assert ("decode_tok_s", 45.0) in registry.published


def _open_metrics(server):
    """Open the metrics stream and return (connection, response, function that reads one event)."""
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    connection.request("GET", "/api/metrics")
    response = connection.getresponse()

    def read_event() -> dict:
        """Read the data of the next event."""
        while not (row := response.readline().decode()).startswith("data: "):
            pass
        return json.loads(row[6:])

    return connection, response, read_event


def test_metrics_stream(core):
    """The stream sends one event per interval, with the public keys."""
    server, _, _ = core
    connection, _, read_event = _open_metrics(server)
    first, second = read_event(), read_event()
    connection.close()
    assert set(first) == {"snapshot", "state", "token_ratio", "uptime_s", "live_throughput"}
    assert (first["live_throughput"]["total"], first["live_throughput"]["requests"]) == ([], [])
    assert second["uptime_s"] > first["uptime_s"] >= 0
    assert second["state"]["queue"] == 0


def test_open_metrics_stream_does_not_hold_the_stop(core):
    """Stopping with the dashboard open sends the last event and ends quickly."""
    server, _, _ = core
    connection, response, read_event = _open_metrics(server)
    read_event()
    start_time = time.monotonic()
    server.stop()
    assert time.monotonic() - start_time < 2.0
    assert response.read().decode().endswith(FOLLOW_END_BLOCK)
    connection.close()
    assert server.follow_streams.open_count() == 0
    threading.Thread(target=server.serve_forever, daemon=True).start()  # the fixture stops it again


def test_two_requests_take_turns(core):
    """With one slot, the second request waits for the first and the queue metric follows it."""
    server, engine, registry = core
    engine.delay_s = 0.15
    results = {}

    def send(identifier: str) -> None:
        """Send a request and keep the answer."""
        results[identifier] = http_request(server, "POST", JSON_ROUTE, body={"id": identifier})

    first_one, second_one = (threading.Thread(target=send, args=(name,)) for name in "ab")
    first_one.start()
    time.sleep(0.1)
    second_one.start()
    time.sleep(0.1)
    assert json.loads(http_request(server, "GET", "/api/state")[2])["queue"] == 1
    first_one.join(10)
    second_one.join(10)
    assert (engine.max_active, engine.order) == (1, ["a", "b"])
    assert json.loads(results["b"][2])["text"] == "t0 t1 t2 "
    assert [value for name, value in registry.published if name == "queue"][-2:] == [1.0, 0.0]
    assert [row["status"] for row in registry.rows] == [200, 200]


def test_disconnection_cancels_the_generation(core):
    """A client that leaves in the middle closes the generation, and the next request is served."""
    server, engine, registry = core
    engine.text_events, engine.delay_s = 200, 0.02
    client = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    body = json.dumps({"id": "cancel"}).encode()
    client.sendall(f"POST {SSE_ROUTE} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    received = b""
    while b"event: text" not in received:
        received += client.recv(4096)
    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
    client.close()
    limit = time.monotonic() + 5
    while not registry.rows and time.monotonic() < limit:
        time.sleep(0.02)
    assert engine.closed_ids == ["cancel"]
    assert (registry.rows[-1]["status"], registry.rows[-1]["reason"]) == (499, "cancelled")
    engine.text_events = 1
    status, _, body = http_request(server, "POST", JSON_ROUTE, body={"id": "next"})
    assert (status, json.loads(body)["text"]) == (200, "t0 ")


@pytest.mark.parametrize(('caminho', 'corpo'), [
    ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Hello'}]}),
    ('/v1/completions', {'prompt': 'Hello'}),
    ('/v1/messages', {'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'Hello'}]}),
    ('/v1/responses', {'input': 'Hello'}),
])
def test_transmissao_desconectada_sai_da_fila(core, caminho, corpo):
    """Drop a disconnected stream before the occupied slot becomes available."""
    servidor, motor, registro = core
    vaga = servidor.engine.admit({'id': 'occupied', 'messages': []})
    try:
        dados = json.dumps({'model': 'm', 'stream': True, **corpo}).encode()
        with socket.create_connection(('127.0.0.1', servidor.server_address[1]), timeout=5) as cliente:
            cliente.sendall(f'POST {caminho} HTTP/1.1\r\nHost: localhost\r\n'
                            f'Content-Length: {len(dados)}\r\n\r\n'.encode() + dados)
            limite = time.monotonic() + 5
            while servidor.engine.state()['queue'] != 1 and time.monotonic() < limite:
                time.sleep(0.02)
            assert servidor.engine.state()['queue'] == 1
        limite = time.monotonic() + 5
        while not registro.rows and time.monotonic() < limite:
            time.sleep(0.02)
        assert [(linha['status'], linha['reason']) for linha in registro.rows] == [(499, 'cancelled')]
        assert servidor.engine.state()['queue'] == 0 and not motor.order
    finally:
        vaga.close()


def test_prompt_substitui_apenas_substitutos_isolados(core, monkeypatch):
    """Repair broken prompt prose without changing a pair or a literal backslash escape."""
    servidor, motor, _ = core
    pedidos = []
    monkeypatch.setattr(motor, 'check_request', pedidos.append)
    corpo = {'model': 'm', 'messages': [{'role': 'user', 'content': [
        {'type': 'text', 'text': '\ud83d😀\udfff literal: ' + r'\ud83d'},
    ]}]}
    assert http_request(servidor, 'POST', '/v1/chat/completions', body=corpo)[0] == 200
    assert pedidos[-1]['messages'][0]['content'] == '�😀� literal: ' + r'\ud83d'


def test_argumentos_preservam_chaves_e_valores_validos(core, monkeypatch):
    """Keep Unicode keys and values and literal escapes in nested tool arguments."""
    servidor, motor, _ = core
    pedidos = []
    monkeypatch.setattr(motor, 'check_request', pedidos.append)
    argumentos = {'😀': ['�', r'\ud800', {'texto': 'ação'}]}
    corpo = {'model': 'm', 'messages': [
        {'role': 'user', 'content': 'Hello'},
        {'role': 'assistant', 'tool_calls': [
            {'id': 'call_1', 'function': {'name': 'read', 'arguments': json.dumps(argumentos)}},
        ]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Done'},
    ]}
    assert http_request(servidor, 'POST', '/v1/chat/completions', body=corpo)[0] == 200
    assert pedidos[-1]['messages'][1]['tool_calls'][0]['arguments'] == argumentos


@pytest.mark.parametrize(('caminho', 'corpo'), [
    ('/v1/messages', {'max_tokens': 16, 'messages': [{'role': 'assistant', 'content': [
        {'type': 'tool_use', 'name': 'read', 'id': 'call_1', 'input': {'nested': [{'text': '\ud800'}]}},
    ]}]}),
    ('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Hello', '\ud800': 1}]}),
    ('/v1/chat/completions', {'messages': [{'role': 'assistant', 'tool_calls': [
        {'id': 'call_1', 'function': {'name': 'read', 'arguments': r'{"\ud800": "value"}'}},
    ]}]}),
    ('/v1/responses', {'input': [{'type': 'function_call', 'call_id': 'call_1', 'name': 'read',
                                 'arguments': r'{"nested": ["\uDFFF"]}'}]}),
])
def test_dados_estruturados_rejeitam_substitutos_isolados(core, caminho, corpo):
    """Reject malformed keys and nested arguments explicitly, even inside JSON strings."""
    servidor, motor, _ = core
    status, _, resposta = http_request(servidor, 'POST', caminho, body={'model': 'm', **corpo})
    assert status == 400
    assert 'invalid Unicode' in json.loads(resposta)['error']['message']
    assert not motor.order


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
def test_historico_anthropic_preserva_argumento_integral(core, monkeypatch, perfil):
    """An integral JSON decimal in a historical tool input reaches the engine exactly."""
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    servidor, motor, _ = core
    pedidos = []
    monkeypatch.setattr(motor, 'check_request', pedidos.append)
    corpo = {'model': 'm', 'max_tokens': 16, 'messages': [
        {'role': 'user', 'content': 'Hello'},
        {'role': 'assistant', 'content': [
            {'type': 'tool_use', 'id': 'call_1', 'name': 'read', 'input': {'nested': ['NUMBER']}},
        ]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'call_1', 'content': 'Done'}]},
    ]}
    dados = json.dumps(corpo).encode().replace(b'"NUMBER"', b'9007199254740993.0')
    status, _, resposta = http_request(servidor, 'POST', '/v1/messages', raw=dados)
    assert status == 200, resposta
    assert pedidos[-1]['messages'][1]['tool_calls'][0]['arguments'] == {'nested': [9007199254740993]}
    dados = dados.replace(b'9007199254740993.0', b'0.10000000000000001')
    status, _, resposta = http_request(servidor, 'POST', '/v1/messages', raw=dados)
    assert status == 400
    assert 'lossy numeric value in historical tool input' in json.loads(resposta)['error']['message']


@pytest.mark.parametrize('caminho', ['/v1/chat/completions', '/v1/responses'])
@pytest.mark.parametrize(('argumentos', 'motivo'), [
    (r'{"nested": [{"destino": "A", "desti\u006eo": "B"}]}', 'duplicate JSON keys'),
    ('{"n": 9007199254740993.0}', 'lose precision'),
    ('{"n": 1000000000000000100.0}', 'lose precision'),
])
def test_historico_openai_rejeita_argumentos_com_perda(core, caminho, argumentos, motivo):
    """Both APIs reject lossy history before the call can reach the engine."""
    servidor, motor, _ = core
    if caminho == '/v1/chat/completions':
        dados = {'messages': [
            {'role': 'user', 'content': 'Hello'},
            {'role': 'assistant', 'tool_calls': [
                {'id': 'call_1', 'function': {'name': 'read', 'arguments': argumentos}},
            ]},
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'Done'},
        ]}
        campo = 'messages[1].tool_calls[0].function.arguments'
    else:
        dados = {'input': [
            {'role': 'user', 'content': 'Hello'},
            {'type': 'function_call', 'call_id': 'call_1', 'name': 'read', 'arguments': argumentos},
            {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'Done'},
        ]}
        campo = 'input[1].arguments'
    status, _, resposta = http_request(servidor, 'POST', caminho, body={'model': 'm', **dados})
    assert status == 400, resposta
    erro = json.loads(resposta)['error']
    assert erro['param'] == campo and motivo in erro['message']
    assert not motor.order


@pytest.mark.parametrize('token', [None, 'test-token'])
def test_health_oculta_erro_de_estado_sem_autenticacao(monkeypatch, token):
    """Only callers allowed to see model details receive the state exception."""
    motor = FakeEngine()
    detalhe = '/private/test-model/weights'

    def falhar():
        raise RuntimeError(detalhe)

    with running_server(motor, FakeRegistry(), policy=Policy.create('127.0.0.1', token=token)) as servidor:
        monkeypatch.setattr(motor, 'state', falhar)
        status, _, resposta = http_request(servidor, 'GET', '/health')
        assert status == 503 and json.loads(resposta)['error']['code'] == 'engine_unavailable'
        assert (detalhe.encode() in resposta) == (token is None)
        if token:
            status, _, resposta = http_request(servidor, 'GET', '/health',
                                               headers={'Authorization': f'Bearer {token}'})
            assert status == 503 and detalhe.encode() in resposta


@pytest.mark.parametrize('transmissao', [False, True])
def test_responses_rejeita_numeros_nao_finitos_no_eco(core, transmissao):
    """A number overflowing a float returns a JSON error, not a broken JSON or SSE response."""
    servidor, motor, _ = core
    for campo, numero in [('max_tool_calls', b'1e400'), ('prompt_cache_key', b'{"nested": [-1e400]}')]:
        corpo = {'model': 'm', 'input': 'Hello', 'stream': transmissao, campo: 'NUMBER'}
        dados = json.dumps(corpo).encode().replace(b'"NUMBER"', numero)
        status, cabecalhos, resposta = http_request(servidor, 'POST', '/v1/responses', raw=dados)
        assert status == 400 and cabecalhos['content-type'].startswith('application/json')
        erro = json.loads(resposta)['error']
        assert erro['param'] == campo and 'finite numbers' in erro['message']
    assert not motor.order


@pytest.fixture
def integrated(tmp_path):
    """Server with the simulated engine, the translators and a registry on disk."""
    registry = Registry(str(tmp_path / "metrics.sqlite"), automatic_writes=False)
    engine = SimulatedEngine(time_scale=0.0)
    with running_server(engine, registry) as server:
        yield server, engine, registry
    registry.close()


def test_translators_through_the_core(integrated):
    """An Anthropic stream and an OpenAI answer go through the core and are recorded."""
    server, _, registry = integrated
    messages = [{"role": "user", "content": "Hello"}]
    status, _, body = http_request(server, "POST", "/v1/messages",
                                   body={"model": "m", "max_tokens": 16, "stream": True, "messages": messages})
    assert status == 200 and b"event: message_start" in body and b"event: message_stop" in body
    status, _, body = http_request(server, "POST", "/v1/chat/completions",
                                   body={"model": "m", "max_tokens": 16, "messages": messages})
    assert (status, json.loads(body)["object"]) == (200, "chat.completion")
    assert [row["status"] for row in registry.requests(10)] == [200, 200]


TOOL_CALL = "<tool_call>\n<function=read>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
TOOL_BODY = {"model": "m", "max_tokens": 512, "messages": [{"role": "user", "content": "Hello"}],
             "tools": [{"name": "read", "input_schema": {"type": "object",
                                                         "properties": {"n": {"type": "integer"}}}}]}


def test_tool_addition_preserva_precisao_do_const(integrated, monkeypatch):
    """A tool added in a system message keeps the exact numeric constraint."""
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', 'strict')
    servidor, motor, _ = integrated
    definicao = {'name': 'read', 'input_schema': {'type': 'object', 'properties': {'n': {'const': 'NUMBER'}}}}
    adicao = {'type': 'tool_addition', 'tool': {'type': 'tool_definition', 'definition': definicao}}
    corpo = {**TOOL_BODY, 'messages': [{'role': 'system', 'content': [adicao]}, *TOOL_BODY['messages']]}
    del corpo['tools']
    dados = json.dumps(corpo).encode().replace(b'"NUMBER"', b'9007199254740993.0')
    for argumento, esperado in [(9007199254740992, 422), (9007199254740993, 200)]:
        motor.fixed_answer = TOOL_CALL.replace('\n1\n', f'\n{argumento}\n')
        status, _, resposta = http_request(servidor, 'POST', '/v1/messages', raw=dados)
        assert status == esperado, resposta
        if status == 200:
            assert json.loads(resposta)['content'][-1]['input'] == {'n': argumento}


def _post(server, path: str, body: dict) -> dict:
    """Post JSON, check the 200 and return the decoded body."""
    status, _, data = http_request(server, "POST", path, body=body)
    assert status == 200, data
    return json.loads(data)


def test_tools_through_the_core(integrated):
    """A call, a call of an unknown tool and the token count with tools reach the registry with their diagnostics."""
    server, engine, registry = integrated
    engine.fixed_answer = TOOL_CALL
    assert _post(server, "/v1/messages", TOOL_BODY)["stop_reason"] == "tool_use"
    engine.fixed_answer = TOOL_CALL.replace("=read", "=other")
    assert _post(server, "/v1/messages", TOOL_BODY)["stop_reason"] == "tool_use"
    without_tools = {k: v for k, v in TOOL_BODY.items() if k != "tools"}
    assert (_post(server, "/v1/messages/count_tokens", TOOL_BODY)["input_tokens"]
            > _post(server, "/v1/messages/count_tokens", without_tools)["input_tokens"])
    rows = registry.requests(10)
    assert [row["reason"] for row in rows] == ["tool_call", "tool_call"]
    assert rows[0]['tool_diagnostics'] == ['unknown_function']
    assert "tool_diagnostics" not in rows[1]


def test_diagnostics_never_have_generated_values(integrated):
    """The recorded diagnostics have names and reasons, never a value the model generated."""
    server, engine, registry = integrated
    engine.fixed_answer = TOOL_CALL.replace("\n1\n", "\nuser-SECRET\n")
    status, _, data = http_request(server, 'POST', '/v1/messages', TOOL_BODY,
                                   headers={'anthropic-version': '2023-06-01'})
    assert status == 422 and b'SECRET' not in data
    engine.fixed_answer = TOOL_CALL + "\n" + TOOL_CALL.replace("\n1\n", "\n2\n")
    response = _post(server, "/v1/messages",
                     dict(TOOL_BODY, tool_choice={"type": "auto", "disable_parallel_tool_use": True}))
    assert [block["type"] for block in response["content"]] == ["tool_use"]
    rows = registry.requests(10)
    assert rows[1]['tool_diagnostics'] == ['invalid_argument_type']
    assert rows[1]['tool_recovery']['attempts'] == 2
    assert "SECRET" not in json.dumps(rows)
    assert rows[0]['tool_diagnostics'] == ['parallel_call_rejected']


@pytest.mark.parametrize("event, status", [
    ({"type": "error", "message": "limit", "invalid_request": True}, 400), ({"type": "error", "message": "down"}, 500)])
def test_queue_records_the_status_of_an_error(event, status):
    """An `error` with `invalid_request` is recorded as 400, any other as 500."""
    engine, registry = FakeEngine(), FakeRegistry()
    engine.generate = lambda request: iter([event])
    assert list(MultiplexedQueue(engine, registry).generate({"id": "r1"})) == [event]
    assert [(row["status"], row["reason"]) for row in registry.rows] == [(status, "error")]


def test_check_does_not_wait_for_a_turn():
    """The previous check runs with the engine busy; only a refusal is recorded."""
    engine, registry = FakeEngine(), FakeRegistry()
    queue = MultiplexedQueue(engine, registry)
    busy = queue.generate({"id": "r0"})
    next(busy)
    queue.check_request({"id": "r1"})
    engine.previous_refusal = InvalidRequest("context_exceeded", "does not fit")
    with pytest.raises(InvalidRequest):
        queue.check_request({"id": "r2"})
    busy.close()
    assert [(row["id"], row["status"], row["prompt"]) for row in registry.rows] == [("r2", 400, 0),
                                                                                    ("r0", 499, 10)]


def test_reserved_queue_blocks_generations():
    """A reserved queue refuses the check and the generation until it is released."""
    queue = MultiplexedQueue(FakeEngine(text_events=0), FakeRegistry())
    assert queue.reserve_switch() and not queue.reserve_switch()
    with pytest.raises(ModelSwitchInProgress):
        queue.check_request({"id": "blocked"})
    events = list(queue.generate({"id": "blocked"}))
    assert [event["type"] for event in events] == ["error"] and events[0]["model_switch"] is True
    queue.release_switch()
    assert list(queue.generate({"id": "free"}))[-1]["type"] == "end"
