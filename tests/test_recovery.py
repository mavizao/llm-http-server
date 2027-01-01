"""Recovery tests use inert, scripted event streams only."""
import json
import pytest
from llm_http_server.tools import parse_events, prepare_tools, politicas_ferramentas, perfil_ferramentas
from llm_http_server.core.queue import MultiplexedQueue
from support import FakeEngine, FakeRegistry, http_request, running_server

ESQUEMA = {'type': 'object', 'properties': {'id': {'type': 'integer'}, 'note': {'type': 'string'}}, 'required': ['id']}
FUNCAO = {'name': 'lookup', 'parameters': ESQUEMA}
FERRAMENTAS = [{'type': 'function', 'function': FUNCAO}]
INVALIDA = '[TOOL_CALLS]lookup[ARGS]{"note":"PRIVATE"}'
VALIDA = '[TOOL_CALLS]lookup[ARGS]{"id":42}'
PEDIDO = {'id': 'public', 'model': 'test-model', 'tools': FERRAMENTAS, 'max_tokens': 128,
          'messages': [{'role': 'user', 'content': 'Lookup 42.'}]}


@pytest.mark.parametrize('opcao,primeiro,segundo', [('--tool-policy', 'strict', 'recover'), ('--tool-retries', '1', '2')])
def test_opcoes_conflitantes(opcao, primeiro, segundo, capsys):
    from llm_http_server.__main__ import main
    with pytest.raises(SystemExit) as erro:
        main([opcao, primeiro, opcao, segundo])
    assert erro.value.code == 2 and 'conflicting values' in capsys.readouterr().err


@pytest.mark.parametrize('perfil,multipla', [('strict', False), ('strict', True), ('recover', True)])
@pytest.mark.parametrize('escolha', [{'type': 'required'}, {'type': 'specific', 'name': 'lookup'}])
@pytest.mark.parametrize('motivo', ['end_turn', 'max_tokens', 'stop_sequence'])
def test_obrigatoria_direta_sem_retry(monkeypatch, perfil, multipla, escolha, motivo):
    from llm_http_server.recovery import EscolhaMultipla
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    motor, registro = FakeEngine(), FakeRegistry()
    def gerar(pedido):
        motor.order.append(pedido['id'])
        yield {'type': 'start', 'id': pedido['id'], 'prompt_tokens': 32, 'reused_tokens': 0}
        yield {'type': 'text', 'delta': 'Plain text'}
        yield {'type': 'end', 'reason': motivo, 'output_tokens': 2}
    motor.generate = gerar
    pedido = dict(PEDIDO, tool_choice=escolha)
    fila = MultiplexedQueue(motor, registro)
    concluidas = []
    fila.set_on_finish(lambda ident, **dados: concluidas.append(ident))
    eventos = list(fila.generate(EscolhaMultipla(pedido) if multipla else pedido))
    assert concluidas == ['public']
    assert motor.order == ['public'] and 'tool_recovery' not in registro.rows[0]
    if motivo == 'end_turn':
        assert [e['type'] for e in eventos] == ['start', 'error']
        assert eventos[-1]['reason'] == 'invalid_tool_call' and registro.rows[0]['status'] == 422
    else:
        assert eventos[1]['delta'] == 'Plain text' and eventos[-1]['reason'] == motivo


@pytest.mark.parametrize('nome,extras,politicas', [
    ('compat', 0, (False, False)), ('strict', 0, (True, True)), ('recover', 1, (True, True)),
])
def test_perfis_explicitos(monkeypatch, nome, extras, politicas):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', nome)
    assert perfil_ferramentas() == (nome, extras) and politicas_ferramentas() == politicas
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '2')
    if nome == 'recover':
        assert perfil_ferramentas() == ('recover', 2)
    else:
        with pytest.raises(ValueError, match='LLM_HTTP_TOOL_RETRIES'):
            perfil_ferramentas()


@pytest.mark.parametrize('chave,valor,politicas', [
    ('LLM_HTTP_TOOL_VALIDATION', 'strict', (True, False)),
    ('LLM_HTTP_TOOL_ERROR_POLICY', 'error', (False, True)),
    ('LLM_HTTP_TOOL_VALIDATION', 'compat', (False, False)),
    ('LLM_HTTP_TOOL_ERROR_POLICY', 'compat', (False, False)),
])
def test_configuracao_individual(monkeypatch, chave, valor, politicas):
    monkeypatch.setenv(chave, valor)
    assert perfil_ferramentas() == ('individual', 0) and politicas_ferramentas() == politicas
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '1')
    with pytest.raises(ValueError, match='LLM_HTTP_TOOL_RETRIES'):
        perfil_ferramentas()


@pytest.mark.parametrize('nome', ['', 'individual', 'unknown'])
def test_perfil_invalido(monkeypatch, nome):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', nome)
    with pytest.raises(ValueError, match='LLM_HTTP_TOOL_POLICY'):
        politicas_ferramentas()


def test_perfil(monkeypatch):
    assert perfil_ferramentas() == ('recover', 1) and politicas_ferramentas() == (True, True)
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '2')
    assert perfil_ferramentas() == ('recover', 2)
    for valor in ('0', '3', '-1', 'abc'):
        monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', valor)
        with pytest.raises(ValueError):
            politicas_ferramentas()
    monkeypatch.delenv('LLM_HTTP_TOOL_RETRIES')
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', 'recover')
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'compat')
    with pytest.raises(ValueError):
        politicas_ferramentas()
    monkeypatch.delenv('LLM_HTTP_TOOL_POLICY')
    assert politicas_ferramentas() == (False, False)


@pytest.mark.parametrize('nome,geracoes,terminal', [
    (None, 2, 'end'), ('recover', 2, 'end'), ('strict', 1, 'error'), ('compat', 1, 'end'),
])
def test_perfil_na_fila(monkeypatch, nome, geracoes, terminal):
    if nome is not None:
        monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', nome)
    motor = Roteiro([INVALIDA, VALIDA])
    registro = FakeRegistry()
    eventos = list(MultiplexedQueue(motor, registro).generate(PEDIDO.copy()))
    assert len(motor.pedidos) == geracoes and len(registro.rows) == 1
    assert eventos[-1]['type'] == terminal
    if geracoes == 2:
        assert registro.rows[0]['tool_recovery']['recovered']
        assert 'PRIVATE' not in json.dumps(eventos)
    else:
        assert 'tool_recovery' not in registro.rows[0]
        assert registro.rows[0]['status'] == (422 if nome == 'strict' else 200)


def test_mencao_literal_sem_regeneracao():
    motor = Roteiro(['<tool_call>'])
    motor.formato = 'qwen'
    registro = FakeRegistry()
    eventos = list(MultiplexedQueue(motor, registro).generate(PEDIDO.copy()))
    assert ''.join(e.get('delta', '') for e in eventos) == '<tool_call>'
    assert len(motor.pedidos) == 1 and 'tool_recovery' not in registro.rows[0]


def test_coordenador():
    from llm_http_server.recovery import recuperar
    motor = Roteiro([INVALIDA, VALIDA])
    registro = {}
    eventos = list(recuperar(PEDIDO, motor, motor.generate, lambda: False, 1, registro))
    assert [e['type'] for e in eventos] == ['start', 'tool_call', 'end']
    assert eventos[-1]['output_tokens'] == 16 and registro['recovered']
    assert motor.pedidos[1]['max_tokens'] == 120 and 'PRIVATE' not in json.dumps(eventos)


@pytest.mark.parametrize('limite,restante', [(3, 0), (5, 2)])
def test_orcamento_compartilhado_por_tentativas(limite, restante):
    from llm_http_server.recovery import recuperar
    motor = Roteiro([INVALIDA, VALIDA])

    def abrir(pedido):
        for evento in motor.generate(pedido):
            if evento['type'] in ('error', 'end'):
                evento['metrics']['reasoning_tokens'] = 3 if len(motor.pedidos) == 1 else restante
            yield evento

    pedido = dict(PEDIDO, thinking_budget=limite)
    eventos = list(recuperar(pedido, motor, abrir, lambda: False, 1, {}))
    assert [p['thinking_budget'] for p in motor.pedidos] == [limite, restante]
    assert eventos[-1]['metrics']['reasoning_tokens'] == limite
    assert eventos[-1]['output_tokens'] == 16


class Roteiro(FakeEngine):
    def __init__(self, respostas):
        super().__init__()
        self.respostas = respostas
        self.formato = 'mistral'
        self.pedidos = []
        self.aberto = False

    def count_tokens(self, request):
        return 120 if len(request['messages']) > 1 or request.get('system') else 100

    def generate(self, request):
        assert not self.aberto
        self.aberto = True
        self.pedidos.append(request)
        numero = len(self.pedidos) - 1
        def fluxo():
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': self.count_tokens(request), 'reused_tokens': 0}
            valor = self.respostas[numero]
            if isinstance(valor, list):
                yield from valor
            else:
                for letra in valor:
                    yield {'type': 'text', 'delta': letra}
            yield {'type': 'end', 'reason': 'end_turn', 'output_tokens': 8, 'metrics': {},
                   'real_engine': {'reused_tokens': 90 + numero}}
        try:
            yield from parse_events(fluxo(), prepare_tools(request, self.formato), False, self.formato)
        finally:
            self.aberto = False


@pytest.mark.parametrize('respostas,limite,quantidade', [
    ([INVALIDA, VALIDA], 128, 2), ([INVALIDA], 39, 1), ([INVALIDA, INVALIDA], 128, 2),
    ([INVALIDA + VALIDA], 128, 1), (['Prose. ' + INVALIDA], 128, 1), (['Plain text'], 128, 1),
    ([INVALIDA, '[TOOL_CALLS]lookup[ARGS]{', VALIDA], 128, 3),
])
def test_fila(monkeypatch, respostas, limite, quantidade):
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '2')
    motor = Roteiro(respostas)
    registro = FakeRegistry()
    fila = MultiplexedQueue(motor, registro)
    eventos = list(fila.generate(dict(PEDIDO, max_tokens=limite, seed=42, cache_prompt=False)))
    assert not motor.aberto and not fila.in_flight and len(motor.pedidos) == quantidade
    assert all(r['seed'] == 42 and not r['cache_prompt'] for r in motor.pedidos)
    assert len({r['id'] for r in motor.pedidos}) == quantidade
    assert len(registro.requests(10)) == 1 and eventos[-1]['output_tokens'] == 8 * quantidade
    assert [e['id'] for e in eventos if e['type'] == 'start'] == ['public']
    assert sum(e['type'] == 'tool_call' for e in eventos) == int(VALIDA in respostas[-1])
    assert 'PRIVATE' not in json.dumps(eventos) + json.dumps(registro.requests())
    if quantidade == 3:
        assert motor.pedidos[2]['messages'] == PEDIDO['messages'] and motor.pedidos[2]['max_tokens'] == 112


def test_cancelamento_preflight():
    motor = Roteiro([INVALIDA])
    registro = FakeRegistry()
    fila = MultiplexedQueue(motor, registro)
    geracao = fila.admit(PEDIDO)
    def contar(request):
        if request['id'] != 'public':
            geracao.cancel()
        return 100
    motor.count_tokens = contar
    assert [e['type'] for e in geracao] == ['start']
    geracao.close()
    assert len(motor.pedidos) == 1 and not fila.in_flight and registro.requests()[0]['status'] == 499


def corpo(rota, stream):
    dados = {'model': 'test-model', 'messages': PEDIDO['messages'], 'stream': stream, 'max_tokens': 128,
             'tools': FERRAMENTAS}
    if rota == 'messages':
        dados['tools'] = [{'name': 'lookup', 'input_schema': ESQUEMA}]
    if rota == 'responses':
        dados = {'model': 'test-model', 'input': 'Lookup 42.', 'stream': stream, 'max_output_tokens': 128,
                 'tools': [{'type': 'function', **FUNCAO}]}
    if rota == 'chat/completions' and stream:
        dados['stream_options'] = {'include_usage': True}
    return dados


@pytest.mark.parametrize('rota', ['chat/completions', 'responses', 'messages'])
@pytest.mark.parametrize('stream', [False, True])
def test_http(rota, stream):
    motor = Roteiro([INVALIDA, VALIDA, INVALIDA, INVALIDA])
    registro = FakeRegistry()
    with running_server(motor, registro) as servidor:
        for sucesso in (True, False):
            status, _, resposta = http_request(servidor, 'POST', '/v1/' + rota, corpo(rota, stream),
                                               headers={'anthropic-version': '2023-06-01'})
            assert status == (200 if sucesso or stream else 422), resposta
            assert b'PRIVATE' not in resposta and b'Please retry' not in resposta
            assert motor.pedidos[-1]['id'].encode() not in resposta
            if not sucesso:
                assert b'invalid tool call' in resposta
                if rota != 'responses':
                    assert b'lookup' not in resposta
                if stream:
                    assert b'response.completed' not in resposta and b'message_stop' not in resposta and b'[DONE]' not in resposta
                continue
            if stream:
                partes = [json.loads(l[6:]) for l in resposta.splitlines() if l.startswith(b'data: {')]
                if rota == 'responses':
                    assert sum(p['type'] == 'response.created' for p in partes) == 1
                    assert partes[-1]['type'] == 'response.completed'
                    doc = partes[-1]['response']
                elif rota == 'messages':
                    assert sum(p['type'] == 'message_start' for p in partes) == 1
                    assert sum(p['type'] == 'content_block_start' for p in partes) == 1
                    assert partes[-1]['type'] == 'message_stop'
                    doc = partes[-2]
                else:
                    assert resposta.count(b'[DONE]') == 1 and len({p['id'] for p in partes}) == 1
                    assert sum(c['finish_reason'] == 'tool_calls' for p in partes for c in p['choices']) == 1
                    doc = partes[-1]
            else:
                doc = json.loads(resposta)
                if rota == 'messages':
                    assert doc['stop_reason'] == 'tool_use' and len(doc['content']) == 1
                elif rota == 'chat/completions':
                    assert len(doc['choices'][0]['message']['tool_calls']) == 1
            if rota == 'responses':
                assert [x['type'] for x in doc['output']] == ['function_call']
            uso = doc['usage']
            assert uso.get('output_tokens', uso.get('completion_tokens')) == 16
            assert uso.get('prompt_tokens', uso.get('input_tokens')) == (10 if rota == 'messages' else 100)
    assert len(motor.pedidos) == 4 and len(registro.requests()) == 2
    acerto, falha = registro.requests()
    assert (falha['status'], acerto['status']) == (422, 200)
    for linha, base in ((acerto, 90), (falha, 92)):
        assert (linha['prompt'], linha['reused'], linha['output']) == (100, base, 16)
        detalhe = linha['tool_recovery']
        assert detalhe['attempts'] == 2 and detalhe['recovered'] == (linha is acerto)
        assert [(t['prompt'], t['reused'], t['output']) for t in detalhe['physical']] == [(100, base, 8), (120, base + 1, 8)]
        assert 'PRIVATE' not in json.dumps(linha)


@pytest.mark.parametrize('formato,ruim,boa', [
    ('qwen', '<tool_call><function=lookup></function></tool_call>',
     '<tool_call><function=lookup><parameter=id>42</parameter></function></tool_call>'),
    ('mistral', '[TOOL_CALLS][{"name":"lookup","arguments":{}}]', VALIDA),
    ('mistral', '[TOOL_CALLS]lookup[ARGS]{"PRIVATE":', VALIDA),
    ('mistral', [{'type': 'tool_call', 'name': 'lookup', 'arguments': {}}], VALIDA),
])
def test_formatos(formato, ruim, boa):
    motor = Roteiro([ruim, boa])
    motor.formato = formato
    eventos = list(MultiplexedQueue(motor, FakeRegistry()).generate(PEDIDO))
    assert eventos[1]['arguments'] == {'id': 42} and len(motor.pedidos) == 2
    assert 'PRIVATE' not in str(motor.pedidos[1])


def test_sem_recuperacao_apos_raciocinio():
    motor = Roteiro([[{'type': 'thinking', 'delta': 'Visible.'}, {'type': 'text', 'delta': INVALIDA}]])
    eventos = list(MultiplexedQueue(motor, FakeRegistry()).generate(PEDIDO))
    assert [e['type'] for e in eventos] == ['start', 'thinking', 'error']
    assert len(motor.pedidos) == 1


def test_erro_privado_e_cancelamento_na_segunda():
    motor = Roteiro([INVALIDA, [{'type': 'error', 'message': 'PRIVATE'}]])
    registro = FakeRegistry()
    fila = MultiplexedQueue(motor, registro)
    eventos = list(fila.generate(PEDIDO))
    assert eventos[-1]['type'] == 'error' and 'PRIVATE' not in str(eventos) + str(registro.requests())
    motor = Roteiro([INVALIDA, VALIDA])
    fila = MultiplexedQueue(motor, FakeRegistry())
    geracao = fila.admit(PEDIDO)
    assert next(geracao)['type'] == 'start'
    assert next(geracao)['type'] == 'tool_call'
    geracao.close()
    assert not motor.aberto and not fila.in_flight and len(motor.pedidos) == 2


def test_uma_vaga_sem_readmissao():
    motor = Roteiro([INVALIDA, VALIDA, VALIDA])
    registro = FakeRegistry()
    fila = MultiplexedQueue(motor, registro)
    primeira = fila.admit(PEDIDO)
    segunda = fila.admit(dict(PEDIDO, id='other'))
    assert fila.waiting_count == 1 and not fila.reserve_switch()
    assert list(primeira)[-1]['reason'] == 'tool_call'
    assert list(segunda)[-1]['reason'] == 'tool_call'
    primeira.close()
    segunda.close()
    assert not fila.in_flight and not fila.waiting_count
    assert [r['id'] for r in registro.requests()] == ['public', 'other']
    assert motor.pedidos[-1]['id'] == 'other'


def test_roteador_com_arbitragem():
    from llm_http_server.core.router_engine import MultiEngineRouter, GPUExecutionArbiter
    arbitro = GPUExecutionArbiter()
    a, b = Roteiro([INVALIDA, VALIDA]), Roteiro([VALIDA])
    router = MultiEngineRouter(engines={'a': a, 'b': b}, arbiter=arbitro)
    registro = FakeRegistry()
    router.bind_registry(registro)
    primeira = router.admit(dict(PEDIDO, model='a'))
    segunda = router.admit(dict(PEDIDO, model='b', id='other'))
    assert not router.reserve_switch()
    assert list(primeira)[-1]['reason'] == 'tool_call'
    assert list(segunda)[-1]['reason'] == 'tool_call'
    primeira.close()
    segunda.close()
    assert [p['model'] for p in a.pedidos] == ['a', 'a'] and len(b.pedidos) == 1
    assert not any(arbitro.state()[k] for k in ('active_prefills', 'active_decodes', 'waiting_prefills'))
    assert len(registro.requests()) == 2


@pytest.mark.parametrize('modo', ['cancel', 'close', 'interrupt', 'closing', 'budget', 'context', 'deadline'])
def test_interrupcao(modo, monkeypatch):
    from llm_http_server import recovery
    motor = Roteiro([INVALIDA])
    registro = FakeRegistry()
    fila = MultiplexedQueue(motor, registro)
    geracao = fila.admit(PEDIDO)
    assert next(geracao)['type'] == 'start'
    if modo == 'cancel':
        geracao.cancel()
    elif modo == 'close':
        geracao.close()
    elif modo == 'interrupt':
        fila.interrupt()
    elif modo == 'closing':
        fila.close_entry()
    elif modo == 'budget':
        motor.count_tokens = lambda req: 613
    elif modo == 'context':
        motor.previous_refusal = ValueError('PRIVATE')
    elif modo == 'deadline':
        monkeypatch.setattr(recovery, 'PRAZO_S', 0)
    eventos = list(geracao)
    geracao.close()
    assert len(motor.pedidos) == 1 and not motor.aberto and not fila.in_flight
    assert len(registro.requests()) == 1 and 'PRIVATE' not in json.dumps(eventos)
    if modo in ('closing', 'budget', 'context', 'deadline'):
        assert eventos[-1]['reason'] == 'invalid_tool_call'
    if modo in ('cancel', 'close', 'interrupt'):
        assert registro.requests()[0]['status'] == 499


@pytest.mark.parametrize('motivo', ['max_tokens', 'stop_sequence'])
def test_parada(motivo):
    motor = Roteiro([[{'type': 'text', 'delta': INVALIDA}, {'type': 'end', 'reason': motivo, 'output_tokens': 8}]])
    fim = list(MultiplexedQueue(motor, FakeRegistry()).generate(PEDIDO))[-1]
    assert fim['reason'] == motivo and len(motor.pedidos) == 1


@pytest.mark.parametrize('inverter', [False, True])
def test_raciocinio_nao_libera_texto_obrigatorio(inverter):
    motor = FakeEngine()
    def gerar(pedido):
        yield {'type': 'start', 'id': pedido['id'], 'prompt_tokens': 100, 'reused_tokens': 0}
        partes = [{'type': 'thinking', 'delta': 'Visible.'}, {'type': 'text', 'delta': 'Discarded.'}]
        yield from reversed(partes) if inverter else partes
        yield {'type': 'end', 'reason': 'end_turn', 'output_tokens': 4}
    motor.generate = gerar
    eventos = list(MultiplexedQueue(motor, FakeRegistry()).generate(dict(PEDIDO, tool_choice={'type': 'required'})))
    assert [e['type'] for e in eventos] == ['start', 'thinking', 'error']
    assert 'Discarded.' not in str(eventos)


def test_obrigatoria_e_erro_do_motor():
    class Direto(Roteiro):
        def generate(self, request):
            self.pedidos.append(request)
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': 100, 'reused_tokens': 0}
            if len(self.pedidos) == 1:
                yield {'type': 'text', 'delta': 'Discarded.'}
                yield {'type': 'end', 'reason': 'end_turn', 'output_tokens': 4}
            else:
                yield {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 42}}
                yield {'type': 'end', 'reason': 'tool_call', 'output_tokens': 3}
    motor = Direto([])
    eventos = list(MultiplexedQueue(motor, FakeRegistry()).generate(dict(PEDIDO, tool_choice={'type': 'required'})))
    assert [e['type'] for e in eventos] == ['start', 'tool_call', 'end'] and eventos[-1]['output_tokens'] == 7
    motor = Roteiro([[{'type': 'error', 'message': 'engine unavailable'}]])
    assert list(MultiplexedQueue(motor, FakeRegistry()).generate(PEDIDO))[-1]['message'] == 'engine unavailable'
    assert len(motor.pedidos) == 1


@pytest.mark.parametrize('required', [None, [1], [dict()]])
def test_required_malformado(required):
    motor = Roteiro([INVALIDA])
    ferramentas = [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'type': 'string', 'required': required}}}]
    fim = list(MultiplexedQueue(motor, FakeRegistry()).generate(dict(PEDIDO, tools=ferramentas)))[-1]
    assert fim['reason'] == 'invalid_tool_call' and len(motor.pedidos) == 1


def test_schema_invalido_nao_repetido():
    class Direto(FakeEngine):
        def generate(self, request):
            self.order.append(request['id'])
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': 10}
            yield {'type': 'text', 'delta': 'held'}
            yield {'type': 'tool_call', 'name': 'lookup', 'arguments': {}}
            yield {'type': 'end', 'reason': 'end_turn', 'output_tokens': 4}
    motor = Direto()
    ferramentas = [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'$ref': '#/missing'}}}]
    eventos = list(MultiplexedQueue(motor, FakeRegistry()).generate(
        dict(PEDIDO, tools=ferramentas, tool_choice={'type': 'required'})))
    assert eventos[-1]['tool_diagnostics'] == ['invalid_schema'] and motor.order == ['public']
    assert [e['type'] for e in eventos] == ['start', 'error']


@pytest.mark.parametrize('sucesso', [True, False])
def test_segunda_correcao_privada(monkeypatch, sucesso):
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '2')
    schema = {'type': 'object', 'properties': {**ESQUEMA['properties'], 'city': {'type': 'string'}},
              'required': ['id', 'city']}
    pedido = dict(PEDIDO, tools=[{'type': 'function', 'function': dict(FUNCAO, parameters=schema)}])
    parcial = '[TOOL_CALLS]lookup[ARGS]{"id":42,"note":"SECOND_PRIVATE"}'
    completa = '[TOOL_CALLS]lookup[ARGS]{"id":42,"city":"Oslo"}'
    motor = Roteiro([INVALIDA, parcial, completa if sucesso else parcial])
    registro = FakeRegistry()
    eventos = list(MultiplexedQueue(motor, registro).generate(pedido))
    assert len(motor.pedidos) == 3 and len(registro.rows) == 1
    for req, campos in zip(motor.pedidos[1:], [['id', 'city'], ['city']], strict=True):
        assert len(req['messages']) == 3
        assert json.loads(req['messages'][-1]['content'])['error']['missing'] == campos
    assert motor.pedidos[2]['messages'][-2]['tool_calls'][0]['arguments'] == {'id': 42, 'note': 'SECOND_PRIVATE'}
    assert eventos[-1]['type'] == ('end' if sucesso else 'error')
    assert type(eventos[-1]) is dict and 'PRIVATE' not in json.dumps([eventos, registro.rows])
    assert sum(e['type'] == 'tool_call' for e in eventos) == int(sucesso)


def test_cancelar_texto_retido():
    class Direto(FakeEngine):
        def generate(self, request):
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': 10}
            for delta in ('first', 'second'):
                yield {'type': 'text', 'delta': delta}
            yield {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 42}}
            yield {'type': 'end', 'reason': 'tool_call', 'output_tokens': 5}
    fila = MultiplexedQueue(Direto(), FakeRegistry())
    geracao = fila.admit(dict(PEDIDO, tool_choice={'type': 'required'}))
    assert next(geracao)['type'] == 'start' and next(geracao)['delta'] == 'first'
    geracao.cancel()
    assert list(geracao) == [] and not fila.in_flight


def test_expirar_na_espera(monkeypatch):
    from llm_http_server import recovery
    from llm_http_server.core.router_engine import MultiEngineRouter, GPUExecutionArbiter
    from concurrent.futures import ThreadPoolExecutor
    import threading
    arbitro = GPUExecutionArbiter()
    a, b = Roteiro([INVALIDA]), Roteiro([VALIDA])
    router = MultiEngineRouter(engines={'a': a, 'b': b}, arbiter=arbitro)
    segunda = router.admit(dict(PEDIDO, model='b', id='other'))
    espera = threading.Event()
    contar = a.count_tokens
    def bloquear(pedido):
        if pedido['id'] != 'public':
            assert next(segunda)['type'] == 'start'
        return contar(pedido)
    a.count_tokens = bloquear
    adquirir = arbitro.acquire_prefill
    def observar(ticket, **kwargs):
        if ticket.model_id == 'a' and a.pedidos:
            espera.set()
        return adquirir(ticket, **kwargs)
    monkeypatch.setattr(arbitro, 'acquire_prefill', observar)
    with ThreadPoolExecutor(1) as pool:
        resultado = pool.submit(list, router.generate(dict(PEDIDO, model='a')))
        try:
            assert espera.wait(3)
            monkeypatch.setattr(recovery, 'PRAZO_S', 0)
            assert resultado.result(timeout=3)[-1]['reason'] == 'invalid_tool_call'
            assert not router.loaded_queues()['a'].in_flight and not arbitro.state()['waiting_prefills']
            assert len(a.pedidos) == 1 and b.aberto
        finally:
            segunda.close()


@pytest.mark.parametrize('uniao', ['anyOf', 'oneOf'])
def test_uniao_invalida(uniao):
    motor = Roteiro([VALIDA])
    ferramentas = [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'properties': {'id': {uniao: {}}}}}}]
    fim = list(MultiplexedQueue(motor, FakeRegistry()).generate(dict(PEDIDO, tools=ferramentas)))[-1]
    assert fim['tool_diagnostics'] == ['invalid_schema'] and len(motor.pedidos) == 1


@pytest.mark.parametrize('stream', [False, True])
def test_raciocinio_final(stream):
    motor = Roteiro([INVALIDA, [{'type': 'thinking', 'delta': '123456789'}, {'type': 'text', 'delta': 'a'}]])
    with running_server(motor, FakeRegistry()) as servidor:
        status, _, resposta = http_request(servidor, 'POST', '/v1/responses', corpo('responses', stream))
        assert status == 200
        doc = ([json.loads(l[6:]) for l in resposta.splitlines() if l.startswith(b'data: {')][-1]['response']
               if stream else json.loads(resposta))
        assert doc['usage']['output_tokens'] == 16
        assert doc['usage']['output_tokens_details']['reasoning_tokens'] == 7


@pytest.mark.parametrize('segundo,resultado', [
    ({'code': 'unsupported_schema'}, 'not_eligible'),
    ({'code': 'invalid_json', 'missing': [None]}, 'not_eligible'),
    ({'code': 'missing_required_argument', 'function': 'lookup', 'missing': ['id'], 'call_index': 0}, 'repeated_error'),
    ({'code': 'missing_required_argument', 'function': 'lookup', 'missing': ['city'], 'call_index': 0}, 'corrected'),
])
def test_decisao_antes_de_filtrar(monkeypatch, segundo, resultado):
    monkeypatch.setenv('LLM_HTTP_TOOL_RETRIES', '2')
    def falha(detalhe):
        return [{'type': 'error', 'reason': 'invalid_tool_call', 'message': 'Rejected', 'output_tokens': 3,
                 'tool_validation': {'errors': [detalhe]}}]
    primeiro = {'code': 'missing_required_argument', 'function': 'lookup', 'missing': ['id'], 'call_index': 0}
    motor = Roteiro([falha(primeiro), falha(dict(segundo, extra='PRIVATE')), VALIDA])
    registro = FakeRegistry()
    eventos = list(MultiplexedQueue(motor, registro).generate(PEDIDO))
    assert registro.rows[0]['tool_recovery']['outcome'] == resultado
    assert len(motor.pedidos) == (3 if resultado == 'corrected' else 2)
    assert 'PRIVATE' not in json.dumps([registro.rows, eventos])


def test_erro_privado_invalido():
    motor = Roteiro([INVALIDA, [{'type': 'error', 'reason': 'invalid_tool_call', 'message': 'PRIVATE', 'output_tokens': 3,
                                 'tool_diagnostics': ['PRIVATE'], 'tool_validation': {
                                     'errors': [{'code': 'invalid_json', 'details': 'PRIVATE'}]}}]])
    registro = FakeRegistry()
    eventos = list(MultiplexedQueue(motor, registro).generate(PEDIDO))
    assert eventos[-1]['reason'] == 'invalid_tool_call' and 'PRIVATE' not in str(eventos) + str(registro.requests())


def test_cancelar_antes_do_filtro():
    class Direto(FakeEngine):
        def generate(self, request):
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': 10}
            geracao.cancel()
            yield {'type': 'tool_call', 'name': 'lookup', 'arguments': {}}
            pytest.fail('advanced a cancelled iterator')
    fila = MultiplexedQueue(Direto(), FakeRegistry())
    geracao = fila.admit(PEDIDO)
    assert len(list(geracao)) == 1 and not fila.in_flight


def test_cancelar_sse():
    from llm_http_server.translators.openai import Generation
    motor = Roteiro([INVALIDA])
    fila = MultiplexedQueue(motor, FakeRegistry())
    conexao = {'closed': False}
    geracao = Generation({'engine': fila, 'client_disconnected': lambda: conexao['closed']}, PEDIDO, True)
    assert next(geracao.origin)['type'] == 'start'
    conexao['closed'] = True
    assert list(geracao.origin) == [] and not fila.in_flight
    assert len(motor.pedidos) == 1


@pytest.mark.parametrize('fechar', [False, True])
def test_prazo_apos_arbitragem(monkeypatch, fechar):
    from llm_http_server import recovery
    from llm_http_server.core.router_engine import MultiEngineRouter, GPUExecutionArbiter
    arbitro = GPUExecutionArbiter()
    motor = Roteiro([INVALIDA])
    router = MultiEngineRouter(engines={'a': motor}, arbiter=arbitro)
    registro = FakeRegistry()
    router.bind_registry(registro)
    adquirir = arbitro.acquire_prefill
    def aguardar(*args, **kwargs):
        adquirir(*args, **kwargs)
        if motor.pedidos:
            if fechar:
                router.loaded_queues()['a'].close_entry()
            else:
                monkeypatch.setattr(recovery, 'PRAZO_S', 0)
    monkeypatch.setattr(arbitro, 'acquire_prefill', aguardar)
    eventos = list(router.generate(dict(PEDIDO, model='a')))
    assert eventos[-1]['reason'] == 'invalid_tool_call' and len(motor.pedidos) == 1
    assert registro.requests()[0]['tool_recovery']['attempts'] == 1
    assert not arbitro.state()['active_prefills']


def test_metricas_fisicas():
    from llm_http_server.translators.openai import Generation
    motor = Roteiro([INVALIDA, VALIDA])
    fila = MultiplexedQueue(motor, FakeRegistry())
    medidas = []
    fila.set_on_finish(lambda ident, **dados: medidas.append((ident, dados['prefill_tokens'], dados['decode_tokens'])))
    geracao = Generation({'engine': fila}, PEDIDO, False)
    list(geracao.events())
    assert medidas == [('public', 10, 8), (motor.pedidos[1]['id'], 29, 8)]
    tempos = geracao.timings()
    assert tempos['predicted_n'] == 16 and tempos['predicted_per_second'] is None and tempos['prompt_ms'] is None


def test_privado():
    eventos = iter([{'type': 'text', 'delta': INVALIDA}, {'type': 'end', 'reason': 'end_turn', 'output_tokens': 8}])
    fim, = parse_events(eventos, prepare_tools(PEDIDO, 'mistral'), False, 'mistral')
    assert fim.chamada == ('lookup', {'note': 'PRIVATE'})
    assert 'PRIVATE' not in json.dumps(fim) and 'PRIVATE' not in repr(fim)
    from llm_http_server.recovery import _corrigir
    novo = _corrigir(PEDIDO, fim, 'missing_required_argument', 120)
    assert len(PEDIDO['messages']) == 1 and novo['messages'][:-2] == PEDIDO['messages']
    anterior, retorno = novo['messages'][-2:]
    assert anterior['tool_calls'][0]['id'] == retorno['tool_call_id']
    assert json.loads(retorno['content'])['error']['missing'] == ['id']
    assert 'PRIVATE' not in retorno['content'] and 'system' not in novo
    fim.chamada = ('lookup', {'note': '<tool_call>PRIVATE'})
    seguro = _corrigir(PEDIDO, fim, 'invalid_json', 80)
    assert 'PRIVATE' not in json.dumps(seguro) and seguro['messages'] == PEDIDO['messages']
