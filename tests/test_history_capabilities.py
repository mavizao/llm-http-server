"""Offline tests of the wire-to-engine boundary. No inference or tool execution."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from llm_http_server.contract import Capabilities, IGNORED_HEADER, NoSwitch
from llm_http_server.core.queue import MultiplexedQueue
from llm_http_server.core.router_engine import MultiEngineRouter, format_public_capabilities
from llm_http_server.translators import anthropic, openai, responses
from test_openai import StubEngine


ROTAS = {'chat': openai.chat_completions, 'responses': responses.create_response,
         'messages': anthropic.handle_messages, 'count': anthropic.handle_count}


def chamar(motor, rota, corpo, fluxo=False):
    contexto = dict(engine=motor, body={'model': 'active-model', 'stream': fluxo, **corpo},
                    switch=NoSwitch(), brand=SimpleNamespace(extension_key='x_test'))
    resposta = ROTAS[rota](contexto)
    if 'sse' in resposta:
        list(resposta['sse'])
    return resposta


@pytest.mark.parametrize('multi', [False, True])
@pytest.mark.parametrize('fluxo', [False, True])
def test_destino_exato_do_chat(multi, fluxo):
    from support import FakeRegistry
    motor = StubEngine(thinking_history=True)
    raiz = (MultiEngineRouter({'B': motor}, catalog_models=('B',), aliases={'alias': 'B'}) if multi
            else MultiplexedQueue(motor, FakeRegistry()))
    fila = raiz.loaded_queues()['B'] if multi else raiz
    def enviar(nome, exato=True):
        contexto = dict(engine=raiz, body=dict(historico('chat'), model=nome, stream=fluxo),
                        headers={'x-exact-model': '1'} if exato else {}, switch=NoSwitch(),
                        brand=SimpleNamespace(extension_key='x_test'))
        resposta = openai.chat_completions(contexto)
        if 'sse' in resposta:
            list(resposta['sse'])
        assert fila.active_leases == 0
        return resposta['status']
    try:
        assert enviar('A') == 409 and motor.last_request is None
        assert enviar('alias') == 409 and motor.last_request is None
        if multi:
            assert enviar('active-model') == 409 and motor.last_request is None
        assert enviar('B' if multi else 'active-model') == 200
        assert motor.last_request['messages'][1]['thinking'] == 'OLD'
        assert enviar('alias', False) == 200
    finally:
        raiz.shut_down()


def ignorados(resposta):
    return set(resposta['headers'].get(IGNORED_HEADER, '').split(', ')) - {''}


def historico(rota):
    a, b = ({'role': 'user', 'content': txt} for txt in ('Earlier', 'Now'))
    if rota == 'chat':
        chamadas = [{'id': i, 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}} for i in 'ab']
        return {'messages': [a, {'role': 'assistant', 'content': 'OK', 'reasoning': 'OLD'}, b,
                             {'role': 'assistant', 'content': '', 'reasoning_content': 'NEW', 'tool_calls': chamadas},
                             *[{'role': 'tool', 'tool_call_id': i, 'content': i} for i in 'ba']]}
    if rota == 'responses':
        def raciocinio(txt):
            return {'type': 'reasoning', 'content': [{'type': 'reasoning_text', 'text': txt}]}
        return {'input': [a, raciocinio('OLD'), {'role': 'assistant', 'content': 'OK'}, b, raciocinio('NEW'),
                          *[{'type': 'function_call', 'call_id': i, 'name': 'lookup', 'arguments': '{}'} for i in 'ab'],
                          *[{'type': 'function_call_output', 'call_id': i, 'output': i} for i in 'ba']]}
    return {'max_tokens': 2048, 'messages': [a, {'role': 'assistant', 'content': [
        {'type': 'thinking', 'thinking': 'OLD'}, {'type': 'text', 'text': 'OK'}]}, b,
        {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'NEW'},
         *[{'type': 'tool_use', 'name': 'lookup', 'id': i, 'input': {}} for i in 'ab']]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': i, 'content': i} for i in 'ba']}]}


@pytest.mark.parametrize('rota', ROTAS)
@pytest.mark.parametrize('fluxo', [False, True])
@pytest.mark.parametrize('historico_ativo', [False, True])
def test_historico_e_ordem(rota, fluxo, historico_ativo):
    motor = StubEngine(thinking_history=historico_ativo)
    corpo = historico(rota)
    antes = deepcopy(corpo)
    resp = chamar(motor, rota, corpo, fluxo)
    assert resp['status'] == 200 and corpo == antes
    pedido = motor.counted if rota == 'count' else motor.last_request
    msgs = pedido['messages']
    assert [(m['tool_call_id'], m['content']) for m in msgs if m['role'] == 'tool'] == [('a', 'a'), ('b', 'b')]
    assert [m['thinking'] for m in msgs if 'thinking' in m] == (['OLD', 'NEW'] if historico_ativo else [])
    aviso = {'chat': 'messages.reasoning_content', 'responses': 'input.reasoning'}.get(rota, 'messages.thinking')
    assert (aviso in ignorados(resp)) == (not historico_ativo)


@pytest.mark.parametrize('rota', ['chat', 'responses'])
@pytest.mark.parametrize('todos', [True, False])
def test_escopo_servidor_antes_do_template(rota, todos):
    motor = StubEngine(thinking_history=True)
    corpo = historico(rota)
    corpo['messages' if rota == 'chat' else 'input'].append({'role': 'system', 'content': 'Late'})
    if rota == 'chat':
        corpo['chat_template_kwargs'] = {'preserve_thinking': todos}
    else:
        corpo['reasoning'] = {'context': 'all_turns' if todos else 'current_turn'}
    assert chamar(motor, rota, corpo)['status'] == 200
    assert [m['thinking'] for m in motor.last_request['messages'] if 'thinking' in m] == (['OLD', 'NEW'] if todos else ['NEW'])
    assert 'preserve_thinking' not in motor.last_request.get('template_variables', {})


@pytest.mark.parametrize('opcoes', [False, True])
def test_midia_ordenada_com_resultado(opcoes):
    from test_openai import data_uri
    motor = StubEngine(media=frozenset({'image'}), thinking_history=True,
                       http_features=frozenset({'media_options'}) if opcoes else frozenset())
    corpo = historico('chat')
    for msg in corpo['messages'][-2:]:
        uri = data_uri('image/png', msg['tool_call_id'].encode())
        msg['content'] = [{'type': 'image_url', 'image_url': {'url': uri}, 'max_pixels': 4096}]
    resposta = chamar(motor, 'chat', corpo)
    assert resposta['status'] == 200
    assert ('max_pixels' in ignorados(resposta)) == (not opcoes)
    for msg, nome in zip(motor.last_request['messages'][-2:], 'ab', strict=True):
        imagem = msg['content'][0]['media']
        assert msg['tool_call_id'] == nome and imagem.data == nome.encode()
        assert imagem.options == ({'max_pixels': 4096} if opcoes else {})


@pytest.mark.parametrize('rota', ROTAS)
def test_texto_antes_dos_resultados_nao_apaga_ordem(rota):
    motor = StubEngine()
    corpo = historico(rota)
    if rota in ('messages', 'count'):
        corpo['messages'][-1]['content'].insert(0, {'type': 'text', 'text': 'before'})
    else:
        corpo['input' if rota == 'responses' else 'messages'].insert(-2, {'role': 'user', 'content': 'before'})
    assert chamar(motor, rota, corpo)['status'] == 200
    pedido = motor.counted if rota == 'count' else motor.last_request
    assert [m['content'] for m in pedido['messages'][-3:]] == ['before', 'a', 'b']


def test_lote_separado_ou_ordem_nativa():
    for separar in (True, False):
        motor = StubEngine(positional_tool_results=separar)
        corpo = historico('chat')
        if separar:
            corpo['messages'].insert(-1, {'role': 'system', 'content': 'Late'})
        assert chamar(motor, 'chat', corpo)['status'] == 200
        assert [m['content'] for m in motor.last_request['messages'] if m['role'] == 'tool'] == ['b', 'a']
    corpo['messages'][-1]['tool_call_id'] = 'other'
    assert chamar(motor, 'chat', corpo)['status'] == 400


def test_perfil_historico_nao_habilita_extensoes():
    motor = StubEngine(thinking_history=True, media=frozenset({'image'}), max_logprobs=20,
                       parameters=frozenset({'thinking_budget', 'top_k'}), raw_prompt=True)
    caps = format_public_capabilities(motor)
    assert caps['thinking_history'] and caps['preserve_thinking'] and not caps['http_features']
    assert not motor.capabilities.extended
    corpo = dict(historico('chat'), logprobs=True, chat_template_kwargs={'add_vision_id': True},
                 mm_processor_kwargs={'max_pixels': 65536}, top_k=20)
    resp = chamar(motor, 'chat', corpo)
    assert ignorados(resp) == {'logprobs', 'chat_template_kwargs.add_vision_id', 'mm_processor_kwargs'}
    assert 'logprobs' not in motor.last_request and motor.last_request['top_k'] == 20
    assert chamar(motor, 'chat', dict(corpo, n=2))['status'] == 400
    assert chamar(motor, 'chat', dict(corpo, thinking_budget=0))['status'] == 400
    resp = chamar(motor, 'responses', dict(historico('responses'), top_logprobs=2,
                                           include=['message.output_text.logprobs']))
    assert 'logprobs' not in motor.last_request
    assert ignorados(resp) == {'top_logprobs', 'include.message.output_text.logprobs'}
    resp = chamar(motor, 'messages', dict(historico('messages'), thinking={'type': 'enabled', 'budget_tokens': 1024},
                                         output_config={'effort': 'high'}))
    assert ignorados(resp) == {'thinking.budget_tokens', 'output_config.effort'}
    assert motor.last_request['template_variables'] == {'enable_thinking': True}
    assert 'thinking_budget' not in motor.last_request


def test_perfil_legado_e_extensoes_explicitas():
    opcoes = dict(thinking_history=True, structured_output=frozenset({'json_object'}), raw_prompt=True,
                  fill_in_middle=True, media=frozenset({'image'}), max_logprobs=20,
                  parameters=frozenset({'thinking_budget', 'top_k'}))
    for permitidos in (None, frozenset(), frozenset({'anthropic_effort'})):
        motor = StubEngine(**opcoes, http_features=permitidos)
        corpo = dict(historico('messages'), thinking={'type': 'enabled', 'budget_tokens': 1024},
                     output_config={'effort': 'high'})
        resp = chamar(motor, 'messages', corpo)
        assert resp['status'] == 200
        assert ('thinking_budget' in motor.last_request) == (permitidos is None)
        assert ('reasoning_effort' in motor.last_request['template_variables']) == (permitidos != frozenset())
        resp = chamar(motor, 'chat', dict(historico('chat'), chat_template_kwargs={'preserve_thinking': False}))
        assert resp['status'] == 200
        assert 'preserve_thinking' not in motor.last_request.get('template_variables', {})
        assert [m['thinking'] for m in motor.last_request['messages'] if 'thinking' in m] == ['NEW']
        if permitidos is None:
            assert chamar(motor, 'messages', dict(corpo, thinking_budget=2048))['status'] == 400
        else:
            assert 'thinking_budget' in ignorados(chamar(motor, 'chat', dict(historico('chat'), thinking_budget=5)))


@pytest.mark.parametrize('rota', ['chat', 'responses'])
@pytest.mark.parametrize('delegar', [False, True])
def test_escopo_nativo_exige_declaracao(rota, delegar):
    motor = StubEngine(thinking_history=True, structured_output=frozenset({'json_object', 'json_schema'}),
                       raw_prompt=True, fill_in_middle=True, max_logprobs=20,
                       http_features=frozenset({'template_history_scope'}) if delegar else None)
    corpo = historico(rota)
    if rota == 'chat':
        corpo['chat_template_kwargs'] = {'preserve_thinking': False}
    else:
        corpo['reasoning'] = {'context': 'current_turn'}
    assert chamar(motor, rota, corpo)['status'] == 200
    pedido = motor.last_request
    assert pedido.get('template_variables', {}).get('preserve_thinking') is (False if delegar else None)
    assert [m['thinking'] for m in pedido['messages'] if 'thinking' in m] == (['OLD', 'NEW'] if delegar else ['NEW'])


@pytest.mark.parametrize('rota', ['chat', 'responses'])
@pytest.mark.parametrize('top', [None, 0, 2])
def test_aviso_logprobs_protegidos(rota, top):
    motor = StubEngine(thinking_history=True, max_logprobs=20, http_features=frozenset({'chat_logprobs'}))
    corpo = dict(historico(rota), top_logprobs=top)
    funcao = {'name': 'lookup', 'parameters': {'type': 'object'}}
    if rota == 'chat':
        corpo.update(logprobs=True, tools=[{'type': 'function', 'function': funcao}])
        esperados = {'logprobs'}
    else:
        corpo.update(include=['message.output_text.logprobs'], tools=[{'type': 'function', **funcao}])
        esperados = {'include.message.output_text.logprobs'}
    if top:
        esperados.add('top_logprobs')
    resposta = chamar(motor, rota, corpo)
    assert resposta['status'] == 200 and ignorados(resposta) == esperados
    assert 'logprobs' not in motor.last_request


@pytest.mark.parametrize('rota', ['chat', 'responses', 'messages', 'count'])
def test_orcamento_zero_e_esforco(rota):
    motor = StubEngine(default_thinking=True, thinking_efforts=('low', 'high'),
                       parameters=frozenset({'thinking_budget'}),
                       http_features=frozenset({'thinking_budget', 'anthropic_effort'}))
    modos = []
    motor.sampling_defaults = lambda ativo: modos.append(ativo) or {'temperature': 0.5}
    corpo = dict(historico(rota), thinking_budget=0)
    conflito = {'chat': {'enable_thinking': True}, 'responses': {'reasoning': {'effort': 'high'}}}
    assert chamar(motor, rota, {**corpo, **conflito.get(rota, {'thinking': {'type': 'adaptive'}})})['status'] == 400
    if rota in ('messages', 'count'):
        corpo['output_config'] = {'effort': 'high'}
    resposta = chamar(motor, rota, corpo)
    assert resposta['status'] == 200
    if rota in ('messages', 'count'):
        assert 'output_config.effort' in ignorados(resposta)
    if rota != 'count':
        assert modos == [False]


def test_opcoes_independentes():
    motor = StubEngine(http_features=frozenset({'thinking_budget', 'add_vision_id'}),
                       parameters=frozenset({'thinking_budget'}), media=frozenset({'image'}))
    resp = chamar(motor, 'chat', dict(historico('chat'), thinking_budget=0, logprobs=True,
                                      chat_template_kwargs={'add_vision_id': True}))
    assert resp['status'] == 200 and 'logprobs' in ignorados(resp)
    assert motor.last_request['thinking_budget'] == 0 and motor.last_request['template_variables']['add_vision_id']
    assert chamar(motor, 'chat', dict(historico('chat'), n=2))['status'] == 400
    for nome in ('unknown', 'template_history_scope', 'thinking_budget', 'media_options', 'chat_logprobs', 'add_vision_id'):
        with pytest.raises(ValueError):
            Capabilities(1, 100, http_features=frozenset({nome}))


@pytest.mark.parametrize('rota', ['messages', 'count'])
@pytest.mark.parametrize('features', [None, frozenset(), frozenset({'thinking_budget'})])
def test_orcamentos_em_messages(rota, features):
    motor = StubEngine(parameters=frozenset({'thinking_budget'}), http_features=features)
    corpo = dict(historico(rota), thinking={'type': 'enabled', 'budget_tokens': 1024}, thinking_budget=2048)
    assert chamar(motor, rota, corpo)['status'] == 400
    corpo['thinking_budget'] = 1024
    resp = chamar(motor, rota, corpo)
    pedido = motor.counted if rota == 'count' else motor.last_request
    assert resp['status'] == 200
    if features:
        assert pedido['thinking_budget'] == 1024
    else:
        assert 'thinking_budget' not in pedido
        assert {'thinking_budget', 'thinking.budget_tokens'} <= ignorados(resp)


@pytest.mark.parametrize('kwargs', [dict(structured_output=frozenset({'json_object'})),
                                   dict(http_features=frozenset(), parameters=frozenset({'thinking_budget'}))])
def test_orcamento_desabilitado(kwargs):
    motor = StubEngine(**kwargs)
    assert 'thinking_budget' not in format_public_capabilities(motor)['parameters']
    for valor in (0, 5):
        resp = chamar(motor, 'chat', dict(historico('chat'), thinking_budget=valor))
        assert resp['status'] == 200 and 'thinking_budget' in ignorados(resp)
        assert 'thinking_budget' not in motor.last_request


@pytest.mark.parametrize('opcao', [{'logprobs': 1}, {'best_of': 2}])
def test_completions_com_template_sem_logprobs(opcao):
    motor = StubEngine(max_logprobs=5, http_features=frozenset({'multiple_choices'}))
    resp = openai.completions(dict(body={'prompt': 'Hello', **opcao}, engine=motor, switch=NoSwitch()))
    assert resp['status'] == 400 and motor.last_request is None
    assert openai._read_logprobs({'logprobs': 1}, StubEngine(raw_prompt=True, max_logprobs=5)) == 1


def test_logprobs_raw_nao_limitam_responses():
    motor = StubEngine(raw_prompt=True, max_logprobs=5, http_features=frozenset())
    resp = chamar(motor, 'responses', {'input': 'Hello', 'top_logprobs': 10})
    assert resp['status'] == 200 and ignorados(resp) == {'top_logprobs'}
    assert 'logprobs' not in motor.last_request


@pytest.mark.parametrize('texto', ['', '   '])
def test_opaco_sem_texto(texto):
    corpo = historico('responses')
    corpo['input'][1].update(encrypted_content='opaque', content=[{'type': 'reasoning_text', 'text': texto}])
    assert chamar(StubEngine(thinking_history=True), 'responses', corpo)['status'] == 400


@pytest.mark.parametrize('habilitado', [False, True])
def test_alias_de_raciocinio_preterido(habilitado):
    motor = StubEngine(thinking_history=habilitado)
    corpo = historico('chat')
    corpo['messages'][1].update(reasoning_content='chosen', reasoning='ignored')
    resp = chamar(motor, 'chat', corpo)
    assert 'messages.reasoning' in ignorados(resp)
    assert motor.last_request['messages'][1].get('thinking') == ('chosen' if habilitado else None)


@pytest.mark.parametrize('opcoes', [dict(http_features=frozenset()), dict(structured_output=frozenset({'json_object'}))])
@pytest.mark.parametrize('escopo,flag', [('current_turn', True), ('all_turns', False)])
def test_escopo_contraditorio_sem_historico(opcoes, escopo, flag):
    motor = StubEngine(**opcoes)
    corpo = dict(input='Hello', reasoning={'context': escopo}, chat_template_kwargs={'preserve_thinking': flag})
    assert chamar(motor, 'responses', corpo)['status'] == 400
    assert motor.last_request is None
    corpo['chat_template_kwargs']['preserve_thinking'] = not flag
    resposta = chamar(motor, 'responses', corpo)
    assert resposta['status'] == 200
    assert ignorados(resposta) == {'reasoning.context', 'chat_template_kwargs.preserve_thinking'}


@pytest.mark.parametrize('rota', ['messages', 'count'])
@pytest.mark.parametrize('campo', ['output_config.format', 'output_format'])
def test_texto_neutro_nao_gera_aviso(rota, campo):
    motor = StubEngine()
    for tipo in ('text', 'json_object'):
        formato = {'type': tipo}
        corpo = dict(messages=[{'role': 'user', 'content': 'Hello'}], max_tokens=10)
        if campo == 'output_format':
            corpo['output_format'] = formato
        else:
            corpo['output_config'] = {'format': formato, 'effort': 'high'}
        resposta = chamar(motor, rota, corpo)
        assert resposta['status'] == 200
        assert (campo in ignorados(resposta)) == (tipo != 'text')
        assert ('output_config.effort' in ignorados(resposta)) == (campo == 'output_config.format')


def test_opacos_e_conflitos():
    motor = StubEngine(thinking_history=True)
    corpo = historico('responses')
    corpo.update(reasoning={'context': 'current_turn'}, chat_template_kwargs={'preserve_thinking': True})
    assert chamar(motor, 'responses', corpo)['status'] == 400
    assert chamar(motor, 'responses', {'input': [{'type': 'reasoning', 'encrypted_content': 'opaque'}]})['status'] == 400
    corpo = historico('messages')
    corpo['messages'][1]['content'].insert(0, {'type': 'redacted_thinking', 'data': 'opaque'})
    assert 'messages.redacted_thinking' in ignorados(chamar(motor, 'messages', corpo))
    assert 'opaque' not in str(motor.last_request)
