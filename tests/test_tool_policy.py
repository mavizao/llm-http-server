"""Offline checks for optional tool policies across the three HTTP protocols."""
import json

import pytest

from llm_http_server.tools import parse_events, prepare_tools, validar_eventos_diretos
from support import FakeEngine, FakeRegistry, http_request, running_server

ESQUEMA = {'type': 'object', 'properties': {'id': {'type': 'integer'}}, 'required': ['id']}
INVALIDA = '[TOOL_CALLS]lookup[ARGS]{}'
VALIDA = '[TOOL_CALLS]lookup[ARGS]{"id":0}'
XML = '<tool_call><function=lookup></function></tool_call>'


def ferramentas(schema):
    return [{'type': 'function', 'function': {'name': 'lookup', 'parameters': schema}}]


@pytest.fixture
def estrito(monkeypatch):
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'strict')
    monkeypatch.setenv('LLM_HTTP_TOOL_ERROR_POLICY', 'error')


def gerar(texto, formato='mistral', schema=ESQUEMA, motivo='end_turn', pedido=None):
    def eventos():
        yield {'type': 'start', 'id': 'test', 'prompt_tokens': 4, 'reused_tokens': 0}
        if isinstance(texto, dict):
            yield texto
        else:
            for letra in texto:
                yield {'type': 'text', 'delta': letra}
        yield {'type': 'end', 'reason': motivo, 'output_tokens': 5, 'metrics': {}}
    preparado = prepare_tools(pedido or {'tools': ferramentas(schema)}, format_=formato)
    return parse_events(eventos(), preparado, False, format_=formato)


@pytest.mark.parametrize('formato,entrada', [
    ('qwen', XML), ('mistral', INVALIDA), ('mistral', '[TOOL_CALLS][{"name":"lookup","arguments":{}}]'),
    ('qwen', {'type': 'tool_call', 'name': 'lookup', 'arguments': {}}),
])
def test_ausente(estrito, formato, entrada):
    inicio, fim = gerar(entrada, formato)
    assert fim['type'] == 'error' and fim['reason'] == 'invalid_tool_call'
    assert fim['tool_validation'] == {'detected': 1, 'accepted': 0, 'rejected': 1, 'errors': [
        {'code': 'missing_required_argument', 'call_index': 0, 'function': 'lookup', 'missing': ['id']}]}


@pytest.mark.parametrize('schema,valor,aceito', [
    ({}, {}, True), ({'required': ['id']}, {'id': False}, True),
    ({'required': ['id']}, {'id': ''}, True), ({'required': ['id']}, {'id': None}, True),
    (ESQUEMA, {'id': None}, False), (ESQUEMA, {'id': 0}, True),
    ({'anyOf': [{'required': ['id']}, {'required': ['x']}]}, {'x': 1}, True),
    ({'anyOf': [{'required': ['id']}, {'required': ['x']}]}, {}, False),
    ({'oneOf': [{'required': ['id']}, {'required': ['x']}]}, {'id': 1, 'x': 1}, False),
    ({'$defs': {'part': ESQUEMA}, '$ref': '#/$defs/part'}, {}, False),
    ({'$defs': {'part': ESQUEMA}, 'properties': {'x': {'$ref': '#/$defs/part'}}}, {'x': {}}, False),
    ({'properties': {'x': {'type': 'array', 'items': ESQUEMA}}}, {'x': [{}]}, False),
])
def test_objeto(estrito, schema, valor, aceito):
    eventos = list(gerar('[TOOL_CALLS]lookup[ARGS]' + json.dumps(valor), schema=schema))
    assert (eventos[-1]['type'] == 'end') == aceito
    assert [e['arguments'] for e in eventos if e['type'] == 'tool_call'] == ([valor] if aceito else [])


def test_vizinhos_e_limite(estrito):
    eventos = list(gerar(VALIDA + INVALIDA + VALIDA))
    assert [e['type'] for e in eventos] == ['start', 'tool_call', 'tool_call', 'end']
    assert eventos[-1]['tool_validation']['errors'][0]['call_index'] == 1
    assert eventos[-1]['tool_validation']['accepted'] == 2
    eventos = list(gerar('Explanation. ' + INVALIDA))
    assert ''.join(e.get('delta', '') for e in eventos).strip() == 'Explanation.'
    assert eventos[-1]['type'] == 'end'
    inicio, fim = gerar('[TOOL_CALLS]lookup[ARGS]{', motivo='max_tokens')
    assert fim['type'] == 'end' and fim['reason'] == 'max_tokens'
    assert fim['tool_validation']['errors'][0]['code'] == 'truncated_tool_call'


def test_independentes(monkeypatch):
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'compat')
    monkeypatch.setenv('LLM_HTTP_TOOL_ERROR_POLICY', 'error')
    assert list(gerar(INVALIDA))[1]['arguments'] == {}
    assert list(gerar('[TOOL_CALLS]lookup'))[-1]['type'] == 'error'
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'strict')
    monkeypatch.setenv('LLM_HTTP_TOOL_ERROR_POLICY', 'compat')
    assert list(gerar(INVALIDA))[1]['synthetic']
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'invalid')
    with pytest.raises(ValueError, match='LLM_HTTP_TOOL_VALIDATION'):
        list(gerar(VALIDA))


@pytest.mark.parametrize('formato,entrada', [
    ('qwen', '<tool_call>\nSECRET\n</tool_call>'),
    ('qwen', '<tool_call><function=lookup><parameter=id>SECRET</parameter></function></tool_call>'),
    ('mistral', '[TOOL_CALLS]lookup[ARGS]{"id":"SECRET"}'),
    ('mistral', '[TOOL_CALLS]lookup[ARGS]{"id":"SECRET[TOOL_CALLS]lookup[ARGS]{}'),
    ('mistral', {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 'SECRET'}}),
])
def test_sem_vazamento(estrito, formato, entrada):
    eventos = list(gerar(entrada, formato))
    assert [e['type'] for e in eventos] == ['start', 'error']
    assert 'SECRET' not in json.dumps(eventos)


def test_sem_ferramentas(estrito):
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 'SECRET'}}
    eventos = list(gerar(entrada, pedido={'tools': None}))
    assert eventos[-1]['type'] == 'error' and 'SECRET' not in json.dumps(eventos)
    assert ''.join(e.get('delta', '') for e in gerar(INVALIDA, pedido={'tools': None})) == INVALIDA


def test_restricoes(estrito):
    pedido = {'tools': ferramentas(ESQUEMA), 'single_call': True}
    eventos = list(gerar(INVALIDA + VALIDA + VALIDA, pedido=pedido))
    assert [e['type'] for e in eventos] == ['start', 'tool_call', 'end']
    assert [e['code'] for e in eventos[-1]['tool_validation']['errors']] == [
        'missing_required_argument', 'parallel_call_rejected']
    pedido['restrict_tools'] = True
    assert list(gerar('[TOOL_CALLS]other[ARGS]{}', pedido=pedido))[-1]['type'] == 'error'


def test_logprobs_nao_expoem_argumentos(estrito):
    pedido = {'tools': ferramentas(ESQUEMA)}
    def fonte():
        yield {'type': 'logprobs', 'tokens': [{'token': 'SECRET'}]}
        yield {'type': 'text', 'delta': 'Ok. [TOOL_CALLS]lookup[ARGS]{"id":"SECRET"}'}
        yield {'type': 'end', 'reason': 'end_turn'}
    eventos = list(parse_events(fonte(), prepare_tools(pedido, 'mistral'), False, 'mistral'))
    assert 'SECRET' not in json.dumps(eventos) and eventos[0]['delta'] == 'Ok.'
    assert not any(e['type'] == 'logprobs' for e in validar_eventos_diretos(fonte(), pedido))


@pytest.mark.parametrize('politicas', [('strict', 'compat'), ('compat', 'error'), ('strict', 'error')])
def test_hermes_e_mencao(monkeypatch, politicas):
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', politicas[0])
    monkeypatch.setenv('LLM_HTTP_TOOL_ERROR_POLICY', politicas[1])
    bloco = '<tool_call>' + json.dumps({'name': 'lookup', 'arguments': {'x': '</tool_call>SECRET' + XML}}) + '</tool_call>'
    for texto in (bloco, '<tool_call>\nSECRET\n</tool_call>', '<tool_call>{"name":"lookup","arguments":{}}</tool_call>',
                  '<tool_call>lookup({"id":"SECRET"})</tool_call>', '<tool_call>SECRET' + XML + '</tool_call>',
                  '<tool_call>lookup({"id":"SECRET<tool_call>literal"})</tool_call>'):
        eventos = list(gerar(texto, 'qwen', {}))
        assert not any(e['type'] == 'tool_call' for e in eventos)
        assert 'SECRET' not in json.dumps(eventos) and '<tool_call>' not in json.dumps(eventos)
        assert eventos[-1]['tool_validation']['rejected'] == 1
        assert eventos[-1]['tool_diagnostics'] == ['invalid_tool_call']
    frase = 'Use <tool_call> para chamar a função.'
    for texto in (frase + XML, frase + bloco + XML):
        eventos = list(gerar(texto, 'qwen', {}))
        assert ''.join(e.get('delta', '') for e in eventos) == frase
        assert len([e for e in eventos if e['type'] == 'tool_call']) == 1


def test_mencao_antes_de_parametro_literal(estrito):
    frase = 'Use <tool_call> para chamar.'
    valor = 'texto </tool_call> literal'
    xml = f'<tool_call><function=lookup>\n<parameter=x>{valor}</parameter>\n</function></tool_call>'
    eventos = list(gerar(frase + ' ' + xml, 'qwen', {'properties': {'x': {'type': 'string'}}}))
    assert ''.join(e.get('delta', '') for e in eventos) == frase
    assert [e['arguments'] for e in eventos if e['type'] == 'tool_call'] == [{'x': valor}]


def test_mencoes_sem_fechamento(estrito, monkeypatch):
    from llm_http_server import tools
    padrao = tools._RE_CALL_TAG
    class Contador:
        buscas = 0

        def search(self, *args):
            self.buscas += 1
            return padrao.search(*args)
    contador = Contador()
    monkeypatch.setattr(tools, '_RE_CALL_TAG', contador)
    frase = '<tool_call> exemplo ' * 5000
    eventos = list(gerar(frase, 'qwen'))
    assert ''.join(e.get('delta', '') for e in eventos) == frase
    assert contador.buscas <= 5001


def test_mencao_com_corte(estrito):
    texto = 'Use <tool_call> aqui. ' + XML + '<tool_call><function=lookup>'
    eventos = list(gerar(texto, 'qwen', {}, motivo='max_tokens'))
    assert ''.join(e.get('delta', '') for e in eventos) == 'Use <tool_call> aqui.'
    assert [e['name'] for e in eventos if e['type'] == 'tool_call'] == ['lookup']
    assert eventos[-1]['reason'] == 'max_tokens'
    assert eventos[-1]['tool_validation']['errors'] == [{'code': 'truncated_tool_call', 'call_index': 1}]


@pytest.mark.parametrize('repeticao', ['<tool_call>', '<tool_call> \n<tool_call>  '])
def test_mencao_e_aberturas_repetidas(estrito, repeticao):
    frase = 'Use <tool_call> aqui.'
    texto = frase + ' ' + XML + repeticao + XML + XML
    eventos = list(gerar(texto, 'qwen', {}))
    assert ''.join(e.get('delta', '') for e in eventos) == frase
    assert [e['name'] for e in eventos if e['type'] == 'tool_call'] == ['lookup'] * 3
    assert 'tool_diagnostics' not in eventos[-1]


def test_mencoes_intercaladas(estrito, monkeypatch):
    from llm_http_server.tools import CallParser
    original = CallParser._call_end
    visitas = []
    def contar(self, inicio=0):
        visitas.append((id(self._buffer), inicio))
        return original(self, inicio)
    monkeypatch.setattr(CallParser, '_call_end', contar)
    texto = ('Use <tool_call> aqui. ' + XML + ' ') * 1000
    eventos = list(gerar(texto, 'qwen', {}))
    assert sum(e['type'] == 'tool_call' for e in eventos) == 1000
    assert len(visitas) == len(set(visitas)) == 1000
    assert len({buffer for buffer, _ in visitas}) == 1


def test_esquemas_com_referencias(estrito):
    esquema = {'$defs': {'i': {'type': 'integer'}}, 'properties': {'id': {'$ref': '#/$defs/i'}}}
    texto = XML.replace('</function>', '<parameter=id>0</parameter></function>')
    assert list(gerar(texto, 'qwen', esquema))[1]['arguments'] == {'id': 0}
    esquema['properties'] = {'x': {'oneOf': [{'properties': {'v': {'$ref': '#/$defs/i'}}},
                                             {'properties': {'v': {'type': 'string'}}}]}}
    valor = {'x': {'v': 'abc'}}
    assert list(gerar('[TOOL_CALLS]lookup[ARGS]' + json.dumps(valor), schema=esquema))[1]['arguments'] == valor
    esquema = {'properties': {'id': {'const': 0, 'enum': [1, 2]}}}
    assert list(gerar(VALIDA, schema=esquema))[-1]['type'] == 'error'


@pytest.mark.parametrize('alvo,valor', [({'properties': {'v': {'type': 'integer'}}, 'required': ['v']}, {'v': 1}),
                                         ({'items': {'type': 'integer'}}, [1])])
def test_referencia_sem_tipo(estrito, alvo, valor):
    esquema = {'$defs': {'obj': alvo}, 'properties': {'x': {'anyOf': [{'$ref': '#/$defs/obj'}, {'type': 'null'}]}}}
    texto = XML.replace('</function>', f'<parameter=x>{json.dumps(valor)}</parameter></function>')
    assert list(gerar(texto, 'qwen', esquema))[1]['arguments'] == {'x': valor}


def test_orcamento_booleanos(estrito):
    from llm_http_server.tools import ParseError, _schema_types
    with pytest.raises(ParseError, match='budget'):
        _schema_types({'anyOf': [False, True, {'type': 'integer'}]}, raiz={}, limite=[3])


def test_chave_nao_serializavel(estrito):
    ruim = {'type': 'tool_call', 'name': 'lookup', 'arguments': {(1, 2): 'SECRET'}}
    boa = dict(ruim, arguments={'id': 1})
    entrada = iter([ruim, boa, {'type': 'end', 'reason': 'end_turn'}])
    chamada, fim = validar_eventos_diretos(entrada, {'tools': ferramentas({'additionalProperties': True})})
    assert chamada['arguments'] == {'id': 1} and fim['tool_validation']['rejected'] == 1


def test_orcamento(estrito, monkeypatch):
    from llm_http_server import tools
    original = tools._aceita_valor
    def conferir(*args, **kwargs):
        assert kwargs['limite'] is not None
        return original(*args, **kwargs)
    monkeypatch.setattr(tools, '_aceita_valor', conferir)
    esquema = {'properties': {'x': {'type': 'array', 'items': {'anyOf': [False] * 99 + [{}]}}}}
    texto = '[TOOL_CALLS]lookup[ARGS]' + json.dumps({'x': [0] * 2000})
    assert list(gerar(texto, schema=esquema))[-1]['type'] == 'error'


def test_indice_truncado(estrito):
    fim = list(gerar(VALIDA + '[TOOL_', motivo='max_tokens'))[-1]
    assert fim['tool_validation']['errors'] == [{'code': 'truncated_tool_call', 'call_index': 1}]


def test_restricao_compat(monkeypatch):
    monkeypatch.setenv('LLM_HTTP_TOOL_VALIDATION', 'compat')
    monkeypatch.setenv('LLM_HTTP_TOOL_ERROR_POLICY', 'compat')
    pedido = {'tools': ferramentas(ESQUEMA), 'restrict_tools': True}
    eventos = list(gerar(XML.replace('lookup', 'other'), 'qwen', pedido=pedido))
    assert eventos[1]['synthetic'] and 'outside allowed_tools' in eventos[1]['delta']


def test_eventos_mutaveis_e_ids(estrito):
    pedido = {'tools': ferramentas({'properties': {'1': {'type': 'integer'}, 'ids': {'items': {'type': 'integer'}}},
                                    'additionalProperties': True})}
    def fonte():
        for chave, args in [('a', {1: 'x'}), ('b', {'1': 7, 1: 'x'}), ('c', {'x': [{1: 'x'}]}), (7, {}), ([1], {})]:
            yield {'type': 'tool_call', 'id': chave, 'name': 'lookup', 'arguments': args}
        valores = [1]
        yield {'type': 'tool_call', 'id': 'good', 'name': 'lookup', 'arguments': {'ids': valores}}
        valores[0] = 'changed'
        yield {'type': 'end', 'reason': 'end_turn'}
    chamada, fim = validar_eventos_diretos(fonte(), pedido)
    assert chamada['arguments'] == {'ids': [1]} and chamada['id'] == 'good'
    assert fim['reason'] == 'tool_call' and fim['tool_validation']['rejected'] == 5


def test_fim_direto(estrito):
    pedido = {'tools': ferramentas(ESQUEMA)}
    chamada = {'type': 'tool_call', 'id': 'id', 'name': 'lookup', 'arguments': {'id': 0}}
    fim = {'type': 'end', 'reason': 'end_turn'}
    assert list(validar_eventos_diretos(iter([chamada, fim]), pedido))[-1]['reason'] == 'tool_call'
    entrada = [{'type': 'text', 'delta': 'Ok.'}, dict(chamada, arguments={}),
               dict(fim, reason='stop_sequence', matched_stop='STOP')]
    fim = list(validar_eventos_diretos(iter(entrada), pedido))[-1]
    assert fim['reason'] == 'stop_sequence' and fim['matched_stop'] == 'STOP'


def test_funcao_textual_incompleta(estrito):
    for conteudo in ('SECRET', 'SECRET' + XML):
        texto = '<tool_call>lookup({"x":"' + conteudo + '"})'
        eventos = list(gerar(texto, 'qwen', {}))
        assert [e['type'] for e in eventos] == ['start', 'error']
        assert 'SECRET' not in json.dumps(eventos)


def test_orcamento_fila(estrito):
    schema = {'properties': {'x': {'anyOf': [{'type': 'string'}] * 40000}}}
    eventos = gerar('[TOOL_CALLS]lookup[ARGS]{"x":"ok"}', schema=schema)
    inicio, chamada, fim = validar_eventos_diretos(eventos, {'tools': ferramentas(schema)})
    assert chamada['arguments'] == {'x': 'ok'} and fim['reason'] == 'tool_call'


@pytest.mark.parametrize('uniao', ['oneOf', 'anyOf'])
@pytest.mark.parametrize('adicionais', [{}, {'additionalProperties': True}])
def test_conversao_uniao_raiz(estrito, uniao, adicionais):
    schema = {**adicionais, uniao: [{'properties': {'id': {'type': 'integer'}}, 'required': ['id']}, {'required': ['nome']}]}
    texto = XML.replace('</function>', '<parameter=id>0</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1]['arguments'] == {'id': 0}


def test_uniao_exclui_ramo_sem_campo_obrigatorio(estrito):
    schema = {'oneOf': [{'properties': {'id': {'type': 'string'}}, 'required': ['id']},
                        {'properties': {'id': {'type': 'integer'}}, 'required': ['id', 'extra']}]}
    texto = XML.replace('</function>', '<parameter=id>0</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1]['arguments'] == {'id': '0'}
    texto = texto.replace('</function>', '<parameter=extra>x</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1]['arguments'] == {'id': 0, 'extra': 'x'}


@pytest.mark.parametrize('livre,esperado', [(True, '0'), (False, 0)])
def test_string_direta_em_uniao(estrito, livre, esperado):
    schema = {'oneOf': [ESQUEMA, {'required': ['id' if livre else 'nome']}]}
    chamada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': '0'}}
    eventos = validar_eventos_diretos(gerar(chamada, schema=schema), {'tools': ferramentas(schema)})
    inicio, resposta, fim = eventos
    assert resposta['arguments'] == {'id': esperado} and fim['reason'] == 'tool_call'


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
@pytest.mark.parametrize('valor', ['123', '000', 'ABC'])
def test_string_com_padrao_em_uniao(monkeypatch, perfil, valor):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    campo = {'oneOf': [{'type': 'string', 'pattern': '^[0-9]+$'},
                       {'type': 'string', 'pattern': '^[A-Z]+$'}, {'type': 'integer'}]}
    schema = {'properties': {'id': campo}}
    args = {'id': valor}
    for entrada in ({'type': 'tool_call', 'name': 'lookup', 'arguments': args},
                    '[TOOL_CALLS]lookup[ARGS]' + json.dumps(args)):
        inicio, resposta, fim = gerar(entrada, schema=schema)
        assert resposta['arguments'] == {'id': valor} and fim['reason'] == 'tool_call'


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
def test_chaves_qwen_distintas(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    schema = {'properties': {k: {'type': 'string'} for k in ('campo', ' campo ')}}
    corpo = '<parameter= campo >X</parameter><parameter=campo>Y</parameter>'
    inicio, chamada, fim = gerar(XML.replace('</function>', corpo + '</function>'), 'qwen', schema)
    assert chamada['arguments'] == {' campo ': 'X', 'campo': 'Y'}
    assert fim['reason'] == 'tool_call'


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
@pytest.mark.parametrize('texto', ['<tool_call>', '  <tool_call>\n', 'Use <tool_call>'])
def test_abertura_literal_no_fim(monkeypatch, perfil, texto):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    eventos = list(gerar(texto, 'qwen'))
    assert ''.join(e.get('delta', '') for e in eventos) == texto
    assert eventos[-1]['reason'] == 'end_turn' and 'tool_diagnostics' not in eventos[-1]


def test_abertura_forcada_ou_truncada(estrito):
    pedido = {'tools': ferramentas(ESQUEMA), 'tool_choice': {'type': 'required'}}
    assert list(gerar('', 'qwen', pedido=pedido))[-1]['reason'] == 'invalid_tool_call'
    eventos = list(gerar('<tool_call>', 'qwen', motivo='max_tokens'))
    assert eventos[-1]['reason'] == 'max_tokens' and not any(e.get('delta') for e in eventos)


@pytest.mark.parametrize('raiz', [True, False])
def test_discriminadores_com_referencia(estrito, raiz):
    defs = {'digitos': {'type': 'string', 'pattern': '^[0-9]+$'},
            'letras': {'type': 'string', 'pattern': '^[A-Z]+$'}}
    opcoes = [{'$ref': '#/$defs/digitos'}, {'$ref': '#/$defs/letras'}, {'type': 'integer'}]
    schema = {'oneOf': [{'properties': {'id': opcao}} for opcao in opcoes]} if raiz else {
        'properties': {'id': {'oneOf': opcoes}}}
    schema['$defs'] = defs
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': '123'}}
    eventos = list(gerar(entrada, schema=schema))
    assert eventos[1].get('arguments') == {'id': '123'}


@pytest.mark.parametrize('inverter', [False, True])
def test_anyof_nao_descarta_alternativa_certa(estrito, inverter):
    ambiguo = {'oneOf': [{'type': 'string', 'pattern': '^[0-9]{3}$'}, {'type': 'string'}]}
    opcoes = [{'type': 'string'}, ambiguo]
    schema = {'properties': {'id': {'anyOf': opcoes[::-1] if inverter else opcoes}}}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': '123'}}
    assert list(gerar(entrada, schema=schema))[1].get('arguments') == {'id': '123'}


def test_oneof_aninhado_com_referencia(estrito):
    interno = {'oneOf': [{'type': 'string', 'pattern': '^[A-Z]+$'}, {'$ref': '#/$defs/minusculas'}]}
    schema = {'$defs': {'minusculas': {'type': 'string', 'pattern': '^[a-z]+$'}},
              'properties': {'id': {'oneOf': [{'type': 'string'}, interno, {'type': 'integer'}]}}}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': '123'}}
    assert list(gerar(entrada, schema=schema))[1].get('arguments') == {'id': '123'}


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
def test_padrao_fora_do_subconjunto_sem_disputa(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    campo = {'oneOf': [{'type': 'string', 'pattern': '^[0-9]{3}$'}, {'type': 'integer'}]}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': '123'}}
    eventos = list(gerar(entrada, schema={'properties': {'id': campo}}))
    assert eventos[1].get('arguments') == {'id': '123'}


def test_padrao_ambiguo_nao_executa_regex_do_cliente(estrito):
    campo = {'oneOf': [{'type': 'string', 'pattern': '^(a+)+$'}, {'type': 'string'}, {'type': 'integer'}]}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 'a' * 5000 + '!'}}
    inicio, fim = gerar(entrada, schema={'properties': {'id': campo}})
    assert fim['type'] == 'error' and fim['tool_validation']['errors'][0]['code'] == 'invalid_schema'


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
def test_padrao_na_conversao_da_raiz(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    tipos = [{'type':'string', 'pattern':'^[A-Z]+$'}, {'type':'integer'}]
    schema = {'oneOf': [{'required':['id'], 'properties':{'id': t}} for t in tipos]}
    entrada = {'type':'tool_call', 'name':'lookup', 'arguments':{'id':'123'}}
    assert list(gerar(entrada, schema=schema))[1].get('arguments') == {'id':123}


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
def test_texto_qwen_aceito_por_adicionais(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    schema = {'oneOf': [{'required': ['id'], 'properties': {'id': {'type': 'string', 'pattern': '^[A-Z]+$'}}},
                        {'required': ['id'], 'additionalProperties': {'type': 'string'}}]}
    texto = XML.replace('</function>', '<parameter=id>abc</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1].get('arguments') == {'id': 'abc'}


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
@pytest.mark.parametrize('texto,valor', [('["abc"]', '["abc"]'), ('["ABC"]', ['ABC'])])
def test_candidato_composto_qwen(monkeypatch, perfil, texto, valor):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    tipos = [{'type': 'array', 'items': {'type': 'string', 'pattern': '^[A-Z]+$'}}, {'type': 'string'}]
    schema = {'oneOf': [{'required': ['id'], 'properties': {'id': t}} for t in tipos]}
    xml = XML.replace('</function>', '<parameter=id>' + texto + '</parameter></function>')
    assert list(gerar(xml, 'qwen', schema))[1].get('arguments') == {'id': valor}


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
@pytest.mark.parametrize('adicional', [{'type': 'array'}, {'type': 'array', 'items': {'type': 'integer'}}])
def test_lista_qwen_por_adicionais(monkeypatch, perfil, adicional):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    lista = {'type': 'array', 'items': {'type': 'string', 'pattern': '^[A-Z]+$'}}
    schema = {'oneOf': [{'required': ['id'], 'properties': {'id': lista}},
                        {'required': ['id'], 'additionalProperties': adicional}]}
    xml = XML.replace('</function>', '<parameter=id>["abc"]</parameter></function>')
    eventos = list(gerar(xml, 'qwen', schema))
    if 'items' in adicional:
        assert eventos[-1]['reason'] == 'invalid_tool_call'
    else:
        assert eventos[1].get('arguments') == {'id': ['abc']}


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
@pytest.mark.parametrize('inverter', [False, True])
def test_dica_adicional_nao_substitui_texto(monkeypatch, perfil, inverter):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    texto = {'type': 'string'}
    lista = {'type': 'array', 'items': {'type': 'string', 'pattern': '^[A-Z]+$'}}
    ramos = [{'properties': {'modo': texto, 'id': tipo}} for tipo in (lista, texto)]
    ramos.append({'properties': {'modo': {'const': 'lista'}}, 'additionalProperties': {'type': 'array'}})
    schema = {'oneOf': [dict(ramo, required=['id', 'modo']) for ramo in ramos]}
    campos = ['<parameter=modo>texto</parameter>', '<parameter=id>["abc"]</parameter>']
    xml = XML.replace('</function>', ''.join(campos[::-1] if inverter else campos) + '</function>')
    assert list(gerar(xml, 'qwen', schema))[1].get('arguments') == {'modo': 'texto', 'id': '["abc"]'}


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
def test_delimitadores_no_documento(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    schema = {'properties': {'id': {'type': 'string'}, 'note': {'type': 'string'}}}

    def bloco(valor):
        return f'<tool_call>\n<function=lookup>\n<parameter=id>\n{valor}\n</parameter>\n</function>\n</tool_call>'

    exemplo = bloco('example')
    for valor in ['use `<parameter=id>` here', 'x</parameter><parameter=note>y', exemplo]:
        chamadas = [e['arguments'] for e in gerar(bloco(valor), 'qwen', schema) if e['type'] == 'tool_call']
        assert chamadas == [{'id': valor}]
    hermes = '<tool_call>\n{"name":"lookup","arguments":{}}\n</tool_call>'
    for inicio in ['a\n</tool_call>\n<tool_call>\n<function=lookup>\n<parameter=id>\nsample\n',
                   'sample\n</parameter>\n</function>\n</tool_call>\n', 'Doc\n' + bloco('x\n' + hermes + '\ny')]:
        eventos = list(gerar(bloco(inicio + '\n' + exemplo + '\nend'), 'qwen', schema))
        assert not any(e['type'] == 'tool_call' for e in eventos)
        assert eventos[-1]['tool_diagnostics']
    eventos = list(gerar(exemplo.removeprefix('<tool_call>\n'), 'qwen', schema))
    assert eventos[-1]['tool_validation']['errors'][0]['code'] == 'missing_tool_opening'
    assert not any(e['type'] == 'tool_call' for e in eventos)
    for cerca in ['`', '```']:
        for fim in ['', cerca]:
            assert not any(e['type'] == 'tool_call' for e in gerar('Example: ' + cerca + VALIDA + fim))
        assert sum(e['type'] == 'tool_call' for e in gerar(cerca + VALIDA + cerca + '\n' + VALIDA)) == 1


@pytest.mark.parametrize('perfil', ['compat', 'strict', 'recover'])
def test_referencias_de_parametros_e_itens(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    ramos = [{'$ref': '#/$defs/' + k} for k in 'ab']
    defs = {k: {'type': 'object', 'properties': {'kind': {'const': k}}, 'required': ['kind']} for k in 'ab'}
    for campo, valor in [(ramos[0], {'kind': 'a'}), ({'allOf': [ramos[0]]}, {'kind': 'a'}),
                          ({'type': 'array', 'items': {'oneOf': ramos}}, [{'kind': 'b'}])]:
        schema = {'$defs': defs, 'properties': {'id': campo}}
        xml = XML.replace('</function>', '<parameter=id>' + json.dumps(valor) + '</parameter></function>')
        for texto, formato in [(xml, 'qwen'), ('[TOOL_CALLS]lookup[ARGS]' + json.dumps({'id': valor}), 'mistral')]:
            assert list(gerar(texto, formato, schema))[1]['arguments'] == {'id': valor}
    schema = {'$defs': defs, 'properties': {'id': {'type': 'array', 'items': ramos[0]}}}
    eventos = list(gerar('[TOOL_CALLS]lookup[ARGS]{"id":[{}]}', schema=schema))
    assert (eventos[1]['type'] == 'tool_call') == (perfil == 'compat')


@pytest.mark.parametrize('perfil', ['strict', 'recover'])
def test_fechamento_em_sufixo_descartado(monkeypatch, perfil):
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', perfil)
    fim = '\n</parameter>\n</function>\n</tool_call>'
    texto = '<tool_call>\n<function=lookup>\n<parameter=id>\nintro' + fim + '\n' + XML + '\n<tool_call>' + fim
    eventos = list(gerar(texto, 'qwen', {'properties': {'id': {'type': 'string'}}}))
    assert eventos[-1]['type'] == 'error'
    assert not any(e['type'] == 'tool_call' for e in eventos)


@pytest.mark.parametrize('restricao', [{'const': 1000000000000000128}, {'enum': [1000000000000000128]}])
def test_inteiro_decimal_com_representacao_curta(restricao):
    schema = {'properties': {'id': {'type': 'integer', **restricao}}}
    prefixo = '[TOOL_CALLS]lookup[ARGS]'
    assert list(gerar(prefixo + '{"id":1000000000000000100.0}', schema=schema))[-1]['type'] == 'error'
    assert list(gerar(prefixo + '{"id":1000000000000000128}', schema=schema))[1]['arguments']['id'] == 1000000000000000128


@pytest.mark.parametrize('modo,x,y', [('a', 1, '2'), ('b', '1', 2)])
def test_tipos_opostos_por_ramo(modo, x, y):
    schema = {'oneOf': [{'required': ['mode', 'x', 'y'], 'properties': {
        'mode': {'const': k}, 'x': {'type': tx}, 'y': {'type': ty}}}
        for k, tx, ty in [('a', 'integer', 'string'), ('b', 'string', 'integer')]]}
    campos = f'<parameter=mode>{modo}</parameter><parameter=x>1</parameter><parameter=y>2</parameter>'
    xml = XML.replace('</function>', campos + '</function>')
    assert list(gerar(xml, 'qwen', schema))[1]['arguments'] == {'mode': modo, 'x': x, 'y': y}


def test_preservar_conversao_explicita_ao_restaurar_adicionais():
    inteiro, texto = {'type': 'integer'}, {'type': 'string'}
    schema = {'oneOf': [{'properties': {'x': inteiro, 'y': texto}},
                        {'properties': {'x': texto, 'y': {'const': 0}}},
                        {'properties': {'x': texto}, 'additionalProperties': inteiro}]}
    xml = XML.replace('</function>', '<parameter=x>1</parameter><parameter=y>2</parameter></function>')
    assert list(gerar(xml, 'qwen', schema))[1]['arguments'] == {'x': 1, 'y': '2'}


def test_chave_exata_allof_e_literal_discriminado():
    schema = {'properties': {'id': {'type': 'string'}}, 'additionalProperties': True,
              'allOf': [{'properties': {' id ': {'type': 'string'}}}]}
    texto = XML.replace('</function>', '<parameter= id >X</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1]['arguments'] == {' id ': 'X'}
    schema = {'oneOf': [{'required': ['id', 'mode'], 'properties': {'mode': {'const': modo}, 'id': {'type': tipo}}}
                        for modo, tipo in [('text', 'string'), ('number', 'integer')]]}
    texto = XML.replace('</function>', '<parameter=mode>text</parameter><parameter=id>123</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1]['arguments'] == {'mode': 'text', 'id': '123'}


@pytest.mark.parametrize('inverter', [False, True])
def test_anyof_com_referencia_ausente(inverter):
    ramos = [{'type': 'object'}, {'$ref': '#/missing'}]
    schema = {'anyOf': ramos[::-1] if inverter else ramos}
    assert list(gerar(INVALIDA, schema=schema))[1]['arguments'] == {}
    assert list(gerar(INVALIDA, schema={'oneOf': ramos}))[-1]['type'] == 'error'


def test_cancelamento_durante_argumento(monkeypatch):
    from types import SimpleNamespace
    from llm_http_server import tools
    instante = [0]
    monkeypatch.setattr(tools, 'time', SimpleNamespace(monotonic=lambda: instante[0]))
    fechado = []

    def fonte():
        try:
            yield {'type': 'text', 'delta': '<tool_call><function=lookup><parameter=id>'}
            for instante[0] in [0.5, 1, 1.5, 2]:
                yield {'type': 'text', 'delta': '1'}
        finally:
            fechado.append(True)

    eventos = parse_events(fonte(), prepare_tools({'tools': ferramentas(ESQUEMA)}), False)
    for segundo in (1, 2):
        assert next(eventos) == {'type': 'phase', 'phase': 'generating'}
        assert instante[0] == segundo
    eventos.close()
    assert fechado


def test_referencias_irmas_compat():
    ramos = [{'$ref':'#/$defs/s', 'pattern':p} for p in ('^[0-9]+$', '^[A-Z]+$')]
    schema = {'$defs':{'s':{'type':'string'}}, 'properties':{'id':{'oneOf':ramos + [{'type':'integer'}]}}}
    for valor in (123, '123', 'ABC'):
        args = {'id':valor}
        entrada = '[TOOL_CALLS]lookup[ARGS]' + json.dumps(args)
        assert list(gerar(entrada, schema=schema))[1].get('arguments') == args


def test_chave_exata_no_ramo_qwen(estrito):
    schema = {'properties':{'campo':{'type':'string'}}, 'additionalProperties':True,
              'oneOf':[{'required':[' campo '], 'properties':{' campo ':{'type':'string'}}}, {'required':['outro']}]}
    texto = XML.replace('</function>', '<parameter= campo >X</parameter></function>')
    assert list(gerar(texto, 'qwen', schema))[1].get('arguments') == {' campo ':'X'}


def test_mencao_terminal_acumulada(estrito):
    texto = 'Use <tool_call> aqui. Exemplo: <tool_call>'
    eventos = list(gerar(texto, 'qwen'))
    assert ''.join(e.get('delta','') for e in eventos) == texto
    assert 'tool_diagnostics' not in eventos[-1]


def test_strings_decodificadas_sem_busca_de_dicas(estrito):
    schema = {'additionalProperties': True, 'anyOf': [{}] + [{'required': [f'k{i}']} for i in range(35000)]}
    eventos = gerar('[TOOL_CALLS]lookup[ARGS]{"a":"x","b":"y"}', schema=schema)
    inicio, chamada, fim = validar_eventos_diretos(eventos, {'tools': ferramentas(schema)})
    assert chamada['arguments'] == {'a': 'x', 'b': 'y'} and fim['reason'] == 'tool_call'


def test_lista_grande_com_conversao_direta(estrito):
    schema = {'properties': {'dados': {'type': 'array', 'items': {'type': 'integer'}}, 'id': {'type': 'integer'}}}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'dados': [0] * 50000, 'id': '1'}}
    eventos = validar_eventos_diretos(gerar(entrada, schema=schema), {'tools': ferramentas(schema)})
    inicio, chamada, fim = eventos
    assert chamada['arguments'] == {'dados': entrada['arguments']['dados'], 'id': 1}
    assert fim['reason'] == 'tool_call'


@pytest.mark.parametrize('ramos,resultado', [(200, 'end'), (300, 'error')])
def test_visitas_em_campos_reutilizados(estrito, ramos, resultado):
    campos = {f'k{i}': [] for i in range(400)}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {**campos, 'id': 'abc'}}
    # Force traversal of all branches: only the last is a definite match.
    eventos = list(gerar(entrada, schema={'anyOf': [{'const': None} for _ in range(ramos - 1)] + [{}]}))
    assert eventos[-1]['type'] == resultado
    if resultado == 'error':
        assert eventos[-1]['tool_validation']['rejected'] == 1
        assert not any(e['type'] == 'tool_call' for e in eventos)
    else:
        assert eventos[1]['arguments'] == entrada['arguments']


def test_lista_grande_em_uniao_direta(estrito):
    schema = {'properties': {'dados': {'type': 'array', 'items': {'type': 'integer'}}},
              'additionalProperties': True, 'anyOf': [ESQUEMA, {'required': ['nome']}]}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'dados': [0] * 50000, 'id': '1'}}
    inicio, chamada, fim = validar_eventos_diretos(gerar(entrada, schema=schema), {'tools': ferramentas(schema)})
    assert chamada['arguments'] == {'dados': entrada['arguments']['dados'], 'id': 1}
    assert fim['reason'] == 'tool_call'


def test_erro_de_conversao_na_uniao(estrito):
    schema = {'oneOf': [ESQUEMA, {'required': ['nome']}]}
    entrada = {'type': 'tool_call', 'name': 'lookup', 'arguments': {'id': 'abc'}}
    inicio, fim = gerar(entrada, schema=schema)
    assert fim['type'] == 'error'
    assert fim['tool_validation']['errors'][0]['code'] == 'invalid_argument_type'


def test_unicode_nome(estrito):
    evento = {'type': 'tool_call', 'name': 'lookup\ud800', 'arguments': {}}
    assert list(gerar(evento))[-1]['type'] == 'error'
    assert list(gerar('[TOOL_CALLS][{"name":"lookup\\ud800","arguments":{}}]'))[-1]['type'] == 'error'


def test_lista_cortada(estrito):
    texto = '[TOOL_CALLS][{"name":"lookup","arguments":{"id":1}},{"name":"lookup","arguments":'
    inicio, chamada, fim = gerar(texto, motivo='max_tokens')
    assert chamada['arguments'] == {'id': 1} and fim['reason'] == 'max_tokens'
    assert fim['tool_validation']['errors'] == [{'code': 'truncated_tool_call', 'call_index': 1}]
    assert list(gerar(texto))[-1]['type'] == 'error'


def test_precisao_http(estrito):
    motor = Motor()
    motor.formato = 'mistral'
    corpo = {'model': 'test-model', 'messages': [{'role': 'user', 'content': 'test'}],
             'tools': ferramentas({'properties': {'id': {'const': 'NUMBER'}}})}
    raw = json.dumps(corpo).encode().replace(b'"NUMBER"', b'9007199254740993.0')
    with running_server(motor, FakeRegistry()) as srv:
        for valor, codigo in [(9007199254740992, 422), (9007199254740993, 200)]:
            motor.texto = '[TOOL_CALLS]lookup[ARGS]' + json.dumps({'id': valor})
            assert http_request(srv, 'POST', '/v1/chat/completions', raw=raw)[0] == codigo
        assert http_request(srv, 'POST', '/v1/chat/completions',
                            raw=raw.replace(b'9007199254740993.0', b'0.10000000000000001'))[0] == 400


class Motor(FakeEngine):
    def generate(self, request):
        if self.formato == 'direct':
            yield {'type': 'start', 'id': request['id'], 'prompt_tokens': 4, 'reused_tokens': 0}
            yield {'type': 'tool_call', 'id': 'bad', 'name': 'lookup', 'arguments': {}}
            if self.texto.endswith(VALIDA):
                yield {'type': 'tool_call', 'id': 'good', 'name': 'lookup', 'arguments': {'id': 0}}
            yield {'type': 'end', 'reason': 'tool_call', 'output_tokens': 5, 'metrics': {}}
        else:
            yield from gerar(self.texto, self.formato, pedido=request)


@pytest.mark.parametrize('rota', ['chat/completions', 'responses', 'messages'])
@pytest.mark.parametrize('formato', ['mistral', 'qwen', 'direct'])
def test_apis(estrito, rota, formato):
    motor = Motor()
    motor.formato = formato
    registro = FakeRegistry()
    corpo = {'model': 'test-model', 'max_tokens': 128, 'messages': [{'role': 'user', 'content': 'test'}],
             'tools': ferramentas(ESQUEMA)}
    if rota == 'responses':
        corpo = {'model': 'test-model', 'input': 'test', 'tools': [{'type': 'function', 'name': 'lookup',
                                                                     'parameters': ESQUEMA}]}
    if rota == 'messages':
        corpo['tools'] = [{'name': 'lookup', 'input_schema': ESQUEMA}]
    ruim, boa = INVALIDA, VALIDA
    if formato == 'qwen':
        ruim, boa = XML, XML.replace('</function>', '<parameter=id>0</parameter></function>')
    with running_server(motor, registro) as srv:
        for stream in (False, True):
            for parcial in (False, True):
                motor.texto = ruim + (boa if parcial else '')
                status, _, dados = http_request(srv, 'POST', '/v1/' + rota, dict(corpo, stream=stream),
                                                headers={'anthropic-version': '2023-06-01'})
                assert b'Please retry' not in dados and b'[TOOL_CALLS]' not in dados and b'<tool_call>' not in dados
                if parcial:
                    assert status == 200 and b'lookup' in dados, dados
                elif stream:
                    assert b'error' in dados and b'invalid tool call' in dados, dados
                    assert b'response.completed' not in dados and b'message_stop' not in dados
                    if rota == 'responses':
                        assert b'response.failed' in dados and b'invalid_tool_call' in dados
                else:
                    assert status == 422 and 'error' in json.loads(dados), dados
                linha = registro.requests(1)[0]
                assert linha['status'] == (200 if parcial else 422)
                assert linha['tool_validation']['accepted'] == int(parcial)
