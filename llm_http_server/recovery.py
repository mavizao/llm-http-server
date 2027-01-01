"""Private, bounded tool correction within one HTTP admission. No tool dispatch."""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Callable, Iterator

from .contract import Engine, Event, Request, output_budget, resolve_prompt_tokens
from .tools import FalhaFerramenta, validar_eventos_diretos, validate_history

class TentativaExpirada(Exception):
    """The queue closed or the retry deadline elapsed before physical admission."""


class Tentativa(dict):
    """Private retry with a gate kept outside the engine's request fields."""
    verificar: Callable[[], None]


class EscolhaMultipla(dict):
    """Server-only admission marker. Multiple choices use strict validation without retries."""


MIN_SAIDA = 32
MAX_FEEDBACK = 512
PRAZO_S = 120.0
ORIENTACOES = {
    'missing_required_argument': 'Supply every required field.',
    'invalid_argument_type': 'Check the argument types in the declared schema.',
    'invalid_argument_schema': 'Match the declared argument schema, including enum and const constraints.',
    'invalid_json': 'Use a complete JSON object for the arguments.',
    'missing_arguments_marker': 'Use the complete tool-call format including arguments.',
    'invalid_function_name': 'Use an exact declared function name.',
    'invalid_call_id': 'Use a valid tool call identifier.',
    'duplicate_argument': 'Supply each argument only once.',
    'disallowed_function': 'Use only the permitted tools.',
    'missing_tool_call': 'The request requires a tool call.',
    'invalid_tool_call': 'Use the complete tool-call format and the declared schemas.',
}
_NOME = re.compile(r'[A-Za-z0-9_.:/-]{1,64}')


def _decisao_privada(fim: Event) -> tuple[str | None, tuple]:
    """Decide on the original diagnostics. Only the allowlisted code may be logged."""
    detalhes = fim.get('tool_validation', {})
    if not isinstance(detalhes, dict) or not isinstance(detalhes.get('errors', []), list):
        return None, ()
    assinatura = []
    for erro in detalhes.get('errors', []):
        if not isinstance(erro, dict):
            return None, ()
        codigo, nome = erro.get('code'), erro.get('function')
        campos, indice = erro.get('missing', []), erro.get('call_index')
        if (not isinstance(codigo, str) or codigo not in ORIENTACOES
                or (nome is not None and not isinstance(nome, str))
                or not isinstance(campos, list) or not all(isinstance(c, str) for c in campos)
                or (indice is not None and type(indice) is not int)):
            return None, ()
        assinatura.append((codigo, nome, tuple(campos), indice))
    return (assinatura[0][0] if assinatura else 'invalid_tool_call'), tuple(assinatura)


def _corrigir(original: Request, fim: Event, codigo: str, restante: int) -> Request:
    """Always branch from the original. Never promote model output to system instructions."""
    novo = dict(original, id=uuid.uuid4().hex, max_tokens=restante)
    orientacao = ('Tool validation failed. No operation was executed. ' + ORIENTACOES[codigo]
                  + ' Retry the original request without repeating this message.')
    chamada = fim.chamada if isinstance(fim, FalhaFerramenta) else None
    if chamada is not None:
        nome, argumentos = chamada
        declaradas = {t['function']['name']: t['function'].get('parameters') or {} for t in original['tools']}
        # Do not reinsert control markers from arbitrary string arguments into another template.
        bruto = json.dumps(argumentos, ensure_ascii=False)
        if (nome in declaradas and _NOME.fullmatch(nome) and len(bruto) <= 2048
                and not any(c in bruto for c in ('<', '>', '[', ']'))):
            obrigatorios = declaradas[nome].get('required', [])
            if not isinstance(obrigatorios, list) or not all(isinstance(k, str) for k in obrigatorios):
                raise ValueError('Invalid required fields in tool schema')
            faltam = [k for k in obrigatorios if k not in argumentos and _NOME.fullmatch(k)]
            erro = {'code': codigo, 'executed': False, 'message': orientacao, 'missing': faltam[:16]}
            mensagens = original['messages']
            usados = {c['id'] for m in mensagens for c in m.get('tool_calls') or []}
            identificador = next(f'r{i:08d}' for i in range(len(usados) + 1) if f'r{i:08d}' not in usados)
            tentativa = {'id': identificador, 'name': nome, 'arguments': argumentos}
            novo['messages'] = [*mensagens, {'role': 'assistant', 'content': '', 'tool_calls': [tentativa]},
                                {'role': 'tool', 'tool_call_id': identificador,
                                 'content': json.dumps({'error': erro}, separators=(',', ':'))}]
            validate_history(novo['messages'])
            return novo
    novo['system'] = (original.get('system') or '') + '\n\n' + orientacao
    return novo


def _falha(fim: Event, codigo: str) -> Event:
    if (fim.get('tool_validation') or {}).get('errors'):
        return dict(fim, type='error', reason='invalid_tool_call', message='The model generated an invalid tool call.')
    return dict(fim, type='error', reason='invalid_tool_call', message='The model generated an invalid tool call.',
                tool_diagnostics=[codigo], tool_validation={'detected': 0, 'accepted': 0, 'rejected': 0,
                                                           'errors': [{'code': codigo}]})


def _terminal_privado(fim: Event, chamadas: int) -> Event:
    """Never forward arbitrary engine diagnostics from an attempt with private history."""
    if fim['type'] == 'error' and fim.get('reason') != 'invalid_tool_call':
        return {'type': 'error', 'message': 'Generation failed during tool recovery.'}
    if isinstance(fim, FalhaFerramenta):
        # The parser owns these diagnostics and the sidecar, not arbitrary engine fields.
        return FalhaFerramenta({'type': 'error', 'reason': 'invalid_tool_call',
                                'message': 'The model generated an invalid tool call.',
                                'tool_validation': fim['tool_validation'], 'tool_diagnostics': fim['tool_diagnostics']},
                               fim.chamada)
    resultado = dict(fim) if fim['type'] == 'end' else _falha({}, 'invalid_tool_call')
    resultado.pop('tool_diagnostics', None)
    resultado.pop('tool_validation', None)
    detalhes = fim.get('tool_validation')
    if isinstance(detalhes, dict) and isinstance(detalhes.get('errors'), list):
        permitidos = set(ORIENTACOES) | {'invalid_schema', 'unknown_function', 'truncated_tool_call', 'parallel_call_rejected'}
        codigos = [e['code'] for e in detalhes['errors'] if isinstance(e, dict)
                   and isinstance(e.get('code'), str) and e['code'] in permitidos]
        if codigos:
            rejeitadas = sum(c != 'unknown_function' for c in codigos)
            resultado['tool_diagnostics'] = codigos
            resultado['tool_validation'] = {'accepted': chamadas, 'rejected': rejeitadas,
                                            'detected': chamadas + rejeitadas, 'errors': [{'code': c} for c in codigos]}
    return resultado


def _observados(fonte: Iterator[Event], cancelar: Callable[[], bool]) -> Iterator[Event]:
    """Check every physical boundary, even if the next layer suppresses an event."""
    while not cancelar():
        try:
            evento = next(fonte)
        except StopIteration:
            return
        if cancelar():
            return
        yield evento


def recuperar(original: Request, motor: Engine, abrir: Callable[[Request], Iterator[Event]],
              cancelar: Callable[[], bool], extras: int, registro: dict, *,
              encerrando: Callable[[], bool] = lambda: False, medir: Callable | None = None) -> Iterator[Event]:
    """One public generation, sequential physical iterators, no admission or dispatch here."""
    inicio = time.monotonic()
    atual = original
    obrigatoria = (original.get('tool_choice') or {}).get('type') in ('required', 'specific')
    tentativas = []
    assinaturas = set()
    primeiro = None
    total = 0
    raciocinio = 0
    medicao_completa = True
    visivel = None
    limite = None
    def verificar() -> None:
        if cancelar() or encerrando():
            raise TentativaExpirada('closing')
        if time.monotonic() - inicio >= PRAZO_S:
            raise TentativaExpirada('deadline')

    for indice in range(extras + 1):
        if cancelar():
            return
        comeco = time.monotonic()
        instante = time.time()
        anterior = None
        if indice:
            anterior = fim
            registro.update(attempts=indice + 1, outcome='interrupted')
        fonte = None
        inicio_fisico = fim = None
        chamadas = 0
        retidos = []
        try:
            if indice:
                verificar()
            fonte = abrir(atual)
            for evento in validar_eventos_diretos(_observados(fonte, cancelar), atual):
                if cancelar():
                    return
                tipo = evento['type']
                if tipo == 'start':
                    inicio_fisico = evento
                    if indice == 0:
                        yield dict(evento, id=original['id'])
                elif tipo in ('end', 'error'):
                    fim = evento
                    break
                elif tipo == 'phase':
                    yield evento
                elif tipo in ('text', 'thinking', 'tool_call'):
                    if tipo == 'tool_call':
                        chamadas += 1
                    if tipo == 'text' and obrigatoria and not chamadas:
                        retidos.append(evento)
                        continue
                    if tipo != 'tool_call' and not evento.get('delta'):
                        continue
                    if visivel is None:
                        visivel = time.monotonic()
                    if tipo == 'tool_call':
                        for trecho in retidos:
                            if cancelar():
                                return
                            yield trecho
                        retidos.clear()
                    if cancelar():
                        return
                    yield evento
        except TentativaExpirada as erro:
            if anterior is None or inicio_fisico is not None:
                raise
            registro.update(attempts=len(tentativas), outcome=str(erro))
            fim = anterior
            break
        finally:
            fechar = getattr(fonte, 'close', None)
            if fechar is not None:
                fechar()
        if cancelar():
            return
        if fim is None:
            raise RuntimeError('Generation ended without a terminal event')
        if inicio_fisico is None and fim['type'] != 'error':
            raise RuntimeError('Generation ended without a start event')
        inicial = inicio_fisico or {}
        prompt, reutilizados = resolve_prompt_tokens(inicial.get('prompt_tokens', 0), inicial.get('reused_tokens', 0), fim)
        if primeiro is None:
            primeiro = (prompt, reutilizados)
        saida = fim.get('output_tokens')
        contavel = type(saida) is int and saida >= 0 and inicio_fisico is not None and prompt > 0
        total += saida if contavel else 0
        medido = (fim.get('metrics') or {}).get('reasoning_tokens')
        if contavel and type(medido) is int and 0 <= medido <= saida:
            raciocinio += medido
        else:
            medicao_completa = False
        if fim['type'] == 'end' and fim['reason'] not in ('max_tokens', 'stop_sequence') and not chamadas and obrigatoria:
            fim = _falha(fim, 'missing_tool_call')
        if retidos and fim['type'] == 'end':
            for trecho in retidos:
                if cancelar():
                    return
                yield trecho
            if cancelar():
                return
        if medir is not None and inicio_fisico is not None:
            medir(atual['id'], instante, prompt, reutilizados, fim)
        invalida = fim['type'] == 'error' and fim.get('reason') == 'invalid_tool_call'
        codigo, assinatura = _decisao_privada(fim) if invalida and contavel else (None, ())
        if indice:
            fim = _terminal_privado(fim, chamadas)
        tentativa = {'prompt': prompt, 'reused': reutilizados, 'output': saida if contavel else None,
                     'duration_ms': round((time.monotonic() - comeco) * 1000, 3),
                     'reason': codigo or fim.get('reason', 'error')}
        tentativas.append(tentativa)
        if not invalida and not indice:
            yield dict(fim)
            return
        registro.update(attempts=len(tentativas), physical=tentativas, recovered=False,
                        initial_error=tentativas[0]['reason'], output_tokens=total)
        if not invalida:
            registro['recovered'] = fim['type'] == 'end' and chamadas > 0 and fim.get('reason') == 'tool_call'
            registro['outcome'] = ('corrected' if registro['recovered'] else 'not_corrected')
            break
        if visivel is not None or chamadas:
            registro['outcome'] = 'already_emitted'
            break
        if not codigo or not contavel or indice >= extras:
            registro['outcome'] = 'exhausted' if indice >= extras else 'not_eligible'
            break
        if assinatura in assinaturas:
            registro['outcome'] = 'repeated_error'
            break
        assinaturas.add(assinatura)
        if encerrando():
            registro['outcome'] = 'closing'
            break
        if time.monotonic() - inicio >= PRAZO_S:
            registro['outcome'] = 'deadline'
            break
        try:
            if limite is None:
                limite = output_budget(primeiro[0], original.get('max_tokens'), motor.capabilities)
            restante = limite - total
            if restante < MIN_SAIDA:
                registro['outcome'] = 'output_budget'
                break
            proximo = _corrigir(original, fim, codigo, restante)
            if raciocinio and original.get('thinking_budget') is not None:
                proximo['thinking_budget'] = max(0, original['thinking_budget'] - raciocinio)
            if cancelar():
                return
            tamanho = motor.count_tokens(proximo)
            if cancelar():
                return
            if tamanho <= 0 or tamanho - primeiro[0] > MAX_FEEDBACK:
                registro['outcome'] = 'feedback_budget'
                break
            proximo['max_tokens'] = output_budget(tamanho, restante, motor.capabilities)
            motor.check_request(proximo)
        except ValueError:
            registro['outcome'] = 'preflight_refused'
            break
        if encerrando():
            registro['outcome'] = 'closing'
            break
        if time.monotonic() - inicio >= PRAZO_S:
            registro['outcome'] = 'deadline'
            break
        atual = Tentativa(proximo)
        atual.verificar = verificar
    if cancelar():
        return
    final = dict(fim)
    if len(tentativas) > 1:
        # The last physical cache estimate and rates are not logical request metrics.
        final.pop('real_engine', None)
        final['usage'] = {'input_tokens': primeiro[0], 'reused_tokens': primeiro[1]}
        final['output_tokens'] = total
        final['metrics'] = {'duration_ms': (time.monotonic() - inicio) * 1000}
        if medicao_completa:
            final['metrics']['reasoning_tokens'] = raciocinio
        final['multiple_attempts'] = True
        final['visible_output_tokens'] = tentativas[-1]['output'] or 0
        if visivel is not None:
            final['metrics']['ttft_ms'] = (visivel - inicio) * 1000
    yield final
