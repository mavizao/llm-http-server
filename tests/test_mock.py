"""Tests of the simulated engine (`llm_http_server.mock`) against the engine contract.

@package tests.test_mock
"""

from __future__ import annotations

import threading
import time

import pytest

from llm_http_server.contract import (CHAVES_METRICAS, SAIDA_MAXIMA, Capacidades, Midia, OrcamentoMidia, PedidoInvalido,
                                 orcamento_saida)
from llm_http_server.mock import MotorSimulado


def pedido(conteudo="Explain how to organize a task list.", **extra) -> dict:
    """Build a minimal request."""
    return {"id": "req_01", "sistema": "You are a helpful assistant.",
            "mensagens": [{"papel": "user", "conteudo": conteudo}], "max_tokens": 1024, "temperatura": 0.0, **extra}


def texto_de(eventos: list[dict], tipo: str = "texto") -> str:
    """Join the deltas of one type."""
    return "".join(e["delta"] for e in eventos if e["tipo"] == tipo)


def motor(**opcoes) -> MotorSimulado:
    """Build an instantaneous engine; `contexto_max` and the other capabilities may come among the options."""
    campos = {nome: opcoes.pop(nome) for nome in ("vagas", "contexto_max", "midias", "raciocinio_padrao", "tokens_midia_max")
              if nome in opcoes}
    capacidades = Capacidades(**{"vagas": 1, "contexto_max": 131072, **campos})
    return MotorSimulado(**{"capacidades": capacidades, "escala_tempo": 0.0, "semente": 7, **opcoes})


def test_events_in_the_order_of_the_contract() -> None:
    """`inicio`, reading progress, `gerando`, text and `fim` with every metric."""
    simulado = motor()
    eventos = list(simulado.gerar(pedido()))
    assert eventos[0] == {"tipo": "inicio", "id": "req_01", "tokens_prompt": simulado.contar_tokens(pedido()),
                          "tokens_reaproveitados": 0}
    gerando = eventos.index({"tipo": "fase", "fase": "gerando"})
    progressos = [e["progresso"] for e in eventos[1:gerando]]
    assert progressos == sorted(progressos) and progressos[-1] == 1.0
    assert {e["tipo"] for e in eventos[gerando + 1:-1]} == {"texto"}
    assert eventos[-1]["motivo"] == "fim_turno"
    assert set(eventos[-1]["metricas"]) == set(CHAVES_METRICAS)


def test_deterministic_text() -> None:
    """The seed and the prompt define the text."""
    a, b, c = (texto_de(list(motor(semente=s).gerar(pedido()))) for s in (1, 1, 2))
    assert a == b != c


def test_max_tokens_and_stop() -> None:
    """`max_tokens` cuts the answer; a stop sequence ends it and does not show up."""
    eventos = list(motor().gerar(pedido(max_tokens=5)))
    assert (eventos[-1]["motivo"], eventos[-1]["tokens_saida"]) == ("max_tokens", 5)
    completo = texto_de(list(motor().gerar(pedido())))
    alvo = " ".join(completo.split(" ")[6:8])
    eventos = list(motor().gerar(pedido(parar=["zzz", alvo])))
    assert eventos[-1]["motivo"] == "parada"
    assert texto_de(eventos) == completo[:completo.find(alvo)]


def test_prefix_cache() -> None:
    """The next turn reuses the previous prompt and answer, until the cache is cleared."""
    simulado = motor()
    primeiro = list(simulado.gerar(pedido()))
    segundo = pedido()
    segundo["mensagens"] += [{"papel": "assistant", "conteudo": texto_de(primeiro)},
                             {"papel": "user", "conteudo": "And then?"}]
    inicio = next(simulado.gerar(segundo))
    assert primeiro[0]["tokens_prompt"] < inicio["tokens_reaproveitados"] < inicio["tokens_prompt"]
    simulado.limpar_cache()
    assert next(simulado.gerar(segundo))["tokens_reaproveitados"] == 0


def test_metrics_agree_with_the_configuration() -> None:
    """Rates, TTFT and duration agree with each other."""
    eventos = list(motor(taxa_prefill=1000.0, taxa_decode=50.0).gerar(pedido("x" * 8000)))
    metricas = eventos[-1]["metricas"]
    prefill_ms = eventos[0]["tokens_prompt"]
    assert metricas["prefill_tok_s"] == pytest.approx(1000.0)
    assert metricas["decode_tok_s"] == pytest.approx(50.0, rel=0.15)
    decode_ms = metricas["tempo_por_token_ms"] * eventos[-1]["tokens_saida"]
    assert metricas["duracao_ms"] == pytest.approx(prefill_ms + decode_ms, abs=1.0)
    assert prefill_ms < metricas["ttft_ms"] < prefill_ms + 40.0


@pytest.mark.parametrize("fase, anterior", [("inicio", None), ("lendo", "fase"), ("gerando", "texto")])
def test_injected_error(fase, anterior) -> None:
    """The error is the last event and the engine stays in `erro` until the next request."""
    simulado = motor()
    simulado.falhar_proxima(fase, "failed")
    eventos = list(simulado.gerar(pedido("y" * 4000)))
    assert eventos[-1] == {"tipo": "erro", "mensagem": "failed"}
    assert anterior is None or eventos[-2]["tipo"] == anterior
    assert simulado.estado()["estado"] == "erro"
    assert list(simulado.gerar(pedido()))[-1]["tipo"] == "fim"
    assert simulado.estado()["estado"] == "ocioso"
    assert list(motor(erro_fase=fase).gerar(pedido()))[-1]["tipo"] == "erro"


ORFAO = [{"papel": "user", "conteudo": "hi"}, {"papel": "tool", "conteudo": "r", "id_chamada": "x"}]


@pytest.mark.parametrize("ruim", [
    {"id": "a", "mensagens": []},
    pedido(max_tokens=0),
    pedido(parar=[""]),
    {"id": "a", "mensagens": [{"papel": "robot", "conteudo": "hi"}]},
    pedido(ferramentas=[{"type": "web"}]),
    pedido(mensagens=ORFAO),
    pedido(escolha_ferramenta={"tipo": "obrigatoria"}),
])
def test_malformed_request(ruim) -> None:
    """The check raises ValueError and the generation yields a single `erro`."""
    simulado = motor()
    with pytest.raises(ValueError):
        simulado.conferir_pedido(ruim)
    assert [e["tipo"] for e in simulado.gerar(ruim)] == ["erro"]


def test_context_refusal() -> None:
    """The exact fit passes; one token above is a refusal that leaves the engine idle, before and during `gerar`."""
    simulado = motor(contexto_max=600)
    exato = 600 - simulado.contar_tokens(pedido())
    simulado.conferir_pedido(pedido(max_tokens=exato))
    assert list(simulado.gerar(pedido(max_tokens=exato)))[-1]["tipo"] == "fim"
    with pytest.raises(PedidoInvalido) as recusa:
        simulado.conferir_pedido(pedido(max_tokens=exato + 1))
    assert (recusa.value.recusa, recusa.value.tokens_necessarios) == ("contexto_excedido", 601)
    assert list(simulado.gerar(pedido(max_tokens=exato + 1))) == [recusa.value.evento()]
    assert simulado.estado()["estado"] == "ocioso"
    ferramentas = [{"type": "function", "function": {"name": "read", "description": "Reads a file from disk"}}]
    with pytest.raises(PedidoInvalido):
        simulado.conferir_pedido(pedido(max_tokens=exato, ferramentas=ferramentas))


def test_output_budget() -> None:
    """Without a limit the default is cut to the free context; a limit above the maximum is reduced, never refused."""
    def orcamento(prompt, maximo, contexto):
        """Resolve the limit for a context size."""
        return orcamento_saida(prompt, maximo, Capacidades(vagas=1, contexto_max=contexto))

    assert [orcamento(768, None, c) for c in (262144, 32768)] == [16384, 16384]
    assert orcamento(20000, None, 32768) == 12768
    assert orcamento(1000, SAIDA_MAXIMA + 1, 262144) == SAIDA_MAXIMA
    with pytest.raises(PedidoInvalido):
        orcamento(769, 32001, 32768)
    sem_limite = pedido()
    del sem_limite["max_tokens"]
    tokens = motor().contar_tokens(sem_limite)
    for contexto, esperado in ((600, ("fim_turno", 2)), (tokens + 1, ("max_tokens", 1))):
        fim = list(motor(resposta_fixa="abcdef", contexto_max=contexto).gerar(sem_limite))[-1]
        assert (fim["motivo"], fim["tokens_saida"]) == esperado


def test_thinking_follows_the_request() -> None:
    """The options of the request win over the default of the engine."""
    resposta = "Let me think.\n</think>\n\nDone."
    pensando, direto = motor(resposta_fixa=resposta, raciocinio_padrao=True), motor(resposta_fixa=resposta)
    eventos = list(pensando.gerar(pedido()))
    assert (texto_de(eventos, "raciocinio"), texto_de(eventos)) == ("Let me think.", "Done.")
    assert texto_de(list(pensando.gerar(pedido(variaveis_template={"enable_thinking": False})))) == resposta
    assert texto_de(list(direto.gerar(pedido()))) == resposta
    assert texto_de(list(direto.gerar(pedido(variaveis_template={"reasoning_effort": "low"})))) == "Done."


def test_state_and_cancellation() -> None:
    """The state follows the phase, a busy engine refuses, and closing the generator frees the slot."""
    simulado = motor()
    assert simulado.estado() == {
        "estado": "ocioso", "contexto_usado": 0, "contexto_max": 131072, "requisicao_atual": None,
        "modelo": "simulated-model", "modelo_nome": "simulated-model",
        "modelo_ativo": {"id": "simulated-model", "nome": "simulated-model"}}
    gerador = simulado.gerar(pedido())
    next(gerador), next(gerador)
    estado = simulado.estado()
    assert estado["estado"] == "lendo" and estado["requisicao_atual"]["id"] == "req_01"
    assert "tokens_saida" not in estado["requisicao_atual"]
    next(e for e in gerador if e["tipo"] == "texto")
    assert simulado.estado()["estado"] == "gerando"
    assert simulado.estado()["requisicao_atual"]["tokens_saida"] == 1
    assert [e["tipo"] for e in simulado.gerar(pedido())] == ["erro"]
    gerador.close()
    assert simulado.estado()["estado"] == "ocioso" and simulado.estado()["requisicao_atual"] is None


def test_several_generations_at_once() -> None:
    """Each slot runs its own request, `sequencias` lists them, and the slot with the best prefix is chosen."""
    simulado = motor(vagas=2)
    assert simulado.estado()["sequencias"] == []
    a, b = simulado.gerar(pedido("first", id="a")), simulado.gerar(pedido("second", id="b"))
    next(a), next(b)
    next(e for e in b if e["tipo"] == "texto")
    estado = simulado.estado()
    assert [(s["id"], s["vaga"], s["estado"]) for s in estado["sequencias"]] == [("a", 0, "lendo"), ("b", 1, "gerando")]
    assert estado["estado"] == "gerando" and estado["requisicao_atual"]["id"] == "a"
    assert next(simulado.gerar(pedido()))["tipo"] == "erro"
    assert list(a)[-1]["tipo"] == list(b)[-1]["tipo"] == "fim"
    assert simulado.estado()["sequencias"] == []
    repetido = simulado.gerar(pedido("second", id="c"))
    next(repetido)
    assert simulado.estado()["sequencias"][0]["vaga"] == 1
    repetido.close()


def test_wall_clock_and_state_from_another_thread() -> None:
    """With scale 1 the generation takes the time of the metrics, and `estado()` may be read meanwhile."""
    simulado = motor(escala_tempo=1.0, taxa_prefill=20000.0, taxa_decode=2000.0, tokens_resposta=(50, 50))
    vistos, fim = set(), threading.Event()

    def observar() -> None:
        """Collect the states until the generation ends."""
        while not fim.is_set():
            vistos.add(simulado.estado()["estado"])
            time.sleep(0.001)

    thread = threading.Thread(target=observar)
    thread.start()
    inicio = time.monotonic()
    eventos = list(simulado.gerar(pedido("w" * 20000)))
    decorrido_ms = (time.monotonic() - inicio) * 1000.0
    fim.set()
    thread.join()
    assert decorrido_ms >= eventos[-1]["metricas"]["duracao_ms"] * 0.9
    assert {"lendo", "gerando"} <= vistos


def test_fixed_answer_with_a_call() -> None:
    """With tools the fixed answer gives text and a call; without them it is all text; a forced choice adds the prefix."""
    resposta = "Reading.\n<tool_call>\n<function=read>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    ferramentas = [{"type": "function", "function": {"name": "read", "parameters": {
        "type": "object", "properties": {"n": {"type": "integer"}}}}}]
    simulado = motor(resposta_fixa=resposta)
    eventos = list(simulado.gerar(pedido(ferramentas=ferramentas)))
    assert texto_de(eventos) == "Reading."
    assert [(e["nome"], e["argumentos"]) for e in eventos if e["tipo"] == "chamada"] == [("read", {"n": 2})]
    assert (eventos[-1]["motivo"], eventos[-1]["tokens_saida"]) == ("chamada", -(-len(resposta) // 3))
    assert texto_de(list(simulado.gerar(pedido()))) == resposta
    com = simulado.contar_tokens(pedido(ferramentas=ferramentas))
    forcado = simulado.contar_tokens(pedido(ferramentas=ferramentas, escolha_ferramenta={"tipo": "obrigatoria"}))
    assert simulado.contar_tokens(pedido()) < com < forcado
    with pytest.raises(ValueError):
        motor(resposta_fixa="")


def test_late_system_message() -> None:
    """A `system` message in the middle keeps its place in the prompt."""
    mensagens = [{"papel": "user", "conteudo": "Look at the file."}, {"papel": "assistant", "conteudo": "Sure."},
                 {"papel": "system", "conteudo": "New tool available."}, {"papel": "user", "conteudo": "Go on."}]
    simulado = motor(resposta_fixa="Sure.")
    list(simulado.gerar(pedido(mensagens=mensagens[:1])))
    assert next(simulado.gerar(pedido(mensagens=mensagens)))["tokens_reaproveitados"] > 0


def test_media_counts_a_fixed_number_of_tokens() -> None:
    """Each item adds `tokens_midia` to the count, inside the budget; two items share the prefix only when equal."""
    simulado = motor(midias=frozenset({"imagem"}), tokens_midia=100, tokens_midia_max=250)
    orcamento = OrcamentoMidia(simulado.capacidades)
    imagem, outra = (simulado.preparar_midia(Midia("imagem", "image/png", dados), orcamento) for dados in (b"a", b"b"))

    def com(*midias) -> dict:
        """Build a request with media before the text."""
        return pedido([{"tipo": "midia", "midia": m} for m in midias] + [{"tipo": "texto", "texto": "What is it?"}])

    base = simulado.contar_tokens(pedido("What is it?"))
    assert [simulado.contar_tokens(com(*m)) - base for m in ([imagem], [imagem, outra])] == [100, 200]
    list(simulado.gerar(com(imagem)))
    igual = next(simulado.gerar(com(imagem)))["tokens_reaproveitados"]
    assert igual > 100 > next(simulado.gerar(com(outra)))["tokens_reaproveitados"]
    with pytest.raises(PedidoInvalido) as recusa:
        simulado.preparar_midia(Midia("imagem", "image/png", b"c"), orcamento)
    assert recusa.value.recusa == "imagem_excedida"
    with pytest.raises(PedidoInvalido):
        simulado.preparar_midia(Midia("video", "video/mp4", b"c"), orcamento)
    eventos = list(motor().gerar(com(imagem)))
    assert (eventos[0]["pedido_invalido"], eventos[0]["recusa"]) == (True, "visao_ausente")
