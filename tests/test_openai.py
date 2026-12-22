"""Tests of the OpenAI translator (`llm_http_server.translators.openai`).

`MotorStub`, `chamar` and the media helpers are also used by `test_anthropic`.

@package tests.test_openai
"""

from __future__ import annotations

import base64
import json

import pytest
from support import MARCA, RegistroFalso, gerar_pdf, servidor_no_ar

from llm_http_server.contract import (PARAMETROS_OPCIONAIS, TIPOS_MIDIA, Capacidades, ErroMidia, ErroTrocaModeloEmAndamento,
                                 Motor, PedidoInvalido, SemTroca)
from llm_http_server.mock import MotorSimulado
from llm_http_server.reasoning import ESFORCOS_RACIOCINIO
from llm_http_server.translators import anthropic, media, openai

PADROES = {True: {"temperatura": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
           False: {"temperatura": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}}
PDF_TEXTO = gerar_pdf(["This page has enough text to be read as text by any engine at all"])
PDF_ESCANEADO = gerar_pdf([""])
CHAT = "/v1/chat/completions"
LEGADO = "/v1/completions"


class MotorStub(Motor):
    """Engine that yields fixed events and keeps what it receives.

    @llmdoc `preparar_midia` returns the `Midia` itself, 64 tokens each, so a test can compare it.
    """

    def __init__(self, deltas=("Hello", ", world"), motivo="fim_turno", raciocinio=(), erro=None, sem_fim=False,
                 fim=None, padroes=None, falha=None, **capacidades) -> None:
        """Configure the engine.

        @param deltas Texts, or ready events.
        @param motivo Reason of `fim`.
        @param raciocinio Thinking texts, before `deltas`.
        @param erro `erro` event (or its message) yielded after `inicio`, or None.
        @param sem_fim True to end without `fim`.
        @param fim Extra fields of `fim`.
        @param padroes Sampling defaults by thinking mode, or an exception; None keeps the ones of the contract.
        @param falha Exception of `conferir_pedido` and `contar_tokens`, or None.
        @param capacidades Fields of `Capacidades`.
        """
        self.capacidades = Capacidades(**{"vagas": 1, "contexto_max": 131072, **capacidades})
        self.deltas, self.motivo, self.raciocinio = deltas, motivo, raciocinio
        self.erro = {"mensagem": erro} if isinstance(erro, str) else erro
        self.sem_fim, self.fim, self.padroes, self.falha = sem_fim, fim or {}, padroes, falha
        self.ultimo_pedido: dict | None = None
        self.contado: dict | None = None
        self.orcamento = None

    def conferir_pedido(self, pedido: dict) -> None:
        """Accept the request, or raise `falha`."""
        if self.falha is not None:
            raise self.falha

    def contar_tokens(self, pedido: dict) -> int:
        """Count words, plus one per tool."""
        if self.falha is not None:
            raise self.falha
        self.contado = pedido
        texto = " ".join([pedido["sistema"], *(m["conteudo"] for m in pedido["mensagens"] if isinstance(m["conteudo"], str))])
        return len(texto.split()) + len(pedido.get("ferramentas") or [])

    def padroes_amostragem(self, raciocinio: bool) -> dict:
        """Return the configured defaults."""
        if isinstance(self.padroes, Exception):
            raise self.padroes
        return super().padroes_amostragem(raciocinio) if self.padroes is None else self.padroes[raciocinio]

    def preparar_midia(self, midia, orcamento):
        """Reserve 64 tokens and return the item; `corrupt` data cannot be decoded and `crash` breaks the engine."""
        if midia.dados == b"corrupt":
            raise ErroMidia("cannot decode the item")
        if midia.dados == b"crash":
            raise ImportError("no decoder")
        self.orcamento = orcamento
        orcamento.reservar(64)
        return midia

    def gerar(self, pedido: dict):
        """Yield the configured events: 100 prompt tokens, 40 of them cached."""
        self.ultimo_pedido = pedido
        yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 100, "tokens_reaproveitados": 40}
        yield {"tipo": "fase", "fase": "lendo", "progresso": 0.5}
        yield {"tipo": "fase", "fase": "gerando"}
        if self.erro:
            yield {"tipo": "erro", **self.erro}
            return
        for delta in self.raciocinio:
            yield {"tipo": "raciocinio", "delta": delta}
        for delta in self.deltas:
            yield delta if isinstance(delta, dict) else {"tipo": "texto", "delta": delta}
        if not self.sem_fim:
            yield {"tipo": "fim", "motivo": self.motivo, "tokens_saida": len(self.deltas), "metricas": {}, **self.fim}

    def estado(self) -> dict:
        """Return a fixed idle state."""
        return {"estado": "ocioso", "fila": 0, "contexto_usado": 0, "contexto_max": 131072, "requisicao_atual": None,
                "modelo": "active-model", "modelo_nome": "Active", "modelo_ativo": {"id": "active-model", "nome": "Active"}}


class TrocaDeUmModelo(SemTroca):
    """Controller that refuses `other-model`."""

    def recusar_modelo(self, modelo: str, estado: dict) -> str | None:
        """Refuse one id, naming the active one."""
        return f"'{modelo}' is not loaded; this server serves '{estado['modelo']}'" if modelo == "other-model" else None


class RotasFalsas:
    """Router that only keeps what is registered."""

    def __init__(self) -> None:
        """Create the empty map."""
        self.mapa = {}

    def registrar(self, metodo: str, caminho: str, funcao) -> None:
        """Keep a route."""
        self.mapa[(metodo, caminho)] = funcao


MAPA = RotasFalsas()
openai.registrar_rotas(MAPA)
anthropic.registrar_rotas(MAPA)


def chamar(caminho: str, corpo=None, motor: Motor | None = None, metodo: str = "POST") -> dict:
    """Call a route with a minimal context."""
    return MAPA.mapa[(metodo, caminho)]({"corpo": corpo, "cabecalhos": {}, "consulta": {}, "motor": motor or MotorStub(),
                                         "registro": None, "troca": TrocaDeUmModelo(), "marca": MARCA})


def fixo(resposta: str, pensando: bool = False) -> MotorSimulado:
    """Build a simulated engine with a fixed answer; the tags arrive split between deltas."""
    return MotorSimulado(Capacidades(vagas=1, contexto_max=131072, raciocinio_padrao=pensando), escala_tempo=0,
                         resposta_fixa=resposta)


def data_uri(mime: str, dados: bytes) -> str:
    """Build a `data:` URI."""
    return f"data:{mime};base64,{base64.b64encode(dados).decode()}"


def chat(motor: Motor | None = None, **extra) -> dict:
    """Call Chat Completions with a user message."""
    return chamar(CHAT, {"messages": [{"role": "user", "content": "hi"}], **extra}, motor)


def blocos(resposta: dict) -> list:
    """Read the SSE blocks of a response."""
    saida = []
    for bloco in resposta["sse"]:
        assert bloco.startswith("data: ") and bloco.endswith("\n\n"), bloco
        dado = bloco[len("data: "):-2]
        saida.append(dado if dado == "[DONE]" else json.loads(dado))
    return saida


def deltas_de(lidos: list) -> list[dict]:
    """Return the deltas of a chat stream."""
    return [b["choices"][0]["delta"] for b in lidos if b != "[DONE]" and b.get("choices")]


FERRAMENTAS = [{"type": "function", "function": {
    "name": "read", "description": "Reads a file", "strict": True,
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "lines": {"type": "integer"}, "scale": {"type": "number"}}}}}]
CHAMADA = ("<tool_call>\n<function=read>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n"
           "<parameter=lines>\n10\n</parameter>\n</function>\n</tool_call>")
DUAS = CHAMADA + "\n" + CHAMADA.replace("a.txt", "b.txt")
RACIOCINIO = "Need call read with path /tmp/a.txt."


def test_registered_routes() -> None:
    """The four routes of the API."""
    rotas = RotasFalsas()
    openai.registrar_rotas(rotas)
    assert set(rotas.mapa) == {("POST", CHAT), ("POST", LEGADO), ("GET", "/v1/models"), ("GET", "/health")}


def test_messages_and_parameters() -> None:
    """Roles, text parts, tool history and parameters reach the engine."""
    motor = MotorStub(parametros=frozenset({"seed"}))
    resposta = chamar(CHAT, {"model": "anything", "messages": [
        {"role": "system", "content": "S1"},
        {"role": "developer", "content": [{"type": "text", "text": "S2"}]},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "user", "content": "and so?"}],
        "max_tokens": 10, "max_completion_tokens": 20, "temperature": 0, "stop": "END", "user": "u", "seed": 7, "n": 1,
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "tool_choice": "auto"}, motor)
    assert resposta["status"] == 200, resposta
    pedido = dict(motor.ultimo_pedido)
    assert pedido.pop("id").startswith("chatcmpl-")
    assert pedido == {
        "modelo": "active-model", "sistema": "S1\n\nS2", "max_tokens": 20, "temperatura": 0.0, "parar": ["END"], "seed": 7,
        "ferramentas": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "mensagens": [
            {"papel": "user", "conteudo": "ab\n\nc"},
            {"papel": "assistant", "conteudo": "", "chamadas": [{"id": "c1", "nome": "f", "argumentos": {}}]},
            {"papel": "tool", "conteudo": "42", "id_chamada": "c1"},
            {"papel": "user", "conteudo": "and so?"}]}


def test_late_system_messages_keep_their_position() -> None:
    """They do not touch the system prompt nor the previous messages; a blank one is dropped."""
    turno = [{"role": "system", "content": "S0"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    motor = MotorStub()
    chamar(CHAT, {"messages": turno}, motor)
    antes = motor.ultimo_pedido
    chamar(CHAT, {"messages": [
        *turno, {"role": "system", "content": "   "}, {"role": "system", "content": "Late 1"},
        {"role": "developer", "content": [{"type": "text", "text": "Late 2"}]}, {"role": "user", "content": "u2"}]}, motor)
    assert motor.ultimo_pedido["sistema"] == antes["sistema"] == "S0"
    assert motor.ultimo_pedido["mensagens"] == antes["mensagens"] + [
        {"papel": "system", "conteudo": "Late 1"}, {"papel": "system", "conteudo": "Late 2"},
        {"papel": "user", "conteudo": "u2"}]


def test_json_answer() -> None:
    """Message, finish reason, usage with cached tokens, and timings."""
    corpo = chat()["json"]
    assert corpo["object"] == "chat.completion" and corpo["model"] == "active-model"
    assert corpo["choices"][0]["message"] == {"role": "assistant", "content": "Hello, world", "refusal": None}
    assert corpo["choices"][0]["finish_reason"] == "stop"
    assert corpo["usage"] == {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                              "prompt_tokens_details": {"cached_tokens": 40}}
    assert (corpo["timings"]["prompt_n"], corpo["timings"]["cache_n"], corpo["timings"]["predicted_n"]) == (60, 40, 2)
    assert chat(MotorStub(motivo="max_tokens"))["json"]["choices"][0]["finish_reason"] == "length"


def test_stream_with_and_without_usage() -> None:
    """Role, content, finish reason, optional usage chunk and `[DONE]`."""
    lidos = blocos(chat(stream=True, stream_options={"include_usage": True}))
    assert lidos[-1] == "[DONE]"
    assert lidos[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(d.get("content", "") for d in deltas_de(lidos)) == "Hello, world"
    assert lidos[-3]["choices"][0]["finish_reason"] == "stop" and lidos[-3]["usage"] is None
    assert lidos[-2]["choices"] == [] and lidos[-2]["usage"]["total_tokens"] == 102 and "timings" in lidos[-2]
    assert MARCA.chave_extensao not in lidos[-2]
    assert len({b["id"] for b in lidos[:-1]}) == 1
    lidos = blocos(chat(stream=True))
    assert lidos[-2]["choices"][0]["finish_reason"] == "stop" and "usage" not in lidos[-2]


def test_metrics_extension_and_timings() -> None:
    """The metrics of any engine leave in English under the key of the brand, and `timings` is computed from them."""
    motor = MotorStub(fim={"metricas": {"decode_tok_s": 40.0, "ttft_ms": 250.0, "prefill_tok_s": 240.0,
                                        "mtp_aceitacao": 0.7},
                           "motor_real": {"preparo_ms": 40, "ttft_com_preparo_ms": 290, "vaga": 1}})
    uso = blocos(chat(motor, stream=True, stream_options={"include_usage": True}))[-2]
    assert uso["x_testbrand"] == {"metrics": {"decode_tok_s": 40.0, "ttft_ms": 250.0, "prefill_tok_s": 240.0,
                                              "mtp_acceptance": 0.7, "setup_ms": 40, "ttft_with_setup_ms": 290}}
    assert uso["timings"] == {"prompt_n": 60, "cache_n": 40, "prompt_ms": 250.0, "predicted_n": 2, "predicted_ms": 50.0,
                              "ttft_ms": 250.0, "prompt_per_second": 240.0, "predicted_per_second": 40.0}


def test_engine_failure() -> None:
    """500 in JSON; an error block without `[DONE]` in a stream."""
    for motor in (MotorStub(erro="breakdown"), MotorStub(sem_fim=True), MotorStub(motivo="unknown")):
        resposta = chat(motor)
        assert (resposta["status"], resposta["json"]["error"]["type"]) == (500, "server_error")
    lidos = blocos(chat(MotorStub(erro="breakdown"), stream=True))
    assert "breakdown" in lidos[-1]["error"]["message"] and "[DONE]" not in lidos


@pytest.mark.parametrize("recusa, status, codigo", [
    ("contexto_excedido", 400, "context_length_exceeded"), ("recusa_motor", 400, "engine_refused_request"),
    ("visao_ausente", 400, "unsupported_content"), ("imagem_excedida", 400, "invalid_value"),
    ("conteudo_invalido", 400, "invalid_value"), ("other", 500, "engine_error"),
])
def test_refusal_during_the_generation(recusa, status, codigo) -> None:
    """The code follows the refusal; an unknown one is a failure of the engine."""
    motor = MotorStub(erro={"mensagem": "refused", "pedido_invalido": True, "recusa": recusa})
    resposta = chat(motor)
    assert (resposta["status"], resposta["json"]["error"]["code"]) == (status, codigo)
    assert blocos(chat(motor, stream=True))[-1]["error"]["code"] == codigo


@pytest.mark.parametrize("fluxo", [False, True])
@pytest.mark.parametrize("falha, status, codigo", [
    (PedidoInvalido("contexto_excedido", "does not fit"), 400, "context_length_exceeded"),
    (ValueError("bad template variable"), 400, "invalid_value"),
    (ErroTrocaModeloEmAndamento("switching"), 503, "model_switch_in_progress"),
    (RuntimeError("breakdown"), 500, "engine_error"),
])
def test_refusal_before_the_generation(falha, status, codigo, fluxo) -> None:
    """The check of the engine answers in JSON, even for a stream, and nothing is generated."""
    for caminho, corpo in ((CHAT, {"messages": [{"role": "user", "content": "hi"}], "tools": FERRAMENTAS}),
                           (LEGADO, {"prompt": "hi"})):
        motor = MotorStub(falha=falha)
        resposta = chamar(caminho, {**corpo, "stream": fluxo}, motor)
        assert (resposta["status"], resposta["json"]["error"]["code"]) == (status, codigo)
        assert str(falha) in resposta["json"]["error"]["message"]
        assert motor.ultimo_pedido is None


def test_thinking_in_reasoning_content() -> None:
    """Thinking never enters the content, in JSON, in a stream and in legacy completions."""
    motor = MotorStub(raciocinio=("Let me", " see."), deltas=("Hello",))
    assert chat(motor)["json"]["choices"][0]["message"] == {
        "role": "assistant", "content": "Hello", "refusal": None, "reasoning_content": "Let me see."}
    deltas = deltas_de(blocos(chat(motor, stream=True)))
    assert [next(iter(d.items())) for d in deltas[1:-1]] == [
        ("reasoning_content", "Let me"), ("reasoning_content", " see."), ("content", "Hello")]
    escolha = chamar(LEGADO, {"prompt": "x"}, motor)["json"]["choices"][0]
    assert (escolha["text"], escolha["reasoning_content"]) == ("Hello", "Let me see.")
    lidos = blocos(chamar(LEGADO, {"prompt": "x", "stream": True}, motor))[:-1]
    assert "".join(b["choices"][0].get("reasoning_content", "") for b in lidos) == "Let me see."
    assert "".join(b["choices"][0]["text"] for b in lidos) == "Hello"
    assert "reasoning_content" not in chat()["json"]["choices"][0]["message"]


@pytest.mark.parametrize("extra, esperado", [
    ({}, None),
    ({"reasoning_effort": "none"}, {"enable_thinking": False}),
    ({"reasoning_effort": "none", "enable_thinking": False}, {"enable_thinking": False}),
    ({"reasoning_effort": "minimal"}, {"reasoning_effort": "low"}),
    ({"reasoning_effort": "medium"}, {"reasoning_effort": "medium"}),
    ({"reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}),
    ({"enable_thinking": True, "reasoning_effort": "low"}, {"enable_thinking": True, "reasoning_effort": "low"}),
    ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}),
    ({"chat_template_kwargs": {"reasoning_effort": "xhigh"}, "reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}),
    ({"chat_template_kwargs": {}}, None),
    ({"chat_template_kwargs": None, "reasoning_effort": "none"}, {"enable_thinking": False}),
])
def test_thinking_options(extra, esperado) -> None:
    """The vocabulary of the API and the raw template values become `variaveis_template`."""
    motor = MotorStub()
    assert chat(motor, **extra)["status"] == 200
    assert motor.ultimo_pedido.get("variaveis_template") == esperado
    assert {v for v in openai.ESFORCOS_OPENAI.values() if v} == set(ESFORCOS_RACIOCINIO)


@pytest.mark.parametrize("extra, parametro", [
    ({"reasoning_effort": "most"}, "reasoning_effort"),
    ({"reasoning_effort": "none", "enable_thinking": True}, "reasoning_effort"),
    ({"reasoning_effort": "low", "enable_thinking": False}, "reasoning_effort"),
    ({"enable_thinking": "no"}, "enable_thinking"),
    ({"chat_template_kwargs": []}, "chat_template_kwargs"),
    ({"chat_template_kwargs": {"preserve_thinking": False}}, "chat_template_kwargs.preserve_thinking"),
    ({"chat_template_kwargs": {"reasoning_effort": "high"}}, "chat_template_kwargs.reasoning_effort"),
    ({"chat_template_kwargs": {"enable_thinking": True}, "enable_thinking": False}, "chat_template_kwargs.enable_thinking"),
    ({"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "none"},
     "chat_template_kwargs.enable_thinking"),
    ({"chat_template_kwargs": {"reasoning_effort": "low"}, "enable_thinking": False}, "reasoning_effort"),
])
def test_invalid_thinking_options(extra, parametro) -> None:
    """Unknown values and contradictions are a JSON 400, even for a stream."""
    motor = MotorStub()
    resposta = chat(motor, stream=True, **extra)
    assert (resposta["status"], resposta["json"]["error"]["param"]) == (400, parametro)
    assert motor.ultimo_pedido is None


def test_effort_the_engine_does_not_have() -> None:
    """The efforts come from the capabilities."""
    motor = MotorStub(esforcos_raciocinio=("low",))
    assert chat(motor, reasoning_effort="low")["status"] == 200
    assert chat(motor, reasoning_effort="high")["json"]["error"]["message"].endswith("accepts none, minimal, low.")


AMOSTRAGEM = ("temperatura", "top_p", "top_k", "presence_penalty")


@pytest.mark.parametrize("extra, padrao, pensando", [
    ({}, False, False), ({}, True, True), ({"enable_thinking": True}, False, True), ({"reasoning_effort": "low"}, False, True),
    ({"reasoning_effort": "none"}, True, False), ({"tools": FERRAMENTAS, "tool_choice": "required"}, True, False),
])
def test_sampling_defaults_follow_the_thinking_mode(extra, padrao, pensando) -> None:
    """An omitted or null field takes the default of the engine for the mode of the request."""
    motor = MotorStub(padroes=PADROES, parametros=frozenset(PARAMETROS_OPCIONAIS), raciocinio_padrao=padrao)
    assert chat(motor, temperature=None, **extra)["status"] == 200
    assert {campo: motor.ultimo_pedido[campo] for campo in AMOSTRAGEM} == PADROES[pensando]
    chamar(LEGADO, {"prompt": "x"}, motor)
    assert motor.ultimo_pedido["temperatura"] == PADROES[padrao]["temperatura"]


def test_sampling_values_of_the_client() -> None:
    """They win over the defaults, and only the parameters the engine supports reach it."""
    enviados = {"top_p": 0.0, "top_k": 0, "seed": -3, "presence_penalty": -0.0, "thinking_budget": 512, "anti_loop": True}
    completo = MotorStub(padroes=PADROES, parametros=frozenset(PARAMETROS_OPCIONAIS))
    chat(completo, temperature=2, **enviados)
    assert {campo: completo.ultimo_pedido[campo] for campo in enviados} == enviados
    assert str(completo.ultimo_pedido["presence_penalty"]) == "0.0"
    basico = MotorStub(padroes=PADROES)
    chat(basico, temperature=2, **enviados)
    assert not set(PARAMETROS_OPCIONAIS) & set(basico.ultimo_pedido) and basico.ultimo_pedido["temperatura"] == 2.0
    sem_padroes = MotorStub(padroes={False: {}}, parametros=frozenset(PARAMETROS_OPCIONAIS))
    chat(sem_padroes)
    assert not {*AMOSTRAGEM, *PARAMETROS_OPCIONAIS, "max_tokens"} & set(sem_padroes.ultimo_pedido)


def test_invalid_sampling_configuration_of_the_engine() -> None:
    """It is a server error, not a client one."""
    resposta = chat(MotorStub(padroes=ValueError("bad variable")))
    assert (resposta["status"], resposta["json"]["error"]["type"]) == (500, "server_error")


@pytest.mark.parametrize("extra, parametro", [
    *(({nome: valor}, nome) for nome, valores in {
        "temperature": (3, float("nan"), 10**400, "1"), "top_p": (True, float("nan"), float("inf"), 1.2, -0.1),
        "top_k": (True, -1, 20.0, 2**32), "seed": (1.5, True), "presence_penalty": (True, 2.1, -2.1, float("nan")),
        "thinking_budget": (0, True), "anti_loop": (1,), "n": (2,), "max_tokens": (0,), "stream": ("yes",),
        "stop": (["a", "b", "c", "d", "e"], 5, [""]), "parallel_tool_calls": ("no",)}.items() for valor in valores),
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "system", "content": "x"}]}, "messages"),
    ({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role"),
    ({"messages": [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c9", "content": "r"}]}, "messages"),
    ({"messages": [{"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "[1]"}}]}]},
     "messages[0].tool_calls[0].function.arguments"),
    ({"tools": [{"type": "web"}]}, "tools[0]"),
    ({"tools": [{"type": "function", "function": {"name": "a b"}}]}, "tools"),
    ({"tools": FERRAMENTAS * 2, "tool_choice": "none"}, "tools"),
    ({"tool_choice": "required"}, "tool_choice"),
    ({"tools": FERRAMENTAS, "tool_choice": {"type": "function", "function": {"name": "x"}}}, "tool_choice"),
    ({"tools": FERRAMENTAS, "tool_choice": "maybe"}, "tool_choice"),
    ({"tools": FERRAMENTAS, "tool_choice": "required", "reasoning_effort": "low"}, "tool_choice"),
])
def test_validation_errors(extra, parametro) -> None:
    """Each invalid field is a 400 that names it, even when the engine does not support the parameter."""
    resposta = chat(**extra)
    assert resposta["status"] == 400
    erro = resposta["json"]["error"]
    assert set(erro) == {"message", "type", "param", "code"}
    assert (erro["type"], erro["param"]) == ("invalid_request_error", parametro)


def test_body_that_is_not_an_object() -> None:
    """There is no parameter to name."""
    resposta = chamar(CHAT, None)
    assert (resposta["status"], resposta["json"]["error"]["code"]) == (400, "invalid_body")


def test_legacy_completions() -> None:
    """The prompt becomes a user message; tokens, several prompts and `echo` are refused."""
    motor = MotorStub()
    corpo = chamar(LEGADO, {"prompt": ["Once upon a time"], "max_tokens": 5}, motor)["json"]
    assert (corpo["object"], corpo["choices"][0]["text"]) == ("text_completion", "Hello, world")
    assert "timings" in corpo
    assert motor.ultimo_pedido["mensagens"] == [{"papel": "user", "conteudo": "Once upon a time"}]
    assert motor.ultimo_pedido["max_tokens"] == 5
    lidos = blocos(chamar(LEGADO, {"prompt": "x", "stream": True, "stream_options": {"include_usage": True}}))
    assert "".join(b["choices"][0]["text"] for b in lidos[:-2]) == "Hello, world"
    assert lidos[-2]["usage"]["completion_tokens"] == 2 and "timings" in lidos[-2] and lidos[-1] == "[DONE]"
    for ruim in ({"prompt": [1, 2]}, {"prompt": ["a", "b"]}, {"prompt": "x", "echo": True}):
        assert chamar(LEGADO, ruim)["status"] == 400


def test_models_and_health() -> None:
    """The list comes from the switch controller, in English; the health follows the state of the engine."""
    assert chamar("/v1/models", metodo="GET")["json"] == {"object": "list", "data": [
        {"id": "active-model", "object": "model", "created": 0, "owned_by": "local", "active": True}]}
    assert chamar("/health", metodo="GET")["json"] == {"status": "ok", "engine": "idle", "queue": 0}
    em_erro, quebrado = MotorStub(), MotorStub()
    em_erro.estado = lambda: {"estado": "erro"}
    quebrado.estado = lambda: 1 / 0
    for motor in (em_erro, quebrado):
        assert chamar("/health", motor=motor, metodo="GET")["status"] == 503
    with pytest.raises(ZeroDivisionError):
        chamar("/v1/models", motor=quebrado, metodo="GET")


@pytest.mark.parametrize("caminho, corpo", [(CHAT, {"messages": [{"role": "user", "content": "hi"}]}),
                                            (LEGADO, {"prompt": "hi"})])
def test_requested_model(caminho, corpo) -> None:
    """The controller may refuse a name with 404; any other is answered with the active id."""
    motor = MotorStub()
    resposta = chamar(caminho, {**corpo, "model": "other-model", "stream": True}, motor)
    erro = resposta["json"]["error"]
    assert (resposta["status"], erro["code"], erro["param"]) == (404, "model_not_found", None)
    assert "serves 'active-model'" in erro["message"] and motor.ultimo_pedido is None
    for modelo in ("active-model", "gpt-4o", None):
        assert chamar(caminho, {**corpo, "model": modelo})["json"]["model"] == "active-model"


# Media


def com_partes(*partes, motor: Motor | None = None, papel: str = "user") -> dict:
    """Call Chat Completions with a message of content parts."""
    mensagens = [{"role": papel, "content": list(partes)}]
    if papel != "user":
        mensagens.insert(0, {"role": "user", "content": "hi"})
    return chamar(CHAT, {"messages": mensagens}, motor)


TODAS = frozenset(TIPOS_MIDIA)
PNG = data_uri("image/png", b"pixels")


def test_media_in_order() -> None:
    """Texts and items keep their order, and consecutive user messages are merged around them."""
    motor = MotorStub(midias=TODAS)
    resposta = chamar(CHAT, {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                                     {"type": "image_url", "image_url": {"url": PNG, "detail": "high"}},
                                     {"type": "video_url", "video_url": {"url": data_uri("video/mp4", b"frames")}}]},
        {"role": "user", "content": "c"}]}, motor)
    assert resposta["status"] == 200, resposta
    partes = motor.ultimo_pedido["mensagens"][0]["conteudo"]
    assert [p["tipo"] for p in partes] == ["texto", "midia", "midia", "texto"]
    assert (partes[0]["texto"], partes[3]["texto"]) == ("ab", "\n\nc")
    assert [(p["midia"].tipo, p["midia"].mime, p["midia"].dados) for p in partes[1:3]] == [
        ("imagem", "image/png", b"pixels"), ("video", "video/mp4", b"frames")]


@pytest.mark.parametrize("parte, mime", [
    ({"type": "image_url", "image_url": PNG}, "image/png"),
    ({"type": "input_image", "image_url": data_uri("image/jpg", b"pixels")}, "image/jpeg"),
    ({"type": "input_image", "image_url": {"url": PNG}}, "image/png"),
    ({"type": "input_image", "b64_json": base64.b64encode(b"pixels").decode()}, "image/png"),
    ({"type": "input_image", "b64_json": "cGl4\nZWxz", "mime_type": "image/webp"}, "image/webp"),
    ({"type": "input_image", "b64_json": PNG}, "image/png"),
])
def test_image_forms(parte, mime) -> None:
    """Every form of an inline image gives the same item, also in a `tool` message."""
    motor = MotorStub(midias=TODAS)
    assert com_partes(parte, motor=motor)["status"] == 200
    midia = motor.ultimo_pedido["mensagens"][0]["conteudo"][0]["midia"]
    assert (midia.tipo, midia.mime, midia.dados) == ("imagem", mime, b"pixels")
    chamada = {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f"}}]}
    chamar(CHAT, {"messages": [chamada, {"role": "tool", "tool_call_id": "c", "content": [parte]}]}, motor)
    assert motor.ultimo_pedido["mensagens"][1]["conteudo"][0]["midia"].dados == b"pixels"


def arquivo(dados: bytes, **extra) -> dict:
    """Build a `file` part with a PDF."""
    return {"type": "file", "file": {"file_data": data_uri("application/pdf", dados), **extra}}


def test_pdf() -> None:
    """A text layer becomes text in any engine; a scanned file is media and needs the capability."""
    texto = MotorStub()
    cru = {"type": "input_file", "file_data": base64.b64encode(PDF_TEXTO).decode()}
    assert com_partes(arquivo(PDF_TEXTO, filename="dir/note.pdf"), cru, motor=texto)["status"] == 200
    conteudo = texto.ultimo_pedido["mensagens"][0]["conteudo"]
    assert conteudo.startswith("[PDF: note.pdf]\n") and conteudo.count("enough text") == 2
    resposta = com_partes(arquivo(PDF_ESCANEADO), motor=texto)
    assert (resposta["status"], resposta["json"]["error"]["code"]) == (400, "unsupported_content")
    assert "scanned PDF" in resposta["json"]["error"]["message"]
    visao = MotorStub(midias=frozenset({"pdf"}))
    assert com_partes(arquivo(PDF_ESCANEADO, filename="scan.pdf"), motor=visao)["status"] == 200
    midia = visao.ultimo_pedido["mensagens"][0]["conteudo"][0]["midia"]
    assert (midia.tipo, midia.dados, midia.nome) == ("pdf", PDF_ESCANEADO, "scan.pdf")


@pytest.mark.parametrize("parte, codigo, trecho", [
    ({"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}, "invalid_value", "SSRF"),
    ({"type": "input_image", "b64_json": "http://example.invalid/a.png"}, "invalid_value", "SSRF"),
    ({"type": "video", "video": {"url": "file:///etc/passwd"}}, "invalid_value", "SSRF"),
    ({"type": "input_file", "file_url": "https://example.invalid/a.pdf"}, "invalid_value", "SSRF"),
    ({"type": "file", "file": {"file_data": "ftp://example.invalid/a.pdf"}}, "invalid_value", "SSRF"),
    ({"type": "image_url"}, "invalid_value", "non-empty"),
    ({"type": "image_url", "image_url": {"url": "data:image/png,abc"}}, "invalid_value", "base64-encoded"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@@"}}, "invalid_value", "invalid base64"),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}, "invalid_value", "non-empty"),
    ({"type": "image_url", "image_url": {"url": data_uri("image/tiff", b"x")}}, "unsupported_content", "MIME type"),
    ({"type": "image_url", "image_url": {"url": data_uri("audio/wav", b"x")}}, "unsupported_content", "audio"),
    ({"type": "input_image"}, "invalid_value", "requires"),
    ({"type": "image", "image": PNG}, "invalid_value", "use `image_url`"),
    ({"type": "input_audio", "input_audio": {}}, "unsupported_content", "audio"),
    ({"type": "file", "file": {"filename": "a.pdf"}}, "invalid_value", "file_data"),
    (arquivo(b"not a pdf"), "invalid_value", ""),
    ({"type": "image_url", "image_url": {"url": data_uri("image/png", b"corrupt")}}, "invalid_image", "cannot decode"),
    ({"type": "hologram"}, "invalid_value", "unknown part type"),
])
def test_refused_parts(parte, codigo, trecho) -> None:
    """Nothing is fetched, and each refusal names the part."""
    motor = MotorStub(midias=TODAS)
    erro = com_partes({"type": "text", "text": "a"}, parte, motor=motor)
    assert erro["status"] == 400, erro
    assert (erro["json"]["error"]["code"], erro["json"]["error"]["param"]) == (codigo, "messages[0].content[1]")
    assert trecho in erro["json"]["error"]["message"] and motor.ultimo_pedido is None


@pytest.mark.parametrize("motor", [MotorStub(), MotorSimulado(escala_tempo=0)])
def test_media_the_engine_does_not_read(motor) -> None:
    """A text engine refuses images and video."""
    for parte in ({"type": "image_url", "image_url": {"url": PNG}},
                  {"type": "video_url", "video_url": {"url": data_uri("video/mp4", b"x")}}):
        resposta = com_partes(parte, motor=motor)
        assert (resposta["status"], resposta["json"]["error"]["code"]) == (400, "unsupported_content")
        assert "not supported by the loaded model" in resposta["json"]["error"]["message"]


def test_media_only_in_user_and_tool_messages() -> None:
    """The templates do not take media elsewhere."""
    for papel in ("system", "assistant"):
        resposta = com_partes({"type": "image_url", "image_url": {"url": PNG}}, motor=MotorStub(midias=TODAS), papel=papel)
        assert resposta["status"] == 400
        assert "only accepted in user and tool messages" in resposta["json"]["error"]["message"]


def test_media_limits(monkeypatch) -> None:
    """Size per item, size of the request and media tokens of the engine."""
    parte = {"type": "image_url", "image_url": {"url": PNG}}
    motor = MotorStub(midias=TODAS, tokens_midia_max=100)
    erro = com_partes(parte, parte, motor=motor)["json"]["error"]
    assert (erro["code"], erro["param"]) == ("invalid_value", "messages[0].content[1]")
    assert "above the engine limit of 100 media tokens" in erro["message"]
    motor = MotorStub(midias=TODAS)
    monkeypatch.setattr(media, "LIMITE_TOTAL_BYTES", 11)
    assert com_partes(parte, motor=motor)["status"] == 200
    assert "total media size" in com_partes(parte, parte, motor=motor)["json"]["error"]["message"]
    monkeypatch.setattr(media, "LIMITE_ITEM_BYTES", 5)
    assert "media item exceeds" in com_partes(parte, motor=motor)["json"]["error"]["message"]


def test_engine_that_breaks_while_preparing_media() -> None:
    """A missing decoder is a server error."""
    parte = {"type": "image_url", "image_url": {"url": data_uri("image/png", b"crash")}}
    assert com_partes(parte, motor=MotorStub(midias=TODAS))["status"] == 500


# Tools, with the simulated engine


def test_call_in_json() -> None:
    """Arguments as a JSON string, converted by the schema, and a null content."""
    escolha = chat(fixo(CHAMADA), tools=FERRAMENTAS)["json"]["choices"][0]
    assert escolha["finish_reason"] == "tool_calls" and escolha["message"]["content"] is None
    chamada, = escolha["message"]["tool_calls"]
    assert chamada["id"].startswith("call_") and chamada["type"] == "function"
    assert chamada["function"]["name"] == "read"
    assert json.loads(chamada["function"]["arguments"]) == {"path": "/tmp/a.txt", "lines": 10}


def test_text_and_two_calls_in_a_stream() -> None:
    """Content first, then two chunks per call, with increasing indexes."""
    lidos = blocos(chat(fixo("Reading both.\n" + DUAS), tools=FERRAMENTAS, stream=True))
    deltas = deltas_de(lidos)
    assert "".join(d.get("content") or "" for d in deltas) == "Reading both."
    chamadas = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert [c["index"] for c in chamadas] == [0, 0, 1, 1]
    assert chamadas[0]["function"] == {"name": "read", "arguments": ""} and "id" not in chamadas[1]
    assert [json.loads(c["function"]["arguments"])["path"] for c in chamadas[1::2]] == ["/tmp/a.txt", "/tmp/b.txt"]
    assert lidos[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_text_around_a_call_is_not_glued() -> None:
    """The content is the same in JSON and in a stream."""
    resposta = "Reading.\n" + CHAMADA + "\n\nThen a summary."
    assert chat(fixo(resposta), tools=FERRAMENTAS)["json"]["choices"][0]["message"]["content"] == (
        "Reading.\n\nThen a summary.")
    deltas = deltas_de(blocos(chat(fixo(resposta), tools=FERRAMENTAS, stream=True)))
    assert "".join(d.get("content") or "" for d in deltas) == "Reading.\n\nThen a summary."


@pytest.mark.parametrize("resposta", [CHAMADA.replace("=lines", "=pages"), CHAMADA.replace("\n10\n", "\n1.5\n")])
def test_malformed_call_is_text(resposta) -> None:
    """The whole answer returns as content."""
    escolha = chat(fixo(resposta), tools=FERRAMENTAS)["json"]["choices"][0]
    assert (escolha["message"]["content"], escolha["finish_reason"]) == (resposta, "stop")


def test_tool_choice() -> None:
    """`none` hides the tools; `required` and a named function force the prefix."""
    assert chat(fixo(CHAMADA), tools=FERRAMENTAS, tool_choice="none")["json"]["choices"][0]["message"][
        "content"] == CHAMADA
    nomeada = {"type": "function", "function": {"name": "read"}}
    continuacao = "<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>"
    for escolha, resposta in ((nomeada, continuacao), ("required", "<function=read>\n" + continuacao)):
        mensagem = chat(fixo(resposta, pensando=True), tools=FERRAMENTAS, tool_choice=escolha,
                        reasoning_effort="none")["json"]["choices"][0]["message"]
        assert json.loads(mensagem["tool_calls"][0]["function"]["arguments"]) == {"path": "/x"}
        assert "reasoning_content" not in mensagem
    motor = MotorStub()
    chat(motor, tools=FERRAMENTAS, tool_choice=nomeada)
    assert motor.ultimo_pedido["escolha_ferramenta"] == {"tipo": "especifica", "nome": "read"}


def test_history_round_trip() -> None:
    """An answer with calls, sent back with the result, reaches the engine structured."""
    mensagem = chat(fixo(CHAMADA), tools=FERRAMENTAS)["json"]["choices"][0]["message"]
    id_chamada = mensagem["tool_calls"][0]["id"]
    historico = [{"role": "user", "content": "read"}, mensagem,
                 {"role": "tool", "tool_call_id": id_chamada, "content": "line 1"}]
    assert chat(MotorSimulado(escala_tempo=0), messages=historico, tools=FERRAMENTAS)["status"] == 200
    motor = MotorStub()
    chat(motor, messages=historico, tools=FERRAMENTAS)
    assert motor.ultimo_pedido["mensagens"][1:] == [
        {"papel": "assistant", "conteudo": "",
         "chamadas": [{"id": id_chamada, "nome": "read", "argumentos": {"path": "/tmp/a.txt", "lines": 10}}]},
        {"papel": "tool", "conteudo": "line 1", "id_chamada": id_chamada}]


def test_parallel_calls_off() -> None:
    """Only the first call leaves."""
    for paralelas, total in ((False, 1), (True, 2)):
        escolha = chat(fixo(DUAS), tools=FERRAMENTAS, parallel_tool_calls=paralelas)["json"]["choices"][0]
        assert (len(escolha["message"]["tool_calls"]), escolha["finish_reason"]) == (total, "tool_calls")


def test_non_finite_arguments() -> None:
    """They are an error, before any chunk of the call."""
    chamada = {"tipo": "chamada", "id": "ab", "nome": "read", "argumentos": {"scale": float("inf")}}
    motor = MotorStub(deltas=["Reading", chamada], motivo="chamada")
    assert chat(motor, tools=FERRAMENTAS)["status"] == 500
    lidos = blocos(chat(motor, tools=FERRAMENTAS, stream=True))
    assert "error" in lidos[-1] and not any("tool_calls" in d for d in deltas_de(lidos))


@pytest.mark.parametrize("final, texto, motivo", [(CHAMADA, None, "tool_calls"), ("It has 3 lines.", "It has 3 lines.",
                                                                                 "stop")])
def test_thinking_before_the_answer(final, texto, motivo) -> None:
    """With an open thinking block, neither the thinking nor the mark reaches the content."""
    resposta = f"{RACIOCINIO}\n</think>\n\n{final}"
    escolha = chat(fixo(resposta, pensando=True), tools=FERRAMENTAS)["json"]["choices"][0]
    assert (escolha["message"]["reasoning_content"], escolha["message"]["content"]) == (RACIOCINIO, texto)
    assert escolha["finish_reason"] == motivo
    lidos = blocos(chat(fixo(resposta, pensando=True), tools=FERRAMENTAS, stream=True))
    assert "</think>" not in json.dumps(lidos)
    assert "".join(d.get("reasoning_content", "") for d in deltas_de(lidos)) == RACIOCINIO


def test_official_sdk() -> None:
    """The official client reads models, answer, stream and error."""
    sdk = pytest.importorskip("openai")
    with servidor_no_ar(MotorStub(), RegistroFalso()) as servidor:
        cliente = sdk.OpenAI(base_url=f"http://127.0.0.1:{servidor.server_address[1]}/v1", api_key="local", max_retries=0)
        pedido = {"model": "active-model", "messages": [{"role": "user", "content": "hi"}]}
        assert [m.id for m in cliente.models.list()] == ["active-model"]
        resposta = cliente.chat.completions.create(**pedido)
        assert resposta.choices[0].message.content == "Hello, world"
        assert resposta.usage.prompt_tokens_details.cached_tokens == 40
        chunks = list(cliente.chat.completions.create(**pedido, stream=True, stream_options={"include_usage": True}))
        assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Hello, world"
        assert chunks[-1].usage.total_tokens == 102
        with pytest.raises(sdk.BadRequestError):
            cliente.chat.completions.create(**pedido, n=2)
