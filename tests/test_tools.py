"""Tests of tool calls (`llm_http_server.tools`) and of the thinking splitter (`llm_http_server.reasoning`).

@package tests.test_tools
"""

from __future__ import annotations

import pytest

from llm_http_server.reasoning import SeparadorRaciocinio, separar_raciocinio, sufixo_parcial
from llm_http_server.tools import (TAMANHO_MAX_NOME, ErroInterpretacao, InterpretadorChamadas, converter_valor,
                              interpretar_chamada, interpretar_chamadas_mistral, interpretar_eventos,
                              preparar_ferramentas, serializar_argumentos, validar_historico)

ESQUEMA = {"type": "object", "properties": {
    "path": {"type": "string"}, "lines": {"type": "integer"}, "optional": {"type": ["integer", "null"]},
    "mixed": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}}
FERRAMENTAS = [{"type": "function", "function": {"name": "read", "description": "Reads", "parameters": ESQUEMA}}]
ESQUEMAS = {"read": ESQUEMA}
CHAMADA = ("<tool_call>\n<function=read>\n<parameter=path>\n/a b\n</parameter>\n<parameter=lines>\n3\n</parameter>\n"
           "</function>\n</tool_call>")
CHAMADA_MISTRAL = '[TOOL_CALLS]read[ARGS]{"path": "/a b", "lines": 3}'
ESPECIFICA = {"tipo": "especifica", "nome": "read"}


def unir(eventos) -> list[dict]:
    """Merge consecutive deltas of the same type."""
    unidos: list[dict] = []
    for evento in eventos:
        if "delta" in evento and unidos and unidos[-1]["tipo"] == evento["tipo"]:
            unidos[-1] = {"tipo": evento["tipo"], "delta": unidos[-1]["delta"] + evento["delta"]}
        else:
            unidos.append(evento)
    return unidos


def alimentar(interpretador: InterpretadorChamadas, texto: str) -> list[dict]:
    """Feed one character at a time, so every tag is split, and finish."""
    eventos = [evento for caractere in texto for evento in interpretador.alimentar(caractere)]
    return unir(eventos + interpretador.concluir())


def motor(texto: str, motivo: str = "fim_turno", tamanho: int = 1):
    """Yield the events of an engine that writes `texto` in pieces of `tamanho` characters."""
    yield {"tipo": "inicio", "id": "r", "tokens_prompt": 1, "tokens_reaproveitados": 0}
    for i in range(0, len(texto), tamanho):
        yield {"tipo": "texto", "delta": texto[i:i + tamanho]}
    yield {"tipo": "fim", "motivo": motivo, "tokens_saida": 1, "metricas": {}}


def pelo_envoltorio(texto: str, aberto: bool, formato: str = "qwen", **pedido) -> list[dict]:
    """Pass a text through `interpretar_eventos` and drop the first and last events."""
    preparo = preparar_ferramentas({"ferramentas": FERRAMENTAS, **pedido}, formato=formato)
    return unir(interpretar_eventos(motor(texto), preparo, aberto, formato=formato))[1:-1]


# Values and complete calls


@pytest.mark.parametrize("texto, esquema, esperado", [
    ("042", {"type": "string"}, "042"),
    ("free text", None, "free text"),
    ("42", {"type": "integer"}, 42),
    ("4.5", {"type": "number"}, 4.5),
    ("false", {"type": "boolean"}, False),
    ('{"a": 1}', {"type": "object"}, {"a": 1}),
    ("[1, 2]", {"type": "array"}, [1, 2]),
    ("null", {"type": ["integer", "null"]}, None),
    ("abc", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "abc"),
    ("7", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, 7),
    ("NaN", {"type": ["number", "string"]}, "NaN"),
    ("2", {"enum": [1, 2, 3]}, 2),
    ("true", {"const": True}, True),
    ("a", {"enum": [1, "a"]}, "a"),
    ("1", {"enum": [1, "a"]}, 1),
    ("1", {"enum": ["1", "2"]}, "1"),
    ("null", {"enum": ["x", None]}, None),
    ("b", {"type": "string", "enum": ["a", "b"]}, "b"),
])
def test_value_converted_by_the_schema(texto, esquema, esperado) -> None:
    """String stays text, JSON types are read and checked, and `enum`/`const` give the type when there is none."""
    valor = converter_valor(texto, esquema)
    assert valor == esperado and type(valor) is type(esperado)


@pytest.mark.parametrize("texto, esquema", [
    ("true", {"type": "integer"}), ("4.5", {"type": "integer"}), ("x", {"type": "object"}), ("1", {"type": "int"}),
    ("4", {"enum": [1, 2, 3]}), ("true", {"enum": [1]}), ("c", {"type": "string", "enum": ["a", "b"]}),
    ("x", {"const": "y"}), ("2", {"type": ["integer", "string"], "enum": [1, "a"]}),
    ("5", {"anyOf": 1}), ("5", {"oneOf": True}), ("1" * 5000, {"type": "integer"}),
])
def test_value_that_does_not_convert(texto, esquema) -> None:
    """Wrong type, value outside `enum`, malformed schema and an integer above the CPython digit limit are refused."""
    with pytest.raises(ErroInterpretacao):
        converter_valor(texto, esquema)


@pytest.mark.parametrize("texto, tipo", [
    ("NaN", "number"), ("Infinity", "number"), ("-Infinity", ["number", "null"]), ("1e999", "number"),
    ('{"a": {"b": NaN}}', "object"), ("[1, Infinity]", "array"),
])
def test_non_finite_number_refused(texto, tipo) -> None:
    """`NaN` and infinity are not JSON, at any depth, and never leave in a serialized call."""
    with pytest.raises(ErroInterpretacao, match="non-finite"):
        converter_valor(texto, {"type": tipo})
    with pytest.raises(ValueError):
        serializar_argumentos({"x": [float("nan")]})
    assert serializar_argumentos({"x": "ç", "n": 1.5}) == '{"x": "ç", "n": 1.5}'


def test_complete_call() -> None:
    """Name and converted parameters; only the line break on each side of a value is removed."""
    assert interpretar_chamada(CHAMADA, ESQUEMAS) == ("read", {"path": "/a b", "lines": 3})
    varias_linhas = CHAMADA.replace("/a b", "line 1\n\nline 3\n")
    assert interpretar_chamada(varias_linhas, ESQUEMAS)[1]["path"] == "line 1\n\nline 3\n"
    assert interpretar_chamada("<tool_call>\n<function=read>\n</function>\n</tool_call>", ESQUEMAS) == ("read", {})
    assert interpretar_chamada(CHAMADA, {"read": {"type": "object"}})[1] == {"path": "/a b", "lines": "3"}


@pytest.mark.parametrize("trecho, motivo", [
    (CHAMADA.replace("=read", "=erase"), "unknown function"),
    (CHAMADA.replace("=lines", "=pages"), "outside the schema"),
    (CHAMADA.replace("\n3\n", "\nthree\n"), "value is not integer"),
    (CHAMADA.replace("</parameter>\n</function>", "</function>"), "without </parameter>"),
    (CHAMADA.replace("<function=read>\n", "<function=read>\njunk\n"), "text outside"),
    ("<tool_call>\nonly text\n</tool_call>", "block missing"),
    (CHAMADA.replace("<parameter=lines>\n3\n", "<parameter=path>\n/b\n"),
     "parameter 'path' of function 'read' repeated"),
])
def test_malformed_call(trecho, motivo) -> None:
    """Each kind of broken call has its reason."""
    with pytest.raises(ErroInterpretacao, match=motivo):
        interpretar_chamada(trecho, ESQUEMAS)


def test_diagnostic_never_carries_the_generated_value() -> None:
    """The message, which goes to the registry, has the reason and the names only, and long names are cut."""
    with pytest.raises(ErroInterpretacao) as erro:
        interpretar_chamada(CHAMADA.replace("\n3\n", "\nSECRET 123\n"), ESQUEMAS)
    assert str(erro.value) == "parameter 'lines' of function 'read': value is not integer"
    with pytest.raises(ErroInterpretacao) as erro:
        interpretar_chamada(CHAMADA.replace("=read", "=" + "f" * 500), ESQUEMAS)
    assert "f" * TAMANHO_MAX_NOME + "…" in str(erro.value)
    assert "f" * (TAMANHO_MAX_NOME + 1) not in str(erro.value)


# Incremental interpreter


def test_text_before_two_calls_and_after() -> None:
    """Text leaves first, whitespace between calls disappears, and later text keeps the whitespace before it."""
    texto = "Reading <two> files.\n\n" + CHAMADA + "\n" + CHAMADA.replace("/a b", "/c") + "\n\nDone."
    eventos = alimentar(InterpretadorChamadas(ESQUEMAS), texto)
    assert [e["tipo"] for e in eventos] == ["texto", "chamada", "chamada", "texto"]
    assert eventos[0]["delta"] == "Reading <two> files."
    assert [e["argumentos"]["path"] for e in eventos[1:3]] == ["/a b", "/c"]
    assert eventos[3]["delta"] == "\n\nDone."


@pytest.mark.parametrize("texto, esperado", [
    (CHAMADA + "\n\nSummary.  \n", ["Summary."]),
    ("A " + CHAMADA + " \n", ["A"]),
])
def test_whitespace_around_a_call(texto, esperado) -> None:
    """There is nothing to separate when the call opens the answer, nor after it at the end."""
    eventos = alimentar(InterpretadorChamadas(ESQUEMAS), texto)
    assert [e["delta"] for e in eventos if e["tipo"] == "texto"] == esperado


def test_text_without_calls_is_unchanged() -> None:
    """Trailing whitespace and a partial tag come out in the end."""
    texto = "Plain answer with trailing space \n and a <tool_c"
    interpretador = InterpretadorChamadas(ESQUEMAS)
    assert alimentar(interpretador, texto) == [{"tipo": "texto", "delta": texto}]
    assert interpretador.diagnosticos == []


def test_fallback_to_text_records_the_reason() -> None:
    """An invalid and an unfinished call return as text; the valid one between them is still interpreted."""
    invalida = CHAMADA.replace("=read", "=erase")
    interpretador = InterpretadorChamadas(ESQUEMAS)
    eventos = alimentar(interpretador, "A " + invalida + CHAMADA + " " + CHAMADA[:30])
    assert [e["tipo"] for e in eventos] == ["texto", "chamada", "texto"]
    assert (eventos[0]["delta"], eventos[2]["delta"]) == ("A " + invalida, " " + CHAMADA[:30])
    assert interpretador.diagnosticos == ["unknown function: 'erase'",
                                          "call without </tool_call> at the end of generation"]


def test_forced_prefix() -> None:
    """The prefix already in the prompt opens the call; if the call fails, it returns with the text."""
    prefixo = "<tool_call>\n<function=read>\n"
    eventos = alimentar(InterpretadorChamadas(ESQUEMAS, prefixo), CHAMADA[len(prefixo):])
    assert [(e["tipo"], e["nome"]) for e in eventos] == [("chamada", "read")]
    assert alimentar(InterpretadorChamadas(ESQUEMAS, prefixo), "no idea") == [
        {"tipo": "texto", "delta": prefixo + "no idea"}]
    assert pelo_envoltorio(CHAMADA[len(prefixo):], False, escolha_ferramenta=ESPECIFICA)[0]["nome"] == "read"
    with pytest.raises(ValueError):
        pelo_envoltorio(CHAMADA[len(prefixo):], True, escolha_ferramenta=ESPECIFICA)


def test_single_call_drops_the_others() -> None:
    """A malformed call does not use up the only one allowed."""
    interpretador = InterpretadorChamadas(ESQUEMAS, chamada_unica=True)
    eventos = alimentar(interpretador, CHAMADA.replace("=read", "=erase") + "\n" + CHAMADA + "\n"
                        + CHAMADA.replace("/a b", "/SECRET") + "\n" + CHAMADA)
    assert [e["tipo"] for e in eventos] == ["texto", "chamada"]
    assert eventos[1]["argumentos"]["path"] == "/a b"
    assert interpretador.diagnosticos[1:] == [
        "call of function 'read' discarded: the request accepts at most one call"] * 2


# Mistral format


@pytest.mark.parametrize("trecho, esperado", [
    (CHAMADA_MISTRAL, [("read", {"path": "/a b", "lines": 3}, None)]),
    ('[TOOL_CALLS]read[CALL_ID]abc[ARGS]{"lines": 1}[TOOL_CALLS]read[ARGS]{}',
     [("read", {"lines": 1}, "abc"), ("read", {}, None)]),
    ('[TOOL_CALLS][{"name": "read", "arguments": "{\\"lines\\": 2}", "id": "x"}]', [("read", {"lines": 2}, "x")]),
])
def test_mistral_calls(trecho, esperado) -> None:
    """Native form, with and without an id, and the older JSON list."""
    assert interpretar_chamadas_mistral(trecho, ESQUEMAS) == esperado


@pytest.mark.parametrize("trecho, motivo", [
    ("[TOOL_CALLS]", r"empty \[TOOL_CALLS\] block"),
    (CHAMADA_MISTRAL + "[TOOL_CALLS]", r"empty \[TOOL_CALLS\] block"),
    ("[TOOL_CALLS]read{}", r"without an \[ARGS\] marker"),
    ("[TOOL_CALLS]erase[ARGS]{}", "unknown function"),
    ('[TOOL_CALLS]read[ARGS]{"lines": "3"}', "value is not integer"),
    ('[TOOL_CALLS]read[ARGS]{"pages": 3}', "outside the schema"),
    ('[TOOL_CALLS]read[ARGS]{"lines": NaN}', "non-finite"),
    ("[TOOL_CALLS]read[ARGS]{} tail", "leftover text"),
    ("[TOOL_CALLS]read[ARGS][1]", "non-object arguments"),
    ("[TOOL_CALLS][1]", "non-object item"),
])
def test_malformed_mistral_calls(trecho, motivo) -> None:
    """The JSON arguments are checked as strictly as the other format."""
    with pytest.raises(ErroInterpretacao, match=motivo):
        interpretar_chamadas_mistral(trecho, ESQUEMAS)


def test_mistral_stream() -> None:
    """Thinking closes with `[/THINK]`, the forced prefix uses the Mistral marks and a bad call returns as text."""
    eventos = pelo_envoltorio("Let me see.[/THINK]Reading. " + CHAMADA_MISTRAL, True, formato="mistral")
    assert [(e["tipo"], e.get("delta") or e["argumentos"]) for e in eventos] == [
        ("raciocinio", "Let me see."), ("texto", "Reading."), ("chamada", {"path": "/a b", "lines": 3})]
    assert pelo_envoltorio('{"lines": 1}', False, formato="mistral", escolha_ferramenta=ESPECIFICA)[0]["argumentos"] == {
        "lines": 1}
    assert pelo_envoltorio("A [TOOL_CALLS]read", False, formato="mistral") == [
        {"tipo": "texto", "delta": "A [TOOL_CALLS]read"}]
    with pytest.raises(ValueError):
        preparar_ferramentas({"ferramentas": FERRAMENTAS}, formato="other")


# Validations and wrapper


def test_prepared_tools() -> None:
    """Automatic, mandatory and specific choice give the prefix the template would write."""
    assert preparar_ferramentas({}).esquemas == {}
    assert preparar_ferramentas({"ferramentas": FERRAMENTAS}).prefixo == ""
    assert not preparar_ferramentas({"ferramentas": FERRAMENTAS}).chamada_unica
    obrigatoria = {"ferramentas": FERRAMENTAS, "escolha_ferramenta": {"tipo": "obrigatoria"}}
    assert preparar_ferramentas(obrigatoria).prefixo == "<tool_call>\n"
    assert preparar_ferramentas(obrigatoria, formato="mistral").prefixo == "[TOOL_CALLS]"
    especifica = {"ferramentas": FERRAMENTAS, "escolha_ferramenta": ESPECIFICA}
    assert preparar_ferramentas(especifica).prefixo == "<tool_call>\n<function=read>\n"


@pytest.mark.parametrize("pedido", [
    {"escolha_ferramenta": {"tipo": "obrigatoria"}},
    {"ferramentas": FERRAMENTAS, "escolha_ferramenta": {"tipo": "especifica", "nome": "other"}},
    {"ferramentas": FERRAMENTAS, "escolha_ferramenta": "auto"},
    {"ferramentas": []},
    {"ferramentas": [{"type": "function", "function": {"name": "a<b"}}]},
    {"ferramentas": FERRAMENTAS * 2},
    {"ferramentas": [{"type": "function", "function": {"name": "a", "parameters": "x"}}]},
    {"ferramentas": FERRAMENTAS, "chamada_unica": "yes"},
])
def test_invalid_tools(pedido) -> None:
    """Malformed list, name or choice is refused."""
    with pytest.raises(ValueError):
        preparar_ferramentas(pedido)


def test_history() -> None:
    """Each result answers a pending call of the last calling assistant message, even after a late system message."""
    chamadas = [{"id": "a", "nome": "read", "argumentos": {}}, {"id": "b", "nome": "read", "argumentos": {}}]
    valido = [{"papel": "user", "conteudo": "x"}, {"papel": "assistant", "conteudo": "", "chamadas": chamadas},
              {"papel": "system", "conteudo": "note"}, {"papel": "tool", "conteudo": "1", "id_chamada": "b"},
              {"papel": "tool", "conteudo": "2", "id_chamada": "a"}]
    validar_historico(valido)
    for invalido in (
        valido + [{"papel": "tool", "conteudo": "3", "id_chamada": "a"}],
        valido[:2] + [{"papel": "assistant", "conteudo": "ok"}, {"papel": "tool", "conteudo": "1", "id_chamada": "a"}],
        [{"papel": "user", "conteudo": "x", "chamadas": chamadas}],
        [{"papel": "assistant", "conteudo": "", "chamadas": [{"id": "a", "nome": "read", "argumentos": "{}"}]}],
        [{"papel": "assistant", "conteudo": "", "chamadas": chamadas + chamadas[:1]}],
    ):
        with pytest.raises(ValueError):
            validar_historico(invalido)


def test_wrapper_reason_and_diagnostics() -> None:
    """`fim` becomes `chamada`, except at `max_tokens`; fallbacks and drops are listed; without tools nothing changes."""
    preparo = preparar_ferramentas({"ferramentas": FERRAMENTAS})
    fim = list(interpretar_eventos(motor(CHAMADA), preparo, False))[-1]
    assert fim["motivo"] == "chamada" and "diagnostico_ferramentas" not in fim
    fim = list(interpretar_eventos(motor(CHAMADA + CHAMADA[:20], "max_tokens"), preparo, False))[-1]
    assert fim["motivo"] == "max_tokens" and len(fim["diagnostico_ferramentas"]) == 1
    sem = unir(interpretar_eventos(motor(CHAMADA), preparar_ferramentas({}), False))
    assert sem[1]["delta"] == CHAMADA and sem[-1]["motivo"] == "fim_turno"
    unica = preparar_ferramentas({"ferramentas": FERRAMENTAS, "chamada_unica": True})
    eventos = list(interpretar_eventos(motor(CHAMADA + "\n" + CHAMADA), unica, False))
    assert [e["tipo"] for e in eventos] == ["inicio", "chamada", "fim"]
    assert len(eventos[-1]["diagnostico_ferramentas"]) == 1


@pytest.mark.parametrize("aberto", [False, True])
def test_closing_the_wrapper_closes_the_engine(aberto) -> None:
    """The engine relies on it to release the slot."""
    fechado = []

    def sem_fim():
        """Yield text for ever and record the closing."""
        try:
            while True:
                yield {"tipo": "texto", "delta": "a"}
        finally:
            fechado.append(True)

    envoltorio = interpretar_eventos(sem_fim(), preparar_ferramentas({"ferramentas": FERRAMENTAS}), aberto)
    next(envoltorio)
    envoltorio.close()
    assert fechado == [True]


# Thinking


@pytest.mark.parametrize("texto, esperado", [
    ("thinking of <tool_call> here\n</think>\n\n" + CHAMADA, [("raciocinio", "thinking of <tool_call> here"),
                                                              ("chamada", None)]),
    ("Need final  in English.\n</think>\n\nNice weather.", [("raciocinio", "Need final  in English."),
                                                            ("texto", "Nice weather.")]),
    ("I will read.</think>Reading.\n\n" + CHAMADA + "\n\nDone.",
     [("raciocinio", "I will read."), ("texto", "Reading."), ("chamada", None), ("texto", "\n\nDone.")]),
    ("still thinking </thi", [("raciocinio", "still thinking </thi")]),
])
def test_open_thinking(texto, esperado) -> None:
    """A call mentioned while thinking is not a call; a generation cut before the mark is thinking only."""
    assert [(e["tipo"], e.get("delta")) for e in pelo_envoltorio(texto, True)] == esperado


def test_closed_thinking_passes_through() -> None:
    """With thinking closed in the prompt, the mark is ordinary text."""
    texto = "no thinking </think> here"
    assert pelo_envoltorio(texto, False) == [{"tipo": "texto", "delta": texto}]
    assert unir(separar_raciocinio(motor(texto), False))[1] == {"tipo": "texto", "delta": texto}


def test_splitter_holds_only_a_possible_mark() -> None:
    """Whitespace and a partial mark are held until the next piece."""
    separador = SeparadorRaciocinio()
    assert separador.alimentar("abc </") == [{"tipo": "raciocinio", "delta": "abc"}]
    assert separador.alimentar("think>end") == [{"tipo": "texto", "delta": "end"}]
    assert separador.concluir() == []
    assert (sufixo_parcial("abc </", "</think>"), sufixo_parcial("abc", "</think>")) == (2, 0)
    with pytest.raises(ValueError):
        SeparadorRaciocinio("")
