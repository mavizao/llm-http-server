"""Tests of tool calls (`llm_http_server.tools`) and of the thinking splitter (`llm_http_server.reasoning`).

@package tests.test_tools
"""

from __future__ import annotations

import pytest

from llm_http_server.reasoning import ThinkingSplitter, split_thinking, partial_suffix
from llm_http_server.tools import (MAX_NAME_LENGTH, ParseError, CallParser, convert_value,
                                   parse_call, parse_mistral_calls, parse_events,
                                   prepare_tools, serialize_arguments, validate_history)

SCHEMA = {"type": "object", "properties": {
    "path": {"type": "string"}, "lines": {"type": "integer"}, "optional": {"type": ["integer", "null"]},
    "mixed": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}}
TOOLS = [{"type": "function", "function": {"name": "read", "description": "Reads", "parameters": SCHEMA}}]
SCHEMAS = {"read": SCHEMA}
TOOL_CALL = ("<tool_call>\n<function=read>\n<parameter=path>\n/a b\n</parameter>\n<parameter=lines>\n3\n</parameter>\n"
             "</function>\n</tool_call>")
MISTRAL_CALL = '[TOOL_CALLS]read[ARGS]{"path": "/a b", "lines": 3}'
SPECIFIC = {"type": "specific", "name": "read"}


def join(events) -> list[dict]:
    """Merge consecutive deltas of the same type."""
    joined_texts: list[dict] = []
    for event in events:
        if "delta" in event and joined_texts and joined_texts[-1]["type"] == event["type"]:
            joined_texts[-1] = {"type": event["type"], "delta": joined_texts[-1]["delta"] + event["delta"]}
        else:
            joined_texts.append(event)
    return joined_texts


def feed(parser: CallParser, text: str) -> list[dict]:
    """Feed one character at a time, so every tag is split, and finish."""
    events = [event for char in text for event in parser.feed(char)]
    return join(events + parser.finish())


def engine(text: str, reason: str = "end_turn", size: int = 1):
    """Yield the events of an engine that writes `text` in pieces of `size` characters."""
    yield {"type": "start", "id": "r", "prompt_tokens": 1, "reused_tokens": 0}
    for i in range(0, len(text), size):
        yield {"type": "text", "delta": text[i:i + size]}
    yield {"type": "end", "reason": reason, "output_tokens": 1, "metrics": {}}


def through_wrapper(text: str, is_open: bool, format_: str = "qwen", **request) -> list[dict]:
    """Pass a text through `parse_events` and drop the first and last events."""
    prepared = prepare_tools({"tools": TOOLS, **request}, format_=format_)
    return join(parse_events(engine(text), prepared, is_open, format_=format_))[1:-1]


# Values and complete calls


@pytest.mark.parametrize("text, schema, expected", [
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
def test_value_converted_by_the_schema(text, schema, expected) -> None:
    """String stays text, JSON types are read and checked, and `enum`/`const` give the type when there is none."""
    value = convert_value(text, schema)
    assert value == expected and type(value) is type(expected)


@pytest.mark.parametrize("text, schema", [
    ("true", {"type": "integer"}), ("4.5", {"type": "integer"}), ("x", {"type": "object"}), ("1", {"type": "int"}),
    ("4", {"enum": [1, 2, 3]}), ("true", {"enum": [1]}), ("c", {"type": "string", "enum": ["a", "b"]}),
    ("x", {"const": "y"}), ("2", {"type": ["integer", "string"], "enum": [1, "a"]}),
    ("5", {"anyOf": 1}), ("5", {"oneOf": True}), ("1" * 5000, {"type": "integer"}),
])
def test_value_that_does_not_convert(text, schema) -> None:
    """Wrong type, value outside `enum`, malformed schema and an integer above the CPython digit limit are refused."""
    with pytest.raises(ParseError):
        convert_value(text, schema)


@pytest.mark.parametrize("text, kind", [
    ("NaN", "number"), ("Infinity", "number"), ("-Infinity", ["number", "null"]), ("1e999", "number"),
    ('{"a": {"b": NaN}}', "object"), ("[1, Infinity]", "array"),
])
def test_non_finite_number_refused(text, kind) -> None:
    """`NaN` and infinity are not JSON, at any depth, and never leave in a serialized call."""
    with pytest.raises(ParseError, match="non-finite"):
        convert_value(text, {"type": kind})
    with pytest.raises(ValueError):
        serialize_arguments({"x": [float("nan")]})
    assert serialize_arguments({"x": "ç", "n": 1.5}) == '{"x": "ç", "n": 1.5}'


def test_complete_call() -> None:
    """Name and converted parameters; only the line break on each side of a value is removed."""
    assert parse_call(TOOL_CALL, SCHEMAS) == ("read", {"path": "/a b", "lines": 3})
    several_rows = TOOL_CALL.replace("/a b", "line 1\n\nline 3\n")
    assert parse_call(several_rows, SCHEMAS)[1]["path"] == "line 1\n\nline 3\n"
    assert parse_call("<tool_call>\n<function=read>\n</function>\n</tool_call>", SCHEMAS) == ("read", {})
    assert parse_call(TOOL_CALL, {"read": {"type": "object"}})[1] == {"path": "/a b", "lines": "3"}


@pytest.mark.parametrize("schema, expected", [
    (SCHEMA, {"path": "/a b"}),
    ({**SCHEMA, "additionalProperties": False}, {"path": "/a b"}),
    ({"type": "object", "properties": {}}, {}),
    ({**SCHEMA, "additionalProperties": True}, {"path": "/a b", "pages": "3"}),
    ({**SCHEMA, "additionalProperties": {"type": "integer"}}, {"path": "/a b", "pages": 3}),
])
def test_undeclared_parameter_is_dropped(schema, expected) -> None:
    """A parameter the schema does not allow is left out, as llama.cpp's grammar leaves it, and the call goes on."""
    schemas = {"read": schema}
    assert parse_call(TOOL_CALL.replace("=lines", "=pages"), schemas) == ("read", expected)
    assert parse_mistral_calls('[TOOL_CALLS]read[ARGS]{"path": "/a b", "pages": 3}', schemas)[0][1] == {
        k: 3 if k == "pages" else v for k, v in expected.items()}


@pytest.mark.parametrize("excerpt, reason", [
    (TOOL_CALL.replace("=read", "=re ad"), "invalid function name"),
    (TOOL_CALL.replace("\n3\n", "\nthree\n"), "value is not integer"),
    (TOOL_CALL.replace("</parameter>\n</function>", "</function>"), "without </parameter>"),
    (TOOL_CALL.replace("<function=read>\n", "<function=read>\njunk\n"), "text outside"),
    ("<tool_call>\nonly text\n</tool_call>", "block missing"),
    (TOOL_CALL.replace("<parameter=lines>\n3\n", "<parameter=path>\n/b\n"),
     "parameter 'path' of function 'read' repeated"),
])
def test_malformed_call(excerpt, reason) -> None:
    """Each kind of broken call has its reason."""
    with pytest.raises(ParseError, match=reason):
        parse_call(excerpt, SCHEMAS)


def test_diagnostic_never_carries_the_generated_value() -> None:
    """The message, which goes to the registry, has the reason and the names only, and long names are cut."""
    with pytest.raises(ParseError) as error:
        parse_call(TOOL_CALL.replace("\n3\n", "\nSECRET 123\n"), SCHEMAS)
    assert str(error.value) == "parameter 'lines' of function 'read': value is not integer"
    with pytest.raises(ParseError) as error:
        parse_call(TOOL_CALL.replace("=path", "=" + "f" * 500).replace("=lines", "=" + "f" * 500), SCHEMAS)
    assert "f" * MAX_NAME_LENGTH + "…" in str(error.value)
    assert "f" * (MAX_NAME_LENGTH + 1) not in str(error.value)


# Incremental interpreter


def test_text_before_two_calls_and_after() -> None:
    """Text leaves first, whitespace between calls disappears, and later text keeps the whitespace before it."""
    text = "Reading <two> files.\n\n" + TOOL_CALL + "\n" + TOOL_CALL.replace("/a b", "/c") + "\n\nDone."
    events = feed(CallParser(SCHEMAS), text)
    assert [e["type"] for e in events] == ["text", "tool_call", "tool_call", "text"]
    assert events[0]["delta"] == "Reading <two> files."
    assert [e["arguments"]["path"] for e in events[1:3]] == ["/a b", "/c"]
    assert events[3]["delta"] == "\n\nDone."


@pytest.mark.parametrize("text, expected", [
    (TOOL_CALL + "\n\nSummary.  \n", ["Summary."]),
    ("A " + TOOL_CALL + " \n", ["A"]),
])
def test_whitespace_around_a_call(text, expected) -> None:
    """There is nothing to separate when the call opens the answer, nor after it at the end."""
    events = feed(CallParser(SCHEMAS), text)
    assert [e["delta"] for e in events if e["type"] == "text"] == expected


def test_text_without_calls_is_unchanged() -> None:
    """Trailing whitespace and a partial tag come out in the end."""
    text = "Plain answer with trailing space \n and a <tool_c"
    parser = CallParser(SCHEMAS)
    assert feed(parser, text) == [{"type": "text", "delta": text}]
    assert parser.diagnostics == []


@pytest.fixture
def compat(monkeypatch):
    """Opt in only where the legacy text fallback is the contract under test."""
    monkeypatch.setenv('LLM_HTTP_TOOL_POLICY', 'compat')


def test_fallback_to_text_records_the_reason(compat) -> None:
    """An invalid and an unfinished call return as text; the valid one between them is still interpreted."""
    invalid_one = TOOL_CALL.replace("\n3\n", "\nthree\n")
    parser = CallParser(SCHEMAS)
    events = feed(parser, "A " + invalid_one + TOOL_CALL + " " + TOOL_CALL[:30])
    assert [e["type"] for e in events] == ["text", "tool_call", "text"]
    assert (events[0]["delta"], events[2]["delta"]) == ("A " + invalid_one, " " + TOOL_CALL[:30])
    assert parser.diagnostics == ["parameter 'lines' of function 'read': value is not integer",
                                  "call without </tool_call> at the end of generation"]


def test_forced_prefix(compat) -> None:
    """The prefix already in the prompt opens the call; if the call fails, it returns with the text."""
    prefix = "<tool_call>\n<function=read>\n"
    events = feed(CallParser(SCHEMAS, prefix), TOOL_CALL[len(prefix):])
    assert [(e["type"], e["name"]) for e in events] == [("tool_call", "read")]
    assert feed(CallParser(SCHEMAS, prefix), "no idea") == [
        {"type": "text", "delta": prefix + "no idea"}]
    assert through_wrapper(TOOL_CALL[len(prefix):], False, tool_choice=SPECIFIC)[0]["name"] == "read"
    with pytest.raises(ValueError):
        through_wrapper(TOOL_CALL[len(prefix):], True, tool_choice=SPECIFIC)


def test_single_call_drops_the_others(compat) -> None:
    """A malformed call does not use up the only one allowed."""
    parser = CallParser(SCHEMAS, single_call=True)
    events = feed(parser, TOOL_CALL.replace("\n3\n", "\nthree\n") + "\n" + TOOL_CALL + "\n"
                  + TOOL_CALL.replace("/a b", "/SECRET") + "\n" + TOOL_CALL)
    assert [e["type"] for e in events] == ["text", "tool_call"]
    assert events[1]["arguments"]["path"] == "/a b"
    assert parser.diagnostics[1:] == [
        "call of function 'read' discarded: the request accepts at most one call"] * 2


# Mistral format


@pytest.mark.parametrize("excerpt, expected", [
    (MISTRAL_CALL, [("read", {"path": "/a b", "lines": 3}, None)]),
    ('[TOOL_CALLS]read[CALL_ID]abc[ARGS]{"lines": 1}[TOOL_CALLS]read[ARGS]{}',
     [("read", {"lines": 1}, "abc"), ("read", {}, None)]),
    ('[TOOL_CALLS][{"name": "read", "arguments": "{\\"lines\\": 2}", "id": "x"}]', [("read", {"lines": 2}, "x")]),
])
def test_mistral_calls(excerpt, expected) -> None:
    """Native form, with and without an id, and the older JSON list."""
    assert parse_mistral_calls(excerpt, SCHEMAS) == expected


@pytest.mark.parametrize("excerpt, reason", [
    ("[TOOL_CALLS]", r"empty \[TOOL_CALLS\] block"),
    (MISTRAL_CALL + "[TOOL_CALLS]", r"empty \[TOOL_CALLS\] block"),
    ("[TOOL_CALLS]read{}", r"without an \[ARGS\] marker"),
    ("[TOOL_CALLS]er ase[ARGS]{}", "invalid function name"),
    ('[TOOL_CALLS]read[ARGS]{"lines": "3"}', "value is not integer"),
    ('[TOOL_CALLS]read[ARGS]{"lines": NaN}', "non-finite"),
    ("[TOOL_CALLS]read[ARGS]{} tail", "leftover text"),
    ("[TOOL_CALLS]read[ARGS][1]", "non-object arguments"),
    ("[TOOL_CALLS][1]", "non-object item"),
])
def test_malformed_mistral_calls(excerpt, reason) -> None:
    """The JSON arguments are checked as strictly as the other format."""
    with pytest.raises(ParseError, match=reason):
        parse_mistral_calls(excerpt, SCHEMAS)


def test_mistral_stream(compat) -> None:
    """Thinking closes with `[/THINK]`, the forced prefix uses the Mistral marks and a bad call returns as text."""
    events = through_wrapper("Let me see.[/THINK]Reading. " + MISTRAL_CALL, True, format_="mistral")
    assert [(e["type"], e.get("delta") or e["arguments"]) for e in events] == [
        ("thinking", "Let me see."), ("text", "Reading."), ("tool_call", {"path": "/a b", "lines": 3})]
    assert through_wrapper('{"lines": 1}', False, format_="mistral", tool_choice=SPECIFIC)[0]["arguments"] == {
        "lines": 1}
    assert through_wrapper("A [TOOL_CALLS]read", False, format_="mistral") == [
        {"type": "text", "delta": "A [TOOL_CALLS]read"}]
    with pytest.raises(ValueError):
        prepare_tools({"tools": TOOLS}, format_="other")


# Validations and wrapper


def test_prepared_tools() -> None:
    """Automatic, mandatory and specific choice give the prefix the template would write."""
    assert prepare_tools({}).schemas == {}
    assert prepare_tools({"tools": TOOLS}).prefix == ""
    assert not prepare_tools({"tools": TOOLS}).single_call
    mandatory = {"tools": TOOLS, "tool_choice": {"type": "required"}}
    assert prepare_tools(mandatory).prefix == "<tool_call>\n"
    assert prepare_tools(mandatory, format_="mistral").prefix == "[TOOL_CALLS]"
    specific = {"tools": TOOLS, "tool_choice": SPECIFIC}
    assert prepare_tools(specific).prefix == "<tool_call>\n<function=read>\n"


@pytest.mark.parametrize("refused", [
    {"tool_choice": {"type": "required"}},
    {"tools": TOOLS, "tool_choice": {"type": "specific", "name": "other"}},
    {"tools": TOOLS, "tool_choice": "auto"},
    {"tools": []},
    {"tools": [{"type": "function", "function": {"name": "a<b"}}]},
    {"tools": TOOLS * 2},
    {"tools": [{"type": "function", "function": {"name": "a", "parameters": "x"}}]},
    {"tools": TOOLS, "single_call": "yes"},
])
def test_invalid_tools(refused) -> None:
    """Malformed list, name or choice is refused."""
    with pytest.raises(ValueError):
        prepare_tools(refused)


def test_history() -> None:
    """Each result answers a pending call of the last calling assistant message, even after a late system message."""
    calls = [{"id": "a", "name": "read", "arguments": {}}, {"id": "b", "name": "read", "arguments": {}}]
    valid = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": calls},
             {"role": "system", "content": "note"}, {"role": "tool", "content": "1", "tool_call_id": "b"},
             {"role": "tool", "content": "2", "tool_call_id": "a"}]
    validate_history(valid)
    for invalid in (
        valid + [{"role": "tool", "content": "3", "tool_call_id": "a"}],
        valid[:2] + [{"role": "assistant", "content": "ok"}, {"role": "tool", "content": "1", "tool_call_id": "a"}],
        [{"role": "user", "content": "x", "tool_calls": calls}],
        [{"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "read", "arguments": "{}"}]}],
        [{"role": "assistant", "content": "", "tool_calls": calls + calls[:1]}],
    ):
        with pytest.raises(ValueError):
            validate_history(invalid)


def test_wrapper_reason_and_diagnostics() -> None:
    """`end` becomes `tool_call`, except at `max_tokens`; fallbacks and drops are listed; without tools nothing changes."""
    prepared = prepare_tools({"tools": TOOLS})
    end = list(parse_events(engine(TOOL_CALL), prepared, False))[-1]
    assert end["reason"] == "tool_call" and "tool_diagnostics" not in end
    end = list(parse_events(engine(TOOL_CALL + TOOL_CALL[:20], "max_tokens"), prepared, False))[-1]
    assert end["reason"] == "max_tokens" and len(end["tool_diagnostics"]) == 1
    without = join(parse_events(engine(TOOL_CALL), prepare_tools({}), False))
    assert without[1]["delta"] == TOOL_CALL and without[-1]["reason"] == "end_turn"
    only_one = prepare_tools({"tools": TOOLS, "single_call": True})
    events = list(parse_events(engine(TOOL_CALL + "\n" + TOOL_CALL), only_one, False))
    assert [e["type"] for e in events] == ["start", "tool_call", "end"]
    assert len(events[-1]["tool_diagnostics"]) == 1


@pytest.mark.parametrize("is_open", [False, True])
def test_closing_the_wrapper_closes_the_engine(is_open) -> None:
    """The engine relies on it to release the slot."""
    closed = []

    def without_end():
        """Yield text for ever and record the closing."""
        try:
            while True:
                yield {"type": "text", "delta": "a"}
        finally:
            closed.append(True)

    wrapper = parse_events(without_end(), prepare_tools({"tools": TOOLS}), is_open)
    next(wrapper)
    wrapper.close()
    assert closed == [True]


# Thinking


@pytest.mark.parametrize("text, expected", [
    ("thinking of <tool_call> here\n</think>\n\n" + TOOL_CALL, [("thinking", "thinking of <tool_call> here"),
                                                                ("tool_call", None)]),
    ("Need final  in English.\n</think>\n\nNice weather.", [("thinking", "Need final  in English."),
                                                            ("text", "Nice weather.")]),
    ("I will read.</think>Reading.\n\n" + TOOL_CALL + "\n\nDone.",
     [("thinking", "I will read."), ("text", "Reading."), ("tool_call", None), ("text", "\n\nDone.")]),
    ("still thinking </thi", [("thinking", "still thinking </thi")]),
])
def test_open_thinking(text, expected) -> None:
    """A call mentioned while thinking is not a call; a generation cut before the mark is thinking only."""
    assert [(e["type"], e.get("delta")) for e in through_wrapper(text, True)] == expected


def test_closed_thinking_passes_through() -> None:
    """With thinking closed in the prompt, the mark is ordinary text."""
    text = "no thinking </think> here"
    assert through_wrapper(text, False) == [{"type": "text", "delta": text}]
    assert join(split_thinking(engine(text), False))[1] == {"type": "text", "delta": text}


def test_splitter_holds_only_a_possible_mark() -> None:
    """Whitespace and a partial mark are held until the next piece."""
    separator = ThinkingSplitter()
    assert separator.feed("abc </") == [{"type": "thinking", "delta": "abc"}]
    assert separator.feed("think>end") == [{"type": "text", "delta": "end"}]
    assert separator.finish() == []
    assert (partial_suffix("abc </", "</think>"), partial_suffix("abc", "</think>")) == (2, 0)
    with pytest.raises(ValueError):
        ThinkingSplitter("")
