"""Separation of the model's thinking from its answer, shared by every engine, with or without tools.

Responsibilities:
- Split a stream (`ThinkingSplitter`) into the thinking, which comes before the closing mark when the prompt ends with
  an open thinking block, and the answer after it. Thinking leaves in `thinking` events and the answer in `text`
  events, both without the mark and without the whitespace around it.
- Wrap the events of any engine (`split_thinking`), replacing its `text` events. With thinking closed in the prompt
  the events pass unchanged.
- Measure the partial beginning of a mark at the end of the pending text (`partial_suffix`), so only what may still
  become a mark is held back.

Thinking never enters the concatenation of `text` events: the translators put it in the `thinking` block (Anthropic) and
in `reasoning_content` (OpenAI). A generation cut before the closing mark ends with thinking only and an empty answer.

@package llm_http_server.reasoning
@llmdoc Single place of the closing mark rule. It runs on the raw text of the engine, before any other interpretation.
"""

from __future__ import annotations

from typing import Iterator

THINKING_END = "</think>"
MISTRAL_THINKING_END = "[/THINK]"

THINKING_EFFORTS = ("xhigh", "medium", "low")
"""Thinking efforts known by the chat templates, and the default of `Capabilities.thinking_efforts`."""


def partial_suffix(text: str, mark: str) -> int:
    """Measure the longest end of `text` that is a beginning of `mark` (the whole mark excluded).

    @param text Text not delivered yet.
    @param mark Mark being searched.
    @return Length from 0 to len(mark) - 1.
    """
    for size in range(min(len(mark) - 1, len(text)), 0, -1):
        if text.endswith(mark[:size]):
            return size
    return 0


class ThinkingSplitter:
    """Incremental split of the generated text into thinking and answer.

    @llmdoc Starts inside the thinking block. Until the closing mark it delivers what is safe, holding a partial mark
            and trailing whitespace; after the mark it drops the leading whitespace of the answer and holds nothing.
    """

    def __init__(self, thinking_end: str = THINKING_END) -> None:
        """Start inside the thinking block.

        @param thinking_end Closing mark (`</think>` or `[/THINK]`).
        @throws ValueError Empty mark.
        """
        if not thinking_end:
            raise ValueError("thinking_end cannot be empty")
        self._thinking_end = thinking_end
        self._buffer = ""
        self._in_thinking = True
        self._response_start = False

    def feed(self, delta: str) -> list[dict]:
        """Add a piece of generated text.

        @param delta New text.
        @return `thinking` and `text` events released by this piece, possibly none.
        """
        self._buffer += delta
        return self._process(final=False)

    def finish(self) -> list[dict]:
        """Finish the split at the end of the generation.

        @return Remaining events. Without a closing mark, everything held is thinking.
        """
        return self._process(final=True)

    def _process(self, final: bool) -> list[dict]:
        """Advance over the held text.

        @param final True at the end of the generation, when nothing else is held.
        @return Released events; empty thinking and empty answer produce none.
        """
        events: list[dict] = []
        if self._in_thinking:
            position = self._buffer.find(self._thinking_end)
            if position >= 0:
                self._deliver(events, "thinking", self._buffer[:position].rstrip())
                self._buffer = self._buffer[position + len(self._thinking_end):]
                self._in_thinking = False
                self._response_start = True
            elif final:
                self._deliver(events, "thinking", self._buffer.rstrip())
                self._buffer = ""
            else:
                safe = self._buffer[:len(self._buffer) - partial_suffix(self._buffer, self._thinking_end)].rstrip()
                self._deliver(events, "thinking", safe)
                self._buffer = self._buffer[len(safe):]
        if not self._in_thinking:
            if self._response_start:
                self._buffer = self._buffer.lstrip()
                self._response_start = not self._buffer
            self._deliver(events, "text", self._buffer)
            self._buffer = ""
        return events

    @staticmethod
    def _deliver(events: list[dict], kind: str, text: str) -> None:
        """Append an event when there is text.

        @param events Output list.
        @param kind `thinking` or `text`.
        @param text Text of the event.
        """
        if text:
            events.append({"type": kind, "delta": text})


def split_thinking(events: Iterator[dict], open_thinking: bool,
                   thinking_end: str = THINKING_END) -> Iterator[dict]:
    """Wrap the events of an engine and split the thinking from the answer.

    @param events Generator of contract events, with the raw model text in `text` events.
    @param open_thinking True when the prompt ends with an open thinking block.
    @param thinking_end Closing mark.
    @return The same events, with `text` replaced by the events of the splitter; held text is released before `end` and
            before a `tool_call` the engine produced itself.
    @llmdoc Closing this generator closes the one of the engine, which relies on it to release the slot.
    """
    if not open_thinking:
        yield from events
        return
    separator = ThinkingSplitter(thinking_end=thinking_end)
    try:
        for event in events:
            kind = event.get("type")
            if kind == "text":
                yield from separator.feed(event["delta"])
            elif kind in ("tool_call", "end"):
                yield from separator.finish()
                yield event
            else:
                yield event
    finally:
        events.close()
