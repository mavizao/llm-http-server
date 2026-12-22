"""Separation of the model's thinking from its answer, shared by every engine, with or without tools.

Responsibilities:
- Split a stream (`SeparadorRaciocinio`) into the thinking, which comes before the closing mark when the prompt ends with
  an open thinking block, and the answer after it. Thinking leaves in `raciocinio` events and the answer in `texto`
  events, both without the mark and without the whitespace around it.
- Wrap the events of any engine (`separar_raciocinio`), replacing its `texto` events. With thinking closed in the prompt
  the events pass unchanged.
- Measure the partial beginning of a mark at the end of the pending text (`sufixo_parcial`), so only what may still
  become a mark is held back.

Thinking never enters the concatenation of `texto` events: the translators put it in the `thinking` block (Anthropic) and
in `reasoning_content` (OpenAI). A generation cut before the closing mark ends with thinking only and an empty answer.

@package llm_http_server.reasoning
@llmdoc Single place of the closing mark rule. It runs on the raw text of the engine, before any other interpretation.
"""

from __future__ import annotations

from typing import Iterator

FIM_RACIOCINIO = "</think>"
FIM_RACIOCINIO_MISTRAL = "[/THINK]"

ESFORCOS_RACIOCINIO = ("xhigh", "medium", "low")
"""Thinking efforts known by the chat templates, and the default of `Capacidades.esforcos_raciocinio`."""


def sufixo_parcial(texto: str, marca: str) -> int:
    """Measure the longest end of `texto` that is a beginning of `marca` (the whole mark excluded).

    @param texto Text not delivered yet.
    @param marca Mark being searched.
    @return Length from 0 to len(marca) - 1.
    """
    for tamanho in range(min(len(marca) - 1, len(texto)), 0, -1):
        if texto.endswith(marca[:tamanho]):
            return tamanho
    return 0


class SeparadorRaciocinio:
    """Incremental split of the generated text into thinking and answer.

    @llmdoc Starts inside the thinking block. Until the closing mark it delivers what is safe, holding a partial mark
            and trailing whitespace; after the mark it drops the leading whitespace of the answer and holds nothing.
    """

    def __init__(self, fim_raciocinio: str = FIM_RACIOCINIO) -> None:
        """Start inside the thinking block.

        @param fim_raciocinio Closing mark (`</think>` or `[/THINK]`).
        @throws ValueError Empty mark.
        """
        if not fim_raciocinio:
            raise ValueError("fim_raciocinio cannot be empty")
        self._fim_raciocinio = fim_raciocinio
        self._buffer = ""
        self._no_raciocinio = True
        self._inicio_resposta = False

    def alimentar(self, delta: str) -> list[dict]:
        """Add a piece of generated text.

        @param delta New text.
        @return `raciocinio` and `texto` events released by this piece, possibly none.
        """
        self._buffer += delta
        return self._processar(final=False)

    def concluir(self) -> list[dict]:
        """Finish the split at the end of the generation.

        @return Remaining events. Without a closing mark, everything held is thinking.
        """
        return self._processar(final=True)

    def _processar(self, final: bool) -> list[dict]:
        """Advance over the held text.

        @param final True at the end of the generation, when nothing else is held.
        @return Released events; empty thinking and empty answer produce none.
        """
        eventos: list[dict] = []
        if self._no_raciocinio:
            posicao = self._buffer.find(self._fim_raciocinio)
            if posicao >= 0:
                self._entregar(eventos, "raciocinio", self._buffer[:posicao].rstrip())
                self._buffer = self._buffer[posicao + len(self._fim_raciocinio):]
                self._no_raciocinio = False
                self._inicio_resposta = True
            elif final:
                self._entregar(eventos, "raciocinio", self._buffer.rstrip())
                self._buffer = ""
            else:
                seguro = self._buffer[:len(self._buffer) - sufixo_parcial(self._buffer, self._fim_raciocinio)].rstrip()
                self._entregar(eventos, "raciocinio", seguro)
                self._buffer = self._buffer[len(seguro):]
        if not self._no_raciocinio:
            if self._inicio_resposta:
                self._buffer = self._buffer.lstrip()
                self._inicio_resposta = not self._buffer
            self._entregar(eventos, "texto", self._buffer)
            self._buffer = ""
        return eventos

    @staticmethod
    def _entregar(eventos: list[dict], tipo: str, texto: str) -> None:
        """Append an event when there is text.

        @param eventos Output list.
        @param tipo `raciocinio` or `texto`.
        @param texto Text of the event.
        """
        if texto:
            eventos.append({"tipo": tipo, "delta": texto})


def separar_raciocinio(eventos: Iterator[dict], raciocinio_aberto: bool,
                       fim_raciocinio: str = FIM_RACIOCINIO) -> Iterator[dict]:
    """Wrap the events of an engine and split the thinking from the answer.

    @param eventos Generator of contract events, with the raw model text in `texto` events.
    @param raciocinio_aberto True when the prompt ends with an open thinking block.
    @param fim_raciocinio Closing mark.
    @return The same events, with `texto` replaced by the events of the splitter; held text is released before `fim` and
            before a `chamada` the engine produced itself.
    @llmdoc Closing this generator closes the one of the engine, which relies on it to release the slot.
    """
    if not raciocinio_aberto:
        yield from eventos
        return
    separador = SeparadorRaciocinio(fim_raciocinio=fim_raciocinio)
    try:
        for evento in eventos:
            tipo = evento.get("tipo")
            if tipo == "texto":
                yield from separador.alimentar(evento["delta"])
            elif tipo in ("chamada", "fim"):
                yield from separador.concluir()
                yield evento
            else:
                yield evento
    finally:
        eventos.close()
