"""Inline media of a request, read the same way for both APIs.

Responsibilities:
- Decode base64 strictly, with the limits per item and per request, and read `data:` URIs.
- Refuse remote and file URLs: the server never fetches anything on behalf of a client.
- Check the MIME type of images, video and PDF files.
- Turn a PDF with a text layer into text, for any engine, and a scanned one into a media item.
- Hand each accepted item to `Motor.preparar_midia`, with the budget of the request.
- Join texts and media items into the ordered content of a contract message (`juntar_partes`, `unir_conteudos`).

@package llm_http_server.translators.media
@llmdoc Errors carry no location and no API format: `RecusaMidia` is the server's refusal, `ErroMidia` may also come from
        the engine, and `PedidoInvalido` is a refusal of the engine. The translators add the path of the block.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

from ..contract import ErroMidia, Midia, Motor, OrcamentoMidia, recusa_midia
from ..core.attachments import (LIMITE_SAIDA_PDF_BYTES, ErroAnexo, extrair_texto_pdf_ou_sinalizar_escaneado,
                                sanitizar_nome_arquivo)

MIB = 1024 * 1024
LIMITE_ITEM_BYTES = 24 * MIB
LIMITE_TOTAL_BYTES = 42 * MIB
"""Limit of all items of a request. In base64 they take about 56 MiB of the request body."""

MIMES_ACEITOS = {
    "imagem": ("image/png", "image/jpeg", "image/webp", "image/gif"),
    "video": ("video/mp4", "video/webm", "video/quicktime"),
    "pdf": ("application/pdf",),
}

RECUSA_AUDIO = "audio inputs are not supported"
RECUSA_URL = ("remote and file URLs are not accepted for security (SSRF protection); the server only reads inline base64 "
              "data")

_ESQUEMAS_BLOQUEADOS = ("http://", "https://", "file://", "ftp://")

Pedaco = str | dict[str, Any]
"""A text, or a `midia` part of the contract."""


class RecusaMidia(ErroMidia):
    """The server refuses a media item before the engine sees it.

    @llmdoc `nao_suportado` tells an unsupported kind of content from a malformed value.
    """

    def __init__(self, mensagem: str, nao_suportado: bool = False) -> None:
        """Store the refusal.

        @param mensagem English message, without the location.
        @param nao_suportado True for a kind of content the server does not accept.
        """
        super().__init__(mensagem)
        self.nao_suportado = nao_suportado


def e_url_bloqueada(texto: Any) -> bool:
    """Say whether a value is a remote or file URL.

    @param texto Value of the body.
    @return True for http, https, file and ftp URLs.
    """
    return isinstance(texto, str) and texto.strip().lower().startswith(_ESQUEMAS_BLOQUEADOS)


def e_data_uri(texto: Any) -> bool:
    """Say whether a value is a `data:` URI.

    @param texto Value of the body.
    @return True when it starts with `data:`.
    """
    return isinstance(texto, str) and texto.strip().lower().startswith("data:")


def conferir_mime(mime: Any, tipo: str) -> str:
    """Normalize a MIME type and check it against the accepted ones.

    @param mime MIME type of the body.
    @param tipo Media type of the contract (key of MIMES_ACEITOS).
    @return Lower-case MIME type, with `image/jpg` corrected to `image/jpeg`.
    @throws RecusaMidia Missing, audio or not accepted.
    """
    if not isinstance(mime, str) or not mime.strip():
        raise RecusaMidia("the MIME type is required")
    mime = mime.strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime.startswith("audio/"):
        raise RecusaMidia(RECUSA_AUDIO, nao_suportado=True)
    if mime not in MIMES_ACEITOS[tipo]:
        raise RecusaMidia(f"MIME type '{mime}' is not supported; accepted: {', '.join(MIMES_ACEITOS[tipo])}",
                          nao_suportado=True)
    return mime


def decodificar_base64(texto: Any) -> bytes:
    """Decode a base64 item.

    @param texto Base64 text without the `data:` prefix. Whitespace is ignored; any other foreign character is an error.
    @return Decoded bytes.
    @throws RecusaMidia Empty, invalid or above LIMITE_ITEM_BYTES. The size is checked before decoding.
    """
    if not isinstance(texto, str) or not texto.strip():
        raise RecusaMidia("base64 data must be a non-empty string")
    limpo = re.sub(r"\s+", "", texto)
    acima = RecusaMidia(f"media item exceeds the {LIMITE_ITEM_BYTES // MIB} MiB limit")
    if len(limpo) > ((LIMITE_ITEM_BYTES + 2) // 3) * 4:
        raise acima
    try:
        dados = base64.b64decode(limpo, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise RecusaMidia(f"invalid base64 payload: {erro}") from erro
    if not dados:
        raise RecusaMidia("base64 payload decoded to empty data")
    if len(dados) > LIMITE_ITEM_BYTES:
        raise acima
    return dados


def ler_data_uri(uri: Any, tipo: str) -> tuple[str, bytes]:
    """Read a `data:<mime>;base64,<data>` URI.

    @param uri Value of the body.
    @param tipo Media type of the contract.
    @return MIME type and decoded bytes.
    @throws RecusaMidia Not a base64 `data:` URI, MIME type not accepted or invalid data.
    """
    if not isinstance(uri, str) or not uri.strip():
        raise RecusaMidia("expected a non-empty `data:<mime>;base64,<data>` URI")
    if not e_data_uri(uri):
        raise RecusaMidia(f"{RECUSA_URL}, as a `data:<mime>;base64,<data>` URI")
    cabecalho, virgula, carga = uri.strip()[len("data:"):].partition(",")
    partes = [parte.strip().lower() for parte in cabecalho.split(";") if parte.strip()]
    if not virgula or len(partes) < 2 or partes[-1] != "base64":
        raise RecusaMidia("the data URI must be base64-encoded (`data:<mime>;base64,<data>`)")
    return conferir_mime(partes[0], tipo), decodificar_base64(carga)


def nome_de_arquivo(nome: Any) -> str | None:
    """Clean the optional name of a file.

    @param nome Value of the body.
    @return Base name, or None when absent or blank.
    @throws RecusaMidia Not a string, or a name with nothing usable.
    """
    if nome is None:
        return None
    if not isinstance(nome, str):
        raise RecusaMidia("the file name must be a string")
    if not nome.strip():
        return None
    try:
        return sanitizar_nome_arquivo(nome)
    except ErroAnexo as erro:
        raise RecusaMidia(erro.mensagem) from erro


class LeitorMidia:
    """Media of one request, prepared by the engine in the order of the body.

    @llmdoc One per request: it adds up the bytes and carries the token budget.
    """

    def __init__(self, motor: Motor, so_contagem: bool = False) -> None:
        """Start without any item.

        @param motor Engine of the route.
        @param so_contagem True on the token counting route.
        """
        self._motor = motor
        self._orcamento = OrcamentoMidia(motor.capacidades, so_contagem=so_contagem)
        self._bytes = 0
        self._texto_pdf = 0

    def _contar(self, dados: bytes) -> None:
        """Add an item to the total of the request.

        @param dados Decoded bytes.
        @throws RecusaMidia Total above LIMITE_TOTAL_BYTES.
        """
        self._bytes += len(dados)
        if self._bytes > LIMITE_TOTAL_BYTES:
            raise RecusaMidia(f"total media size exceeds the {LIMITE_TOTAL_BYTES // MIB} MiB limit")

    def exigir(self, tipo: str) -> None:
        """Refuse a media type the engine does not read, before decoding anything.

        @param tipo Media type of the contract.
        @throws PedidoInvalido `visao_ausente`.
        """
        if tipo not in self._motor.capacidades.midias:
            raise recusa_midia(tipo)

    def preparar(self, tipo: str, mime: str, dados: bytes, nome: str | None = None) -> dict[str, Any]:
        """Hand an item to the engine.

        @param tipo Media type of the contract.
        @param mime Accepted MIME type.
        @param dados Decoded bytes.
        @param nome File name, or None.
        @return `midia` part of the contract.
        @throws RecusaMidia Total above LIMITE_TOTAL_BYTES. ErroMidia or PedidoInvalido From the engine.
        """
        self.exigir(tipo)
        self._contar(dados)
        return self._entregar(tipo, mime, dados, nome)

    def _entregar(self, tipo: str, mime: str, dados: bytes, nome: str | None) -> dict[str, Any]:
        """Hand an item already counted to the engine. Parameters and errors as in `preparar`."""
        return {"tipo": "midia", "midia": self._motor.preparar_midia(Midia(tipo, mime, dados, nome), self._orcamento)}

    def data_uri(self, uri: Any, tipo: str) -> dict[str, Any]:
        """Read and prepare an item given as a `data:` URI.

        @param uri Value of the body.
        @param tipo Media type of the contract.
        @return `midia` part of the contract.
        @throws RecusaMidia, ErroMidia or PedidoInvalido, as in `ler_data_uri` and `preparar`.
        """
        self.exigir(tipo)
        return self.preparar(tipo, *ler_data_uri(uri, tipo))

    def em_base64(self, texto: Any, mime: Any, tipo: str) -> dict[str, Any]:
        """Read and prepare an item given as base64 and a separate MIME type.

        @param texto Base64 data.
        @param mime MIME type of the body.
        @param tipo Media type of the contract.
        @return `midia` part of the contract.
        @throws RecusaMidia, ErroMidia or PedidoInvalido, as in `decodificar_base64` and `preparar`.
        """
        self.exigir(tipo)
        mime = conferir_mime(mime, tipo)
        return self.preparar(tipo, mime, decodificar_base64(texto))

    def pdf(self, mime: str, dados: bytes, nome: str | None, rotulo: str) -> Pedaco:
        """Read a PDF: its text when there is a usable text layer, a media item otherwise.

        @param mime Accepted MIME type.
        @param dados Decoded bytes.
        @param nome File name, or None.
        @param rotulo Word that labels the text of a named file (`PDF`, `Document`).
        @return Text, or `midia` part for a scanned file.
        @throws RecusaMidia Invalid, encrypted or damaged file, or total above LIMITE_TOTAL_BYTES or, in extracted text,
                LIMITE_SAIDA_PDF_BYTES. PedidoInvalido Scanned file in an engine that does not read `pdf`.
        """
        self._contar(dados)
        try:
            texto, _paginas, escaneado = extrair_texto_pdf_ou_sinalizar_escaneado(dados)
        except ErroAnexo as erro:
            raise RecusaMidia(erro.mensagem) from erro
        if escaneado or texto is None:
            self.exigir("pdf")
            return self._entregar("pdf", mime, dados, nome)
        self._texto_pdf += len(texto.encode("utf-8", errors="replace"))
        if self._texto_pdf > LIMITE_SAIDA_PDF_BYTES:
            raise RecusaMidia(f"the text of the PDF files exceeds the {LIMITE_SAIDA_PDF_BYTES // MIB} MiB limit of a "
                              "request")
        return f"[{rotulo}: {nome}]\n{texto}" if nome else texto


def juntar_partes(pedacos: list[Pedaco], separador: str) -> str | list[dict[str, Any]]:
    """Build the content of a contract message.

    @param pedacos Texts and `midia` parts, in order.
    @param separador Text put between two consecutive texts. Nothing goes between a text and a media item.
    @return A single text without media; otherwise the ordered list of parts, with consecutive texts merged.
    """
    if all(isinstance(pedaco, str) for pedaco in pedacos):
        return separador.join(pedacos)
    saida: list[dict[str, Any]] = []
    for pedaco in pedacos:
        if not isinstance(pedaco, str):
            saida.append(pedaco)
        elif saida and saida[-1]["tipo"] == "texto":
            saida[-1] = {"tipo": "texto", "texto": saida[-1]["texto"] + separador + pedaco}
        else:
            saida.append({"tipo": "texto", "texto": pedaco})
    return saida


def unir_conteudos(anterior: str | list[dict], novo: str | list[dict], separador: str) -> str | list[dict]:
    """Merge the content of two consecutive messages of the same role.

    @param anterior Content so far.
    @param novo Content of the next message.
    @param separador Text between the two.
    @return Text when both are text, otherwise the parts of both with the separator between them.
    """
    pedacos: list[Pedaco] = []
    for conteudo in (anterior, separador, novo):
        if isinstance(conteudo, str):
            pedacos.append(conteudo)
        else:
            pedacos.extend(parte["texto"] if parte["tipo"] == "texto" else parte for parte in conteudo)
    return juntar_partes(pedacos, "")
