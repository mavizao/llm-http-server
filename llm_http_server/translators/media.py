"""Inline media of a request, read the same way for both APIs.

Responsibilities:
- Decode base64 strictly, with the limits per item and per request, and read `data:` URIs.
- Refuse remote and file URLs: the server never fetches anything on behalf of a client.
- Check the MIME type of images, video and PDF files.
- Turn a PDF with a text layer into text, for any engine, and a scanned one into a media item.
- Hand each accepted item to `Engine.prepare_media`, with the budget of the request.
- Join texts and media items into the ordered content of a contract message (`join_parts`, `join_contents`).

@package llm_http_server.translators.media
@llmdoc Errors carry no location and no API format: `MediaRefusal` is the server's refusal, `MediaError` may also come from
        the engine, and `InvalidRequest` is a refusal of the engine. The translators add the path of the block.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

from ..contract import MediaError, Media, Engine, MediaBudget, media_refusal
from ..core.attachments import (PDF_OUTPUT_LIMIT_BYTES, AttachmentError, extract_pdf_text_or_flag_scanned,
                                sanitize_file_name)

MIB = 1024 * 1024
ITEM_LIMIT_BYTES = 24 * MIB
TOTAL_LIMIT_BYTES = 42 * MIB
"""Limit of all items of a request. In base64 they take about 56 MiB of the request body."""

ACCEPTED_MIMES = {
    "image": ("image/png", "image/jpeg", "image/webp", "image/gif"),
    "video": ("video/mp4", "video/webm", "video/quicktime"),
    "pdf": ("application/pdf",),
}

AUDIO_REFUSAL = "audio inputs are not supported"
URL_REFUSAL = ("remote and file URLs are not accepted for security (SSRF protection); the server only reads inline base64 "
               "data")

_BLOCKED_SCHEMES = ("http://", "https://", "file://", "ftp://")

Piece = str | dict[str, Any]
"""A text, or a `media` part of the contract."""


class MediaRefusal(MediaError):
    """The server refuses a media item before the engine sees it.

    @llmdoc `unsupported` tells an unsupported kind of content from a malformed value.
    """

    def __init__(self, message: str, unsupported: bool = False) -> None:
        """Store the refusal.

        @param message English message, without the location.
        @param unsupported True for a kind of content the server does not accept.
        """
        super().__init__(message)
        self.unsupported = unsupported


def is_blocked_url(text: Any) -> bool:
    """Say whether a value is a remote or file URL.

    @param text Value of the body.
    @return True for http, https, file and ftp URLs.
    """
    return isinstance(text, str) and text.strip().lower().startswith(_BLOCKED_SCHEMES)


def is_data_uri(text: Any) -> bool:
    """Say whether a value is a `data:` URI.

    @param text Value of the body.
    @return True when it starts with `data:`.
    """
    return isinstance(text, str) and text.strip().lower().startswith("data:")


def check_mime(mime: Any, kind: str) -> str:
    """Normalize a MIME type and check it against the accepted ones.

    @param mime MIME type of the body.
    @param kind Media type of the contract (key of ACCEPTED_MIMES).
    @return Lower-case MIME type, with `image/jpg` corrected to `image/jpeg`.
    @throws MediaRefusal Missing, audio or not accepted.
    """
    if not isinstance(mime, str) or not mime.strip():
        raise MediaRefusal("the MIME type is required")
    mime = mime.strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime.startswith("audio/"):
        raise MediaRefusal(AUDIO_REFUSAL, unsupported=True)
    if mime not in ACCEPTED_MIMES[kind]:
        raise MediaRefusal(f"MIME type '{mime}' is not supported; accepted: {', '.join(ACCEPTED_MIMES[kind])}",
                           unsupported=True)
    return mime


def decode_base64(text: Any) -> bytes:
    """Decode a base64 item.

    @param text Base64 text without the `data:` prefix. Whitespace is ignored; any other foreign character is an error.
    @return Decoded bytes.
    @throws MediaRefusal Empty, invalid or above ITEM_LIMIT_BYTES. The size is checked before decoding.
    """
    if not isinstance(text, str) or not text.strip():
        raise MediaRefusal("base64 data must be a non-empty string")
    clean = re.sub(r"\s+", "", text)
    too_large = MediaRefusal(f"media item exceeds the {ITEM_LIMIT_BYTES // MIB} MiB limit")
    if len(clean) > ((ITEM_LIMIT_BYTES + 2) // 3) * 4:
        raise too_large
    try:
        data = base64.b64decode(clean, validate=True)
    except (binascii.Error, ValueError) as error:
        raise MediaRefusal(f"invalid base64 payload: {error}") from error
    if not data:
        raise MediaRefusal("base64 payload decoded to empty data")
    if len(data) > ITEM_LIMIT_BYTES:
        raise too_large
    return data


def read_data_uri(uri: Any, kind: str) -> tuple[str, bytes]:
    """Read a `data:<mime>;base64,<data>` URI.

    @param uri Value of the body.
    @param kind Media type of the contract.
    @return MIME type and decoded bytes.
    @throws MediaRefusal Not a base64 `data:` URI, MIME type not accepted or invalid data.
    """
    if not isinstance(uri, str) or not uri.strip():
        raise MediaRefusal("expected a non-empty `data:<mime>;base64,<data>` URI")
    if not is_data_uri(uri):
        raise MediaRefusal(f"{URL_REFUSAL}, as a `data:<mime>;base64,<data>` URI")
    header, comma, payload = uri.strip()[len("data:"):].partition(",")
    parts = [part.strip().lower() for part in header.split(";") if part.strip()]
    if not comma or len(parts) < 2 or parts[-1] != "base64":
        raise MediaRefusal("the data URI must be base64-encoded (`data:<mime>;base64,<data>`)")
    return check_mime(parts[0], kind), decode_base64(payload)


def file_name(name: Any) -> str | None:
    """Clean the optional name of a file.

    @param name Value of the body.
    @return Base name, or None when absent or blank.
    @throws MediaRefusal Not a string, or a name with nothing usable.
    """
    if name is None:
        return None
    if not isinstance(name, str):
        raise MediaRefusal("the file name must be a string")
    if not name.strip():
        return None
    try:
        return sanitize_file_name(name)
    except AttachmentError as error:
        raise MediaRefusal(error.message) from error


class MediaReader:
    """Media of one request, prepared by the engine in the order of the body.

    @llmdoc One per request: it adds up the bytes and carries the token budget.
    """

    def __init__(self, engine: Engine, count_only: bool = False) -> None:
        """Start without any item.

        @param engine Engine of the route.
        @param count_only True on the token counting route.
        """
        self._engine = engine
        self._budget = MediaBudget(engine.capabilities, count_only=count_only)
        self._bytes = 0
        self._pdf_text = 0

    def _count(self, data: bytes) -> None:
        """Add an item to the total of the request.

        @param data Decoded bytes.
        @throws MediaRefusal Total above TOTAL_LIMIT_BYTES.
        """
        self._bytes += len(data)
        if self._bytes > TOTAL_LIMIT_BYTES:
            raise MediaRefusal(f"total media size exceeds the {TOTAL_LIMIT_BYTES // MIB} MiB limit")

    def require(self, kind: str) -> None:
        """Refuse a media type the engine does not read, before decoding anything.

        @param kind Media type of the contract.
        @throws InvalidRequest `vision_missing`.
        """
        if kind not in self._engine.capabilities.media:
            raise media_refusal(kind)

    def prepare(self, kind: str, mime: str, data: bytes, name: str | None = None) -> dict[str, Any]:
        """Hand an item to the engine.

        @param kind Media type of the contract.
        @param mime Accepted MIME type.
        @param data Decoded bytes.
        @param name File name, or None.
        @return `media` part of the contract.
        @throws MediaRefusal Total above TOTAL_LIMIT_BYTES. MediaError or InvalidRequest From the engine.
        """
        self.require(kind)
        self._count(data)
        return self._deliver(kind, mime, data, name)

    def _deliver(self, kind: str, mime: str, data: bytes, name: str | None) -> dict[str, Any]:
        """Hand an item already counted to the engine. Parameters and errors as in `prepare`."""
        return {"type": "media", "media": self._engine.prepare_media(Media(kind, mime, data, name), self._budget)}

    def data_uri(self, uri: Any, kind: str) -> dict[str, Any]:
        """Read and prepare an item given as a `data:` URI.

        @param uri Value of the body.
        @param kind Media type of the contract.
        @return `media` part of the contract.
        @throws MediaRefusal, MediaError or InvalidRequest, as in `read_data_uri` and `prepare`.
        """
        self.require(kind)
        return self.prepare(kind, *read_data_uri(uri, kind))

    def to_base64(self, text: Any, mime: Any, kind: str) -> dict[str, Any]:
        """Read and prepare an item given as base64 and a separate MIME type.

        @param text Base64 data.
        @param mime MIME type of the body.
        @param kind Media type of the contract.
        @return `media` part of the contract.
        @throws MediaRefusal, MediaError or InvalidRequest, as in `decode_base64` and `prepare`.
        """
        self.require(kind)
        mime = check_mime(mime, kind)
        return self.prepare(kind, mime, decode_base64(text))

    def pdf(self, mime: str, data: bytes, name: str | None, label: str) -> Piece:
        """Read a PDF: its text when there is a usable text layer, a media item otherwise.

        @param mime Accepted MIME type.
        @param data Decoded bytes.
        @param name File name, or None.
        @param label Word that labels the text of a named file (`PDF`, `Document`).
        @return Text, or `media` part for a scanned file.
        @throws MediaRefusal Invalid, encrypted or damaged file, or total above TOTAL_LIMIT_BYTES or, in extracted text,
                PDF_OUTPUT_LIMIT_BYTES. InvalidRequest Scanned file in an engine that does not read `pdf`.
        """
        self._count(data)
        try:
            text, _pages, scanned = extract_pdf_text_or_flag_scanned(data)
        except AttachmentError as error:
            raise MediaRefusal(error.message) from error
        if scanned or text is None:
            self.require("pdf")
            return self._deliver("pdf", mime, data, name)
        self._pdf_text += len(text.encode("utf-8", errors="replace"))
        if self._pdf_text > PDF_OUTPUT_LIMIT_BYTES:
            raise MediaRefusal(f"the text of the PDF files exceeds the {PDF_OUTPUT_LIMIT_BYTES // MIB} MiB limit of a "
                               "request")
        return f"[{label}: {name}]\n{text}" if name else text


def join_parts(pieces: list[Piece], separator: str) -> str | list[dict[str, Any]]:
    """Build the content of a contract message.

    @param pieces Texts and `media` parts, in order.
    @param separator Text put between two consecutive texts. Nothing goes between a text and a media item.
    @return A single text without media; otherwise the ordered list of parts, with consecutive texts merged.
    """
    if all(isinstance(piece, str) for piece in pieces):
        return separator.join(pieces)
    output: list[dict[str, Any]] = []
    for piece in pieces:
        if not isinstance(piece, str):
            output.append(piece)
        elif output and output[-1]["type"] == "text":
            output[-1] = {"type": "text", "text": output[-1]["text"] + separator + piece}
        else:
            output.append({"type": "text", "text": piece})
    return output


def join_contents(previous: str | list[dict], new: str | list[dict], separator: str) -> str | list[dict]:
    """Merge the content of two consecutive messages of the same role.

    @param previous Content so far.
    @param new Content of the next message.
    @param separator Text between the two.
    @return Text when both are text, otherwise the parts of both with the separator between them.
    """
    pieces: list[Piece] = []
    for content in (previous, separator, new):
        if isinstance(content, str):
            pieces.append(content)
        else:
            pieces.extend(part["text"] if part["type"] == "text" else part for part in content)
    return join_parts(pieces, "")
