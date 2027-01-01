"""Inline media of a request, read the same way for both APIs.

Responsibilities:
- Decode base64 strictly, with the limits per item and per request, and read `data:` URIs.
- Refuse remote and file URLs: the server never fetches anything on behalf of a client.
- Check the MIME type of images, video and PDF files.
- Turn a PDF with a text layer into text, for any engine, and one with scanned pages into a media item.
- Validate the media options, of the request and of each item (`read_media_options`).
- Hand each accepted item to `Engine.prepare_media`, with its options and the budget of the request.
- Join texts and media items into the ordered content of a contract message (`join_parts`, `join_contents`).

@package llm_http_server.translators.media
@llmdoc Errors carry no location and no API format: `MediaRefusal` is the server's refusal, `MediaError` may also come from
        the engine, and `InvalidRequest` is a refusal of the engine. The translators add the path of the block.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
from typing import Any

from ..contract import MEDIA_OPTIONS, Capabilities, MediaError, Media, Engine, MediaBudget, media_refusal
from ..core.attachments import PDF_OUTPUT_LIMIT_BYTES, AttachmentError, read_pdf, sanitize_file_name

MIB = 1024 * 1024
ITEM_LIMIT_BYTES = 24 * MIB
TOTAL_LIMIT_BYTES = 42 * MIB
"""Limit of all items of a request. In base64 they take about 56 MiB of the request body."""

ACCEPTED_MIMES = {
    "image": ("image/png", "image/jpeg", "image/webp", "image/gif"),
    "video": ("video/mp4", "video/webm", "video/quicktime"),
    "pdf": ("application/pdf",),
}

VIDEO_OPTIONS = ("fps", "max_frames", "do_sample_frames")
"""Media options that only a video has."""
MAX_FPS = 240

AUDIO_REFUSAL ="audio inputs are not supported"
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


def pick_media_options(*sources: Any) -> dict[str, Any]:
    """Collect the media options written in the objects of an item, without validating them.

    @param sources Values of the body, such as the part and its `video_url`; the ones that are not objects are skipped.
    @return Options that are not null; the last source wins.
    """
    return {name: source[name] for source in sources if isinstance(source, dict)
            for name in MEDIA_OPTIONS if source.get(name) is not None}


def read_media_options(source: dict) -> dict[str, Any]:
    """Validate the media options of an object.

    @param source Object with any of the keys of MEDIA_OPTIONS; the other keys are not read, and null counts as absent.
    @return Options given.
    @throws MediaRefusal Invalid value.
    """
    options = pick_media_options(source)
    for name, value in options.items():
        if name == "do_sample_frames":
            if not isinstance(value, bool):
                raise MediaRefusal(f"`{name}` must be a boolean")
        elif isinstance(value, bool) or not isinstance(value, (int, float) if name == "fps" else int):
            raise MediaRefusal(f"`{name}` must be {'a number' if name == 'fps' else 'an integer'}")
        elif name == "fps" and not 0 < value <= MAX_FPS:
            raise MediaRefusal(f"`fps` must be greater than 0, up to {MAX_FPS}")
        elif value < 1 and name != "fps":
            raise MediaRefusal(f"`{name}` must be greater than zero")
    if "fps" in options:
        options["fps"] = float(options["fps"])
    if options.get("min_pixels", 0) > options.get("max_pixels", math.inf):
        raise MediaRefusal("`min_pixels` must not be greater than `max_pixels`")
    return options


class MediaReader:
    """Media of one request, prepared by the engine in the order of the body.

    @llmdoc One per request: it adds up the bytes and carries the token budget and the media options of the request.
    """

    def __init__(self, engine: Engine, count_only: bool = False, options: dict[str, Any] | None = None,
                 ignored: list[str] | None = None) -> None:
        """Start without any item.

        @param engine Engine of the route.
        @param count_only True on the token counting route.
        @param options Options for every item, from `read_media_options`. The ones of an item win over them, and the ones
               only a video has do not reach the other items.
        @param ignored List that receives the names of the options of an item the engine does not know, which is the case
               of an engine that is not `Capabilities.extended`.
        """
        self._engine = engine
        self._budget = MediaBudget(engine.capabilities, count_only=count_only)
        self._options = options or {}
        self._ignored = [] if ignored is None else ignored
        self._bytes = 0
        self._pdf_text = 0

    @property
    def capabilities(self) -> Capabilities:
        """Capabilities of the engine that prepares the items."""
        return self._engine.capabilities

    def _item_options(self, kind: str, options: dict[str, Any] | None) -> dict[str, Any]:
        """Join the options of the request and of an item.

        @param kind Media type of the contract.
        @param options Options of the item, or None.
        @return Value of `Media.options`.
        @throws MediaRefusal A video option in another item, or limits of pixels that contradict each other.
        """
        if 'media_options' not in self.capabilities.recursos_http:
            self._ignored.extend(name for name in MEDIA_OPTIONS if name in (options or {}))
            return {}
        shared = {name: value for name, value in self._options.items() if kind == "video" or name not in VIDEO_OPTIONS}
        if kind != "video":
            for name in VIDEO_OPTIONS:
                if name in (options or {}):
                    raise MediaRefusal(f"`{name}` only applies to video")
        return read_media_options({**shared, **(options or {})})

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

    def prepare(self, kind: str, mime: str, data: bytes, name: str | None = None,
                options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Hand an item to the engine.

        @param kind Media type of the contract.
        @param mime Accepted MIME type.
        @param data Decoded bytes.
        @param name File name, or None.
        @param options Options of the item, or None.
        @return `media` part of the contract.
        @throws MediaRefusal Total above TOTAL_LIMIT_BYTES or invalid options. MediaError or InvalidRequest From the engine.
        """
        self.require(kind)
        self._count(data)
        return self._deliver(kind, mime, data, name, options)

    def _deliver(self, kind: str, mime: str, data: bytes, name: str | None, options: dict[str, Any] | None = None,
                 page_texts: tuple[str, ...] = (), scanned_pages: tuple[int, ...] = ()) -> dict[str, Any]:
        """Hand an item already counted to the engine. The last two are the fields of `Media`; the rest is as in `prepare`."""
        item = Media(kind, mime, data, name, self._item_options(kind, options), page_texts, scanned_pages)
        return {"type": "media", "media": self._engine.prepare_media(item, self._budget)}

    def data_uri(self, uri: Any, kind: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Read and prepare an item given as a `data:` URI.

        @param uri Value of the body.
        @param kind Media type of the contract.
        @param options Options of the item, or None.
        @return `media` part of the contract.
        @throws MediaRefusal, MediaError or InvalidRequest, as in `read_data_uri` and `prepare`.
        """
        self.require(kind)
        return self.prepare(kind, *read_data_uri(uri, kind), options=options)

    def to_base64(self, text: Any, mime: Any, kind: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Read and prepare an item given as base64 and a separate MIME type.

        @param text Base64 data.
        @param mime MIME type of the body.
        @param kind Media type of the contract.
        @param options Options of the item, or None.
        @return `media` part of the contract.
        @throws MediaRefusal, MediaError or InvalidRequest, as in `decode_base64` and `prepare`.
        """
        self.require(kind)
        mime = check_mime(mime, kind)
        return self.prepare(kind, mime, decode_base64(text), options=options)

    def pdf(self, mime: str, data: bytes, name: str | None, label: str,
            options: dict[str, Any] | None = None) -> Piece:
        """Read a PDF: its text when there is a usable text layer, a media item when it has scanned pages.

        @param mime Accepted MIME type.
        @param data Decoded bytes.
        @param name File name, or None.
        @param label Word that labels the text of a named file (`PDF`, `Document`).
        @param options Options of a scanned item, or None.
        @return Text, or `media` part. A file that mixes both kinds of page is a media item in an engine that reads `pdf`; in the
                others it is text, with a note in the place of each scanned page.
        @throws MediaRefusal Invalid, encrypted or damaged file, or total above TOTAL_LIMIT_BYTES or, in extracted text,
                PDF_OUTPUT_LIMIT_BYTES. InvalidRequest Scanned file in an engine that does not read `pdf`.
        """
        self._count(data)
        try:
            content = read_pdf(data)
        except AttachmentError as error:
            raise MediaRefusal(error.message) from error
        if content.is_scanned:
            self.require("pdf")
            if not content.scanned_pages or len(content.scanned_pages) == len(content.pages):
                return self._deliver("pdf", mime, data, name, options)
        text = content.text()
        if not text:
            raise MediaRefusal("PDF contains no readable text or visible page content")
        self._pdf_text += len(text.encode("utf-8", errors="replace"))
        if self._pdf_text > PDF_OUTPUT_LIMIT_BYTES:
            raise MediaRefusal(f"the text of the PDF files exceeds the {PDF_OUTPUT_LIMIT_BYTES // MIB} MiB limit of a "
                               "request")
        header = f"[{label}: {name}]\n" if name else ""
        if content.scanned_pages and "pdf" in self.capabilities.media:
            return self._deliver("pdf", mime, data, name, options, content.page_texts(header), content.scanned_pages)
        return header + text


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
