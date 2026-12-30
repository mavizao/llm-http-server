"""Text extraction from files: plain text, source code and PDF.

Responsibilities:
- Decode and validate the uploads of `POST /api/attachments/extract` (`name`, `content_base64`, `mime_type`), with a size
  limit on the file and on the decompressed PDF streams. The extracted text is never cut: the context of the model
  decides what fits.
- Extract PDF text page by page with `pypdf`; without it, with the `pdftotext` program; without both, with a small
  parser that handles simple files.
- Tell a PDF with a text layer from a scanned one and from one that mixes both kinds of page (`read_pdf`).
- Decode text files (UTF-8 with or without BOM, UTF-16 with BOM, CP1252) and refuse binary content.

@package llm_http_server.core.attachments
@llmdoc CPU only: never touches the engine or the network. Every failure is an `AttachmentError` with an HTTP status and an
        English message.
"""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import zlib
from dataclasses import dataclass
from typing import Any, BinaryIO

from .pdf_scan import MAX_CONTENT_BYTES, find_scanned_pages

ATTACHMENT_LIMIT_BYTES = 25 * 1024 * 1024
STREAM_DECOMPRESSION_LIMIT_BYTES = 16 * 1024 * 1024
PDF_OUTPUT_LIMIT_BYTES = ATTACHMENT_LIMIT_BYTES
PDFTOTEXT_STDERR_LIMIT_BYTES = 4 * 1024
PDFTOTEXT_TIMEOUT_S = 30.0
MIN_ALNUM_TEXT_PAGE = 40
"""Below this, even a drawing or chart can be more useful than the extracted text."""
MAXIMO_ALFANUMERICO_CARIMBO = 200
COBERTURA_MINIMA_DIGITALIZACAO = 0.80
UNREAD_PAGE_NOTE = "[Note: this page has no text layer and was not read.]"
UNREAD_IMAGE_NOTE = "[Note: only the text above was read; any image or drawing on this page was not.]"
"""Notes that take the place of a scanned page when only the text of the file is used."""

EXACT_CODE_NAMES = {
    "dockerfile": "dockerfile", "makefile": "makefile", ".env": "dotenv", ".gitignore": "ini", ".editorconfig": "ini",
}

CODE_EXTENSIONS = {
    ".py": "python", ".pyw": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx", ".php": "php", ".phtml": "php",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cu": "cpp", ".hip": "cpp", ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".cs": "csharp",
    ".rb": "ruby", ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".ps1": "powershell", ".bat": "bat", ".cmd": "bat",
    ".sql": "sql", ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".xml": "xml",
    ".json": "json", ".jsonl": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".conf": "ini", ".cfg": "ini", ".env": "dotenv",
    ".md": "markdown", ".markdown": "markdown", ".csv": "csv", ".tsv": "tsv", ".diff": "diff", ".patch": "diff",
}

BLOCKED_BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".avif",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mkv", ".avi", ".mov",
    ".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".zst",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".obj", ".o", ".lib", ".a", ".hsaco",
    ".safetensors", ".pt", ".pth", ".gguf", ".onnx", ".sqlite", ".db",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods",
}

BINARY_MESSAGE = "unsupported binary file; send text, source code or PDF files"
PROTECTED_PDF_MESSAGE = "password-protected PDF; remove the protection before sending"


class AttachmentError(Exception):
    """A file was refused or could not be read."""

    def __init__(self, status: int, message: str) -> None:
        """Store the HTTP status and the message.

        @param status 400 (malformed), 413 (too large), 415 (unsupported type) or 422 (unreadable content).
        @param message English message.
        """
        super().__init__(message)
        self.status = status
        self.message = message


def sanitize_file_name(name: Any) -> str:
    """Reduce a file name to its base name, without control characters.

    @param name Name sent by the client.
    @return Safe, non empty name of at most 240 characters.
    @throws AttachmentError 400 when missing or invalid.
    @llmdoc The name is only a label; it is never used to open a file.
    """
    if not isinstance(name, str) or not name.strip():
        raise AttachmentError(400, "missing file name")
    clean = name.replace("\\", "/").split("/")[-1]
    clean = "".join(c for c in clean if ord(c) >= 32 and c != "\x7f").strip()
    if not clean or clean in (".", ".."):
        raise AttachmentError(400, "invalid file name")
    return clean[:240]


def _decode_base64(content: Any) -> bytes:
    """Decode the content of an upload.

    @param content Base64 text, with or without a `data:...;base64,` prefix.
    @return File bytes.
    @throws AttachmentError 400 (missing or invalid), 413 (too large) or 422 (empty).
    @llmdoc The size is estimated before decoding, to avoid the allocation.
    """
    if not isinstance(content, str) or not content.strip():
        raise AttachmentError(400, "missing file content")
    text = content.strip()
    if text.startswith("data:") and "," in text[:256]:
        text = text.split(",", 1)[1].strip()
    too_large_error = f"file exceeds the {ATTACHMENT_LIMIT_BYTES // (1024 * 1024)} MiB limit"
    if len(text) > ((ATTACHMENT_LIMIT_BYTES + 2) // 3) * 4 + 1024:
        raise AttachmentError(413, too_large_error)
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as error:
        raise AttachmentError(400, f"invalid base64: {error}") from error
    if not data:
        raise AttachmentError(422, "empty file")
    if len(data) > ATTACHMENT_LIMIT_BYTES:
        raise AttachmentError(413, too_large_error)
    return data


_RE_PDF_TEXT_START = re.compile(rb"\bBT\b")
_RE_PDF_STRING_OR_END = re.compile(rb"\(|\bET\b")


def _large_pdf_error() -> AttachmentError:
    """Build the error of a PDF whose text goes above the memory limit."""
    return AttachmentError(422, f"extracted PDF text exceeds the {PDF_OUTPUT_LIMIT_BYTES // (1024 * 1024)} MiB safety limit")


def _cobre_folha(matriz: tuple[float, ...], caixa: Any) -> bool:
    """Check the visible area of an axis-aligned image, including quarter turns."""
    a, b, c, d, x, y = matriz
    if not ((abs(b) < 0.001 and abs(c) < 0.001) or (abs(a) < 0.001 and abs(d) < 0.001)):
        return False
    esquerda, baixo, direita, alto = map(float, caixa)
    largura = min(direita, x + max(a, 0) + max(c, 0)) - max(esquerda, x + min(a, 0) + min(c, 0))
    altura = min(alto, y + max(b, 0) + max(d, 0)) - max(baixo, y + min(b, 0) + min(d, 0))
    return (direita > esquerda and alto > baixo and largura > 0 and altura > 0
            and largura * altura >= COBERTURA_MINIMA_DIGITALIZACAO * (direita - esquerda) * (alto - baixo))


def _tem_imagem_de_folha(pagina: Any) -> bool | None:
    """Check image placements without rendering. None means the content exceeds the inspection limit."""
    from pypdf import Transformation

    fluxo = pagina.get_contents()
    if fluxo is None:
        return False
    if len(fluxo.get_data()) > MAX_CONTENT_BYTES:
        return None
    recursos = pagina.get("/Resources")
    objetos = recursos.get_object().get("/XObject") if recursos is not None else None
    objetos = objetos.get_object() if objetos is not None else {}
    matriz = Transformation()
    recortado = False
    pilha = []
    for operandos, operador in fluxo.operations:
        if operador == b"q":
            pilha.append((matriz, recortado))
        elif operador == b"Q" and pilha:
            matriz, recortado = pilha.pop()
        elif operador == b"cm" and len(operandos) == 6:
            matriz = Transformation(tuple(map(float, operandos))).transform(matriz)
        elif operador in (b"W", b"W*"):
            recortado = True
        elif not recortado and operador in (b"Do", b"INLINE IMAGE") and _cobre_folha(matriz.ctm, pagina.cropbox):
            if operador == b"INLINE IMAGE":
                return True
            if operandos and operandos[0] in objetos and objetos[operandos[0]].get_object().get("/Subtype") == "/Image":
                return True
    return False


def _pypdf_pages(data: bytes) -> tuple[list[str], tuple[int, ...], tuple[int, ...]]:
    """Return page text, pages with full-page images and sparse pages too large to inspect."""
    import pypdf  # optional dependency
    from pypdf.errors import DependencyError, FileNotDecryptedError

    erro_dependencia = 'AES-encrypted PDF support requires the "llm-http-server[pdf]" extra'
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise AttachmentError(422, PROTECTED_PDF_MESSAGE)
        total = len(reader.pages)
    except AttachmentError:
        raise
    except DependencyError as error:
        raise AttachmentError(422, erro_dependencia) from error
    except FileNotDecryptedError as error:
        raise AttachmentError(422, PROTECTED_PDF_MESSAGE) from error
    except Exception as error:
        raise AttachmentError(422, f"could not read the PDF: {error}") from error
    pages: list[str] = []
    carimbadas: list[int] = []
    incertas: list[int] = []
    accumulated = 0
    for index in range(total):
        try:
            pagina = reader.pages[index]
            text = (pagina.extract_text() or "").strip()
            letras = sum(map(str.isalnum, text))
            if MIN_ALNUM_TEXT_PAGE <= letras <= MAXIMO_ALFANUMERICO_CARIMBO:
                imagem = _tem_imagem_de_folha(pagina)
                if imagem is None:
                    incertas.append(index + 1)
                elif imagem:
                    carimbadas.append(index + 1)
        except DependencyError as error:
            raise AttachmentError(422, erro_dependencia) from error
        except Exception as error:
            raise AttachmentError(422, f"failed to read PDF page {index + 1}: {error}") from error
        pages.append(text)
        accumulated += len(text.encode("utf-8", errors="replace"))
        if accumulated > PDF_OUTPUT_LIMIT_BYTES:
            raise _large_pdf_error()
    return pages, tuple(carimbadas), tuple(incertas)


def _drain(stream: BinaryIO, limit: int, target: bytearray, on_overflow=None) -> None:
    """Read a pipe to the end, keeping at most `limit` bytes.

    @param stream Pipe of the child process.
    @param limit Bytes kept.
    @param target Buffer that receives them.
    @param on_overflow Called once when there are more bytes than `limit`; None just discards the rest.
    @llmdoc Runs in its own thread: waiting on two pipes at once with `selectors` does not work on Windows.
    """
    try:
        while block := stream.read(65536):
            missing = limit - len(target)
            target.extend(block[:missing])
            if len(block) > missing and on_overflow is not None:
                on_overflow()
                return
    except (OSError, ValueError):
        pass  # the pipe was closed because the process was killed


def _pdftotext_pages(data: bytes) -> list[str] | None:
    """Extract the text of each page with the `pdftotext` program.

    @param data PDF bytes.
    @return Text of each page, or None when the program is not installed.
    @throws AttachmentError 422 when the program fails, takes too long or writes too much.
    """
    executable = shutil.which("pdftotext")
    if not executable:
        return None
    descriptor, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
        process = subprocess.Popen([executable, "-enc", "UTF-8", path, "-"], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        output, diagnostic = bytearray(), bytearray()
        overflowed = threading.Event()

        def interrupt() -> None:
            """Kill the program that wrote more than the limit."""
            overflowed.set()
            process.kill()

        readers = [threading.Thread(target=_drain, args=(process.stdout, PDF_OUTPUT_LIMIT_BYTES, output, interrupt),
                                    daemon=True),
                   threading.Thread(target=_drain, args=(process.stderr, PDFTOTEXT_STDERR_LIMIT_BYTES, diagnostic),
                                    daemon=True)]
        for reader in readers:
            reader.start()
        try:
            process.wait(timeout=PDFTOTEXT_TIMEOUT_S)
        except subprocess.TimeoutExpired as error:
            process.kill()
            process.wait()
            raise AttachmentError(422, "timed out extracting the PDF with pdftotext") from error
        finally:
            for reader in readers:
                reader.join(timeout=5)
            process.stdout.close()
            process.stderr.close()
        if overflowed.is_set():
            raise _large_pdf_error()
        if process.returncode != 0:
            detail = diagnostic.decode("utf-8", errors="replace").strip()
            raise AttachmentError(422, f"failed to extract the PDF with pdftotext: {detail or process.returncode}")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    pages = [page.strip() for page in output.decode("utf-8", errors="replace").split("\x0c")]
    if len(pages) > 1 and not pages[-1]:
        pages.pop()
    return pages


def _unescape_pdf_string(raw: bytes) -> str:
    """Decode a PDF literal string `(...)`.

    @param raw Bytes between the parentheses.
    @return Text; UTF-16BE when it starts with that BOM, Latin-1 otherwise.
    """
    output = bytearray()
    i, n = 0, len(raw)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < n:
        b = raw[i]
        if b != 92 or i + 1 >= n:
            output.append(b)
            i += 1
            continue
        next_one = raw[i + 1]
        i += 2
        if next_one in escapes:
            output.append(escapes[next_one])
        elif 48 <= next_one <= 55:
            octal = bytes([next_one])
            while len(octal) < 3 and i < n and 48 <= raw[i] <= 55:
                octal += raw[i:i + 1]
                i += 1
            output.append(int(octal, 8) & 0xFF)
        elif next_one == 13:
            if i < n and raw[i] == 10:
                i += 1
        elif next_one != 10:
            output.append(next_one)
    if output.startswith(b"\xfe\xff"):
        return bytes(output[2:]).decode("utf-16-be", errors="replace")
    return output.decode("latin-1")


def _pdf_stream_texts(stream: bytes) -> list[str]:
    """Extract the literal strings of the text blocks of a page content stream.

    @param stream Decompressed stream.
    @return One text per `BT ... ET` block.
    @llmdoc The end of a block is only searched outside its strings, whose text may have the letters `ET`.
    """
    excerpts: list[str] = []
    i, n = 0, len(stream)
    while (opening := _RE_PDF_TEXT_START.search(stream, i)) is not None:
        i = opening.end()
        parts: list[str] = []
        while (brand := _RE_PDF_STRING_OR_END.search(stream, i)) is not None:
            i = brand.end()
            if brand.group() != b"(":
                break
            depth, start = 1, i
            while i < n and depth > 0:
                if stream[i] == 92:
                    i += 2
                    continue
                depth += {40: 1, 41: -1}.get(stream[i], 0)
                i += 1
            if depth == 0:
                parts.append(_unescape_pdf_string(stream[start:i - 1]))
        joined = "".join(parts).strip()
        if joined:
            excerpts.append(joined)
        if brand is None:
            break
    return excerpts


def _pure_python_pages(data: bytes) -> list[str]:
    """Extract the text of a simple PDF without any library.

    @param data PDF bytes.
    @return One text per page, as far as the streams can be matched to pages.
    @throws AttachmentError 422 when the text is too large. The caller checks the trailer for encryption first.
    """
    total = max(1, len(re.findall(rb"/Type\s*/Page\b", data)))
    texts: list[str] = []
    accumulated = 0
    for found_item in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.DOTALL):
        dictionary = re.split(rb"(?:[\r\n]|endstream)\s*endobj\b|\b\d+\s+\d+\s+obj\b",
                              data[max(0, found_item.start() - 2048):found_item.start()])[-1]
        if re.search(rb"/Subtype\s*/Image\b", dictionary):
            continue
        decompressor = zlib.decompressobj()
        try:
            content = decompressor.decompress(found_item.group(1), STREAM_DECOMPRESSION_LIMIT_BYTES)
            cut = bool(decompressor.unconsumed_tail)
        except zlib.error:
            content = found_item.group(1)[:STREAM_DECOMPRESSION_LIMIT_BYTES]
            cut = len(found_item.group(1)) > STREAM_DECOMPRESSION_LIMIT_BYTES
        if cut:  # the text may be in the part that was not read
            raise _large_pdf_error()
        if b"BT" not in content or (b"Tj" not in content and b"TJ" not in content):
            continue
        text = "\n".join(_pdf_stream_texts(content)).strip()
        if text:
            texts.append(text)
            accumulated += len(text.encode("utf-8"))
            if accumulated > PDF_OUTPUT_LIMIT_BYTES:
                raise _large_pdf_error()
    if len(texts) <= total:
        return texts + [""] * (total - len(texts))
    return texts[:total - 1] + ["\n".join(texts[total - 1:])]


def _trailer_criptografado(dados: bytes) -> bool:
    """Look for encryption metadata in the trailer or xref stream dictionary, never in page streams."""
    fim = dados.rfind(b"%%EOF")
    marcador = dados.rfind(b"startxref", 0, fim) if fim >= 0 else -1
    if marcador < 0:
        return False
    referencia = re.compile(rb"\s+([0-9]{1,10})\s*").fullmatch(dados, marcador + len(b"startxref"), fim)
    if referencia is None:
        return False
    inicio = int(referencia[1])
    if inicio >= marcador:
        return False
    if re.compile(rb"xref\s").match(dados, inicio, marcador):
        trailer = re.compile(rb"(?<![^\r\n])[ \t]*trailer\s*<<").search(dados, inicio, marcador)
        if trailer is None:
            return False
        inicio = trailer.end()
    else:
        cabecalho = re.compile(rb"[0-9]+\s+[0-9]+\s+obj\s*<<").match(dados, inicio, marcador)
        if cabecalho is None:
            return False
        fluxo = re.compile(rb"(?<=[\s>])stream\r?\n").search(dados, cabecalho.end(), marcador)
        if fluxo is None:
            return False
        inicio, marcador = cabecalho.end(), fluxo.start()
    chave = rb"/(?:E|#45)(?:n|#6[eE])(?:c|#63)(?:r|#72)(?:y|#79)(?:p|#70)(?:t|#74)(?=[\s%<])"
    return re.compile(chave).search(dados, inicio, marcador) is not None


def _extract_pdf_pages(data: bytes) -> tuple[list[str], str, tuple[int, ...], tuple[int, ...]]:
    """Return page texts, extractor name, confirmed scans and pages too large to inspect."""
    if not data.lstrip().startswith(b"%PDF-"):
        raise AttachmentError(422, "file with the .pdf extension has no valid PDF signature")
    try:
        paginas, carimbadas, incertas = _pypdf_pages(data)
        return paginas, "pypdf", carimbadas, incertas
    except ImportError:
        pass
    if _trailer_criptografado(data):
        raise AttachmentError(422, 'encrypted PDF support requires the "llm-http-server[pdf]" extra')
    pages = _pdftotext_pages(data)
    if pages is not None:
        return pages, "pdftotext", (), ()
    return _pure_python_pages(data), "internal", (), ()


@dataclass(frozen=True)
class PdfContent:
    """Text of a PDF and which of its pages are scanned.

    @llmdoc `pages` has the text of each page, empty for a page without any. `scanned_pages` lists the page numbers,
            starting at 1, that may need an image. `is_scanned` says no nonblank page can be read as text alone.
            Without pypdf, an entirely textless file is assumed to need visual reading.
    """

    pages: list[str]
    scanned_pages: tuple[int, ...]
    is_scanned: bool
    extractor: str
    incertas: tuple[int, ...] = ()

    def text(self) -> str:
        """Join the pages, with a `--- Page N ---` heading when there is more than one.

        @return Single text, without the blank pages and with a note in each scanned page of `scanned_pages`.
        """
        blocks = []
        conjunto = set(self.scanned_pages)
        for number, text in enumerate(self.pages, start=1):
            if number in conjunto:
                text = f"{text}\n{UNREAD_IMAGE_NOTE}" if text else UNREAD_PAGE_NOTE
            if text:
                blocks.append(f"--- Page {number} ---\n{text}" if len(self.pages) > 1 else text)
        return "\n\n".join(blocks)

    def page_texts(self, header: str) -> tuple[str, ...]:
        """Write what goes to the model for each page when the engine reads the scanned ones.

        @param header Text before the first page, such as `[PDF: name]` and a line break.
        @return Value of `Media.page_texts`: the heading and text of a page with extracted text, only the heading of a
                confirmed scan, and an empty text for a blank one. Pages in `incertas` keep their text alongside the image.
        """
        blocks = []
        before = f"\n{header}"
        conjunto = set(self.scanned_pages)
        confirmadas = conjunto.difference(self.incertas)
        for number, text in enumerate(self.pages, start=1):
            if not text and number not in conjunto:
                blocks.append("")
                continue
            blocks.append(f"{before}--- Page {number} ---\n{'' if number in confirmadas else text}")
            before = "\n\n"
        if self.pages[-1] and len(self.pages) not in confirmadas:
            blocks[-1] += "\n"
        return tuple(blocks)


def read_pdf(data: bytes) -> PdfContent:
    """Extract the text of a PDF and find its scanned pages.

    @param data PDF bytes.
    @return Content of the file. Blank pages do not count as scans or as usable text.
    @throws AttachmentError 422 when the content is not a readable PDF.
    @llmdoc Without pypdf, pdftotext cannot tell blank pages from scans. The fallback marks empty pages beside extracted
            text and sparse pages beside substantial text as possibly scanned, without discarding the extracted text.
    """
    if not data:
        raise AttachmentError(422, "empty file")
    pages, extractor, carimbadas, incertas = _extract_pdf_pages(data)
    candidatas = [numero for numero, texto in enumerate(pages, start=1)
                  if sum(map(str.isalnum, texto)) < MIN_ALNUM_TEXT_PAGE]
    if extractor != "pypdf":
        tem_texto = any(pages)
        suspeitas = ()
        if extractor == "pdftotext" and tem_texto:
            suspeitas = tuple(candidatas if len(candidatas) < len(pages) else
                              (numero for numero, texto in enumerate(pages, start=1) if not texto))
        return PdfContent(pages, suspeitas, not tem_texto, extractor, suspeitas)
    digitalizadas = carimbadas + (find_scanned_pages(data, pages, candidatas) if candidatas else ())
    conjunto = set(digitalizadas)
    somente_imagens = bool(digitalizadas) and not any(texto and numero not in conjunto
                                                    for numero, texto in enumerate(pages, start=1))
    return PdfContent(pages, tuple(sorted(digitalizadas + incertas)), somente_imagens, extractor, incertas)


def _decode_text(data: bytes) -> str:
    """Decode a text file.

    @param data File bytes.
    @return Text with `\\n` line breaks.
    @throws AttachmentError 415 for binary content.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = data.decode("utf-16")
        except UnicodeDecodeError as error:
            raise AttachmentError(415, f"unreadable UTF-16 file: {error}") from error
    elif b"\x00" in data:
        raise AttachmentError(415, BINARY_MESSAGE)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    sample = text[:8192]
    controls = sum(1 for c in sample if ord(c) < 32 and c not in "\t\n\r\f")
    if sample and controls / len(sample) > 0.05:
        raise AttachmentError(415, BINARY_MESSAGE)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extract_attachment(body: Any) -> dict[str, Any]:
    """Process the body of `POST /api/attachments/extract`.

    @param body JSON object with `name` and `content_base64`.
    @return Text and metadata (`name`, `category`, `extension`, `language`, `size_bytes`, `pages`, `scanned_pages`, `characters`, `original_characters`, `truncated`, `estimated_tokens`, `extractor`, `text`).
    @throws AttachmentError With the HTTP status of the answer.
    @llmdoc `truncated` is always false and stays in the answer for the clients that read it. `scanned_pages` counts the pages
            that require an image, each with a note in `text`: a client whose model reads them sends the file itself.
    """
    if not isinstance(body, dict):
        raise AttachmentError(400, "the JSON body must be an object with name and content_base64")
    name = sanitize_file_name(body.get("name"))
    data = _decode_base64(body.get("content_base64"))
    lower_name = name.lower()
    extension = os.path.splitext(lower_name)[1]
    if not extension and lower_name.startswith(".") and lower_name.count(".") == 1:
        extension = lower_name
    is_pdf = extension == ".pdf" or data.lstrip().startswith(b"%PDF-")
    if not is_pdf and extension in BLOCKED_BINARY_EXTENSIONS:
        raise AttachmentError(415, f"unsupported extension {extension}; send text, source code or PDF files")
    pages, scanned_pages = None, 0
    if is_pdf:
        content = read_pdf(data)
        if not any(content.pages):
            if content.is_scanned:
                raise AttachmentError(422, "PDF without extractable text (it may be a scanned image document)")
            raise AttachmentError(422, "PDF contains no readable text or visible page content")
        pages, scanned_pages, extractor, text = (len(content.pages), len(content.scanned_pages), content.extractor,
                                                 content.text())
        if len(text.encode("utf-8", errors="replace")) > PDF_OUTPUT_LIMIT_BYTES:
            raise _large_pdf_error()
        category, language = "pdf", "text"
    else:
        text, extractor = _decode_text(data), "text"
        if not text.strip():
            raise AttachmentError(422, "empty text file")
        language = EXACT_CODE_NAMES.get(lower_name) or CODE_EXTENSIONS.get(extension, "")
        category = "code" if language else "text"
    return {"name": name, "category": category, "extension": extension, "language": language,
            "size_bytes": len(data), "pages": pages, "scanned_pages": scanned_pages, "characters": len(text),
            "original_characters": len(text), "truncated": False, "estimated_tokens": max(1, (len(text) + 3) // 4),
            "extractor": extractor, "text": text}
