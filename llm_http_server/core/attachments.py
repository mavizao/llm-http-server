"""Text extraction from files: plain text, source code and PDF.

Responsibilities:
- Decode and validate the uploads of `POST /api/anexos/extrair` (`nome`, `conteudo_base64`, `tipo_mime`), with a size
  limit on the file and on the decompressed PDF streams. The extracted text is never cut: the context of the model
  decides what fits.
- Extract PDF text page by page with `pypdf`; without it, with the `pdftotext` program; without both, with a small
  parser that handles simple files.
- Tell a PDF with a text layer from a scanned one, for the API translators.
- Decode text files (UTF-8 with or without BOM, UTF-16 with BOM, CP1252) and refuse binary content.

@package llm_http_server.core.attachments
@llmdoc CPU only: never touches the engine or the network. Every failure is an `ErroAnexo` with an HTTP status and an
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
from typing import Any, BinaryIO

LIMITE_ANEXO_BYTES = 25 * 1024 * 1024
LIMITE_DESCOMPRESSAO_STREAM_BYTES = 16 * 1024 * 1024
LIMITE_SAIDA_PDF_BYTES = LIMITE_ANEXO_BYTES
LIMITE_STDERR_PDFTOTEXT_BYTES = 4 * 1024
PRAZO_PDFTOTEXT_S = 30.0
MIN_ALFANUM_PAGINA_TEXTUAL = 40
"""A page with fewer letters and digits than this has no useful text: only a page number or a header."""

NOMES_CODIGO_EXATOS = {
    "dockerfile": "dockerfile", "makefile": "makefile", ".env": "dotenv", ".gitignore": "ini", ".editorconfig": "ini",
}

EXTENSOES_CODIGO = {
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

EXTENSOES_BINARIAS_BLOQUEADAS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".avif",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".webm", ".mkv", ".avi", ".mov",
    ".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".zst",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".obj", ".o", ".lib", ".a", ".hsaco",
    ".safetensors", ".pt", ".pth", ".gguf", ".onnx", ".sqlite", ".db",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".ods",
}

MENSAGEM_BINARIO = "unsupported binary file; send text, source code or PDF files"
MENSAGEM_PDF_PROTEGIDO = "password-protected PDF; remove the protection before sending"


class ErroAnexo(Exception):
    """A file was refused or could not be read."""

    def __init__(self, status: int, mensagem: str) -> None:
        """Store the HTTP status and the message.

        @param status 400 (malformed), 413 (too large), 415 (unsupported type) or 422 (unreadable content).
        @param mensagem English message.
        """
        super().__init__(mensagem)
        self.status = status
        self.mensagem = mensagem


def sanitizar_nome_arquivo(nome: Any) -> str:
    """Reduce a file name to its base name, without control characters.

    @param nome Name sent by the client.
    @return Safe, non empty name of at most 240 characters.
    @throws ErroAnexo 400 when missing or invalid.
    @llmdoc The name is only a label; it is never used to open a file.
    """
    if not isinstance(nome, str) or not nome.strip():
        raise ErroAnexo(400, "missing file name")
    limpo = nome.replace("\\", "/").split("/")[-1]
    limpo = "".join(c for c in limpo if ord(c) >= 32 and c != "\x7f").strip()
    if not limpo or limpo in (".", ".."):
        raise ErroAnexo(400, "invalid file name")
    return limpo[:240]


def _decodificar_base64(conteudo: Any) -> bytes:
    """Decode the content of an upload.

    @param conteudo Base64 text, with or without a `data:...;base64,` prefix.
    @return File bytes.
    @throws ErroAnexo 400 (missing or invalid), 413 (too large) or 422 (empty).
    @llmdoc The size is estimated before decoding, to avoid the allocation.
    """
    if not isinstance(conteudo, str) or not conteudo.strip():
        raise ErroAnexo(400, "missing file content")
    texto = conteudo.strip()
    if texto.startswith("data:") and "," in texto[:256]:
        texto = texto.split(",", 1)[1].strip()
    muito_grande = f"file exceeds the {LIMITE_ANEXO_BYTES // (1024 * 1024)} MiB limit"
    if len(texto) > ((LIMITE_ANEXO_BYTES + 2) // 3) * 4 + 1024:
        raise ErroAnexo(413, muito_grande)
    try:
        dados = base64.b64decode(texto, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise ErroAnexo(400, f"invalid base64: {erro}") from erro
    if not dados:
        raise ErroAnexo(422, "empty file")
    if len(dados) > LIMITE_ANEXO_BYTES:
        raise ErroAnexo(413, muito_grande)
    return dados


_RE_INICIO_TEXTO_PDF = re.compile(rb"\bBT\b")
_RE_STRING_OU_FIM_PDF = re.compile(rb"\(|\bET\b")


def _erro_pdf_grande() -> ErroAnexo:
    """Build the error of a PDF whose text goes above the memory limit."""
    return ErroAnexo(422, f"extracted PDF text exceeds the {LIMITE_SAIDA_PDF_BYTES // (1024 * 1024)} MiB safety limit")


def _paginas_pypdf(dados: bytes) -> list[str]:
    """Extract the text of each page with `pypdf`.

    @param dados PDF bytes.
    @return Text of each page, empty for a page without text.
    @throws ImportError `pypdf` is not installed. ErroAnexo 422 for a protected, corrupted or oversized file.
    """
    import pypdf  # optional dependency

    try:
        leitor = pypdf.PdfReader(io.BytesIO(dados))
    except Exception as erro:
        raise ErroAnexo(422, f"could not read the PDF: {erro}") from erro
    if leitor.is_encrypted:
        try:
            aberto = bool(leitor.decrypt(""))
        except Exception as erro:
            raise ErroAnexo(422, MENSAGEM_PDF_PROTEGIDO) from erro
        if not aberto:
            raise ErroAnexo(422, MENSAGEM_PDF_PROTEGIDO)
    try:
        total = len(leitor.pages)
    except Exception as erro:
        raise ErroAnexo(422, f"invalid PDF page structure: {erro}") from erro
    paginas: list[str] = []
    acumulado = 0
    for indice in range(total):
        try:
            texto = (leitor.pages[indice].extract_text() or "").strip()
        except Exception as erro:
            raise ErroAnexo(422, f"failed to extract text from PDF page {indice + 1}: {erro}") from erro
        paginas.append(texto)
        acumulado += len(texto.encode("utf-8", errors="replace"))
        if acumulado > LIMITE_SAIDA_PDF_BYTES:
            raise _erro_pdf_grande()
    return paginas


def _drenar(fluxo: BinaryIO, limite: int, destino: bytearray, ao_estourar=None) -> None:
    """Read a pipe to the end, keeping at most `limite` bytes.

    @param fluxo Pipe of the child process.
    @param limite Bytes kept.
    @param destino Buffer that receives them.
    @param ao_estourar Called once when there are more bytes than `limite`; None just discards the rest.
    @llmdoc Runs in its own thread: waiting on two pipes at once with `selectors` does not work on Windows.
    """
    try:
        while bloco := fluxo.read(65536):
            falta = limite - len(destino)
            destino.extend(bloco[:falta])
            if len(bloco) > falta and ao_estourar is not None:
                ao_estourar()
                return
    except (OSError, ValueError):
        pass  # the pipe was closed because the process was killed


def _paginas_pdftotext(dados: bytes) -> list[str] | None:
    """Extract the text of each page with the `pdftotext` program.

    @param dados PDF bytes.
    @return Text of each page, or None when the program is not installed.
    @throws ErroAnexo 422 when the program fails, takes too long or writes too much.
    """
    executavel = shutil.which("pdftotext")
    if not executavel:
        return None
    descritor, caminho = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(descritor, "wb") as arquivo:
            arquivo.write(dados)
        processo = subprocess.Popen([executavel, "-enc", "UTF-8", caminho, "-"], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        saida, diagnostico = bytearray(), bytearray()
        estourou = threading.Event()

        def interromper() -> None:
            """Kill the program that wrote more than the limit."""
            estourou.set()
            processo.kill()

        leitores = [threading.Thread(target=_drenar, args=(processo.stdout, LIMITE_SAIDA_PDF_BYTES, saida, interromper),
                                     daemon=True),
                    threading.Thread(target=_drenar, args=(processo.stderr, LIMITE_STDERR_PDFTOTEXT_BYTES, diagnostico),
                                     daemon=True)]
        for leitor in leitores:
            leitor.start()
        try:
            processo.wait(timeout=PRAZO_PDFTOTEXT_S)
        except subprocess.TimeoutExpired as erro:
            processo.kill()
            processo.wait()
            raise ErroAnexo(422, "timed out extracting the PDF with pdftotext") from erro
        finally:
            for leitor in leitores:
                leitor.join(timeout=5)
            processo.stdout.close()
            processo.stderr.close()
        if estourou.is_set():
            raise _erro_pdf_grande()
        if processo.returncode != 0:
            detalhe = diagnostico.decode("utf-8", errors="replace").strip()
            raise ErroAnexo(422, f"failed to extract the PDF with pdftotext: {detalhe or processo.returncode}")
    finally:
        try:
            os.unlink(caminho)
        except OSError:
            pass
    paginas = [pagina.strip() for pagina in saida.decode("utf-8", errors="replace").split("\x0c")]
    if len(paginas) > 1 and not paginas[-1]:
        paginas.pop()
    return paginas


def _desescapar_string_pdf(bruto: bytes) -> str:
    """Decode a PDF literal string `(...)`.

    @param bruto Bytes between the parentheses.
    @return Text; UTF-16BE when it starts with that BOM, Latin-1 otherwise.
    """
    saida = bytearray()
    i, n = 0, len(bruto)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < n:
        b = bruto[i]
        if b != 92 or i + 1 >= n:
            saida.append(b)
            i += 1
            continue
        proximo = bruto[i + 1]
        i += 2
        if proximo in escapes:
            saida.append(escapes[proximo])
        elif 48 <= proximo <= 55:
            octal = bytes([proximo])
            while len(octal) < 3 and i < n and 48 <= bruto[i] <= 55:
                octal += bruto[i:i + 1]
                i += 1
            saida.append(int(octal, 8) & 0xFF)
        elif proximo == 13:
            if i < n and bruto[i] == 10:
                i += 1
        elif proximo != 10:
            saida.append(proximo)
    if saida.startswith(b"\xfe\xff"):
        return bytes(saida[2:]).decode("utf-16-be", errors="replace")
    return saida.decode("latin-1")


def _textos_do_stream_pdf(fluxo: bytes) -> list[str]:
    """Extract the literal strings of the text blocks of a page content stream.

    @param fluxo Decompressed stream.
    @return One text per `BT ... ET` block.
    @llmdoc The end of a block is only searched outside its strings, whose text may have the letters `ET`.
    """
    trechos: list[str] = []
    i, n = 0, len(fluxo)
    while (abertura := _RE_INICIO_TEXTO_PDF.search(fluxo, i)) is not None:
        i = abertura.end()
        partes: list[str] = []
        while (marca := _RE_STRING_OU_FIM_PDF.search(fluxo, i)) is not None:
            i = marca.end()
            if marca.group() != b"(":
                break
            profundidade, inicio = 1, i
            while i < n and profundidade > 0:
                if fluxo[i] == 92:
                    i += 2
                    continue
                profundidade += {40: 1, 41: -1}.get(fluxo[i], 0)
                i += 1
            if profundidade == 0:
                partes.append(_desescapar_string_pdf(fluxo[inicio:i - 1]))
        junto = "".join(partes).strip()
        if junto:
            trechos.append(junto)
        if marca is None:
            break
    return trechos


def _paginas_python_puro(dados: bytes) -> list[str]:
    """Extract the text of a simple PDF without any library.

    @param dados PDF bytes.
    @return One text per page, as far as the streams can be matched to pages.
    @throws ErroAnexo 422 for a protected file or one whose text is too large.
    """
    if b"/Encrypt" in dados:
        raise ErroAnexo(422, MENSAGEM_PDF_PROTEGIDO)
    total = max(1, len(re.findall(rb"/Type\s*/Page\b", dados)))
    textos: list[str] = []
    acumulado = 0
    for achado in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", dados, flags=re.DOTALL):
        dicionario = re.split(rb"(?:[\r\n]|endstream)\s*endobj\b|\b\d+\s+\d+\s+obj\b",
                              dados[max(0, achado.start() - 2048):achado.start()])[-1]
        if re.search(rb"/Subtype\s*/Image\b", dicionario):
            continue
        descompressor = zlib.decompressobj()
        try:
            conteudo = descompressor.decompress(achado.group(1), LIMITE_DESCOMPRESSAO_STREAM_BYTES)
            cortado = bool(descompressor.unconsumed_tail)
        except zlib.error:
            conteudo = achado.group(1)[:LIMITE_DESCOMPRESSAO_STREAM_BYTES]
            cortado = len(achado.group(1)) > LIMITE_DESCOMPRESSAO_STREAM_BYTES
        if cortado:  # the text may be in the part that was not read
            raise _erro_pdf_grande()
        if b"BT" not in conteudo or (b"Tj" not in conteudo and b"TJ" not in conteudo):
            continue
        texto = "\n".join(_textos_do_stream_pdf(conteudo)).strip()
        if texto:
            textos.append(texto)
            acumulado += len(texto.encode("utf-8"))
            if acumulado > LIMITE_SAIDA_PDF_BYTES:
                raise _erro_pdf_grande()
    if len(textos) <= total:
        return textos + [""] * (total - len(textos))
    return textos[:total - 1] + ["\n".join(textos[total - 1:])]


def _extrair_paginas_pdf(dados: bytes) -> tuple[list[str], str]:
    """Extract the text of each page with the best extractor available.

    @param dados PDF bytes.
    @return (text of each page, extractor name).
    @throws ErroAnexo 422 when the content is not a readable PDF.
    """
    if not dados.lstrip().startswith(b"%PDF-"):
        raise ErroAnexo(422, "file with the .pdf extension has no valid PDF signature")
    try:
        return _paginas_pypdf(dados), "pypdf"
    except ImportError:
        pass
    paginas = _paginas_pdftotext(dados)
    if paginas is not None:
        return paginas, "pdftotext"
    return _paginas_python_puro(dados), "interno"


def _juntar_paginas(paginas: list[str]) -> str:
    """Join the pages, with a `--- Page N ---` heading when there is more than one.

    @param paginas Text of each page.
    @return Single text, without the empty pages.
    """
    return "\n\n".join(f"--- Page {numero} ---\n{texto}" if len(paginas) > 1 else texto
                       for numero, texto in enumerate(paginas, start=1) if texto)


def extrair_texto_pdf_ou_sinalizar_escaneado(dados: bytes) -> tuple[str | None, int, bool]:
    """Extract the text of a PDF, or say that it is a scanned document.

    @param dados PDF bytes.
    @return (text, pages, False), or (None, pages, True) when at least half of the pages have no useful text.
    @throws ErroAnexo 422 when the content is not a readable PDF.
    """
    if not dados:
        raise ErroAnexo(422, "empty file")
    paginas, _extrator = _extrair_paginas_pdf(dados)
    sem_texto = sum(1 for texto in paginas if sum(map(str.isalnum, texto)) < MIN_ALFANUM_PAGINA_TEXTUAL)
    if sem_texto * 2 >= len(paginas):
        return None, len(paginas), True
    return _juntar_paginas(paginas), len(paginas), False


def _decodificar_texto(dados: bytes) -> str:
    """Decode a text file.

    @param dados File bytes.
    @return Text with `\\n` line breaks.
    @throws ErroAnexo 415 for binary content.
    """
    if dados.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            texto = dados.decode("utf-16")
        except UnicodeDecodeError as erro:
            raise ErroAnexo(415, f"unreadable UTF-16 file: {erro}") from erro
    elif b"\x00" in dados:
        raise ErroAnexo(415, MENSAGEM_BINARIO)
    else:
        try:
            texto = dados.decode("utf-8-sig")
        except UnicodeDecodeError:
            texto = dados.decode("cp1252", errors="replace")
    amostra = texto[:8192]
    controles = sum(1 for c in amostra if ord(c) < 32 and c not in "\t\n\r\f")
    if amostra and controles / len(amostra) > 0.05:
        raise ErroAnexo(415, MENSAGEM_BINARIO)
    return texto.replace("\r\n", "\n").replace("\r", "\n")


def extrair_anexo(corpo: Any) -> dict[str, Any]:
    """Process the body of `POST /api/anexos/extrair`.

    @param corpo JSON object with `nome` and `conteudo_base64`.
    @return Text and metadata, with internal keys (`nome`, `categoria`, `extensao`, `linguagem`, `tamanho_bytes`,
            `paginas`, `caracteres`, `caracteres_originais`, `truncado`, `tokens_estimados`, `extrator`, `texto`).
    @throws ErroAnexo With the HTTP status of the answer.
    @llmdoc `truncado` is always false and stays in the answer for the clients that read it.
    """
    if not isinstance(corpo, dict):
        raise ErroAnexo(400, "the JSON body must be an object with nome and conteudo_base64")
    nome = sanitizar_nome_arquivo(corpo.get("nome"))
    dados = _decodificar_base64(corpo.get("conteudo_base64"))
    nome_min = nome.lower()
    extensao = os.path.splitext(nome_min)[1]
    if not extensao and nome_min.startswith(".") and nome_min.count(".") == 1:
        extensao = nome_min
    eh_pdf = extensao == ".pdf" or dados.lstrip().startswith(b"%PDF-")
    if not eh_pdf and extensao in EXTENSOES_BINARIAS_BLOQUEADAS:
        raise ErroAnexo(415, f"unsupported extension {extensao}; send text, source code or PDF files")
    paginas = None
    if eh_pdf:
        lista, extrator = _extrair_paginas_pdf(dados)
        paginas, texto = len(lista), _juntar_paginas(lista)
        if not texto:
            raise ErroAnexo(422, "PDF without extractable text (it may be a scanned image document)")
        categoria, linguagem = "pdf", "text"
    else:
        texto, extrator = _decodificar_texto(dados), "texto"
        if not texto.strip():
            raise ErroAnexo(422, "empty text file")
        linguagem = NOMES_CODIGO_EXATOS.get(nome_min) or EXTENSOES_CODIGO.get(extensao, "")
        categoria = "codigo" if linguagem else "texto"
    return {"nome": nome, "categoria": categoria, "extensao": extensao, "linguagem": linguagem,
            "tamanho_bytes": len(dados), "paginas": paginas, "caracteres": len(texto),
            "caracteres_originais": len(texto), "truncado": False, "tokens_estimados": max(1, (len(texto) + 3) // 4),
            "extrator": extrator, "texto": texto}
