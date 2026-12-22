"""Web pages and static files of `ui/`.

Responsibilities:
- Serve the dashboard at `/`, the chat at `/chat`, the token page at `/login` and any file of `ui/` at `/static/...`.
- Fill the brand placeholders of the HTML pages.
- Send a browser without a session to the token page when the server has a token.
- Choose the MIME type from its own table (the Windows registry often has `.js` wrong).
- Refuse paths that leave `ui/`.

@package llm_http_server.core.static
"""

from __future__ import annotations

import hashlib
import html
import mimetypes
import os
from urllib.parse import unquote

from ..contract import Marca

TIPOS_MIME = {
    ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".gif": "image/gif", ".ico": "image/x-icon", ".webp": "image/webp", ".woff": "font/woff",
    ".woff2": "font/woff2", ".ttf": "font/ttf", ".txt": "text/plain; charset=utf-8",
    ".map": "application/json; charset=utf-8", ".wasm": "application/wasm",
}

PASTA_UI_PADRAO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
DESTINOS_LOGIN = ("/", "/chat")
"""Pages the token page may send the browser to."""


def tipo_mime(caminho: str) -> str:
    """Return the MIME type of a file.

    @param caminho File path.
    @return MIME type, with the charset for text; `application/octet-stream` when unknown.
    """
    extensao = os.path.splitext(caminho)[1].lower()
    if extensao in TIPOS_MIME:
        return TIPOS_MIME[extensao]
    adivinhado, _ = mimetypes.guess_type(caminho)
    return adivinhado or "application/octet-stream"


def resolver_seguro(pasta: str, relativo: str) -> str | None:
    """Turn a relative URL path into a file inside a folder.

    @param pasta Root folder.
    @param relativo Path after the URL prefix, still percent-encoded.
    @return Real absolute path, or None when it leaves the folder or is not a file.
    @llmdoc Refuses backslash, colon, null byte and `..`, then checks the real path, with symbolic links resolved.
    """
    texto = unquote(relativo)
    if "\x00" in texto or "\\" in texto or ":" in texto:
        return None
    partes = [p for p in texto.split("/") if p not in ("", ".")]
    if any(p == ".." for p in partes):
        return None
    raiz = os.path.realpath(pasta)
    alvo = os.path.realpath(os.path.join(raiz, *partes)) if partes else raiz
    if os.path.commonpath([raiz, alvo]) != raiz or not os.path.isfile(alvo):
        return None
    return alvo


def versao_dos_arquivos(pasta: str) -> str:
    """Compute the version that goes in the asset URLs.

    @param pasta Folder of the pages.
    @return Short hash of every file, so a browser never mixes assets of two versions.
    """
    resumo = hashlib.sha256()
    for raiz, pastas, nomes in os.walk(pasta):
        pastas.sort()
        for nome in sorted(nomes):
            caminho = os.path.join(raiz, nome)
            resumo.update(os.path.relpath(caminho, pasta).encode("utf-8"))
            with open(caminho, "rb") as arquivo:
                resumo.update(arquivo.read())
    return resumo.hexdigest()[:12]


class PaginasWeb:
    """Pages and static files of one server, with its brand."""

    def __init__(self, marca: Marca, com_token: bool, pasta: str = PASTA_UI_PADRAO) -> None:
        """Prepare the placeholder values.

        @param marca Brand of the server.
        @param com_token True when the server has a token, which turns the token page on.
        @param pasta Folder of the pages.
        """
        self._pasta = pasta
        self._com_token = com_token
        valores = {"BRAND_NAME": marca.nome, "BRAND_LETTER": marca.letra,
                   "STORAGE_PREFIX": marca.prefixo_armazenamento, "EXTENSION_KEY": marca.chave_extensao,
                   "AUTH_MODE": "token" if com_token else "none", "ASSET_VERSION": versao_dos_arquivos(pasta)}
        self._valores = {("{{%s}}" % nome).encode(): html.escape(valor, quote=True).encode("utf-8")
                         for nome, valor in valores.items()}

    def arquivo(self, relativo: str) -> dict:
        """Build the response of a file.

        @param relativo Path relative to the folder, as it came in the URL.
        @return 200 with the content, or 404.
        @llmdoc `no-cache` makes the browser revalidate after an update. Pages may not be framed by another site.
        """
        alvo = resolver_seguro(self._pasta, relativo)
        if alvo is None:
            return {"status": 404, "cabecalhos": {}, "json": {"error": "file not found"}}
        with open(alvo, "rb") as arquivo:
            conteudo = arquivo.read()
        cabecalhos = {"Content-Type": tipo_mime(alvo), "Cache-Control": "no-cache",
                      "X-Content-Type-Options": "nosniff"}
        if alvo.endswith(".html"):
            for marcador, valor in self._valores.items():
                conteudo = conteudo.replace(marcador, valor)
            cabecalhos["X-Frame-Options"] = "SAMEORIGIN"
        return {"status": 200, "cabecalhos": cabecalhos, "bytes": conteudo}

    def _pagina(self, contexto: dict, relativo: str) -> dict:
        """Serve a page, or send the browser to the token page.

        @param contexto Request context, with `autenticado`.
        @param relativo File of the page.
        @return The page, or a redirect to `/login`.
        """
        if self._com_token and not contexto.get("autenticado"):
            return {"status": 302, "cabecalhos": {"Location": f"/login?next={contexto['caminho']}",
                                                  "Cache-Control": "no-store"}, "bytes": b""}
        return self.arquivo(relativo)

    def _login(self, contexto: dict) -> dict:
        """Serve the token page, or skip it when it is not needed.

        @param contexto Request context, with `autenticado` and the `next` query field.
        @return The page, or a redirect to the page asked in `next`.
        """
        if self._com_token and not contexto.get("autenticado"):
            return self.arquivo("login/index.html")
        destino = contexto["consulta"].get("next", "/")
        return {"status": 302, "cabecalhos": {"Location": destino if destino in DESTINOS_LOGIN else "/",
                                              "Cache-Control": "no-store"}, "bytes": b""}

    def registrar_rotas(self, rotas) -> None:
        """Register the page and static file routes.

        @param rotas Route table.
        """
        rotas.registrar("GET", "/", lambda contexto: self._pagina(contexto, "dashboard/index.html"))
        rotas.registrar("GET", "/chat", lambda contexto: self._pagina(contexto, "chat/index.html"))
        rotas.registrar("GET", "/login", self._login)
        rotas.registrar("GET", "/static/*", lambda contexto: self.arquivo(contexto["caminho"][len("/static/"):]))
