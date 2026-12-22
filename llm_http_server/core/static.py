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

from ..contract import Brand

MIME_TYPES = {
    ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".gif": "image/gif", ".ico": "image/x-icon", ".webp": "image/webp", ".woff": "font/woff",
    ".woff2": "font/woff2", ".ttf": "font/ttf", ".txt": "text/plain; charset=utf-8",
    ".map": "application/json; charset=utf-8", ".wasm": "application/wasm",
}

DEFAULT_UI_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
LOGIN_TARGETS = ("/", "/chat")
"""Pages the token page may send the browser to."""


def mime_type(path: str) -> str:
    """Return the MIME type of a file.

    @param path File path.
    @return MIME type, with the charset for text; `application/octet-stream` when unknown.
    """
    extension = os.path.splitext(path)[1].lower()
    if extension in MIME_TYPES:
        return MIME_TYPES[extension]
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def safe_resolve(folder: str, relative: str) -> str | None:
    """Turn a relative URL path into a file inside a folder.

    @param folder Root folder.
    @param relative Path after the URL prefix, still percent-encoded.
    @return Real absolute path, or None when it leaves the folder or is not a file.
    @llmdoc Refuses backslash, colon, null byte and `..`, then checks the real path, with symbolic links resolved.
    """
    text = unquote(relative)
    if "\x00" in text or "\\" in text or ":" in text:
        return None
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None
    root = os.path.realpath(folder)
    target = os.path.realpath(os.path.join(root, *parts)) if parts else root
    if os.path.commonpath([root, target]) != root or not os.path.isfile(target):
        return None
    return target


def files_version(folder: str) -> str:
    """Compute the version that goes in the asset URLs.

    @param folder Folder of the pages.
    @return Short hash of every file, so a browser never mixes assets of two versions.
    """
    summary = hashlib.sha256()
    for root, folders, names in os.walk(folder):
        folders.sort()
        for name in sorted(names):
            path = os.path.join(root, name)
            summary.update(os.path.relpath(path, folder).encode("utf-8"))
            with open(path, "rb") as file:
                summary.update(file.read())
    return summary.hexdigest()[:12]


class WebPages:
    """Pages and static files of one server, with its brand."""

    def __init__(self, brand: Brand, with_token: bool, folder: str = DEFAULT_UI_FOLDER) -> None:
        """Prepare the placeholder values.

        @param brand Brand of the server.
        @param with_token True when the server has a token, which turns the token page on.
        @param folder Folder of the pages.
        """
        self._folder = folder
        self._with_token = with_token
        values = {"BRAND_NAME": brand.name, "BRAND_LETTER": brand.letter,
                  "STORAGE_PREFIX": brand.storage_prefix, "EXTENSION_KEY": brand.extension_key,
                  "AUTH_MODE": "token" if with_token else "none", "ASSET_VERSION": files_version(folder)}
        self._values = {("{{%s}}" % name).encode(): html.escape(value, quote=True).encode("utf-8")
                        for name, value in values.items()}

    def file(self, relative: str) -> dict:
        """Build the response of a file.

        @param relative Path relative to the folder, as it came in the URL.
        @return 200 with the content, or 404.
        @llmdoc `no-cache` makes the browser revalidate after an update. Pages may not be framed by another site.
        """
        target = safe_resolve(self._folder, relative)
        if target is None:
            return {"status": 404, "headers": {}, "json": {"error": "file not found"}}
        with open(target, "rb") as file:
            content = file.read()
        headers = {"Content-Type": mime_type(target), "Cache-Control": "no-cache",
                   "X-Content-Type-Options": "nosniff"}
        if target.endswith(".html"):
            for marker, value in self._values.items():
                content = content.replace(marker, value)
            headers["X-Frame-Options"] = "SAMEORIGIN"
        return {"status": 200, "headers": headers, "bytes": content}

    def _page(self, context: dict, relative: str) -> dict:
        """Serve a page, or send the browser to the token page.

        @param context Request context, with `authenticated`.
        @param relative File of the page.
        @return The page, or a redirect to `/login`.
        """
        if self._with_token and not context.get("authenticated"):
            return {"status": 302, "headers": {"Location": f"/login?next={context['path']}",
                                               "Cache-Control": "no-store"}, "bytes": b""}
        return self.file(relative)

    def _login(self, context: dict) -> dict:
        """Serve the token page, or skip it when it is not needed.

        @param context Request context, with `authenticated` and the `next` query field.
        @return The page, or a redirect to the page asked in `next`.
        """
        if self._with_token and not context.get("authenticated"):
            return self.file("login/index.html")
        target = context["query"].get("next", "/")
        return {"status": 302, "headers": {"Location": target if target in LOGIN_TARGETS else "/",
                                           "Cache-Control": "no-store"}, "bytes": b""}

    def register_routes(self, routes) -> None:
        """Register the page and static file routes.

        @param routes Route table.
        """
        routes.register("GET", "/", lambda context: self._page(context, "dashboard/index.html"))
        routes.register("GET", "/chat", lambda context: self._page(context, "chat/index.html"))
        routes.register("GET", "/login", self._login)
        routes.register("GET", "/static/*", lambda context: self.file(context["path"][len("/static/"):]))
