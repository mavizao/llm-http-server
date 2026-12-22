"""HTTP route table.

Responsibilities:
- Keep the function of each (method, path) pair, with an exact path or a prefix ending in `*`.
- Resolve a request, telling an unknown path (404) from a method that is not accepted (405).

A route function receives the `contexto` dictionary built by `core.server` and returns
`{"status", "cabecalhos", "json"}`, `{"status", "cabecalhos", "sse"}` or `{"status", "cabecalhos", "bytes"}`.

@package llm_http_server.core.routes
@llmdoc Routing by equality or prefix only; there are no path parameters.
"""

from __future__ import annotations

import threading
from typing import Callable


class Rotas:
    """Route table. Each server has its own."""

    def __init__(self) -> None:
        """Create an empty table."""
        self._exatas: dict[tuple[str, str], Callable] = {}
        self._prefixos: list[tuple[str, str, Callable]] = []
        self._trava = threading.Lock()

    def registrar(self, metodo: str, caminho: str, funcao: Callable) -> None:
        """Register the function of a route.

        @param metodo HTTP method, in any case.
        @param caminho Exact path, or a prefix ending in `*` (for example `/static/*`).
        @param funcao Function `funcao(contexto) -> response`.
        @throws ValueError The route already exists or the path does not start with `/`.
        """
        metodo = metodo.upper()
        if not caminho.startswith("/"):
            raise ValueError(f"route path must start with '/': {caminho!r}")
        with self._trava:
            if caminho.endswith("*"):
                prefixo = caminho[:-1]
                if any(m == metodo and p == prefixo for m, p, _ in self._prefixos):
                    raise ValueError(f"route already registered: {metodo} {caminho}")
                self._prefixos.append((metodo, prefixo, funcao))
                self._prefixos.sort(key=lambda item: len(item[1]), reverse=True)
            else:
                chave = (metodo, caminho)
                if chave in self._exatas:
                    raise ValueError(f"route already registered: {metodo} {caminho}")
                self._exatas[chave] = funcao

    def resolver(self, metodo: str, caminho: str) -> tuple[Callable | None, bool]:
        """Find the function of a request.

        @param metodo HTTP method.
        @param caminho Path, without the query string.
        @return (function or None, path exists). An existing path with no function means 405.
        @llmdoc An exact route wins over a prefix; among prefixes, the longest wins.
        """
        metodo = metodo.upper()
        funcao = self._exatas.get((metodo, caminho))
        if funcao is not None:
            return funcao, True
        for m, prefixo, f in self._prefixos:
            if m == metodo and caminho.startswith(prefixo):
                return f, True
        return None, bool(self.metodos(caminho))

    def metodos(self, caminho: str) -> list[str]:
        """List the methods accepted on a path.

        @param caminho Path of the request.
        @return Sorted methods, for the `Allow` header of a 405.
        """
        encontrados = {m for m, c in self._exatas if c == caminho}
        encontrados.update(m for m, p, _ in self._prefixos if caminho.startswith(p))
        return sorted(encontrados)
