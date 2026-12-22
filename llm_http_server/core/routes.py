"""HTTP route table.

Responsibilities:
- Keep the function of each (method, path) pair, with an exact path or a prefix ending in `*`.
- Resolve a request, telling an unknown path (404) from a method that is not accepted (405).

A route function receives the `context` dictionary built by `core.server` and returns
`{"status", "headers", "json"}`, `{"status", "headers", "sse"}` or `{"status", "headers", "bytes"}`.

@package llm_http_server.core.routes
@llmdoc Routing by equality or prefix only; there are no path parameters.
"""

from __future__ import annotations

import threading
from typing import Callable


class Routes:
    """Route table. Each server has its own."""

    def __init__(self) -> None:
        """Create an empty table."""
        self._exact: dict[tuple[str, str], Callable] = {}
        self._prefixes: list[tuple[str, str, Callable]] = []
        self._lock = threading.Lock()

    def register(self, method: str, path: str, function: Callable) -> None:
        """Register the function of a route.

        @param method HTTP method, in any case.
        @param path Exact path, or a prefix ending in `*` (for example `/static/*`).
        @param function Function `function(context) -> response`.
        @throws ValueError The route already exists or the path does not start with `/`.
        """
        method = method.upper()
        if not path.startswith("/"):
            raise ValueError(f"route path must start with '/': {path!r}")
        with self._lock:
            if path.endswith("*"):
                prefix = path[:-1]
                if any(m == method and p == prefix for m, p, _ in self._prefixes):
                    raise ValueError(f"route already registered: {method} {path}")
                self._prefixes.append((method, prefix, function))
                self._prefixes.sort(key=lambda item: len(item[1]), reverse=True)
            else:
                key = (method, path)
                if key in self._exact:
                    raise ValueError(f"route already registered: {method} {path}")
                self._exact[key] = function

    def resolve(self, method: str, path: str) -> tuple[Callable | None, bool]:
        """Find the function of a request.

        @param method HTTP method.
        @param path Path, without the query string.
        @return (function or None, path exists). An existing path with no function means 405.
        @llmdoc An exact route wins over a prefix; among prefixes, the longest wins.
        """
        method = method.upper()
        function = self._exact.get((method, path))
        if function is not None:
            return function, True
        for m, prefix, f in self._prefixes:
            if m == method and path.startswith(prefix):
                return f, True
        return None, bool(self.methods(path))

    def methods(self, path: str) -> list[str]:
        """List the methods accepted on a path.

        @param path Path of the request.
        @return Sorted methods, for the `Allow` header of a 405.
        """
        found_values = {m for m, c in self._exact if c == path}
        found_values.update(m for m, p, _ in self._prefixes if path.startswith(p))
        return sorted(found_values)
