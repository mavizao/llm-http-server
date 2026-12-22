"""Exposure policy: who may reach the server and how a request proves it.

Responsibilities:
- Refuse to listen outside loopback unless the operator asked for it, named the accepted hosts and set a token.
- Check the `Host` header (DNS rebinding) and the `Origin` header (cross-site requests) of every request.
- Authenticate `/v1/*` and `/api/*` by `Authorization: Bearer`, `X-API-Key` or a browser session cookie.
- Keep the browser sessions opened with the token.

@package llm_http_server.core.security
@llmdoc Fail-closed: the policy is validated before the socket is opened, so a refused configuration never listens.
        Traffic is plain HTTP; on a network that is not trusted, put a TLS proxy in front.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

HOSTS_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
WILDCARD_ADDRESSES = frozenset({"0.0.0.0", "::", ""})
MUTATING_METHODS = frozenset({"POST", "PUT", "DELETE"})
SESSION_ROUTE = "/api/session"
SESSION_END_ROUTE = "/api/session/logout"
SESSION_LIFETIME_S = 12 * 3600.0
MAX_SESSIONS = 1000


class PolicyError(ValueError):
    """The exposure configuration is refused. The message tells the operator which option is missing."""


def normalize_host(value: str | None) -> str:
    """Extract the lower-case host of a `Host` header or listen address.

    @param value For example `203.0.113.10:8080` or `[::1]:8080`.
    @return Host without port and brackets, or an empty string when absent or malformed.
    """
    if not isinstance(value, str):
        return ""
    text = value.strip().lower()
    if not text or any(c in text for c in (" ", "\t", "\r", "\n", "/", "@", "\\")):
        return ""
    if text.startswith("["):
        closing = text.find("]")
        if closing < 0:
            return ""
        rest = text[closing + 1:]
        if rest and (not rest.startswith(":") or not rest[1:].isdecimal()):
            return ""
        return text[1:closing]
    if text.count(":") > 1:  # IPv6 without brackets, as in a listen address
        return text
    if ":" in text:
        host, port = text.rsplit(":", 1)
        return host if port.isdecimal() else ""
    return text


def wildcard_address(address: str) -> bool:
    """Say whether a listen address means every interface, however it is written (`0`, `::0`, a host name).

    @param address Listen address, without a port.
    @return True when any address it resolves to is unspecified; False when it does not resolve, since listening
            fails too.
    """
    try:
        found_values = {item[4][0] for item in socket.getaddrinfo(address.strip("[]"), None, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        return False
    for text in found_values:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
        if ip.is_unspecified or (getattr(ip, "ipv4_mapped", None) or ip).is_unspecified:
            return True
    return False


def normalize_origin(origin: str | None) -> str:
    """Normalize a `scheme://host[:port]` origin for exact comparison.

    @param origin `Origin` header or entry of `--allowed-origins`.
    @return Canonical origin without the default port, or an empty string when invalid.
    """
    if not isinstance(origin, str):
        return ""
    try:
        parts = urlsplit(origin.strip().rstrip("/"))
        port = parts.port
    except ValueError:
        return ""
    schema, host = parts.scheme.lower(), (parts.hostname or "").lower()
    if schema not in ("http", "https") or not host or parts.path or parts.query or parts.fragment:
        return ""
    host = f"[{host}]" if ":" in host else host
    if port is None or (schema, port) in (("http", 80), ("https", 443)):
        return f"{schema}://{host}"
    return f"{schema}://{host}:{port}"


def text_list(items: Iterable[str] | str | None) -> list[str]:
    """Read a comma separated text or an iterable of texts.

    @param items Value of the option.
    @return Non empty items, trimmed.
    """
    if items is None:
        return []
    parts = items.split(",") if isinstance(items, str) else list(items)
    return [part.strip() for part in parts if part.strip()]


def load_token(file: str | os.PathLike[str] | None, variables: Iterable[str]) -> str | None:
    """Load the API token.

    @param file Token file (`--token-file`), or None.
    @param variables Environment variables read, in order, when there is no file.
    @return Token, or None when none is configured.
    @throws PolicyError Unreadable or empty token file.
    """
    if file is not None:
        try:
            content = Path(file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise PolicyError(f"cannot read the token file {file}: {error}") from error
        if not content:
            raise PolicyError(f"empty token file: {file}")
        return content
    for name in variables:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


@dataclass(frozen=True)
class Policy:
    """Validated exposure policy of one server.

    @llmdoc Build it with `create`, which applies the rules. `origins` is None when the operator listed none: then an
            external server accepts the origins whose host is in `hosts`.
    """

    external: bool
    hosts: frozenset[str]
    origins: frozenset[str] | None
    token: str | None

    @classmethod
    def create(cls, address: str, allow_external: bool = False, hosts: Iterable[str] | str | None = None,
               origins: Iterable[str] | str | None = None, token: str | None = None, allow_no_token: bool = False,
               token_variables: Iterable[str] = ()) -> "Policy":
        """Validate the options and build the policy.

        @param address Listen address.
        @param allow_external `--allow-external`.
        @param hosts `--allowed-hosts`.
        @param origins `--allowed-origins`.
        @param token API token, or None.
        @param allow_no_token `--allow-no-token`.
        @param token_variables Token environment variables, only for the message.
        @return Policy ready to use.
        @throws PolicyError Invalid entry, or an address outside loopback without `--allow-external`, without a token
                or, on a wildcard address, without `--allowed-hosts`.
        """
        given = text_list(hosts)
        invalid_values = [item for item in given if not normalize_host(item)]
        if invalid_values:
            raise PolicyError(f"invalid entry in --allowed-hosts: {', '.join(invalid_values)}")
        normalized_hosts = frozenset(normalize_host(item) for item in given)
        normalized_origins = None
        if origins is not None:
            raw_ones = text_list(origins)
            invalid_ones = [item for item in raw_ones if not normalize_origin(item)]
            if invalid_ones:
                raise PolicyError(f"invalid entry in --allowed-origins: {', '.join(invalid_ones)}")
            normalized_origins = frozenset(normalize_origin(item) for item in raw_ones)
        host = normalize_host(address)
        if host in HOSTS_LOOPBACK:
            return cls(False, normalized_hosts | HOSTS_LOOPBACK, normalized_origins, token)
        if not allow_external:
            raise PolicyError(f"refusing to listen on {address!r}: addresses outside loopback need --allow-external, "
                              "--allowed-hosts and a token")
        if not normalized_hosts and (host in WILDCARD_ADDRESSES or wildcard_address(address)):
            raise PolicyError(f"refusing to listen on {address!r}: a wildcard address needs --allowed-hosts with the "
                              "names or addresses clients use, for example "
                              "--allowed-hosts localhost,127.0.0.1,192.168.0.10")
        if not token and not allow_no_token:
            names = " or ".join(token_variables)
            raise PolicyError(f"refusing to listen on {address!r}: addresses outside loopback need a token; use "
                              f"--token-file{' or set ' + names if names else ''}. --allow-no-token skips this check "
                              "on a host isolated by a firewall")
        return cls(True, normalized_hosts or HOSTS_LOOPBACK | {host}, normalized_origins, token)

    def host_allowed(self, header: str | None) -> bool:
        """Check a `Host` header.

        @param header Raw value.
        @return True when the host is in the list.
        """
        return normalize_host(header) in self.hosts

    def origin_allowed(self, origin: str | None) -> bool:
        """Check an `Origin` header.

        @param origin Raw value.
        @return True for a listed origin. On loopback, any loopback origin is also accepted; on an external server
                without a list, any origin whose host is accepted.
        """
        normal = normalize_origin(origin)
        if not normal:
            return False
        if self.origins is not None and normal in self.origins:
            return True
        host = (urlsplit(normal).hostname or "").lower()
        if not self.external:
            return host in HOSTS_LOOPBACK
        return self.origins is None and host in self.hosts

    def requires_token(self, path: str) -> bool:
        """Say whether a path needs authentication.

        @param path Path of the request.
        @return True for `/v1/*` and `/api/*`, except the login route, when there is a token.
        """
        return bool(self.token) and path != SESSION_ROUTE and path.startswith(("/v1/", "/api/"))

    def token_matches(self, candidate: str | None) -> bool:
        """Compare a token in constant time.

        @param candidate Token sent by the client.
        @return True when it is the configured token.
        """
        if not self.token or not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self.token.encode("utf-8"))

    def headers_match(self, authorization: str | None, key: str | None) -> bool:
        """Check `Authorization: Bearer` and `X-API-Key`.

        @param authorization `Authorization` header.
        @param key `X-API-Key` header.
        @return True when either carries the token.
        """
        bearer = None
        if authorization and authorization.strip().lower().startswith("bearer "):
            bearer = authorization.strip()[7:].strip()
        return self.token_matches(bearer) or self.token_matches((key or "").strip())


class Sessions:
    """Browser sessions opened with the token.

    @llmdoc The cookie carries a random identifier, never the token. Sessions live in memory: a restart asks for the
            token again. The cookie name has the port because browsers share cookies between ports of the same host.
    """

    def __init__(self, prefix: str, port: int) -> None:
        """Create an empty register.

        @param prefix Brand prefix of the cookie name.
        @param port Port of the server.
        """
        self.cookie_name = f"{prefix}_session_{port}"
        self._lock = threading.Lock()
        self._valid: dict[str, float] = {}

    def open(self) -> str:
        """Open a session.

        @return Value of the `Set-Cookie` header.
        """
        identifier = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._valid = {i: end for i, end in self._valid.items() if end > now}
            while len(self._valid) >= MAX_SESSIONS:
                del self._valid[next(iter(self._valid))]
            self._valid[identifier] = now + SESSION_LIFETIME_S
        return (f"{self.cookie_name}={identifier}; Path=/; Max-Age={int(SESSION_LIFETIME_S)}; HttpOnly; "
                "SameSite=Strict")

    def _new_id(self, header: str | None) -> str | None:
        """Read the session identifier from a `Cookie` header.

        @param header Raw value.
        @return Identifier, or None.
        """
        if not header:
            return None
        try:
            item = SimpleCookie(header).get(self.cookie_name)
        except CookieError:
            return None
        return item.value if item is not None else None

    def valid_one(self, header: str | None) -> bool:
        """Check the session of a request.

        @param header `Cookie` header.
        @return True for an open session that has not expired.
        """
        identifier = self._new_id(header)
        if identifier is None:
            return False
        with self._lock:
            return self._valid.get(identifier, 0.0) > time.monotonic()

    def close(self, header: str | None) -> str:
        """Close the session of a request.

        @param header `Cookie` header.
        @return Value of the `Set-Cookie` header that removes the cookie.
        """
        identifier = self._new_id(header)
        with self._lock:
            self._valid.pop(identifier or "", None)
        return f"{self.cookie_name}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
