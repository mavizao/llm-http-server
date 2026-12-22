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
ENDERECOS_CURINGA = frozenset({"0.0.0.0", "::", ""})
METODOS_MUTAVEIS = frozenset({"POST", "PUT", "DELETE"})
ROTA_SESSAO = "/api/session"
ROTA_FIM_SESSAO = "/api/session/logout"
VALIDADE_SESSAO_S = 12 * 3600.0
MAXIMO_SESSOES = 1000


class ErroPolitica(ValueError):
    """The exposure configuration is refused. The message tells the operator which option is missing."""


def normalizar_host(valor: str | None) -> str:
    """Extract the lower-case host of a `Host` header or listen address.

    @param valor For example `203.0.113.10:8080` or `[::1]:8080`.
    @return Host without port and brackets, or an empty string when absent or malformed.
    """
    if not isinstance(valor, str):
        return ""
    texto = valor.strip().lower()
    if not texto or any(c in texto for c in (" ", "\t", "\r", "\n", "/", "@", "\\")):
        return ""
    if texto.startswith("["):
        fechamento = texto.find("]")
        if fechamento < 0:
            return ""
        resto = texto[fechamento + 1:]
        if resto and (not resto.startswith(":") or not resto[1:].isdecimal()):
            return ""
        return texto[1:fechamento]
    if texto.count(":") > 1:  # IPv6 without brackets, as in a listen address
        return texto
    if ":" in texto:
        host, porta = texto.rsplit(":", 1)
        return host if porta.isdecimal() else ""
    return texto


def endereco_curinga(endereco: str) -> bool:
    """Say whether a listen address means every interface, however it is written (`0`, `::0`, a host name).

    @param endereco Listen address, without a port.
    @return True when any address it resolves to is unspecified; False when it does not resolve, since listening
            fails too.
    """
    try:
        encontrados = {item[4][0] for item in socket.getaddrinfo(endereco.strip("[]"), None, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        return False
    for texto in encontrados:
        ip = ipaddress.ip_address(texto.split("%", 1)[0])
        if ip.is_unspecified or (getattr(ip, "ipv4_mapped", None) or ip).is_unspecified:
            return True
    return False


def normalizar_origem(origem: str | None) -> str:
    """Normalize a `scheme://host[:port]` origin for exact comparison.

    @param origem `Origin` header or entry of `--allowed-origins`.
    @return Canonical origin without the default port, or an empty string when invalid.
    """
    if not isinstance(origem, str):
        return ""
    try:
        partes = urlsplit(origem.strip().rstrip("/"))
        porta = partes.port
    except ValueError:
        return ""
    esquema, host = partes.scheme.lower(), (partes.hostname or "").lower()
    if esquema not in ("http", "https") or not host or partes.path or partes.query or partes.fragment:
        return ""
    host = f"[{host}]" if ":" in host else host
    if porta is None or (esquema, porta) in (("http", 80), ("https", 443)):
        return f"{esquema}://{host}"
    return f"{esquema}://{host}:{porta}"


def lista_de_texto(itens: Iterable[str] | str | None) -> list[str]:
    """Read a comma separated text or an iterable of texts.

    @param itens Value of the option.
    @return Non empty items, trimmed.
    """
    if itens is None:
        return []
    partes = itens.split(",") if isinstance(itens, str) else list(itens)
    return [parte.strip() for parte in partes if parte.strip()]


def carregar_token(arquivo: str | os.PathLike[str] | None, variaveis: Iterable[str]) -> str | None:
    """Load the API token.

    @param arquivo Token file (`--token-file`), or None.
    @param variaveis Environment variables read, in order, when there is no file.
    @return Token, or None when none is configured.
    @throws ErroPolitica Unreadable or empty token file.
    """
    if arquivo is not None:
        try:
            conteudo = Path(arquivo).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as erro:
            raise ErroPolitica(f"cannot read the token file {arquivo}: {erro}") from erro
        if not conteudo:
            raise ErroPolitica(f"empty token file: {arquivo}")
        return conteudo
    for nome in variaveis:
        valor = os.environ.get(nome, "").strip()
        if valor:
            return valor
    return None


@dataclass(frozen=True)
class Politica:
    """Validated exposure policy of one server.

    @llmdoc Build it with `criar`, which applies the rules. `origens` is None when the operator listed none: then an
            external server accepts the origins whose host is in `hosts`.
    """

    externo: bool
    hosts: frozenset[str]
    origens: frozenset[str] | None
    token: str | None

    @classmethod
    def criar(cls, endereco: str, permitir_externo: bool = False, hosts: Iterable[str] | str | None = None,
              origens: Iterable[str] | str | None = None, token: str | None = None, permitir_sem_token: bool = False,
              variaveis_token: Iterable[str] = ()) -> "Politica":
        """Validate the options and build the policy.

        @param endereco Listen address.
        @param permitir_externo `--allow-external`.
        @param hosts `--allowed-hosts`.
        @param origens `--allowed-origins`.
        @param token API token, or None.
        @param permitir_sem_token `--allow-no-token`.
        @param variaveis_token Token environment variables, only for the message.
        @return Policy ready to use.
        @throws ErroPolitica Invalid entry, or an address outside loopback without `--allow-external`, without a token
                or, on a wildcard address, without `--allowed-hosts`.
        """
        informados = lista_de_texto(hosts)
        invalidos = [item for item in informados if not normalizar_host(item)]
        if invalidos:
            raise ErroPolitica(f"invalid entry in --allowed-hosts: {', '.join(invalidos)}")
        hosts_norm = frozenset(normalizar_host(item) for item in informados)
        origens_norm = None
        if origens is not None:
            brutas = lista_de_texto(origens)
            invalidas = [item for item in brutas if not normalizar_origem(item)]
            if invalidas:
                raise ErroPolitica(f"invalid entry in --allowed-origins: {', '.join(invalidas)}")
            origens_norm = frozenset(normalizar_origem(item) for item in brutas)
        host = normalizar_host(endereco)
        if host in HOSTS_LOOPBACK:
            return cls(False, hosts_norm | HOSTS_LOOPBACK, origens_norm, token)
        if not permitir_externo:
            raise ErroPolitica(f"refusing to listen on {endereco!r}: addresses outside loopback need --allow-external, "
                               "--allowed-hosts and a token")
        if not hosts_norm and (host in ENDERECOS_CURINGA or endereco_curinga(endereco)):
            raise ErroPolitica(f"refusing to listen on {endereco!r}: a wildcard address needs --allowed-hosts with the "
                               "names or addresses clients use, for example "
                               "--allowed-hosts localhost,127.0.0.1,192.168.0.10")
        if not token and not permitir_sem_token:
            nomes = " or ".join(variaveis_token)
            raise ErroPolitica(f"refusing to listen on {endereco!r}: addresses outside loopback need a token; use "
                               f"--token-file{' or set ' + nomes if nomes else ''}. --allow-no-token skips this check "
                               "on a host isolated by a firewall")
        return cls(True, hosts_norm or HOSTS_LOOPBACK | {host}, origens_norm, token)

    def host_autorizado(self, cabecalho: str | None) -> bool:
        """Check a `Host` header.

        @param cabecalho Raw value.
        @return True when the host is in the list.
        """
        return normalizar_host(cabecalho) in self.hosts

    def origem_autorizada(self, origem: str | None) -> bool:
        """Check an `Origin` header.

        @param origem Raw value.
        @return True for a listed origin. On loopback, any loopback origin is also accepted; on an external server
                without a list, any origin whose host is accepted.
        """
        normal = normalizar_origem(origem)
        if not normal:
            return False
        if self.origens is not None and normal in self.origens:
            return True
        host = (urlsplit(normal).hostname or "").lower()
        if not self.externo:
            return host in HOSTS_LOOPBACK
        return self.origens is None and host in self.hosts

    def exige_token(self, caminho: str) -> bool:
        """Say whether a path needs authentication.

        @param caminho Path of the request.
        @return True for `/v1/*` and `/api/*`, except the login route, when there is a token.
        """
        return bool(self.token) and caminho != ROTA_SESSAO and caminho.startswith(("/v1/", "/api/"))

    def token_confere(self, candidato: str | None) -> bool:
        """Compare a token in constant time.

        @param candidato Token sent by the client.
        @return True when it is the configured token.
        """
        if not self.token or not candidato:
            return False
        return hmac.compare_digest(candidato.encode("utf-8"), self.token.encode("utf-8"))

    def cabecalhos_conferem(self, autorizacao: str | None, chave: str | None) -> bool:
        """Check `Authorization: Bearer` and `X-API-Key`.

        @param autorizacao `Authorization` header.
        @param chave `X-API-Key` header.
        @return True when either carries the token.
        """
        portador = None
        if autorizacao and autorizacao.strip().lower().startswith("bearer "):
            portador = autorizacao.strip()[7:].strip()
        return self.token_confere(portador) or self.token_confere((chave or "").strip())


class Sessoes:
    """Browser sessions opened with the token.

    @llmdoc The cookie carries a random identifier, never the token. Sessions live in memory: a restart asks for the
            token again. The cookie name has the port because browsers share cookies between ports of the same host.
    """

    def __init__(self, prefixo: str, porta: int) -> None:
        """Create an empty register.

        @param prefixo Brand prefix of the cookie name.
        @param porta Port of the server.
        """
        self.nome_cookie = f"{prefixo}_session_{porta}"
        self._trava = threading.Lock()
        self._validas: dict[str, float] = {}

    def abrir(self) -> str:
        """Open a session.

        @return Value of the `Set-Cookie` header.
        """
        identificador = secrets.token_urlsafe(32)
        agora = time.monotonic()
        with self._trava:
            self._validas = {i: fim for i, fim in self._validas.items() if fim > agora}
            while len(self._validas) >= MAXIMO_SESSOES:
                del self._validas[next(iter(self._validas))]
            self._validas[identificador] = agora + VALIDADE_SESSAO_S
        return (f"{self.nome_cookie}={identificador}; Path=/; Max-Age={int(VALIDADE_SESSAO_S)}; HttpOnly; "
                "SameSite=Strict")

    def _identificador(self, cabecalho: str | None) -> str | None:
        """Read the session identifier from a `Cookie` header.

        @param cabecalho Raw value.
        @return Identifier, or None.
        """
        if not cabecalho:
            return None
        try:
            item = SimpleCookie(cabecalho).get(self.nome_cookie)
        except CookieError:
            return None
        return item.value if item is not None else None

    def valida(self, cabecalho: str | None) -> bool:
        """Check the session of a request.

        @param cabecalho `Cookie` header.
        @return True for an open session that has not expired.
        """
        identificador = self._identificador(cabecalho)
        if identificador is None:
            return False
        with self._trava:
            return self._validas.get(identificador, 0.0) > time.monotonic()

    def fechar(self, cabecalho: str | None) -> str:
        """Close the session of a request.

        @param cabecalho `Cookie` header.
        @return Value of the `Set-Cookie` header that removes the cookie.
        """
        identificador = self._identificador(cabecalho)
        with self._trava:
            self._validas.pop(identificador or "", None)
        return f"{self.nome_cookie}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
