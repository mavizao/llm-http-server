"""HTTP server: connection handling, SSE and the routes of the web pages.

Responsibilities:
- Run a `ThreadingHTTPServer` (one thread per connection, up to a limit) with the engine behind the FIFO queue.
- Give each request a deadline to arrive, and each write a deadline to be taken by the client.
- Apply the exposure policy to every request, before reading its body.
- Read the body strictly, build the route context, call the route and write its JSON, binary or SSE response.
- Close the route stream when the client disconnects, which closes the generation in the engine.
- Answer the errors of the core in the format of the API the path belongs to.
- Register the `/api/*` routes: state, metrics, history, requests, attachments, models, switch, engine start, session.
- Stop in order: follow streams, new generations, running responses (up to a deadline), then the accept loop.

@package llm_http_server.core.server
"""

from __future__ import annotations

import io
import json
from decimal import Decimal, InvalidOperation
import os
import re
import select
import socket
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from ..tools import politicas_ferramentas
from ..contract import (IGNORED_HEADER, MEDIA_TYPES, Brand, Engine, ModelSwitchError, ModelSwitchInProgress,
                        ServerStopping, State, SwitchController)
from ..metrics.live_throughput import ThroughputSampler
from ..translators import corrigir_unicode_textual, validar_unicode
from . import attachments
from .queue import MultiplexedQueue
from .router_engine import (ModelLoadError, ModelNotLoadedError, MultiEngineRouter, format_public_capabilities,
                            release_context_leases)
from .routes import Routes
from .security import MUTATING_METHODS, SESSION_END_ROUTE, SESSION_ROUTE, Policy, Sessions
from .static import DEFAULT_UI_FOLDER, WebPages
from .streams import FOLLOW_END_BLOCK, FollowStreams

BODY_LIMIT_BYTES = 64 * 1024 * 1024
PUBLIC_BODY_LIMIT_BYTES = 64 * 1024
"""Body limit of the routes that need no token: the pages, `/health` and the login."""
REQUEST_TIMEOUT_S = 60.0
"""Time for a request to arrive whole, counted from its first byte or, when it was sent ahead, from the end of the
previous response; also the idle time of an open connection."""
WRITE_TIMEOUT_S = 60.0
"""Time for a client to take each piece of a response."""
MAX_CONNECTIONS = 256
HISTORY_WINDOWS = ("15m", "1h", "6h", "24h", "7d", "30d")
ACCEPTED_START_PHASES = ("ready", "not_applicable", "deferred")
"""Phases of `start_engine` answered with 200. `switch_in_progress` answers 503 and `failed` answers 500."""
ALLOWED_CORS_HEADERS = ("Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta, "
                        "OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version")
DISCONNECTION_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
WRITE_ERRORS = (*DISCONNECTION_ERRORS, TimeoutError)
STOP_DELAY_S = 0.5
"""Time between a stop asked by a route and the stop itself, for its response to reach the client."""
FOLLOW_END_TIMEOUT_S = 5.0
STOP_TIMEOUT_S = 30.0
"""Time given to the running responses when the server stops."""
INTERRUPTION_TIMEOUT_S = 2.0
"""Time for the responses cut at the deadline to send their error."""
WRONG_TOKEN_DELAY_S = 0.5


def _corrigir_texto_do_prompt(corpo: dict, caminho: str) -> None:
    """Repair only prompt prose, not tool inputs, outputs, or other structured fields."""
    def campo(objeto, chave):
        if isinstance(objeto.get(chave), str):
            objeto[chave] = corrigir_unicode_textual(objeto[chave])

    def conteudo(objeto, chave, partes):
        campo(objeto, chave)
        if isinstance(objeto.get(chave), list):
            for parte in objeto[chave]:
                if isinstance(parte, dict) and isinstance(parte.get('type'), str) and parte['type'] in partes:
                    campo(parte, partes[parte['type']])

    if caminho == '/v1/completions':
        campo(corpo, 'prompt')
        campo(corpo, 'suffix')
        entrada = corpo.get('prompt')
        if isinstance(entrada, list) and len(entrada) == 1 and isinstance(entrada[0], str):
            entrada[0] = corrigir_unicode_textual(entrada[0])
        return

    if caminho == '/v1/responses':
        campo(corpo, 'instructions')
        campo(corpo, 'input')
        mensagens = corpo.get('input')
        partes = {'text': 'text', 'input_text': 'text', 'output_text': 'text', 'refusal': 'refusal'}
    elif caminho in ('/v1/messages', '/v1/messages/count_tokens'):
        partes = {'text': 'text'}
        conteudo(corpo, 'system', partes)
        mensagens = corpo.get('messages')
    elif caminho == '/v1/chat/completions':
        partes = {'text': 'text', 'refusal': 'refusal'}
        mensagens = corpo.get('messages')
    else:
        return

    if not isinstance(mensagens, list):
        return
    for mensagem in mensagens:
        if not isinstance(mensagem, dict):
            continue
        if caminho == '/v1/responses':
            tipo = mensagem.get('type') or 'message'
            if tipo == 'reasoning' and isinstance(mensagem.get('content'), list):
                conteudo(mensagem, 'content', {'reasoning_text': 'text'})
            if tipo != 'message':
                continue
        papel = mensagem.get('role')
        if papel not in ('user', 'assistant', 'system', 'developer'):
            continue
        if papel == 'assistant' and caminho == '/v1/chat/completions':
            campo(mensagem, 'reasoning_content')
            campo(mensagem, 'reasoning')
        elif papel == 'assistant' and caminho in ('/v1/messages', '/v1/messages/count_tokens'):
            conteudo(mensagem, 'content', {'thinking': 'thinking', 'compaction': 'content'})
        conteudo(mensagem, 'content', partes)


def _ler_corpo(dados: bytes, caminho: str):
    """Read JSON without rounding historical tool inputs or strictly validated tool definitions."""
    texto = dados.decode('utf-8')
    validar_definicoes = politicas_ferramentas()[0]
    if validar_definicoes or caminho in ('/v1/messages', '/v1/messages/count_tokens'):
        corpo = _ler_corpo_com_numeros_exatos(texto, caminho, validar_definicoes)
    else:
        corpo = json.loads(texto)
    if '\\ud' in texto or '\\uD' in texto:
        if isinstance(corpo, dict):
            _corrigir_texto_do_prompt(corpo, caminho)
        validar_unicode(corpo)
    return corpo


def _ler_corpo_com_numeros_exatos(texto: str, caminho: str, validar_definicoes: bool):
    """Keep exact whole numbers and reject lossy fractions in the selected tool data."""
    campos_exatos: dict[int, str] = {}

    def normalizar(valor, campo_exato=None):
        if isinstance(valor, Decimal):
            numero = float(valor)
            if campo_exato is not None:
                if not valor.is_finite() or valor.adjusted() > 308:
                    raise ValueError(f'unsupported numeric range in {campo_exato}')
                if valor == valor.to_integral_value():
                    if not valor.is_zero() and (not numero.is_integer() or int(numero) != valor):
                        return int(valor)
                elif Decimal(str(numero)) != valor:
                    raise ValueError(f'lossy numeric value in {campo_exato}')
            return numero
        if isinstance(valor, dict):
            campo_exato = campos_exatos.get(id(valor), campo_exato)
            for chave, item in valor.items():
                campo = 'tool definition' if validar_definicoes and valor is corpo and chave == 'tools' else campo_exato
                valor[chave] = normalizar(item, campo)
        elif isinstance(valor, list):
            for indice, item in enumerate(valor):
                valor[indice] = normalizar(item, campo_exato)
        return valor

    try:
        corpo = json.loads(texto, parse_float=Decimal, parse_constant=Decimal)
        if caminho in ('/v1/messages', '/v1/messages/count_tokens') and isinstance(corpo, dict):
            mensagens = corpo.get('messages')
            if isinstance(mensagens, list):
                for mensagem in mensagens:
                    if not isinstance(mensagem, dict):
                        continue
                    papel = mensagem.get('role')
                    blocos = mensagem.get('content')
                    if not isinstance(blocos, list):
                        continue
                    for bloco in blocos:
                        if not isinstance(bloco, dict):
                            continue
                        tipo = bloco.get('type')
                        if papel == 'assistant' and tipo == 'tool_use':
                            argumentos = bloco.get('input')
                            if isinstance(argumentos, dict):
                                campos_exatos[id(argumentos)] = 'historical tool input'
                        elif validar_definicoes and papel == 'system' and tipo == 'tool_addition':
                            ferramenta = bloco.get('tool')
                            if isinstance(ferramenta, dict) and ferramenta.get('type') == 'tool_definition':
                                definicao = ferramenta.get('definition')
                                if isinstance(definicao, dict):
                                    campos_exatos[id(definicao)] = 'tool definition'
        return normalizar(corpo)
    except InvalidOperation as erro:
        raise ValueError('invalid numeric value') from erro


class HTTPBodyError(ValueError):
    """The request body cannot be read. Carries the HTTP status (400, 408, 413 or 501)."""

    def __init__(self, status: int, message: str) -> None:
        """Store the status and the message.

        @param status HTTP status.
        @param message English message.
        """
        super().__init__(message)
        self.status = status


def error_body(path: str, status: int, message: str) -> dict[str, Any]:
    """Build the JSON body of a core error in the format of the API of the path.

    @param path Path of the request.
    @param status HTTP status.
    @param message English message.
    @return Anthropic body for `/v1/messages`, OpenAI body for the rest of `/v1/`, `{"error": text}` otherwise.
    """
    if path.startswith("/v1/messages"):
        types = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                 404: "not_found_error", 405: "invalid_request_error", 413: "request_too_large"}
        return {"type": "error", "error": {"type": types.get(status, "api_error"), "message": message}}
    if path.startswith("/v1/"):
        types = {401: "authentication_error", 403: "permission_error"}
        kind = "server_error" if status >= 500 else types.get(status, "invalid_request_error")
        return {"error": {"message": message, "type": kind, "param": None, "code": None}}
    return {"error": message}


def sse_error_block(path: str, message: str) -> str:
    """Build the SSE block of a route that fails in the middle of the stream.

    @param path Path of the request.
    @param message English message.
    @return Complete block: `event: error` for Anthropic, plain `data:` for the others.
    """
    body = json.dumps(error_body(path, 500, message), ensure_ascii=False)
    event = "event: error\n" if path.startswith("/v1/messages") else ""
    return f"{event}data: {body}\n\n"


def _utf8(text: str) -> bytes:
    """Encode a response. A lone surrogate, which JSON lets a client send, becomes `?`."""
    return text.encode("utf-8", errors="replace")


def _connection_closed(connection: socket.socket) -> bool:
    """Say whether the other side closed a connection, without waiting and without taking its bytes.

    @param connection Accepted socket.
    @return True only when the connection ended. A failure of the check itself is not the end of the connection.
    @llmdoc Opens no file descriptor, so it also works when the process has none left. On Linux the end is seen even
            behind bytes of a next request; elsewhere those bytes hide it.
    """
    try:
        if hasattr(select, "poll"):
            end = getattr(select, "POLLRDHUP", 0)
            query = select.poll()
            query.register(connection, select.POLLIN | end)
            events = query.poll(0)
            if not events:
                return False
            if events[0][1] & (end | select.POLLHUP | select.POLLERR):
                return True
        elif not select.select([connection], [], [], 0)[0]:
            return False
        return connection.recv(1, socket.MSG_PEEK) == b""
    except DISCONNECTION_ERRORS:
        return True
    except (OSError, ValueError):
        return False


class _TimedReader(io.RawIOBase):
    """Input of a connection with a deadline for the whole request, not for each read.

    @llmdoc A client that sends one byte at a time cannot hold the thread. An idle connection that reaches the deadline
            ends as if the client had closed it.
    """

    def __init__(self, connection: socket.socket) -> None:
        """Wrap a connection, whose own timeout stays as the write deadline.

        @param connection Accepted socket.
        """
        super().__init__()
        self._connection = connection
        self.stored_only = False
        """While True, nothing is read from the socket: only what the buffer above already holds is available."""
        self.restart(True)

    def readable(self) -> bool:
        """Say that this object can be read."""
        return True

    def restart(self, idle: bool) -> None:
        """Start the deadline of the next request.

        @param idle True when no byte of it has arrived, so its first byte starts the deadline again.
        """
        self._idle = idle
        self._limit = time.monotonic() + REQUEST_TIMEOUT_S

    def readinto(self, target: Any) -> int | None:
        """Read what is available.

        @param target Buffer.
        @return Bytes read; 0 at the end of the input or of the idle time; None with `stored_only`.
        @throws TimeoutError The request did not arrive whole in REQUEST_TIMEOUT_S.
        """
        if self.stored_only:
            return None
        left = self._limit - time.monotonic()
        try:
            if left <= 0:
                raise TimeoutError("request deadline")
            self._connection.settimeout(left)
            try:
                read_count = self._connection.recv_into(target)
            finally:
                self._connection.settimeout(WRITE_TIMEOUT_S)
        except TimeoutError:
            if self._idle:
                return 0
            raise
        if self._idle and read_count:
            self._idle = False
            self._limit = time.monotonic() + REQUEST_TIMEOUT_S
        return read_count


def _json(status: int, body: Any) -> dict[str, Any]:
    """Build a JSON route response."""
    return {"status": status, "headers": {}, "json": body}


class HTTPHandler(BaseHTTPRequestHandler):
    """Handles the requests of one connection."""

    protocol_version = "HTTP/1.1"
    server_version = f"llm-http-server/{__version__}"
    sys_version = ""
    server: "InferenceServer"

    def log_message(self, format_: str, *arguments: Any) -> None:
        """Write an access log line, unless the server is quiet."""
        if not self.server.quiet:
            super().log_message(format_, *arguments)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        """Log the request line without the query, which may carry data of the client."""
        self.log_message('"%s" %s %s', re.sub(r"\?\S*", "", self.requestline), getattr(code, "value", code), size)

    def setup(self) -> None:
        """Prepare the connection with its deadlines and disable Nagle buffering for low-latency SSE."""
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.connection.settimeout(WRITE_TIMEOUT_S)
        self._reading = _TimedReader(self.connection)
        self._gave_up = False
        self.rfile.close()
        self.rfile = io.BufferedReader(self._reading)

    def handle_one_request(self) -> None:
        """Handle the next request of the connection, with a new deadline."""
        self._reading.stored_only = True
        stored = self.rfile.peek(1)
        self._reading.stored_only = False
        self._reading.restart(idle=not stored)
        super().handle_one_request()

    def do_GET(self) -> None:
        """Handle a GET request."""
        self._dispatch()

    def do_POST(self) -> None:
        """Handle a POST request."""
        self._dispatch()

    def do_PUT(self) -> None:
        """Handle a PUT request (no route uses it: 404 or 405)."""
        self._dispatch()

    def do_DELETE(self) -> None:
        """Handle a DELETE request (no route uses it: 404 or 405)."""
        self._dispatch()

    def do_OPTIONS(self) -> None:
        """Answer a CORS preflight.

        @llmdoc A preflight has no body. One that announces a body ends the connection, so its bytes are never read as
                the next request.
        """
        if (self.headers.get("Transfer-Encoding") is not None
            or any(value.strip() != "0" for value in self.headers.get_all("Content-Length") or [])):
            self.close_connection = True
        if not self.server.policy.host_allowed(self.headers.get("Host")):
            self._refuse(urlsplit(self.path).path or "/", 403, "Host header not allowed")
            return
        self.send_response(204)
        self._send_cors()
        if self.server.policy.origin_allowed(self.headers.get("Origin")):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            requested = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers", requested or ALLOWED_CORS_HEADERS)
            self.send_header("Access-Control-Max-Age", "600")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", "0")
        try:
            self.end_headers()
        except WRITE_ERRORS:
            self.close_connection = True

    def _send_cors(self) -> None:
        """Add the CORS headers when the origin is accepted."""
        origin = self.headers.get("Origin")
        if self.server.policy.origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Expose-Headers", IGNORED_HEADER)
            self.send_header("Vary", "Origin")

    def _refuse(self, path: str, status: int, message: str, headers: dict[str, str] | None = None) -> None:
        """Answer an error before the body is read, which ends the connection.

        @param path Path of the request.
        @param status HTTP status.
        @param message English message.
        @param headers Extra headers.
        """
        self.close_connection = True
        self._write_json(status, dict(headers or {}, Connection="close"), error_body(path, status, message))

    def _authenticated(self) -> bool:
        """Say whether the request carries the token or an open session (always true without a token)."""
        policy = self.server.policy
        return (not policy.token
                or policy.headers_match(self.headers.get("Authorization"), self.headers.get("X-API-Key"))
                or self.server.sessions.valid_one(self.headers.get("Cookie")))

    def _read_body(self, limit: int) -> bytes:
        """Read the request body with strict framing (RFC 9112, sections 6 and 7.1).

        @param limit Largest body accepted, in bytes.
        @return Body bytes, empty when there is none.
        @throws HTTPBodyError 400 for bad syntax, conflicting headers or a truncated body, 413 above the limit, 501 for
                an unsupported transfer coding.
        """
        encodings = [part.strip(" \t").lower() for value in self.headers.get_all("Transfer-Encoding") or []
                     for part in value.split(",")]
        sizes = [part.strip(" \t") for value in self.headers.get_all("Content-Length") or []
                 for part in value.split(",")]
        if encodings:
            if sizes:
                raise HTTPBodyError(400, "conflicting Transfer-Encoding and Content-Length headers")
            if "" in encodings or "chunked" in encodings[:-1]:
                raise HTTPBodyError(400, "invalid Transfer-Encoding header")
            if encodings != ["chunked"]:
                raise HTTPBodyError(501, f"unsupported Transfer-Encoding: {', '.join(encodings)}")
            return self._read_chunks(limit)
        if not sizes:
            return b""
        if not all(re.fullmatch(r"[0-9]+", t) for t in sizes):
            raise HTTPBodyError(400, "invalid Content-Length header")
        # Compared as text first: Python refuses to convert a very long number.
        normal_ones = {t.lstrip("0") or "0" for t in sizes}
        if len(normal_ones) != 1:
            raise HTTPBodyError(400, "conflicting Content-Length headers")
        normal = normal_ones.pop()
        size = int(normal) if len(normal) <= len(str(limit)) else limit + 1
        if size > limit:
            raise HTTPBodyError(413, "request body too large")
        body = self.rfile.read(size) if size else b""
        if len(body) != size:
            raise HTTPBodyError(400, "incomplete request body")
        return body

    def _read_chunks(self, limit: int) -> bytes:
        """Read a `chunked` body.

        @param limit Largest body accepted, in bytes.
        @return Body bytes.
        @throws HTTPBodyError 400 for bad framing, 413 above the limit.
        """
        body = bytearray()
        while True:
            row = self.rfile.readline(1024)
            text_length = row.split(b";", 1)[0].strip(b" \t\r\n")
            if not row.endswith(b"\r\n") or not re.fullmatch(rb"[0-9a-fA-F]+", text_length):
                raise HTTPBodyError(400, "invalid chunk size")
            size = int(text_length, 16)
            if size == 0:
                while (final := self.rfile.readline(1024)) != b"\r\n":
                    if not final.endswith(b"\r\n"):
                        raise HTTPBodyError(400, "invalid chunk trailer")
                return bytes(body)
            if len(body) + size > limit:
                raise HTTPBodyError(413, "request body too large")
            data = self.rfile.read(size)
            if len(data) != size:
                raise HTTPBodyError(400, "incomplete chunk data")
            if self.rfile.readline(1024) != b"\r\n":
                raise HTTPBodyError(400, "missing CRLF after chunk data")
            body += data

    def _dispatch(self) -> None:
        """Check the request, call its route and write the response.

        @llmdoc An exception of the route becomes a 500 in the format of the API, with the traceback in stderr.
        """
        parts = urlsplit(self.path)
        path = parts.path or "/"
        server, policy = self.server, self.server.policy
        if not policy.host_allowed(self.headers.get("Host")):
            self._refuse(path, 403, "Host header not allowed")
            return
        origin = self.headers.get("Origin")
        if self.command in MUTATING_METHODS and origin is not None and not policy.origin_allowed(origin):
            self._refuse(path, 403, "origin not allowed")
            return
        authenticated = self._authenticated()
        if policy.requires_token(path) and not authenticated:
            self._refuse(path, 401, "authentication required: send Authorization: Bearer <token> or X-API-Key",
                         {"WWW-Authenticate": "Bearer"})
            return
        try:
            large = path.startswith(("/v1/", "/api/")) and path != SESSION_ROUTE
            raw_body = self._read_body(BODY_LIMIT_BYTES if large else PUBLIC_BODY_LIMIT_BYTES)
        except HTTPBodyError as error:
            self._refuse(path, error.status, f"unreadable request body: {error}")
            return
        except TimeoutError:
            self._refuse(path, 408, f"the request did not arrive within {REQUEST_TIMEOUT_S:.0f} seconds")
            return
        except DISCONNECTION_ERRORS:
            self.close_connection = True
            return
        function, exists = server.routes.resolve(self.command, path)
        if function is None:
            if exists:
                self._write_json(405, {"Allow": ", ".join(server.routes.methods(path))},
                                 error_body(path, 405, f"method {self.command} not allowed on {path}"))
            else:
                self._write_json(404, {}, error_body(path, 404, f"no such route: {self.command} {path}"))
            return
        body = None
        if raw_body.strip():
            try:
                body = _ler_corpo(raw_body, path)
            except (ValueError, RecursionError) as error:  # ValueError covers bad Unicode, bad JSON and huge integers
                self._write_json(400, {}, error_body(path, 400, f"invalid JSON body: {error}"))
                return
        context = {
            "body": body, "headers": {key.lower(): value for key, value in self.headers.items()},
            "query": {c: v[-1] for c, v in parse_qs(parts.query, keep_blank_values=True).items()},
            "engine": server.engine, "resolve_engine": server.resolve_engine, "registry": server.registry,
            "switch": server.switch, "brand": server.brand, "policy": policy,
            "throughput_sampler": server.throughput_sampler, "follow_streams": server.follow_streams,
            "origin_allowed": policy.origin_allowed, "authenticated": authenticated, "method": self.command,
            "path": path, "still_authenticated": self._authenticated,
            "client_disconnected": self._client_disconnected,
        }
        with server.response_in_progress():
            self._answer(function, context, path)

    def _client_disconnected(self) -> bool:
        """Say whether the client closed the connection. Once true, it stays true and no response is written.

        @llmdoc A client that closes only its sending side counts as gone, as in the common reverse proxies.
        """
        self._gave_up = self._gave_up or _connection_closed(self.connection)
        return self._gave_up

    def _answer(self, function: Callable[[dict], dict], context: dict[str, Any], path: str) -> None:
        """Call a route and write its response, releasing any pre-admission engine leases in `finally`.

        @param function Route.
        @param context Request context.
        @param path Path of the request.
        """
        try:
            try:
                response = function(context)
                status, headers = response["status"], response.get("headers") or {}
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self._write_json(500, {}, error_body(path, 500, "internal server error"))
                return
            if self._gave_up:  # nobody is left to read the response
                if "sse" in response:
                    close = getattr(response["sse"], "close", None)
                    if close is not None:
                        close()
                self.close_connection = True
                self.log_request(499)
                return
            if "sse" in response:
                self._write_sse(status, headers, response["sse"], path)
            elif "bytes" in response:
                self._write_bytes(status, headers, response["bytes"])
            else:
                self._write_json(status, headers, response.get("json"))
        finally:
            release_context_leases(context)

    def _write_bytes(self, status: int, headers: dict[str, str], content: bytes) -> None:
        """Write a response with `Content-Length`. A client that disconnected is ignored.

        @param status HTTP status.
        @param headers Headers of the route.
        @param content Body.
        """
        try:
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, str(value))
            self._send_cors()
            if status != 204:
                self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except WRITE_ERRORS:
            self.close_connection = True

    def _write_json(self, status: int, headers: dict[str, str], obj: Any) -> None:
        """Write a JSON response, logging the kind of an error.

        @param status HTTP status.
        @param headers Headers of the route.
        @param obj Serializable object.
        @llmdoc The log has the path without the query and the type or code of the error, never text of the client.
        """
        if status >= 400 and isinstance(obj, dict) and obj.get("error"):
            error = obj["error"]
            kind = (error.get("type") or error.get("code") or "error") if isinstance(error, dict) else "api_error"
            self.log_message("HTTP %d %s %s -> %s", status, self.command, self.path.split("?", 1)[0],
                             re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(kind))[:80])
        headers = {"Content-Type": "application/json; charset=utf-8", **headers}
        self._write_bytes(status, headers, _utf8(json.dumps(obj, ensure_ascii=False)))

    def _write_sse(self, status: int, headers: dict[str, str], blocks: Iterator[str], path: str) -> None:
        """Write an SSE stream, sending each block as soon as the route produces it.

        @param status HTTP status.
        @param headers Headers of the route.
        @param blocks Complete SSE blocks.
        @param path Path of the request, for the format of an error in the middle of the stream.
        @llmdoc The route iterator is always closed, which closes the generation and releases the slot.
        """
        self.close_connection = True
        try:
            self.send_response(status)
            for key, value in headers.items():
                if key.lower() not in ("content-length", "content-type"):
                    self.send_header(key, str(value))
            for key, value in (("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-cache"),
                               ("X-Accel-Buffering", "no"), ("Connection", "close")):
                self.send_header(key, value)
            self._send_cors()
            self.end_headers()
            self.wfile.flush()
            blocks = iter(blocks)
            while True:
                try:
                    block = next(blocks)
                except StopIteration:
                    break
                except Exception as error:  # of the route, even when it looks like a disconnection
                    traceback.print_exc(file=sys.stderr)
                    self.wfile.write(_utf8(sse_error_block(path, f"internal error in the stream: {error}")))
                    self.wfile.flush()
                    break
                self.wfile.write(_utf8(block))
                self.wfile.flush()
        except WRITE_ERRORS:
            pass
        finally:
            close = getattr(blocks, "close", None)
            if close is not None:
                close()


class InferenceServer(ThreadingHTTPServer):
    """HTTP server with the shared objects of the routes.

    @llmdoc Implements `contract.ServerControl`. On Windows `SO_REUSEADDR` is off: there it would let two servers
            listen on the same port.
    """

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: str, port: int, *, engine: MultiplexedQueue | MultiEngineRouter, registry,
                 routes: Routes, switch: SwitchController, brand: Brand, policy: Policy,
                 quiet: bool = False) -> None:
        """Open the socket and connect the shared objects.

        @param address Listen address, already accepted by the policy.
        @param port TCP port; 0 picks a free one.
        @param engine Queue in front of the engine.
        @param registry Metrics registry.
        @param routes Route table.
        @param switch Switch controller.
        @param brand Brand.
        @param policy Exposure policy.
        @param quiet Turns the access log off.
        @throws OSError The port is in use.
        """
        if ":" in address:
            self.address_family = socket.AF_INET6
        self.engine = engine
        self.registry = registry
        self.routes = routes
        self.switch = switch
        self.brand = brand
        self.policy = policy
        self.quiet = quiet
        self.exit_code = 0
        self.follow_streams = FollowStreams()
        self.throughput_sampler = ThroughputSampler(engine.state)
        self._connections = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self._responses = 0
        self._response_ended = threading.Condition()
        super().__init__((address, port), HTTPHandler)
        self.sessions = Sessions(brand.storage_prefix, self.server_address[1])
        engine.set_context_hint(switch.context_hint)
        engine.set_on_finish(self.throughput_sampler.record_finish)
        switch.bind(self)
        self.throughput_sampler.start()

    # Connections and responses in progress.

    def process_request(self, request: Any, client_address: Any) -> None:
        """Start the thread of a connection, or refuse it above MAX_CONNECTIONS.

        @param request Accepted socket.
        @param client_address Client address.
        """
        if not self._connections.acquire(blocking=False):
            try:
                request.settimeout(1.0)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nRetry-After: 1\r\n"
                                b"Content-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        """Handle a connection and give its place back.

        @param request Accepted socket.
        @param client_address Client address.
        """
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()

    @contextmanager
    def response_in_progress(self) -> Iterator[None]:
        """Count a response in progress while the `with` block lasts, for the stop to wait for it."""
        with self._response_ended:
            self._responses += 1
        try:
            yield
        finally:
            with self._response_ended:
                self._responses -= 1
                self._response_ended.notify_all()

    def _wait_for_responses(self, timeout_s: float) -> bool:
        """Wait for every response in progress.

        @param timeout_s Longest wait, in seconds.
        @return True when none is left.
        """
        with self._response_ended:
            return self._response_ended.wait_for(lambda: self._responses == 0, timeout=max(0.0, timeout_s))

    # contract.ServerControl

    def state(self) -> State:
        """Return the engine state with the queue."""
        return self.engine.state()

    def resolve_engine(self, model: str | None = None, *, acquire_lease: bool = False) -> Engine:
        """Resolve the per-model queue for `model` when running a `MultiEngineRouter`."""
        if isinstance(self.engine, MultiEngineRouter):
            return self.engine.resolve_engine(model, acquire_lease=acquire_lease)
        resolver = getattr(self.engine, "resolve_engine", None)
        return resolver(model) if callable(resolver) else self.engine

    def reserve_switch(self) -> bool:
        """Block new generations when the queue is idle."""
        return self.engine.reserve_switch()

    def release_switch(self) -> None:
        """Accept generations again."""
        self.engine.release_switch()

    def request_stop(self, exit_code: int) -> None:
        """Stop the server shortly after this call, with an exit code.

        @param exit_code Code returned by `llm_http_server.app.run`.
        """
        self.exit_code = exit_code
        timer = threading.Timer(STOP_DELAY_S, self.stop)
        timer.daemon = True
        timer.start()

    def drain(self) -> None:
        """End the follow streams, refuse new generations and wait for the responses in progress.

        @llmdoc At STOP_TIMEOUT_S the generations still running end with an error the client can retry.
        """
        limit = time.monotonic() + STOP_TIMEOUT_S
        self.engine.close_entry()
        self.follow_streams.request_stop(FOLLOW_END_TIMEOUT_S)
        if self._wait_for_responses(0):
            return
        print(f"{self.brand.name}: stopping; waiting up to {STOP_TIMEOUT_S:.0f} s for the responses in progress",
              flush=True)
        if not self._wait_for_responses(limit - time.monotonic()):
            self.engine.interrupt()
            self._wait_for_responses(INTERRUPTION_TIMEOUT_S)

    def stop(self) -> None:
        """Wait for the responses in progress and stop accepting connections.

        @llmdoc Never call it from the thread of `serve_forever`, which it waits for.
        """
        self.drain()
        self.shutdown()

    def server_close(self) -> None:
        """Close the socket and stop the throughput sampler."""
        try:
            super().server_close()
        finally:
            self.throughput_sampler.stop()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Log an unexpected connection error; a client that disconnected is not one."""
        if not isinstance(sys.exc_info()[1], WRITE_ERRORS):
            super().handle_error(request, client_address)


def local_request_refusal(context: dict[str, Any], action: str) -> dict[str, Any] | None:
    """Extra guards of the routes that change the engine.

    @param context Request context.
    @param action Action, in English, for the message.
    @return 403 or 415 response, or None when the request may go on.
    @llmdoc Besides the origin, already checked, it asks for a header that a form or a `no-cors` request of another site
            cannot send.
    """
    headers = context["headers"]
    if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return _json(403, {"error": "cross-site request refused"})
    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return _json(415, {"error": "Content-Type must be application/json"})
    if headers.get("x-local-request", "").strip() != "1":
        return _json(403, {"error": f"the X-Local-Request: 1 header is required to {action}"})
    return None


def public_capabilities(engine: Engine) -> dict[str, Any]:
    """Describe the engine capabilities for the web pages and API clients.

    @param engine Engine.
    @return The `capabilities` block of the public state.
    @throws ValueError Invalid sampling configuration of the engine (`sampling_defaults`).
    """
    return format_public_capabilities(engine)


class APIRoutes:
    """Routes of `/api/*`, used by the dashboard and the chat."""

    def __init__(self, engine: MultiplexedQueue | MultiEngineRouter,
                 system_sources: Callable[[], dict] | None = None,
                 metrics_interval_s: float = 1.0) -> None:
        """Prepare what does not change while the server runs.

        @param engine Queue (or multi-engine router) in front of the engine.
        @param system_sources Function that describes the metric sources, or None.
        @param metrics_interval_s Interval between events of `/api/metrics`.
        @throws ValueError Invalid sampling configuration of the engine: better at startup than on every request.
        """
        self._capabilities = None if isinstance(engine, MultiEngineRouter) else public_capabilities(engine)
        self._system_sources = system_sources
        self._interval_s = metrics_interval_s
        self._started = time.monotonic()

    @staticmethod
    def _single_model_profile_state(state: dict[str, Any]) -> dict[str, Any]:
        """Project a multi-engine aggregate state onto the primary model's `(slots, max_context)` for `active_profile`."""
        if state.get("multi_engine") is not True:
            return state
        p_slots = state.get("primary_slots")
        p_ctx = state.get("primary_max_context")
        slots_val = p_slots if isinstance(p_slots, int) and p_slots > 0 else None
        ctx_val = p_ctx if isinstance(p_ctx, int) and p_ctx > 0 else None
        return {**state, "slots": slots_val, "max_context": ctx_val}

    def _public_state(self, context: dict[str, Any], *, strict_model_query: bool = True) -> dict[str, Any]:
        """Build the public engine state.

        @param context Request context.
        @param strict_model_query True to fail-loud with `ModelNotLoadedError` when `?model=X` is not currently loaded.
        @return State with the active profile, the model switch, per-model capabilities and loaded models.
        @throws ModelNotLoadedError When `strict_model_query` is True and `?model=X` does not match any loaded model.
        """
        switch = context["switch"]
        engine = context.get("_root_engine", context["engine"])
        if isinstance(engine, MultiEngineRouter):
            modelo = (context.get("query") or {}).get("model")
            state = engine.estado_publico(modelo, estrito=strict_model_query)
        else:
            state = engine.state()
            state["capabilities"] = self._capabilities if self._capabilities is not None else public_capabilities(engine)
        state["active_profile"] = switch.active_profile(self._single_model_profile_state(state))
        state["model_switch"] = switch.switch_state(state)
        return state

    def state(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/state`: engine state, live throughput, token totals and metrics snapshot."""
        try:
            public_state = self._public_state(context, strict_model_query=True)
        except ModelNotLoadedError as error:
            return _json(404, {"error": str(error)})
        registry = context["registry"]
        measures = {"live_throughput": context["throughput_sampler"].snapshot_view(), "token_ratio": registry.token_ratio(),
                    "snapshot": registry.snapshot()}
        return _json(200, {**public_state, **measures})

    def metrics(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/metrics`: one SSE event per interval, until the client, its session or the server ends."""
        wanted = (context.get("query") or {}).get("model")
        if isinstance(wanted, str) and wanted.strip():
            try:
                self._public_state(context, strict_model_query=True)
            except ModelNotLoadedError as error:
                return _json(404, {"error": str(error)})
        registry, sampler = context["registry"], context["throughput_sampler"]

        def blocks() -> Iterator[str]:
            """Produce the events of the stream."""
            with context["follow_streams"].subscribe() as end_signal:
                while context["still_authenticated"]():
                    data = {"snapshot": registry.snapshot(), "token_ratio": registry.token_ratio(),
                            "uptime_s": time.monotonic() - self._started,
                            "live_throughput": sampler.snapshot_view()}
                    if self._system_sources is not None:
                        data["system_sources"] = self._system_sources()
                    data["state"] = self._public_state(context, strict_model_query=False)
                    yield f"event: metrics\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    if end_signal.wait(self._interval_s):
                        yield FOLLOW_END_BLOCK
                        return

        return {"status": 200, "headers": {}, "sse": blocks()}

    def history(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/history?window=1h`: aggregated history of a window."""
        window = context["query"].get("window", "1h")
        if window not in HISTORY_WINDOWS:
            return _json(400, {"error": f"invalid window: {window}; use {', '.join(HISTORY_WINDOWS)}"})
        return _json(200, context["registry"].history(window))

    def requests(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/requests?limit=50`: last recorded requests (1 to 1000)."""
        text = context["query"].get("limit", "50")
        if not re.fullmatch(r"[0-9]{1,4}", text) or not 1 <= int(text) <= 1000:
            return _json(400, {"error": f"invalid limit: {text}; use 1 to 1000"})
        return _json(200, context["registry"].requests(int(text)))

    def extract_attachment(self, context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/attachments/extract`: text of a file attached in the chat."""
        try:
            result = attachments.extract_attachment(context["body"])
        except attachments.AttachmentError as error:
            return _json(error.status, {"error": error.message})
        return _json(200, result)

    def models(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/models`: model catalog, active profile and current switch."""
        switch, state = context["switch"], context["engine"].state()
        profile_state = self._single_model_profile_state(state)
        body = {"active_model": state["active_model"]["id"], "active_profile": switch.active_profile(profile_state),
                "models": switch.catalog(state), "switch": switch.switch_state(state),
                "switch_enabled": bool(switch.enabled), "switch_timeout_s": switch.timeout_s}
        return _json(200, body)

    def switch_state(self, context: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/model/switch`: current or last model switch."""
        body = context["switch"].switch_state(context["engine"].state())
        return _json(200, body)

    def switch_model(self, context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/model/switch`: start a switch (202), or say the target is already active (200)."""
        refusal = local_request_refusal(context, "switch models")
        if refusal is not None:
            return refusal
        if not isinstance(context["body"], dict):
            return _json(400, {"error": "the JSON body must be an object with model"})
        try:
            status, body = context["switch"].request_switch(context["body"])
        except ModelSwitchError as error:
            return _json(error.status, {"error": error.message})
        return _json(status, body)

    def load_model(self, context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/model/load`: hot-load a cataloged model in-process on `MultiEngineRouter`."""
        refusal = local_request_refusal(context, "load a model")
        if refusal is not None:
            return refusal
        body = context["body"]
        if not isinstance(body, dict) or not isinstance(body.get("model"), str) or not body["model"].strip():
            return _json(400, {"error": "the JSON body must be an object with a non-empty model string"})
        evict_lru = body.get("evict_lru", True)
        start_session = body.get("start_session", False)
        if not isinstance(evict_lru, bool) or not isinstance(start_session, bool):
            return _json(400, {"error": "evict_lru and start_session must be booleans"})
        engine = context["engine"]
        load_fn = getattr(engine, "load_model", None)
        if not callable(load_fn):
            return _json(501, {"error": "in-process model hot-loading requires MultiEngineRouter"})
        try:
            result = dict(load_fn(body["model"], evict_lru=evict_lru, start_session=start_session))
            if "capabilities" not in result and hasattr(engine, "resolve_engine"):
                try:
                    resolved = engine.resolve_engine(result["model"], auto_load=False)
                except TypeError:
                    resolved = engine.resolve_engine(result["model"])
                result["capabilities"] = public_capabilities(resolved)
        except ModelNotLoadedError as error:
            return _json(404, {"error": str(error)})
        except (ServerStopping, ModelSwitchInProgress) as error:
            return _json(503, {"error": str(error)})
        except (ModelLoadError, ModelSwitchError) as error:
            return _json(error.status, {"error": error.message})

        if start_session:
            engine_start = result.get("engine_start") if isinstance(result.get("engine_start"), dict) else {}
            phase = engine_start.get("phase")
            if phase not in ACCEPTED_START_PHASES:
                status = 503 if phase == "switch_in_progress" else 500
                result["loaded"] = True
                result["session_started"] = False
                result["error"] = (
                    engine_start.get("error")
                    or engine_start.get("reason")
                    or f"engine start ended in phase {phase}"
                )
                return _json(status, result)
            result["session_started"] = True
        return _json(200, result)

    def unload_model(self, context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/model/unload`: unload an idle co-resident model in-process on `MultiEngineRouter`."""
        refusal = local_request_refusal(context, "unload a model")
        if refusal is not None:
            return refusal
        body = context["body"]
        if not isinstance(body, dict) or not isinstance(body.get("model"), str) or not body["model"].strip():
            return _json(400, {"error": "the JSON body must be an object with a non-empty model string"})
        engine = context["engine"]
        unload_fn = getattr(engine, "unload_model", None)
        if not callable(unload_fn):
            return _json(501, {"error": "in-process model unloading requires MultiEngineRouter"})
        try:
            result = unload_fn(body["model"])
        except (ServerStopping, ModelSwitchInProgress) as error:
            return _json(503, {"error": str(error)})
        except (ModelLoadError, ModelSwitchError) as error:
            return _json(error.status, {"error": error.message})
        return _json(200, result)

    def start_engine(self, context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/engine/start`: open the engine session before the first request."""
        refusal = local_request_refusal(context, "start the engine")
        if refusal is not None:
            return refusal
        target_engine = context["engine"]
        body_in = context.get("body")
        result: dict[str, Any] | None = None
        if isinstance(body_in, dict) and "model" in body_in and body_in["model"] is not None:
            if not isinstance(body_in["model"], str) or not body_in["model"].strip():
                return _json(400, {"error": "model must be a non-empty string"})
            requested_model = body_in["model"]
            if isinstance(target_engine, MultiEngineRouter):
                try:
                    with target_engine.resolve_leased_engine(requested_model) as leased_queue:
                        result = leased_queue.start_engine()
                except ModelNotLoadedError as error:
                    return _json(404, {"error": str(error)})
                except (ServerStopping, ModelSwitchInProgress) as error:
                    return _json(503, {"error": str(error)})
                except (ModelLoadError, ModelSwitchError) as error:
                    return _json(error.status, {"error": error.message})
            elif hasattr(target_engine, "resolve_engine"):
                try:
                    target_engine = target_engine.resolve_engine(requested_model)
                except ModelNotLoadedError as error:
                    return _json(404, {"error": str(error)})
                except (ServerStopping, ModelSwitchInProgress) as error:
                    return _json(503, {"error": str(error)})
                except (ModelLoadError, ModelSwitchError) as error:
                    return _json(error.status, {"error": error.message})
        if result is None:
            result = target_engine.start_engine()
        phase = result.get("phase")
        status = 200 if phase in ACCEPTED_START_PHASES else 503 if phase == "switch_in_progress" else 500
        body: dict[str, Any] = {"engine_start": result}
        if status != 200:
            body["error"] = result.get("error") or result.get("reason") or f"engine start ended in phase {phase}"
        return _json(status, body)

    def register_routes(self, routes: Routes) -> None:
        """Register the routes.

        @param routes Route table.
        """
        for method, path, function in (
                ("GET", "/api/state", self.state), ("GET", "/api/metrics", self.metrics),
                ("GET", "/api/history", self.history), ("GET", "/api/requests", self.requests),
                ("POST", "/api/attachments/extract", self.extract_attachment), ("GET", "/api/models", self.models),
                ("GET", "/api/model/switch", self.switch_state), ("POST", "/api/model/switch", self.switch_model),
                ("POST", "/api/model/load", self.load_model), ("POST", "/api/model/unload", self.unload_model),
                ("POST", "/api/engine/start", self.start_engine)):
            routes.register(method, path, function)


def register_session_routes(routes: Routes, policy: Policy, sessions: Callable[[], Sessions]) -> None:
    """Register the browser session routes.

    @param routes Route table.
    @param policy Exposure policy, which has the token.
    @param sessions Function that returns the sessions of the server.
    """

    def open(context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/session`: exchange the token for a session cookie."""
        if context["headers"].get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return _json(415, {"error": "Content-Type must be application/json"})
        if not policy.token:
            return _json(404, {"error": "this server has no token configured"})
        body = context["body"]
        token = body.get("token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not policy.token_matches(token.strip()):
            time.sleep(WRONG_TOKEN_DELAY_S)
            return _json(401, {"error": "invalid token"})
        return {"status": 204, "headers": {"Set-Cookie": sessions().open(), "Cache-Control": "no-store"},
                "bytes": b""}

    def close(context: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/session/logout`: close the session and remove the cookie."""
        cookie = sessions().close(context["headers"].get("cookie"))
        return {"status": 204, "headers": {"Set-Cookie": cookie, "Cache-Control": "no-store"}, "bytes": b""}

    routes.register("POST", SESSION_ROUTE, open)
    routes.register("POST", SESSION_END_ROUTE, close)


def create_server(address: str, port: int, *, engine, registry, switch: SwitchController, brand: Brand,
                  policy: Policy, quiet: bool = False, system_sources: Callable[[], dict] | None = None,
                  metrics_interval_s: float = 1.0, ui_folder: str = DEFAULT_UI_FOLDER,
                  auto_load_lru: bool | None = None) -> InferenceServer:
    """Assemble a server ready for `serve_forever`.

    @param address Listen address.
    @param port TCP port.
    @param engine Engine (raw `Engine`, `MultiplexedQueue`, or `MultiEngineRouter`).
    @param registry Metrics registry.
    @param switch Switch controller.
    @param brand Brand.
    @param policy Exposure policy, already validated for `address`.
    @param quiet Turns the access log off.
    @param system_sources Function that describes the metric sources, or None.
    @param metrics_interval_s Interval between events of `/api/metrics`.
    @param ui_folder Folder of the web pages.
    @param auto_load_lru Optional override for `--auto-load-lru` when `engine` is a `MultiEngineRouter`.
    @return Server with every route registered.
    """
    from ..translators import anthropic, openai, responses

    politicas_ferramentas()
    if auto_load_lru is True and not isinstance(engine, MultiEngineRouter):
        raise ValueError("auto_load_lru=True requires a MultiEngineRouter engine instance.")

    queue: MultiplexedQueue | MultiEngineRouter
    if isinstance(engine, MultiEngineRouter):
        engine.bind_registry(registry)
        if auto_load_lru is not None:
            engine.set_auto_load_lru(bool(auto_load_lru))
        queue = engine
    elif isinstance(engine, MultiplexedQueue):
        engine.bind_registry(registry)
        queue = engine
    else:
        queue = MultiplexedQueue(engine, registry)
    routes = Routes()
    openai.register_routes(routes)
    responses.register_routes(routes)
    anthropic.register_routes(routes)
    APIRoutes(queue, system_sources, metrics_interval_s).register_routes(routes)
    WebPages(brand, bool(policy.token), ui_folder).register_routes(routes)
    server: InferenceServer
    register_session_routes(routes, policy, lambda: server.sessions)
    server = InferenceServer(address, port, engine=queue, registry=registry, routes=routes, switch=switch, brand=brand,
                             policy=policy, quiet=quiet)
    return server
