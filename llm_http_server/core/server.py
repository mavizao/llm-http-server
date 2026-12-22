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
from ..contract import ControladorTroca, ErroTrocaModelo, Estado, Marca
from ..metrics.live_throughput import AmostradorVazao
from . import attachments, public_api
from .queue import FilaMultiplexada
from .routes import Rotas
from .security import METODOS_MUTAVEIS, ROTA_FIM_SESSAO, ROTA_SESSAO, Politica, Sessoes
from .static import PASTA_UI_PADRAO, PaginasWeb
from .streams import BLOCO_FIM_ACOMPANHAMENTO, FluxosAcompanhamento

LIMITE_CORPO_BYTES = 64 * 1024 * 1024
LIMITE_CORPO_PUBLICO_BYTES = 64 * 1024
"""Body limit of the routes that need no token: the pages, `/health` and the login."""
PRAZO_PEDIDO_S = 60.0
"""Time for a request to arrive whole, counted from its first byte or, when it was sent ahead, from the end of the
previous response; also the idle time of an open connection."""
PRAZO_ESCRITA_S = 60.0
"""Time for a client to take each piece of a response."""
MAXIMO_CONEXOES = 256
JANELAS_HISTORICO = ("15m", "1h", "6h", "24h", "7d", "30d")
FASES_PARTIDA_ACEITAS = ("ready", "not_applicable", "deferred")
"""Phases of `iniciar_motor` answered with 200. `switch_in_progress` answers 503 and `failed` answers 500."""
CABECALHOS_CORS_PERMITIDOS = ("Content-Type, Authorization, X-API-Key, Anthropic-Version, Anthropic-Beta, "
                              "OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version")
ERROS_DESCONEXAO = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
ERROS_ESCRITA = (*ERROS_DESCONEXAO, TimeoutError)
ATRASO_ENCERRAMENTO_S = 0.5
"""Time between a stop asked by a route and the stop itself, for its response to reach the client."""
PRAZO_FIM_ACOMPANHAMENTO_S = 5.0
PRAZO_ENCERRAMENTO_S = 30.0
"""Time given to the running responses when the server stops."""
PRAZO_INTERRUPCAO_S = 2.0
"""Time for the responses cut at the deadline to send their error."""
ATRASO_TOKEN_ERRADO_S = 0.5


class ErroCorpoHTTP(ValueError):
    """The request body cannot be read. Carries the HTTP status (400, 408, 413 or 501)."""

    def __init__(self, status: int, mensagem: str) -> None:
        """Store the status and the message.

        @param status HTTP status.
        @param mensagem English message.
        """
        super().__init__(mensagem)
        self.status = status


def corpo_erro(caminho: str, status: int, mensagem: str) -> dict[str, Any]:
    """Build the JSON body of a core error in the format of the API of the path.

    @param caminho Path of the request.
    @param status HTTP status.
    @param mensagem English message.
    @return Anthropic body for `/v1/messages`, OpenAI body for the rest of `/v1/`, `{"error": text}` otherwise.
    """
    if caminho.startswith("/v1/messages"):
        tipos = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                 404: "not_found_error", 405: "invalid_request_error", 413: "request_too_large"}
        return {"type": "error", "error": {"type": tipos.get(status, "api_error"), "message": mensagem}}
    if caminho.startswith("/v1/"):
        tipos = {401: "authentication_error", 403: "permission_error"}
        tipo = "server_error" if status >= 500 else tipos.get(status, "invalid_request_error")
        return {"error": {"message": mensagem, "type": tipo, "param": None, "code": None}}
    return {"error": mensagem}


def bloco_sse_erro(caminho: str, mensagem: str) -> str:
    """Build the SSE block of a route that fails in the middle of the stream.

    @param caminho Path of the request.
    @param mensagem English message.
    @return Complete block: `event: error` for Anthropic, plain `data:` for the others.
    """
    corpo = json.dumps(corpo_erro(caminho, 500, mensagem), ensure_ascii=False)
    evento = "event: error\n" if caminho.startswith("/v1/messages") else ""
    return f"{evento}data: {corpo}\n\n"


def _utf8(texto: str) -> bytes:
    """Encode a response. A lone surrogate, which JSON lets a client send, becomes `?`."""
    return texto.encode("utf-8", errors="replace")


def _conexao_encerrada(conexao: socket.socket) -> bool:
    """Say whether the other side closed a connection, without waiting and without taking its bytes.

    @param conexao Accepted socket.
    @return True only when the connection ended. A failure of the check itself is not the end of the connection.
    @llmdoc Opens no file descriptor, so it also works when the process has none left. On Linux the end is seen even
            behind bytes of a next request; elsewhere those bytes hide it.
    """
    try:
        if hasattr(select, "poll"):
            fim = getattr(select, "POLLRDHUP", 0)
            consulta = select.poll()
            consulta.register(conexao, select.POLLIN | fim)
            eventos = consulta.poll(0)
            if not eventos:
                return False
            if eventos[0][1] & (fim | select.POLLHUP | select.POLLERR):
                return True
        elif not select.select([conexao], [], [], 0)[0]:
            return False
        return conexao.recv(1, socket.MSG_PEEK) == b""
    except ERROS_DESCONEXAO:
        return True
    except (OSError, ValueError):
        return False


class _LeituraComPrazo(io.RawIOBase):
    """Input of a connection with a deadline for the whole request, not for each read.

    @llmdoc A client that sends one byte at a time cannot hold the thread. An idle connection that reaches the deadline
            ends as if the client had closed it.
    """

    def __init__(self, conexao: socket.socket) -> None:
        """Wrap a connection, whose own timeout stays as the write deadline.

        @param conexao Accepted socket.
        """
        super().__init__()
        self._conexao = conexao
        self.so_guardado = False
        """While True, nothing is read from the socket: only what the buffer above already holds is available."""
        self.reiniciar(True)

    def readable(self) -> bool:
        """Say that this object can be read."""
        return True

    def reiniciar(self, ociosa: bool) -> None:
        """Start the deadline of the next request.

        @param ociosa True when no byte of it has arrived, so its first byte starts the deadline again.
        """
        self._ociosa = ociosa
        self._limite = time.monotonic() + PRAZO_PEDIDO_S

    def readinto(self, destino: Any) -> int | None:
        """Read what is available.

        @param destino Buffer.
        @return Bytes read; 0 at the end of the input or of the idle time; None with `so_guardado`.
        @throws TimeoutError The request did not arrive whole in PRAZO_PEDIDO_S.
        """
        if self.so_guardado:
            return None
        resta = self._limite - time.monotonic()
        try:
            if resta <= 0:
                raise TimeoutError("request deadline")
            self._conexao.settimeout(resta)
            try:
                lidos = self._conexao.recv_into(destino)
            finally:
                self._conexao.settimeout(PRAZO_ESCRITA_S)
        except TimeoutError:
            if self._ociosa:
                return 0
            raise
        if self._ociosa and lidos:
            self._ociosa = False
            self._limite = time.monotonic() + PRAZO_PEDIDO_S
        return lidos


def _json(status: int, corpo: Any) -> dict[str, Any]:
    """Build a JSON route response."""
    return {"status": status, "cabecalhos": {}, "json": corpo}


class ManipuladorHTTP(BaseHTTPRequestHandler):
    """Handles the requests of one connection."""

    protocol_version = "HTTP/1.1"
    server_version = f"llm-http-server/{__version__}"
    sys_version = ""
    server: "ServidorInferencia"

    def log_message(self, formato: str, *argumentos: Any) -> None:
        """Write an access log line, unless the server is quiet."""
        if not self.server.silencioso:
            super().log_message(formato, *argumentos)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        """Log the request line without the query, which may carry data of the client."""
        self.log_message('"%s" %s %s', re.sub(r"\?\S*", "", self.requestline), getattr(code, "value", code), size)

    def setup(self) -> None:
        """Prepare the connection with its deadlines."""
        super().setup()
        self.connection.settimeout(PRAZO_ESCRITA_S)
        self._leitura = _LeituraComPrazo(self.connection)
        self._desistencia = False
        self.rfile.close()
        self.rfile = io.BufferedReader(self._leitura)

    def handle_one_request(self) -> None:
        """Handle the next request of the connection, with a new deadline."""
        self._leitura.so_guardado = True
        guardado = self.rfile.peek(1)
        self._leitura.so_guardado = False
        self._leitura.reiniciar(ociosa=not guardado)
        super().handle_one_request()

    def do_GET(self) -> None:
        """Handle a GET request."""
        self._despachar()

    def do_POST(self) -> None:
        """Handle a POST request."""
        self._despachar()

    def do_PUT(self) -> None:
        """Handle a PUT request (no route uses it: 404 or 405)."""
        self._despachar()

    def do_DELETE(self) -> None:
        """Handle a DELETE request (no route uses it: 404 or 405)."""
        self._despachar()

    def do_OPTIONS(self) -> None:
        """Answer a CORS preflight.

        @llmdoc A preflight has no body. One that announces a body ends the connection, so its bytes are never read as
                the next request.
        """
        if (self.headers.get("Transfer-Encoding") is not None
                or any(valor.strip() != "0" for valor in self.headers.get_all("Content-Length") or [])):
            self.close_connection = True
        if not self.server.politica.host_autorizado(self.headers.get("Host")):
            self._recusar(urlsplit(self.path).path or "/", 403, "Host header not allowed")
            return
        self.send_response(204)
        self._enviar_cors()
        if self.server.politica.origem_autorizada(self.headers.get("Origin")):
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            pedidos = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers", pedidos or CABECALHOS_CORS_PERMITIDOS)
            self.send_header("Access-Control-Max-Age", "600")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", "0")
        try:
            self.end_headers()
        except ERROS_ESCRITA:
            self.close_connection = True

    def _enviar_cors(self) -> None:
        """Add the CORS headers when the origin is accepted."""
        origem = self.headers.get("Origin")
        if self.server.politica.origem_autorizada(origem):
            self.send_header("Access-Control-Allow-Origin", origem)
            self.send_header("Vary", "Origin")

    def _recusar(self, caminho: str, status: int, mensagem: str, cabecalhos: dict[str, str] | None = None) -> None:
        """Answer an error before the body is read, which ends the connection.

        @param caminho Path of the request.
        @param status HTTP status.
        @param mensagem English message.
        @param cabecalhos Extra headers.
        """
        self.close_connection = True
        self._escrever_json(status, dict(cabecalhos or {}, Connection="close"), corpo_erro(caminho, status, mensagem))

    def _autenticado(self) -> bool:
        """Say whether the request carries the token or an open session (always true without a token)."""
        politica = self.server.politica
        return (not politica.token
                or politica.cabecalhos_conferem(self.headers.get("Authorization"), self.headers.get("X-API-Key"))
                or self.server.sessoes.valida(self.headers.get("Cookie")))

    def _ler_corpo(self, limite: int) -> bytes:
        """Read the request body with strict framing (RFC 9112, sections 6 and 7.1).

        @param limite Largest body accepted, in bytes.
        @return Body bytes, empty when there is none.
        @throws ErroCorpoHTTP 400 for bad syntax, conflicting headers or a truncated body, 413 above the limit, 501 for
                an unsupported transfer coding.
        """
        codificacoes = [parte.strip(" \t").lower() for valor in self.headers.get_all("Transfer-Encoding") or []
                        for parte in valor.split(",")]
        tamanhos = [parte.strip(" \t") for valor in self.headers.get_all("Content-Length") or []
                    for parte in valor.split(",")]
        if codificacoes:
            if tamanhos:
                raise ErroCorpoHTTP(400, "conflicting Transfer-Encoding and Content-Length headers")
            if "" in codificacoes or "chunked" in codificacoes[:-1]:
                raise ErroCorpoHTTP(400, "invalid Transfer-Encoding header")
            if codificacoes != ["chunked"]:
                raise ErroCorpoHTTP(501, f"unsupported Transfer-Encoding: {', '.join(codificacoes)}")
            return self._ler_blocos(limite)
        if not tamanhos:
            return b""
        if not all(re.fullmatch(r"[0-9]+", t) for t in tamanhos):
            raise ErroCorpoHTTP(400, "invalid Content-Length header")
        # Compared as text first: Python refuses to convert a very long number.
        normais = {t.lstrip("0") or "0" for t in tamanhos}
        if len(normais) != 1:
            raise ErroCorpoHTTP(400, "conflicting Content-Length headers")
        normal = normais.pop()
        tamanho = int(normal) if len(normal) <= len(str(limite)) else limite + 1
        if tamanho > limite:
            raise ErroCorpoHTTP(413, "request body too large")
        corpo = self.rfile.read(tamanho) if tamanho else b""
        if len(corpo) != tamanho:
            raise ErroCorpoHTTP(400, "incomplete request body")
        return corpo

    def _ler_blocos(self, limite: int) -> bytes:
        """Read a `chunked` body.

        @param limite Largest body accepted, in bytes.
        @return Body bytes.
        @throws ErroCorpoHTTP 400 for bad framing, 413 above the limit.
        """
        corpo = bytearray()
        while True:
            linha = self.rfile.readline(1024)
            tamanho_texto = linha.split(b";", 1)[0].strip(b" \t\r\n")
            if not linha.endswith(b"\r\n") or not re.fullmatch(rb"[0-9a-fA-F]+", tamanho_texto):
                raise ErroCorpoHTTP(400, "invalid chunk size")
            tamanho = int(tamanho_texto, 16)
            if tamanho == 0:
                while (final := self.rfile.readline(1024)) != b"\r\n":
                    if not final.endswith(b"\r\n"):
                        raise ErroCorpoHTTP(400, "invalid chunk trailer")
                return bytes(corpo)
            if len(corpo) + tamanho > limite:
                raise ErroCorpoHTTP(413, "request body too large")
            dados = self.rfile.read(tamanho)
            if len(dados) != tamanho:
                raise ErroCorpoHTTP(400, "incomplete chunk data")
            if self.rfile.readline(1024) != b"\r\n":
                raise ErroCorpoHTTP(400, "missing CRLF after chunk data")
            corpo += dados

    def _despachar(self) -> None:
        """Check the request, call its route and write the response.

        @llmdoc An exception of the route becomes a 500 in the format of the API, with the traceback in stderr.
        """
        partes = urlsplit(self.path)
        caminho = partes.path or "/"
        servidor, politica = self.server, self.server.politica
        if not politica.host_autorizado(self.headers.get("Host")):
            self._recusar(caminho, 403, "Host header not allowed")
            return
        origem = self.headers.get("Origin")
        if self.command in METODOS_MUTAVEIS and origem is not None and not politica.origem_autorizada(origem):
            self._recusar(caminho, 403, "origin not allowed")
            return
        autenticado = self._autenticado()
        if politica.exige_token(caminho) and not autenticado:
            self._recusar(caminho, 401, "authentication required: send Authorization: Bearer <token> or X-API-Key",
                          {"WWW-Authenticate": "Bearer"})
            return
        try:
            grande = caminho.startswith(("/v1/", "/api/")) and caminho != ROTA_SESSAO
            corpo_cru = self._ler_corpo(LIMITE_CORPO_BYTES if grande else LIMITE_CORPO_PUBLICO_BYTES)
        except ErroCorpoHTTP as erro:
            self._recusar(caminho, erro.status, f"unreadable request body: {erro}")
            return
        except TimeoutError:
            self._recusar(caminho, 408, f"the request did not arrive within {PRAZO_PEDIDO_S:.0f} seconds")
            return
        except ERROS_DESCONEXAO:
            self.close_connection = True
            return
        funcao, existe = servidor.rotas.resolver(self.command, caminho)
        if funcao is None:
            if existe:
                self._escrever_json(405, {"Allow": ", ".join(servidor.rotas.metodos(caminho))},
                                    corpo_erro(caminho, 405, f"method {self.command} not allowed on {caminho}"))
            else:
                self._escrever_json(404, {}, corpo_erro(caminho, 404, f"no such route: {self.command} {caminho}"))
            return
        corpo = None
        if corpo_cru.strip():
            try:
                corpo = json.loads(corpo_cru.decode("utf-8"))
            except (ValueError, RecursionError) as erro:  # ValueError covers bad UTF-8, bad JSON and huge integers
                self._escrever_json(400, {}, corpo_erro(caminho, 400, f"invalid JSON body: {erro}"))
                return
        contexto = {
            "corpo": corpo, "cabecalhos": {chave.lower(): valor for chave, valor in self.headers.items()},
            "consulta": {c: v[-1] for c, v in parse_qs(partes.query, keep_blank_values=True).items()},
            "motor": servidor.motor, "registro": servidor.registro, "troca": servidor.troca, "marca": servidor.marca,
            "amostrador_vazao": servidor.amostrador_vazao, "acompanhamentos": servidor.acompanhamentos,
            "origem_autorizada": politica.origem_autorizada, "autenticado": autenticado, "metodo": self.command,
            "caminho": caminho, "ainda_autenticado": self._autenticado,
            "cliente_desconectou": self._cliente_desconectou,
        }
        with servidor.atendimento():
            self._atender(funcao, contexto, caminho)

    def _cliente_desconectou(self) -> bool:
        """Say whether the client closed the connection. Once true, it stays true and no response is written.

        @llmdoc A client that closes only its sending side counts as gone, as in the common reverse proxies.
        """
        self._desistencia = self._desistencia or _conexao_encerrada(self.connection)
        return self._desistencia

    def _atender(self, funcao: Callable[[dict], dict], contexto: dict[str, Any], caminho: str) -> None:
        """Call a route and write its response.

        @param funcao Route.
        @param contexto Request context.
        @param caminho Path of the request.
        """
        try:
            resposta = funcao(contexto)
            status, cabecalhos = resposta["status"], resposta.get("cabecalhos") or {}
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._escrever_json(500, {}, corpo_erro(caminho, 500, "internal server error"))
            return
        if self._desistencia:  # nobody is left to read the response
            self.close_connection = True
            self.log_request(499)
            return
        if "sse" in resposta:
            self._escrever_sse(status, cabecalhos, resposta["sse"], caminho)
        elif "bytes" in resposta:
            self._escrever_bytes(status, cabecalhos, resposta["bytes"])
        else:
            self._escrever_json(status, cabecalhos, resposta.get("json"))

    def _escrever_bytes(self, status: int, cabecalhos: dict[str, str], conteudo: bytes) -> None:
        """Write a response with `Content-Length`. A client that disconnected is ignored.

        @param status HTTP status.
        @param cabecalhos Headers of the route.
        @param conteudo Body.
        """
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                self.send_header(chave, str(valor))
            self._enviar_cors()
            if status != 204:
                self.send_header("Content-Length", str(len(conteudo)))
            self.end_headers()
            self.wfile.write(conteudo)
        except ERROS_ESCRITA:
            self.close_connection = True

    def _escrever_json(self, status: int, cabecalhos: dict[str, str], objeto: Any) -> None:
        """Write a JSON response, logging the kind of an error.

        @param status HTTP status.
        @param cabecalhos Headers of the route.
        @param objeto Serializable object.
        @llmdoc The log has the path without the query and the type or code of the error, never text of the client.
        """
        if status >= 400 and isinstance(objeto, dict) and objeto.get("error"):
            erro = objeto["error"]
            tipo = (erro.get("type") or erro.get("code") or "error") if isinstance(erro, dict) else "api_error"
            self.log_message("HTTP %d %s %s -> %s", status, self.command, self.path.split("?", 1)[0],
                             re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(tipo))[:80])
        cabecalhos = {"Content-Type": "application/json; charset=utf-8", **cabecalhos}
        self._escrever_bytes(status, cabecalhos, _utf8(json.dumps(objeto, ensure_ascii=False)))

    def _escrever_sse(self, status: int, cabecalhos: dict[str, str], blocos: Iterator[str], caminho: str) -> None:
        """Write an SSE stream, sending each block as soon as the route produces it.

        @param status HTTP status.
        @param cabecalhos Headers of the route.
        @param blocos Complete SSE blocks.
        @param caminho Path of the request, for the format of an error in the middle of the stream.
        @llmdoc The route iterator is always closed, which closes the generation and releases the slot.
        """
        self.close_connection = True
        try:
            self.send_response(status)
            for chave, valor in cabecalhos.items():
                if chave.lower() not in ("content-length", "content-type"):
                    self.send_header(chave, str(valor))
            for chave, valor in (("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-cache"),
                                 ("X-Accel-Buffering", "no"), ("Connection", "close")):
                self.send_header(chave, valor)
            self._enviar_cors()
            self.end_headers()
            self.wfile.flush()
            blocos = iter(blocos)
            while True:
                try:
                    bloco = next(blocos)
                except StopIteration:
                    break
                except Exception as erro:  # of the route, even when it looks like a disconnection
                    traceback.print_exc(file=sys.stderr)
                    self.wfile.write(_utf8(bloco_sse_erro(caminho, f"internal error in the stream: {erro}")))
                    break
                self.wfile.write(_utf8(bloco))
        except ERROS_ESCRITA:
            pass
        finally:
            fechar = getattr(blocos, "close", None)
            if fechar is not None:
                fechar()


class ServidorInferencia(ThreadingHTTPServer):
    """HTTP server with the shared objects of the routes.

    @llmdoc Implements `contract.ControleServidor`. On Windows `SO_REUSEADDR` is off: there it would let two servers
            listen on the same port.
    """

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(self, endereco: str, porta: int, *, motor: FilaMultiplexada, registro, rotas: Rotas,
                 troca: ControladorTroca, marca: Marca, politica: Politica, silencioso: bool = False) -> None:
        """Open the socket and connect the shared objects.

        @param endereco Listen address, already accepted by the policy.
        @param porta TCP port; 0 picks a free one.
        @param motor Queue in front of the engine.
        @param registro Metrics registry.
        @param rotas Route table.
        @param troca Switch controller.
        @param marca Brand.
        @param politica Exposure policy.
        @param silencioso Turns the access log off.
        @throws OSError The port is in use.
        """
        if ":" in endereco:
            self.address_family = socket.AF_INET6
        self.motor = motor
        self.registro = registro
        self.rotas = rotas
        self.troca = troca
        self.marca = marca
        self.politica = politica
        self.silencioso = silencioso
        self.codigo_saida = 0
        self.acompanhamentos = FluxosAcompanhamento()
        self.amostrador_vazao = AmostradorVazao(motor.estado)
        self._conexoes = threading.BoundedSemaphore(MAXIMO_CONEXOES)
        self._atendimentos = 0
        self._fim_atendimento = threading.Condition()
        super().__init__((endereco, porta), ManipuladorHTTP)
        self.sessoes = Sessoes(marca.prefixo_armazenamento, self.server_address[1])
        motor.definir_dica_contexto(troca.dica_contexto)
        motor.definir_ao_concluir(self.amostrador_vazao.registrar_conclusao)
        troca.vincular(self)
        self.amostrador_vazao.iniciar()

    # Connections and responses in progress.

    def process_request(self, request: Any, client_address: Any) -> None:
        """Start the thread of a connection, or refuse it above MAXIMO_CONEXOES.

        @param request Accepted socket.
        @param client_address Client address.
        """
        if not self._conexoes.acquire(blocking=False):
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
            self._conexoes.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        """Handle a connection and give its place back.

        @param request Accepted socket.
        @param client_address Client address.
        """
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conexoes.release()

    @contextmanager
    def atendimento(self) -> Iterator[None]:
        """Count a response in progress while the `with` block lasts, for the stop to wait for it."""
        with self._fim_atendimento:
            self._atendimentos += 1
        try:
            yield
        finally:
            with self._fim_atendimento:
                self._atendimentos -= 1
                self._fim_atendimento.notify_all()

    def _aguardar_atendimentos(self, prazo_s: float) -> bool:
        """Wait for every response in progress.

        @param prazo_s Longest wait, in seconds.
        @return True when none is left.
        """
        with self._fim_atendimento:
            return self._fim_atendimento.wait_for(lambda: self._atendimentos == 0, timeout=max(0.0, prazo_s))

    # contract.ControleServidor

    def estado(self) -> Estado:
        """Return the engine state with the queue."""
        return self.motor.estado()

    def reservar_troca(self) -> bool:
        """Block new generations when the queue is idle."""
        return self.motor.reservar_troca()

    def liberar_troca(self) -> None:
        """Accept generations again."""
        self.motor.liberar_troca()

    def encerrar(self, codigo_saida: int) -> None:
        """Stop the server shortly after this call, with an exit code.

        @param codigo_saida Code returned by `llm_http_server.app.executar`.
        """
        self.codigo_saida = codigo_saida
        temporizador = threading.Timer(ATRASO_ENCERRAMENTO_S, self.parar)
        temporizador.daemon = True
        temporizador.start()

    def escoar(self) -> None:
        """End the follow streams, refuse new generations and wait for the responses in progress.

        @llmdoc At PRAZO_ENCERRAMENTO_S the generations still running end with an error the client can retry.
        """
        limite = time.monotonic() + PRAZO_ENCERRAMENTO_S
        self.motor.fechar_entrada()
        self.acompanhamentos.encerrar(PRAZO_FIM_ACOMPANHAMENTO_S)
        if self._aguardar_atendimentos(0):
            return
        print(f"{self.marca.nome}: stopping; waiting up to {PRAZO_ENCERRAMENTO_S:.0f} s for the responses in progress",
              flush=True)
        if not self._aguardar_atendimentos(limite - time.monotonic()):
            self.motor.interromper()
            self._aguardar_atendimentos(PRAZO_INTERRUPCAO_S)

    def parar(self) -> None:
        """Wait for the responses in progress and stop accepting connections.

        @llmdoc Never call it from the thread of `serve_forever`, which it waits for.
        """
        self.escoar()
        self.shutdown()

    def server_close(self) -> None:
        """Close the socket and stop the throughput sampler."""
        try:
            super().server_close()
        finally:
            self.amostrador_vazao.parar()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Log an unexpected connection error; a client that disconnected is not one."""
        if not isinstance(sys.exc_info()[1], ERROS_ESCRITA):
            super().handle_error(request, client_address)


def recusa_solicitacao_local(contexto: dict[str, Any], acao: str) -> dict[str, Any] | None:
    """Extra guards of the routes that change the engine.

    @param contexto Request context.
    @param acao Action, in English, for the message.
    @return 403 or 415 response, or None when the request may go on.
    @llmdoc Besides the origin, already checked, it asks for a header that a form or a `no-cors` request of another site
            cannot send.
    """
    cabecalhos = contexto["cabecalhos"]
    if cabecalhos.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return _json(403, {"error": "cross-site request refused"})
    if cabecalhos.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return _json(415, {"error": "Content-Type must be application/json"})
    if cabecalhos.get("x-solicitacao-local", "").strip() != "1":
        return _json(403, {"error": f"the X-Solicitacao-Local: 1 header is required to {acao}"})
    return None


class RotasAPI:
    """Routes of `/api/*`, used by the dashboard and the chat."""

    def __init__(self, motor: FilaMultiplexada, fontes_sistema: Callable[[], dict] | None = None,
                 intervalo_metricas_s: float = 1.0) -> None:
        """Prepare what does not change while the server runs.

        @param motor Queue in front of the engine.
        @param fontes_sistema Function that describes the metric sources, or None.
        @param intervalo_metricas_s Interval between events of `/api/metricas`.
        @throws ValueError Invalid sampling configuration of the engine: better at startup than on every request.
        """
        self._capacidades = public_api.capacidades_publicas(motor)
        self._fontes_sistema = fontes_sistema
        self._intervalo_s = intervalo_metricas_s
        self._iniciado = time.monotonic()

    def _estado_publico(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """Build the public engine state.

        @param contexto Request context.
        @return State with the active profile, the model switch and the capabilities.
        """
        troca = contexto["troca"]
        estado = contexto["motor"].estado()
        estado["perfil_ativo"] = troca.perfil_ativo(estado)
        estado["troca_modelo"] = troca.estado_troca(estado)
        return dict(public_api.publicar(estado, public_api.CAMINHOS_ESTADO), capabilities=self._capacidades)

    def estado(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/estado`: engine state, live throughput, token totals and metrics snapshot."""
        registro = contexto["registro"]
        medidas = {"vazao_ao_vivo": contexto["amostrador_vazao"].retrato(), "razao_tokens": registro.razao_tokens(),
                   "instantaneo": registro.instantaneo()}
        return _json(200, {**self._estado_publico(contexto), **public_api.publicar(medidas)})

    def metricas(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/metricas`: one SSE event per interval, until the client, its session or the server ends."""
        registro, amostrador = contexto["registro"], contexto["amostrador_vazao"]

        def blocos() -> Iterator[str]:
            """Produce the events of the stream."""
            with contexto["acompanhamentos"].inscrever() as sinal_fim:
                while contexto["ainda_autenticado"]():
                    dados = {"instantaneo": registro.instantaneo(), "razao_tokens": registro.razao_tokens(),
                             "tempo_no_ar_s": time.monotonic() - self._iniciado,
                             "vazao_ao_vivo": amostrador.retrato()}
                    if self._fontes_sistema is not None:
                        dados["fontes_sistema"] = self._fontes_sistema()
                    publico = dict(public_api.publicar(dados), state=self._estado_publico(contexto))
                    yield f"event: metricas\ndata: {json.dumps(publico, ensure_ascii=False)}\n\n"
                    if sinal_fim.wait(self._intervalo_s):
                        yield BLOCO_FIM_ACOMPANHAMENTO
                        return

        return {"status": 200, "cabecalhos": {}, "sse": blocos()}

    def historico(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/historico?janela=1h`: aggregated history of a window."""
        janela = contexto["consulta"].get("janela", "1h")
        if janela not in JANELAS_HISTORICO:
            return _json(400, {"error": f"invalid window: {janela}; use {', '.join(JANELAS_HISTORICO)}"})
        return _json(200, public_api.publicar(contexto["registro"].historico(janela)))

    def requisicoes(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/requisicoes?limite=50`: last recorded requests (1 to 1000)."""
        texto = contexto["consulta"].get("limite", "50")
        if not re.fullmatch(r"[0-9]{1,4}", texto) or not 1 <= int(texto) <= 1000:
            return _json(400, {"error": f"invalid limit: {texto}; use 1 to 1000"})
        return _json(200, public_api.publicar(contexto["registro"].requisicoes(int(texto)),
                                              public_api.CAMINHOS_REQUISICOES))

    def extrair_anexo(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/anexos/extrair`: text of a file attached in the chat."""
        try:
            resultado = attachments.extrair_anexo(contexto["corpo"])
        except attachments.ErroAnexo as erro:
            return _json(erro.status, {"error": erro.mensagem})
        return _json(200, public_api.publicar(resultado, public_api.CAMINHOS_ANEXO))

    def modelos(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/modelos`: model catalog, active profile and current switch."""
        troca, estado = contexto["troca"], contexto["motor"].estado()
        corpo = {"modelo_ativo": estado["modelo_ativo"]["id"], "perfil_ativo": troca.perfil_ativo(estado),
                 "modelos": troca.catalogo(estado), "troca": troca.estado_troca(estado),
                 "troca_habilitada": bool(troca.habilitada), "switch_timeout_s": troca.prazo_s}
        return _json(200, public_api.publicar(corpo, public_api.CAMINHOS_CATALOGO))

    def estado_troca(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`GET /api/modelo/troca`: current or last model switch."""
        corpo = contexto["troca"].estado_troca(contexto["motor"].estado())
        return _json(200, public_api.publicar(corpo, public_api.CAMINHOS_TROCA))

    def trocar_modelo(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/modelo/trocar`: start a switch (202), or say the target is already active (200)."""
        recusa = recusa_solicitacao_local(contexto, "switch models")
        if recusa is not None:
            return recusa
        if not isinstance(contexto["corpo"], dict):
            return _json(400, {"error": "the JSON body must be an object with modelo"})
        try:
            status, corpo = contexto["troca"].solicitar(contexto["corpo"])
        except ErroTrocaModelo as erro:
            return _json(erro.status, {"error": erro.mensagem})
        return _json(status, public_api.publicar(corpo, public_api.CAMINHOS_TROCA))

    def iniciar_motor(self, contexto: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/motor/iniciar`: open the engine session before the first request."""
        recusa = recusa_solicitacao_local(contexto, "start the engine")
        if recusa is not None:
            return recusa
        resultado = contexto["motor"].iniciar_motor()
        fase = resultado.get("fase")
        status = 200 if fase in FASES_PARTIDA_ACEITAS else 503 if fase == "switch_in_progress" else 500
        corpo: dict[str, Any] = {"partida_motor": resultado}
        if status != 200:
            corpo["erro"] = resultado.get("erro") or resultado.get("motivo") or f"engine start ended in phase {fase}"
        return _json(status, public_api.publicar(corpo))

    def registrar_rotas(self, rotas: Rotas) -> None:
        """Register the routes.

        @param rotas Route table.
        """
        for metodo, caminho, funcao in (
                ("GET", "/api/estado", self.estado), ("GET", "/api/metricas", self.metricas),
                ("GET", "/api/historico", self.historico), ("GET", "/api/requisicoes", self.requisicoes),
                ("POST", "/api/anexos/extrair", self.extrair_anexo), ("GET", "/api/modelos", self.modelos),
                ("GET", "/api/modelo/troca", self.estado_troca), ("POST", "/api/modelo/trocar", self.trocar_modelo),
                ("POST", "/api/motor/iniciar", self.iniciar_motor)):
            rotas.registrar(metodo, caminho, funcao)


def registrar_rotas_sessao(rotas: Rotas, politica: Politica, sessoes: Callable[[], Sessoes]) -> None:
    """Register the browser session routes.

    @param rotas Route table.
    @param politica Exposure policy, which has the token.
    @param sessoes Function that returns the sessions of the server.
    """

    def abrir(contexto: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/session`: exchange the token for a session cookie."""
        if contexto["cabecalhos"].get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return _json(415, {"error": "Content-Type must be application/json"})
        if not politica.token:
            return _json(404, {"error": "this server has no token configured"})
        corpo = contexto["corpo"]
        token = corpo.get("token") if isinstance(corpo, dict) else None
        if not isinstance(token, str) or not politica.token_confere(token.strip()):
            time.sleep(ATRASO_TOKEN_ERRADO_S)
            return _json(401, {"error": "invalid token"})
        return {"status": 204, "cabecalhos": {"Set-Cookie": sessoes().abrir(), "Cache-Control": "no-store"},
                "bytes": b""}

    def fechar(contexto: dict[str, Any]) -> dict[str, Any]:
        """`POST /api/session/logout`: close the session and remove the cookie."""
        cookie = sessoes().fechar(contexto["cabecalhos"].get("cookie"))
        return {"status": 204, "cabecalhos": {"Set-Cookie": cookie, "Cache-Control": "no-store"}, "bytes": b""}

    rotas.registrar("POST", ROTA_SESSAO, abrir)
    rotas.registrar("POST", ROTA_FIM_SESSAO, fechar)


def criar_servidor(endereco: str, porta: int, *, motor, registro, troca: ControladorTroca, marca: Marca,
                   politica: Politica, silencioso: bool = False, fontes_sistema: Callable[[], dict] | None = None,
                   intervalo_metricas_s: float = 1.0, pasta_ui: str = PASTA_UI_PADRAO) -> ServidorInferencia:
    """Assemble a server ready for `serve_forever`.

    @param endereco Listen address.
    @param porta TCP port.
    @param motor Engine, still without the queue.
    @param registro Metrics registry.
    @param troca Switch controller.
    @param marca Brand.
    @param politica Exposure policy, already validated for `endereco`.
    @param silencioso Turns the access log off.
    @param fontes_sistema Function that describes the metric sources, or None.
    @param intervalo_metricas_s Interval between events of `/api/metricas`.
    @param pasta_ui Folder of the web pages.
    @return Server with every route registered.
    """
    from ..translators import anthropic, openai

    fila = FilaMultiplexada(motor, registro)
    rotas = Rotas()
    openai.registrar_rotas(rotas)
    anthropic.registrar_rotas(rotas)
    RotasAPI(fila, fontes_sistema, intervalo_metricas_s).registrar_rotas(rotas)
    PaginasWeb(marca, bool(politica.token), pasta_ui).registrar_rotas(rotas)
    servidor: ServidorInferencia
    registrar_rotas_sessao(rotas, politica, lambda: servidor.sessoes)
    servidor = ServidorInferencia(endereco, porta, motor=fila, registro=registro, rotas=rotas, troca=troca, marca=marca,
                                  politica=politica, silencioso=silencioso)
    return servidor
