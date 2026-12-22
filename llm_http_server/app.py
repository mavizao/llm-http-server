"""Command line options and life cycle of a server.

Responsibilities:
- Define the server options once, for every engine that uses the package.
- Assemble engine, registry, metrics collector, policy and HTTP server from a `Composicao`.
- Open the engine session before accepting requests, serve until Ctrl+C, SIGTERM or a model switch, and release
  everything in order.

@package llm_http_server.app
@llmdoc An engine adds its own options to the parser, builds the `Composicao` and returns the code of `executar`.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass

from .contract import Composicao
from .core.security import ErroPolitica, Politica, carregar_token
from .core.server import FASES_PARTIDA_ACEITAS, ServidorInferencia, criar_servidor
from .metrics.collector import ColetorSistema
from .metrics.registry import Registro

BANCO_PADRAO = os.path.join("data", "metrics.sqlite")
CODIGO_CONFIGURACAO = 2
CARENCIA_SEGUNDO_SINAL_S = 2.0
"""A second SIGTERM forces the exit only after this long: service managers sometimes repeat the first one."""


@dataclass(frozen=True)
class OpcoesServidor:
    """Server options, in the form `executar` reads."""

    porta: int = 8080
    endereco: str = "127.0.0.1"
    permitir_externo: bool = False
    hosts: str | None = None
    origens: str | None = None
    arquivo_token: str | None = None
    permitir_sem_token: bool = False
    banco: str = BANCO_PADRAO
    silencioso: bool = False


def adicionar_opcoes(analisador: argparse.ArgumentParser, banco_padrao: str = BANCO_PADRAO) -> None:
    """Add the server options to a parser.

    @param analisador Parser of the engine command.
    @param banco_padrao Default metrics file of the engine.
    """
    grupo = analisador.add_argument_group("HTTP server")
    grupo.add_argument("--port", type=int, default=8080, metavar="N", help="TCP port (default: 8080)")
    grupo.add_argument("--host", default="127.0.0.1", metavar="ADDRESS", help="listen address (default: 127.0.0.1)")
    grupo.add_argument("--allow-external", action="store_true",
                       help="allow a listen address outside loopback; also needs --allowed-hosts and a token")
    grupo.add_argument("--allowed-hosts", metavar="LIST",
                       help="comma separated names or addresses accepted in the Host header")
    grupo.add_argument("--allowed-origins", metavar="LIST",
                       help="comma separated origins accepted from browsers, for example https://chat.example.com")
    grupo.add_argument("--token-file", metavar="FILE", help="file with the API token")
    grupo.add_argument("--allow-no-token", action="store_true",
                       help="allow external access without a token, on a host isolated by a firewall")
    grupo.add_argument("--metrics-db", default=banco_padrao, metavar="FILE",
                       help=f"SQLite file for the metrics (default: {banco_padrao})")
    grupo.add_argument("--quiet", action="store_true", help="turn the access log off")


def opcoes_de(argumentos: argparse.Namespace) -> OpcoesServidor:
    """Read the options added by `adicionar_opcoes`.

    @param argumentos Parsed command line.
    @return Server options.
    """
    return OpcoesServidor(porta=argumentos.port, endereco=argumentos.host, permitir_externo=argumentos.allow_external,
                          hosts=argumentos.allowed_hosts, origens=argumentos.allowed_origins,
                          arquivo_token=argumentos.token_file, permitir_sem_token=argumentos.allow_no_token,
                          banco=argumentos.metrics_db, silencioso=argumentos.quiet)


class _Sinais:
    """Stop signals of the process, installed while the server runs."""

    def __init__(self, servidor: ServidorInferencia) -> None:
        """Prepare the handlers.

        @param servidor Server to stop.
        """
        self._servidor = servidor
        self._primeiro: float | None = None
        self._anteriores: dict[int, object] = {}

    @property
    def pedido(self) -> bool:
        """True after the first SIGTERM."""
        return self._primeiro is not None

    def _sigterm(self, numero: int, _quadro: object) -> None:
        """Stop the server on the first signal; force the exit on a later one."""
        if self._primeiro is None:
            self._primeiro = time.monotonic()
            threading.Thread(target=self._servidor.parar, name="sigterm-shutdown", daemon=True).start()
        elif time.monotonic() - self._primeiro >= CARENCIA_SEGUNDO_SINAL_S:
            signal.signal(numero, signal.SIG_DFL)
            os.kill(os.getpid(), numero)

    def __enter__(self) -> "_Sinais":
        """Install the handlers: SIGTERM on POSIX and Ctrl+Break on Windows."""
        if os.name == "nt":
            self._anteriores[signal.SIGBREAK] = signal.signal(signal.SIGBREAK, signal.default_int_handler)
        else:
            self._anteriores[signal.SIGTERM] = signal.signal(signal.SIGTERM, self._sigterm)
        return self

    def __exit__(self, *_erro: object) -> None:
        """Restore the previous handlers."""
        for numero, anterior in self._anteriores.items():
            signal.signal(numero, anterior)


def _abrir_motor(servidor: ServidorInferencia, nome: str) -> bool:
    """Open the engine session, so the first request does not pay for it.

    @param servidor Server, not accepting connections yet.
    @param nome Brand name, for the messages.
    @return False when the engine failed to start.
    """
    inicio = time.perf_counter()
    resultado = servidor.motor.iniciar_motor()
    fase = resultado.get("fase")
    if fase not in FASES_PARTIDA_ACEITAS:
        motivo = resultado.get("erro") or resultado.get("motivo") or f"unexpected phase {fase!r}"
        print(f"{nome}: the engine failed to start: {motivo}", file=sys.stderr, flush=True)
        return False
    if fase == "deferred":
        print(f"{nome}: the engine session will open on the first request ({resultado.get('motivo')})", flush=True)
    else:
        print(f"{nome}: engine ready in {time.perf_counter() - inicio:.1f} s", flush=True)
    return True


def _url(servidor: ServidorInferencia) -> str:
    """Return the address shown to the operator."""
    endereco, porta = servidor.server_address[:2]
    return f"http://{f'[{endereco}]' if ':' in endereco else endereco}:{porta}/"


def executar(composicao: Composicao, opcoes: OpcoesServidor) -> int:
    """Run a server until it is told to stop.

    @param composicao Brand, engine, switch controller and metric readers.
    @param opcoes Server options.
    @return Exit code: 0; the code of `ControleServidor.encerrar`; 1 when the engine or the socket fails; 2 when the
            configuration is refused.
    @llmdoc The policy is checked first, so a refused configuration opens neither the socket nor the engine. The engine
            is released even when the start fails.
    """
    marca, motor = composicao.marca, composicao.motor
    try:
        token = carregar_token(opcoes.arquivo_token, marca.variaveis_token)
        politica = Politica.criar(opcoes.endereco, opcoes.permitir_externo, opcoes.hosts, opcoes.origens, token,
                                  opcoes.permitir_sem_token, marca.variaveis_token)
    except ErroPolitica as erro:
        print(f"{marca.nome}: {erro}", file=sys.stderr, flush=True)
        motor.desligar()
        return CODIGO_CONFIGURACAO
    registro = coletor = servidor = None
    try:
        registro = Registro(opcoes.banco)
        coletor = ColetorSistema(registro, composicao.leitores)
        try:
            servidor = criar_servidor(opcoes.endereco, opcoes.porta, motor=motor, registro=registro,
                                      troca=composicao.troca, marca=marca, politica=politica,
                                      silencioso=opcoes.silencioso, fontes_sistema=coletor.fontes)
        except OSError as erro:
            print(f"{marca.nome}: cannot listen on {opcoes.endereco}:{opcoes.porta}: {erro}", file=sys.stderr,
                  flush=True)
            return 1
        except ValueError as erro:  # the sampling defaults of the engine are read here
            print(f"{marca.nome}: invalid engine configuration: {erro}", file=sys.stderr, flush=True)
            return CODIGO_CONFIGURACAO
        coletor.iniciar()
        with _Sinais(servidor) as sinais:
            try:
                if not _abrir_motor(servidor, marca.nome):
                    return 1
                if not sinais.pedido:
                    if politica.externo and not politica.token:
                        print(f"{marca.nome}: WARNING: external access without a token; anyone who reaches this port "
                              "can use the engine", file=sys.stderr, flush=True)
                    print(f"{marca.nome}: listening on {_url(servidor)}", flush=True)
                    servidor.serve_forever()
            except KeyboardInterrupt:
                try:
                    servidor.escoar()
                except KeyboardInterrupt:  # a second Ctrl+C stops now
                    pass
        return servidor.codigo_saida
    finally:
        for fechar in (motor.desligar, coletor.parar if coletor else None, servidor.server_close if servidor else None,
                       registro.fechar if registro else None):
            if fechar is not None:
                try:
                    fechar()
                except Exception as erro:
                    print(f"{marca.nome}: error while stopping: {type(erro).__name__}: {erro}", file=sys.stderr,
                          flush=True)
