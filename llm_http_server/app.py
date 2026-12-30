"""Command line options and life cycle of a server.

Responsibilities:
- Define the server options once, for every engine that uses the package.
- Assemble engine, registry, metrics collector, policy and HTTP server from a `Composition`.
- Open the engine session before accepting requests, serve until Ctrl+C, SIGTERM or a model switch, and release
  everything in order.

@package llm_http_server.app
@llmdoc An engine adds its own options to the parser, builds the `Composition` and returns the code of `run`.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass

from .contract import Composition
from .core.security import PolicyError, Policy, load_token
from .core.server import ACCEPTED_START_PHASES, InferenceServer, create_server
from .metrics.collector import SystemCollector
from .metrics.registry import Registry

DEFAULT_DATABASE = os.path.join("data", "metrics.sqlite")
EXIT_CONFIGURATION = 2
SECOND_SIGNAL_GRACE_S = 2.0
"""A second SIGTERM forces the exit only after this long: service managers sometimes repeat the first one."""


@dataclass(frozen=True)
class ServerOptions:
    """Server options, in the form `run` reads."""

    port: int = 8080
    address: str = "127.0.0.1"
    allow_external: bool = False
    hosts: str | None = None
    origins: str | None = None
    token_file: str | None = None
    allow_no_token: bool = False
    database: str = DEFAULT_DATABASE
    quiet: bool = False
    auto_load_lru: bool = False


def add_options(parser: argparse.ArgumentParser, default_database: str = DEFAULT_DATABASE) -> None:
    """Add the server options to a parser.

    @param parser Parser of the engine command.
    @param default_database Default metrics file of the engine.
    """
    group = parser.add_argument_group("HTTP server")
    group.add_argument("--port", type=int, default=8080, metavar="N", help="TCP port (default: 8080)")
    group.add_argument("--host", default="127.0.0.1", metavar="ADDRESS", help="listen address (default: 127.0.0.1)")
    group.add_argument("--allow-external", action="store_true",
                       help="allow a listen address outside loopback; also needs --allowed-hosts and a token")
    group.add_argument("--allowed-hosts", metavar="LIST",
                       help="comma separated names or addresses accepted in the Host header")
    group.add_argument("--allowed-origins", metavar="LIST",
                       help="comma separated origins accepted from browsers, for example https://chat.example.com")
    group.add_argument("--token-file", metavar="FILE", help="file with the API token")
    group.add_argument("--allow-no-token", action="store_true",
                       help="allow external access without a token, on a host isolated by a firewall")
    group.add_argument("--metrics-db", default=default_database, metavar="FILE",
                       help=f"SQLite file for the metrics (default: {default_database})")
    group.add_argument("--quiet", action="store_true", help="turn the access log off")
    group.add_argument("--auto-load-lru", action="store_true",
                       help="hot-load requested cataloged models on demand, evicting idle LRU models (in_flight == 0)")


def options_from(arguments: argparse.Namespace) -> ServerOptions:
    """Read the options added by `add_options`.

    @param arguments Parsed command line.
    @return Server options.
    """
    return ServerOptions(port=arguments.port, address=arguments.host, allow_external=arguments.allow_external,
                         hosts=arguments.allowed_hosts, origins=arguments.allowed_origins,
                         token_file=arguments.token_file, allow_no_token=arguments.allow_no_token,
                         database=arguments.metrics_db, quiet=arguments.quiet,
                         auto_load_lru=bool(getattr(arguments, "auto_load_lru", False)))


class _Signals:
    """Stop signals of the process, installed while the server runs."""

    def __init__(self, server: InferenceServer) -> None:
        """Prepare the handlers.

        @param server Server to stop.
        """
        self._server = server
        self._first: float | None = None
        self._previous_ones: dict[int, object] = {}

    @property
    def request(self) -> bool:
        """True after the first SIGTERM."""
        return self._first is not None

    def _sigterm(self, number: int, _frame: object) -> None:
        """Stop the server on the first signal; force the exit on a later one."""
        if self._first is None:
            self._first = time.monotonic()
            threading.Thread(target=self._server.stop, name="sigterm-shutdown", daemon=True).start()
        elif time.monotonic() - self._first >= SECOND_SIGNAL_GRACE_S:
            signal.signal(number, signal.SIG_DFL)
            os.kill(os.getpid(), number)

    def __enter__(self) -> "_Signals":
        """Install the handlers: SIGTERM on POSIX and Ctrl+Break on Windows."""
        if os.name == "nt":
            self._previous_ones[signal.SIGBREAK] = signal.signal(signal.SIGBREAK, signal.default_int_handler)
        else:
            self._previous_ones[signal.SIGTERM] = signal.signal(signal.SIGTERM, self._sigterm)
        return self

    def __exit__(self, *_error: object) -> None:
        """Restore the previous handlers."""
        for number, previous in self._previous_ones.items():
            signal.signal(number, previous)


def _open_engine(server: InferenceServer, name: str) -> bool:
    """Open the engine session, so the first request does not pay for it.

    @param server Server, not accepting connections yet.
    @param name Brand name, for the messages.
    @return False when the engine failed to start.
    """
    start_time = time.perf_counter()
    result = server.engine.start_engine()
    phase = result.get("phase")
    if phase not in ACCEPTED_START_PHASES:
        reason = result.get("error") or result.get("reason") or f"unexpected phase {phase!r}"
        print(f"{name}: the engine failed to start: {reason}", file=sys.stderr, flush=True)
        return False
    if phase == "deferred":
        print(f"{name}: the engine session will open on the first request ({result.get('reason')})", flush=True)
    else:
        print(f"{name}: engine ready in {time.perf_counter() - start_time:.1f} s", flush=True)
    return True


def _url(server: InferenceServer) -> str:
    """Return the address shown to the operator."""
    address, port = server.server_address[:2]
    return f"http://{f'[{address}]' if ':' in address else address}:{port}/"


def run(composition: Composition, options: ServerOptions) -> int:
    """Run a server until it is told to stop.

    @param composition Brand, engine, switch controller and metric readers.
    @param options Server options.
    @return Exit code: 0; the code of `ServerControl.request_stop`; 1 when the engine or the socket fails; 2 when the
            configuration is refused.
    @llmdoc The policy is checked first, so a refused configuration opens neither the socket nor the engine. The engine
            is released even when the start fails.
    """
    brand, engine = composition.brand, composition.engine
    try:
        token = load_token(options.token_file, brand.token_variables)
        policy = Policy.create(options.address, options.allow_external, options.hosts, options.origins, token,
                               options.allow_no_token, brand.token_variables)
    except PolicyError as error:
        print(f"{brand.name}: {error}", file=sys.stderr, flush=True)
        engine.shut_down()
        return EXIT_CONFIGURATION
    registry = collector = server = None
    try:
        registry = Registry(options.database)
        collector = SystemCollector(registry, composition.readers)
        try:
            server = create_server(options.address, options.port, engine=engine, registry=registry,
                                   switch=composition.switch, brand=brand, policy=policy,
                                   quiet=options.quiet, system_sources=collector.sources,
                                   auto_load_lru=True if options.auto_load_lru else None)
        except OSError as error:
            print(f"{brand.name}: cannot listen on {options.address}:{options.port}: {error}", file=sys.stderr,
                  flush=True)
            return 1
        except ValueError as error:  # the sampling defaults of the engine are read here
            print(f"{brand.name}: invalid engine configuration: {error}", file=sys.stderr, flush=True)
            return EXIT_CONFIGURATION
        collector.start()
        with _Signals(server) as signals:
            try:
                if not _open_engine(server, brand.name):
                    return 1
                if not signals.request:
                    if policy.external and not policy.token:
                        print(f"{brand.name}: WARNING: external access without a token; anyone who reaches this port "
                              "can use the engine", file=sys.stderr, flush=True)
                    print(f"{brand.name}: listening on {_url(server)}", flush=True)
                    server.serve_forever()
            except KeyboardInterrupt:
                try:
                    server.drain()
                except KeyboardInterrupt:  # a second Ctrl+C stops now
                    pass
        return server.exit_code
    finally:
        motor_em_uso = server.engine if server is not None else engine
        for close in (motor_em_uso.shut_down, collector.stop if collector else None,
                      server.server_close if server else None, registry.close if registry else None):
            if close is not None:
                try:
                    close()
                except Exception as error:
                    print(f"{brand.name}: error while stopping: {type(error).__name__}: {error}", file=sys.stderr,
                          flush=True)
