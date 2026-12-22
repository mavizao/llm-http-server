"""Demo server with the simulated engine: `python -m llm_http_server`.

@package llm_http_server.__main__
@llmdoc For client tests and for working on the web pages without a GPU. Real engines have their own command.
"""

from __future__ import annotations

import argparse
import sys

from .app import adicionar_opcoes, executar, opcoes_de
from .contract import PARAMETROS_OPCIONAIS, TIPOS_MIDIA, Capacidades, Composicao, Marca
from .metrics.linux_readers import LeitorHostLinux, LeitorSysfsAmd
from .mock import MotorSimulado

MARCA_DEMONSTRACAO = Marca(nome="LLM-HTTP-SERVER", letra="L", prefixo_armazenamento="llm-http-server",
                           chave_extensao="x_llm_http_server")


def principal(argumentos: list[str] | None = None) -> int:
    """Run the demo server.

    @param argumentos Command line; None reads `sys.argv`.
    @return Exit code of `executar`.
    """
    analisador = argparse.ArgumentParser(prog="python -m llm_http_server", allow_abbrev=False,
                                         description="HTTP server with a simulated engine, for demos and client tests.")
    analisador.add_argument("--slots", type=int, default=1, metavar="N", help="concurrent requests (default: 1)")
    analisador.add_argument("--context", type=int, default=131072, metavar="N",
                            help="context tokens per slot (default: 131072)")
    analisador.add_argument("--media", action="store_true", help="accept images, video and scanned PDF files")
    adicionar_opcoes(analisador)
    opcoes = analisador.parse_args(argumentos)
    try:
        capacidades = Capacidades(vagas=opcoes.slots, contexto_max=opcoes.context,
                                  midias=frozenset(TIPOS_MIDIA if opcoes.media else ()),
                                  parametros=frozenset(PARAMETROS_OPCIONAIS))
    except ValueError as erro:
        analisador.error(str(erro))
    composicao = Composicao(marca=MARCA_DEMONSTRACAO, motor=MotorSimulado(capacidades=capacidades),
                            leitores=(LeitorHostLinux(), LeitorSysfsAmd()))
    return executar(composicao, opcoes_de(opcoes))


if __name__ == "__main__":
    sys.exit(principal())
