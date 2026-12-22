"""Shared helpers of the server tests: fake engine, fake registry, live server and a small PDF writer.

@package tests.support
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from llm_http_server.contract import Capacidades, Marca, Motor, SemTroca
from llm_http_server.core.security import Politica
from llm_http_server.core.server import ServidorInferencia, criar_servidor

MARCA = Marca(nome="TESTBRAND", letra="T", prefixo_armazenamento="testbrand", chave_extensao="x_testbrand",
              variaveis_token=("TESTBRAND_TOKEN",))


class MotorFalso(Motor):
    """Engine with a delay per event that records concurrency, order and early closing."""

    def __init__(self, eventos_texto: int = 3, atraso_s: float = 0.05) -> None:
        """Configure the fake engine.

        @param eventos_texto `texto` events of each generation.
        @param atraso_s Wait before each of them.
        """
        self.capacidades = Capacidades(vagas=1, contexto_max=131072)
        self.eventos_texto = eventos_texto
        self.atraso_s = atraso_s
        self.trava = threading.Lock()
        self.ativos = 0
        self.max_ativos = 0
        self.ordem: list[str] = []
        self.fechados: list[str] = []
        self.recusa_previa: Exception | None = None

    def conferir_pedido(self, pedido: dict) -> None:
        """Accept the request, or raise `recusa_previa`."""
        if self.recusa_previa is not None:
            raise self.recusa_previa

    def contar_tokens(self, pedido: dict) -> int:
        """Count words as tokens."""
        return sum(len(m["conteudo"].split()) for m in pedido["mensagens"])

    def gerar(self, pedido: dict) -> Iterator[dict]:
        """Yield the events of the contract, recording an early close in `fechados`."""
        with self.trava:
            self.ativos += 1
            self.max_ativos = max(self.max_ativos, self.ativos)
            self.ordem.append(pedido["id"])
        concluiu = False
        try:
            yield {"tipo": "inicio", "id": pedido["id"], "tokens_prompt": 10, "tokens_reaproveitados": 2}
            yield {"tipo": "fase", "fase": "gerando"}
            for indice in range(self.eventos_texto):
                time.sleep(self.atraso_s)
                yield {"tipo": "texto", "delta": f"t{indice} "}
            concluiu = True
            yield {"tipo": "fim", "motivo": "fim_turno", "tokens_saida": self.eventos_texto,
                   "metricas": {"decode_tok_s": 45.0, "prefill_tok_s": 1500.0, "ttft_ms": 12.0, "mtp_aceitacao": 0.7,
                                "duracao_ms": 99.0}}
        finally:
            with self.trava:
                self.ativos -= 1
                if not concluiu:
                    self.fechados.append(pedido["id"])

    def estado(self) -> dict:
        """Return a fixed idle state."""
        return {"estado": "ocioso", "contexto_usado": 0, "contexto_max": 131072, "modelo": "test-model",
                "requisicao_atual": None}


class RegistroFalso:
    """Registry that keeps what it receives in lists."""

    def __init__(self) -> None:
        """Create the empty lists."""
        self.trava = threading.Lock()
        self.publicados: list[tuple[str, float]] = []
        self.linhas: list[dict] = []

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Keep a metric."""
        with self.trava:
            self.publicados.append((nome, valor))

    def registrar_requisicao(self, linha: dict) -> None:
        """Keep a request line."""
        with self.trava:
            self.linhas.append(linha)

    def instantaneo(self) -> dict:
        """Return the last value of each metric."""
        with self.trava:
            return dict(self.publicados)

    def historico(self, janela: str) -> dict:
        """Echo the window."""
        return {"janela": janela}

    def requisicoes(self, limite: int = 50) -> list[dict]:
        """Return the last lines."""
        with self.trava:
            return self.linhas[-limite:]

    def razao_tokens(self) -> dict:
        """Return fixed totals."""
        return {"desde_carga": {"gerados": 1, "prefill_novo": 2, "em_cache": 3}}


@contextmanager
def servidor_no_ar(motor: Motor, registro: Any, **opcoes: Any) -> Iterator[ServidorInferencia]:
    """Run a server on a free loopback port while the `with` block lasts.

    @param motor Engine.
    @param registro Registry.
    @param opcoes Extra arguments of `criar_servidor`.
    @return Context manager that gives the server.
    """
    argumentos = {"troca": SemTroca(), "marca": MARCA, "politica": Politica.criar("127.0.0.1"), "silencioso": True,
                  "intervalo_metricas_s": 0.05, **opcoes}
    servidor = criar_servidor("127.0.0.1", 0, motor=motor, registro=registro, **argumentos)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    try:
        yield servidor
    finally:
        servidor.shutdown()
        servidor.server_close()


def requisitar(servidor: ServidorInferencia, metodo: str, caminho: str, corpo: Any = None,
               cabecalhos: dict[str, str] | None = None, cru: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    """Make a request on a new connection.

    @param servidor Running server.
    @param metodo HTTP method.
    @param caminho Path with query.
    @param corpo JSON object, or None.
    @param cabecalhos Extra headers.
    @param cru Raw body, which wins over `corpo`.
    @return (status, lower-case headers, body).
    """
    conexao = http.client.HTTPConnection("127.0.0.1", servidor.server_address[1], timeout=10)
    dados = cru if cru is not None else (json.dumps(corpo).encode() if corpo is not None else None)
    conexao.request(metodo, caminho, body=dados, headers={"Content-Type": "application/json", **(cabecalhos or {})})
    resposta = conexao.getresponse()
    conteudo = resposta.read()
    conexao.close()
    return resposta.status, {k.lower(): v for k, v in resposta.getheaders()}, conteudo


def gerar_pdf(paginas: list[str]) -> bytes:
    """Write a valid PDF 1.4 with one line of text per page.

    @param paginas Latin-1 text of each page.
    @return File bytes.
    """
    filhos = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(paginas)))
    objetos = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{filhos}] /Count {len(paginas)} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for indice, texto in enumerate(paginas):
        escapado = texto.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        fluxo = f"BT /F1 12 Tf 72 720 Td ({escapado}) Tj ET\n"
        objetos.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * indice} 0 R >>")
        objetos.append(f"<< /Length {len(fluxo)} >>\nstream\n{fluxo}\nendstream")
    saida = bytearray(b"%PDF-1.4\n")
    deslocamentos = []
    for numero, objeto in enumerate(objetos, start=1):
        deslocamentos.append(len(saida))
        saida += f"{numero} 0 obj\n{objeto}\nendobj\n".encode("latin-1")
    inicio = len(saida)
    saida += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    saida += b"".join(f"{d:010d} 00000 n \n".encode() for d in deslocamentos)
    saida += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{inicio}\n%%EOF\n".encode()
    return bytes(saida)
