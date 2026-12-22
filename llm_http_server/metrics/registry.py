"""Metrics registry of the HTTP server: in-memory ring, SQLite history and dashboard aggregates.

Responsibilities:
- Receive samples (`publicar`) and request rows (`registrar_requisicao`) without blocking the engine path: both only
  touch in-memory structures under a short lock; a dedicated thread writes to SQLite in batches, one transaction per
  second.
- Keep a 120 s ring per metric name for `instantaneo()` (last value and recent series).
- Persist in SQLite the raw 1 s samples (kept for 24 h), the 1 min rollup (7 days), the 1 h rollup (30 days) and the
  request table, with configurable retention.
- Answer the history (`historico`) with a resolution chosen by the window, the request list, the token ratio (last hour,
  last 24 h and since the model load) and the dashboard aggregates (P95, requests per minute, cache, re-ingestion and
  MTP acceptance).
- Measure the storage (database size, rows per table and growth per day).

SQLite schema (table, column and metric names are fixed, because existing databases use them):
- `amostras_segundo(nome, t, soma, contagem, maximo)`: one bucket per name and whole second.
- `amostras_minuto(...)` and `amostras_hora(...)`: same columns, with `t` at the start of the bucket.
- `requisicoes(id, hora, status, prompt, reaproveitado, saida, tok_s, duracao_ms, ttft_ms, mtp_aceitacao, extras)`.
- `tamanho_banco(t, bytes)`: one sample of the file size per hour, for the growth per day.

@package llm_http_server.metrics.registry
@llmdoc Every returned dictionary uses the internal Portuguese keys; `llm_http_server.core.public_api` translates them on the
        way out. Thread-safe: a short memory lock for the engine path and a database lock for the batch writes and the
        reads (fixed order: database before memory). The clock is injectable (`relogio`), so tests can simulate 30 days.
"""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import sqlite3
import threading
import time
from typing import Callable

_registrador = logging.getLogger(__name__)

# History window -> (source table, bucket width in seconds, window length in seconds).
_JANELAS = {
    "15m": ("amostras_segundo", 5, 15 * 60),
    "1h": ("amostras_segundo", 15, 3600),
    "6h": ("amostras_minuto", 60, 6 * 3600),
    "24h": ("amostras_minuto", 300, 24 * 3600),
    "7d": ("amostras_minuto", 1800, 7 * 86400),
    "30d": ("amostras_hora", 7200, 30 * 86400),
}

_CAMPOS_OBRIGATORIOS = ("status", "prompt", "reaproveitado", "saida")
_CAMPOS_OPCIONAIS = ("tok_s", "duracao_ms", "ttft_ms", "mtp_aceitacao")
_CAMPOS_REQUISICAO = ("hora",) + _CAMPOS_OBRIGATORIOS + _CAMPOS_OPCIONAIS
_TABELAS = ("amostras_segundo", "amostras_minuto", "amostras_hora", "requisicoes")

# Slack for late samples before the rollup of a minute is closed.
_FOLGA_ROLLUP_S = 2
_INTERVALO_MANUTENCAO_S = 60
_INTERVALO_TAMANHO_S = 3600


class Registro:
    """Metrics registry with an in-memory ring, batch writes to SQLite and dashboard aggregates.

    @llmdoc `publicar` and `registrar_requisicao` are cheap (memory only); the writer thread flushes every
            `intervalo_gravacao_s`. With `gravacao_automatica=False` (tests) the caller runs `descarregar()`.
    """

    def __init__(
        self,
        caminho: str,
        relogio: Callable[[], float] = time.time,
        janela_anel_s: float = 120.0,
        retencao_bruta_s: int = 86400,
        retencao_minuto_s: int = 7 * 86400,
        retencao_hora_s: int = 30 * 86400,
        retencao_requisicoes_s: int = 30 * 86400,
        ultimas_n: int = 100,
        intervalo_gravacao_s: float = 1.0,
        gravacao_automatica: bool = True,
    ) -> None:
        """Open (or create) the database, load the state it needs and, if asked, start the writer thread.

        @param caminho Path of the SQLite file; the directory is created when missing.
        @param relogio Function that returns the current time in Unix seconds.
        @param janela_anel_s Length of the in-memory series per name, used by `instantaneo()`.
        @param retencao_bruta_s Retention of the 1 s samples.
        @param retencao_minuto_s Retention of the 1 min rollup.
        @param retencao_hora_s Retention of the 1 h rollup.
        @param retencao_requisicoes_s Retention of the request table.
        @param ultimas_n Number of recent requests used by the dashboard aggregates.
        @param intervalo_gravacao_s Interval between transactions of the writer thread.
        @param gravacao_automatica True to start the writer thread; False to call `descarregar()` by hand.
        @throws ValueError A numeric parameter is not positive.
        @llmdoc Uses WAL mode and `check_same_thread=False`; every database operation runs under `_trava_banco`.
        """
        for rotulo, valor in (
            ("janela_anel_s", janela_anel_s), ("retencao_bruta_s", retencao_bruta_s),
            ("retencao_minuto_s", retencao_minuto_s), ("retencao_hora_s", retencao_hora_s),
            ("retencao_requisicoes_s", retencao_requisicoes_s), ("ultimas_n", ultimas_n),
            ("intervalo_gravacao_s", intervalo_gravacao_s),
        ):
            if not valor > 0:
                raise ValueError(f"{rotulo} must be positive, got {valor!r}")

        self._caminho = caminho
        self._relogio = relogio
        self._janela_anel_s = float(janela_anel_s)
        self._retencao = {
            "amostras_segundo": int(retencao_bruta_s),
            "amostras_minuto": int(retencao_minuto_s),
            "amostras_hora": int(retencao_hora_s),
            "requisicoes": int(retencao_requisicoes_s),
        }
        self._ultimas_n = int(ultimas_n)
        self._intervalo_gravacao_s = float(intervalo_gravacao_s)

        self._trava_memoria = threading.Lock()
        self._trava_banco = threading.Lock()

        # In-memory state (guarded by _trava_memoria).
        self._aneis: dict[str, collections.deque] = {}
        self._pendentes_amostras: dict[tuple[str, int], list[float]] = {}
        self._pendentes_requisicoes: list[dict] = []
        self._recentes: collections.deque = collections.deque(maxlen=self._ultimas_n)
        self._horas_ultimo_minuto: collections.deque = collections.deque()
        self._carga = float(relogio())
        self._armazenamento: dict | None = None
        self._ultimo_erro: str | None = None

        # Maintenance state (guarded by _trava_banco).
        self._minuto_feito: int | None = None
        self._hora_feita: int | None = None
        self._segundos_a_rolar: set[int] = set()
        self._ultima_manutencao = -math.inf
        self._ultima_amostra_tamanho = -math.inf

        pasta = os.path.dirname(os.path.abspath(caminho))
        os.makedirs(pasta, exist_ok=True)
        self._conexao = sqlite3.connect(caminho, check_same_thread=False, isolation_level=None)
        self._criar_esquema()
        self._carregar_estado()

        self._parar = threading.Event()
        self._thread: threading.Thread | None = None
        if gravacao_automatica:
            self._thread = threading.Thread(target=self._laco_gravacao, name="llm-http-server-metrics-writer", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ main interface

    def publicar(self, nome: str, valor: float, instante: float | None = None) -> None:
        """Publish one sample of a metric.

        @param nome Internal metric name.
        @param valor Finite number.
        @param instante Time of the sample in Unix seconds; None uses the clock.
        @throws TypeError The name is not a string or the value is not a number.
        @throws ValueError The name is empty or the value is not finite.
        @llmdoc Hot path: memory only. Adds to the pending bucket (name, second) and to the ring.
        """
        if not isinstance(nome, str):
            raise TypeError(f"metric name must be a string, got {type(nome).__name__}")
        if not nome:
            raise ValueError("empty metric name")
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise TypeError(f"value of {nome} must be a number, got {type(valor).__name__}")
        valor = float(valor)
        if not math.isfinite(valor):
            raise ValueError(f"value of {nome} is not finite: {valor!r}")
        t = float(self._relogio()) if instante is None else float(instante)
        segundo = int(math.floor(t))
        with self._trava_memoria:
            anel = self._aneis.get(nome)
            if anel is None:
                anel = self._aneis[nome] = collections.deque()
            anel.append((t, valor))
            limite = t - self._janela_anel_s
            while anel and anel[0][0] < limite:
                anel.popleft()
            balde = self._pendentes_amostras.get((nome, segundo))
            if balde is None:
                self._pendentes_amostras[(nome, segundo)] = [valor, 1.0, valor]
            else:
                balde[0] += valor
                balde[1] += 1.0
                if valor > balde[2]:
                    balde[2] = valor

    def registrar_requisicao(self, linha: dict) -> None:
        """Record a finished (or failed) request.

        @param linha Dictionary with `status`, `prompt`, `reaproveitado` and `saida` (required); `hora` (default: the
               clock); `tok_s`, `duracao_ms`, `ttft_ms` and `mtp_aceitacao` (optional, may be None); and `reingestao`
               (optional bool, stated by the engine). Any other key (`id`, `modelo`, `motivo`, the sampling fields
               `temperatura`, `top_p`, `top_k` and `presence_penalty`...) is stored in `extras` and comes back in
               `requisicoes()`.
        @throws KeyError A required field is missing.
        @throws TypeError A numeric field is not a number, or an extra value is not JSON serializable.
        @llmdoc Hot path: memory only. The row enters the pending queue and the recent aggregates. Extra values are
                checked here, because a bad one would stop the writer thread later.
        """
        normal = self._normalizar_requisicao(linha)
        with self._trava_memoria:
            self._pendentes_requisicoes.append(normal)
            self._recentes.append(normal)
            self._horas_ultimo_minuto.append(normal["hora"])

    def instantaneo(self) -> dict:
        """Return the current snapshot for the dashboard SSE.

        @return `{"agora": t, "metricas": {name: {"ultimo": v, "instante": t, "serie": [[t, v], ...]}},
                "agregados": {...}, "armazenamento": {...} | None, "erro_gravacao": str | None}`. The series covers the
                last `janela_anel_s`; `agregados` comes from `_agregados()`; `armazenamento` is the last measurement of
                the maintenance, renewed every minute.
        @llmdoc Memory only, never touches the database. Safe to call every second.
        """
        agora = float(self._relogio())
        limite = agora - self._janela_anel_s
        with self._trava_memoria:
            metricas = {}
            for nome, anel in self._aneis.items():
                while anel and anel[0][0] < limite:
                    anel.popleft()
                if not anel:
                    continue
                ultimo_t, ultimo_v = anel[-1]
                metricas[nome] = {
                    "ultimo": ultimo_v,
                    "instante": ultimo_t,
                    "serie": [[t, v] for t, v in anel],
                }
            agregados = self._agregados(agora)
            armazenamento = dict(self._armazenamento) if self._armazenamento is not None else None
            erro = self._ultimo_erro
        return {
            "agora": agora,
            "metricas": metricas,
            "agregados": agregados,
            "armazenamento": armazenamento,
            "erro_gravacao": erro,
        }

    def historico(self, janela: str) -> dict:
        """Return the history of a window, aggregated in buckets.

        @param janela One of `15m`, `1h`, `6h`, `24h`, `7d`, `30d`.
        @return `{name: [[bucket_start, average, maximum], ...]}` in time order. The window decides the resolution: 15m
                (5 s buckets) and 1h (15 s) read the 1 s samples; 6h (1 min), 24h (5 min) and 7d (30 min) read the 1 min
                rollup; 30d (2 h) reads the 1 h rollup. Samples not written yet (less than 1 s old) and minutes or hours
                still open are left out.
        @throws ValueError Unknown window.
        @llmdoc The average is weighted by the sample count.
        """
        if janela not in _JANELAS:
            raise ValueError(f"unknown window {janela!r}; use one of {', '.join(_JANELAS)}")
        tabela, balde, duracao = _JANELAS[janela]
        inicio = int(math.floor(float(self._relogio()) - duracao))
        sql = (
            f"SELECT nome, (t / {balde}) * {balde} AS b, SUM(soma) / SUM(contagem), MAX(maximo) "
            f"FROM {tabela} WHERE t >= ? GROUP BY nome, b ORDER BY nome, b"
        )
        resultado: dict[str, list] = {}
        with self._trava_banco:
            for nome, b, media, maximo in self._conexao.execute(sql, (inicio,)):
                resultado.setdefault(nome, []).append([b, media, maximo])
        return resultado

    def requisicoes(self, limite: int = 50) -> list[dict]:
        """Return the most recent requests, newest first.

        @param limite Maximum number of rows.
        @return Rows with the fields given to `registrar_requisicao`, extras included.
        @throws ValueError The limit is not a positive integer.
        @llmdoc Joins the pending rows with the database under both locks, so no row is duplicated.
        """
        if not isinstance(limite, int) or limite <= 0:
            raise ValueError(f"limit must be a positive integer, got {limite!r}")
        colunas = ", ".join(_CAMPOS_REQUISICAO)
        with self._trava_banco:
            with self._trava_memoria:
                pendentes = [dict(r) for r in reversed(self._pendentes_requisicoes[-limite:])]
            faltam = limite - len(pendentes)
            linhas = []
            if faltam > 0:
                linhas = self._conexao.execute(
                    f"SELECT {colunas}, extras FROM requisicoes ORDER BY id DESC LIMIT ?", (faltam,)
                ).fetchall()
        saida = pendentes
        for linha in linhas:
            registro = dict(zip(_CAMPOS_REQUISICAO, linha[:-1]))
            if linha[-1]:
                registro.update(json.loads(linha[-1]))
            saida.append(registro)
        return saida

    def razao_tokens(self) -> dict:
        """Return how the tokens split between generated, newly prefilled and cached.

        @return `{"ultima_hora": {...}, "ultimas_24h": {...}, "desde_carga": {...}, "carga": t}`. Each period has
                `gerados` (sum of `saida`), `prefill_novo` (sum of `prompt - reaproveitado`), `em_cache` (sum of
                `reaproveitado`) and `requisicoes`. The load time is the creation of the registry or the last
                `marcar_carga()`.
        @llmdoc Adds the database and the pending rows under both locks, so no row is lost or counted twice.
        """
        agora = float(self._relogio())
        with self._trava_memoria:
            carga = self._carga
        periodos = {"ultima_hora": agora - 3600, "ultimas_24h": agora - 86400, "desde_carga": carga}
        resultado: dict = {"carga": carga}
        with self._trava_banco:
            with self._trava_memoria:
                pendentes = list(self._pendentes_requisicoes)
            for rotulo, desde in periodos.items():
                gerados, novo, cache, n = self._conexao.execute(
                    "SELECT COALESCE(SUM(saida), 0), COALESCE(SUM(prompt - reaproveitado), 0), "
                    "COALESCE(SUM(reaproveitado), 0), COUNT(*) FROM requisicoes WHERE hora >= ?",
                    (desde,),
                ).fetchone()
                for r in pendentes:
                    if r["hora"] >= desde:
                        gerados += r["saida"]
                        novo += r["prompt"] - r["reaproveitado"]
                        cache += r["reaproveitado"]
                        n += 1
                resultado[rotulo] = {"gerados": gerados, "prefill_novo": novo, "em_cache": cache, "requisicoes": n}
        return resultado

    # ------------------------------------------------------------------ maintenance interface

    def marcar_carga(self, instante: float | None = None) -> None:
        """Mark when the model was loaded, the start of the `desde_carga` period of `razao_tokens()`.

        @param instante Time of the load; None uses the clock.
        @llmdoc For an engine that reloads the model without recreating the registry.
        """
        t = float(self._relogio()) if instante is None else float(instante)
        with self._trava_memoria:
            self._carga = t

    def armazenamento(self) -> dict:
        """Measure the storage now, without waiting for the maintenance.

        @return `{"bytes": int, "linhas": {table: int}, "crescimento_bytes_dia": float | None,
                "linhas_ultimas_24h": {table: int}, "retencao_s": {table: int}, "medido_em": t}`. The growth per day is
                None until the samples of the file size span at least 1 h.
        @llmdoc Also refreshes the value shown by `instantaneo()`.
        """
        with self._trava_banco:
            medida = self._medir_armazenamento(float(self._relogio()))
        with self._trava_memoria:
            self._armazenamento = medida
        return dict(medida)

    def descarregar(self) -> None:
        """Write the pending data in one transaction and run the maintenance that is due (rollup, retention, size).

        @throws sqlite3.Error The write failed; the pending data goes back to the queue.
        """
        with self._trava_banco:
            self._descarregar_sob_trava()

    def fechar(self) -> None:
        """Stop the writer thread, write what is pending and close the database.

        @llmdoc Idempotent; the registry must not be used afterwards.
        """
        self._parar.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._trava_banco:
            if self._conexao is None:
                return
            self._descarregar_sob_trava()
            self._conexao.close()
            self._conexao = None

    def __enter__(self) -> "Registro":
        """Allow the registry in a `with` block.

        @return The registry itself.
        """
        return self

    def __exit__(self, *excecao) -> None:
        """Close the registry at the end of the `with` block.

        @param excecao Type, value and traceback of the exception, if any.
        """
        self.fechar()

    # ------------------------------------------------------------------ internals

    def _criar_esquema(self) -> None:
        """Create the missing tables and indexes and turn WAL mode on."""
        c = self._conexao
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        for tabela in ("amostras_segundo", "amostras_minuto", "amostras_hora"):
            c.execute(
                f"CREATE TABLE IF NOT EXISTS {tabela} (nome TEXT NOT NULL, t INTEGER NOT NULL, soma REAL NOT NULL, "
                f"contagem REAL NOT NULL, maximo REAL NOT NULL, PRIMARY KEY (nome, t)) WITHOUT ROWID"
            )
            c.execute(f"CREATE INDEX IF NOT EXISTS {tabela}_t ON {tabela}(t)")
        c.execute(
            "CREATE TABLE IF NOT EXISTS requisicoes (id INTEGER PRIMARY KEY AUTOINCREMENT, hora REAL NOT NULL, "
            "status INTEGER NOT NULL, prompt INTEGER NOT NULL, reaproveitado INTEGER NOT NULL, saida INTEGER NOT NULL, "
            "tok_s REAL, duracao_ms REAL, ttft_ms REAL, mtp_aceitacao REAL, extras TEXT)"
        )
        c.execute("CREATE INDEX IF NOT EXISTS requisicoes_hora ON requisicoes(hora)")
        c.execute("CREATE TABLE IF NOT EXISTS tamanho_banco (t INTEGER PRIMARY KEY, bytes INTEGER NOT NULL)")

    def _carregar_estado(self) -> None:
        """Recover from the database how far the rollups went and the last requests used by the aggregates.

        @llmdoc Lets the server restart without losing the aggregates or redoing the rollups.
        """
        c = self._conexao
        (ultimo_minuto,) = c.execute("SELECT MAX(t) FROM amostras_minuto").fetchone()
        if ultimo_minuto is not None:
            self._minuto_feito = int(ultimo_minuto) + 60
        else:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()
            self._minuto_feito = None if primeiro is None else (int(primeiro) // 60) * 60
        (ultima_hora,) = c.execute("SELECT MAX(t) FROM amostras_hora").fetchone()
        if ultima_hora is not None:
            self._hora_feita = int(ultima_hora) + 3600
        else:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_minuto").fetchone()
            self._hora_feita = None if primeiro is None else (int(primeiro) // 3600) * 3600
        colunas = ", ".join(_CAMPOS_REQUISICAO)
        linhas = c.execute(
            f"SELECT {colunas}, extras FROM requisicoes ORDER BY id DESC LIMIT ?", (self._ultimas_n,)
        ).fetchall()
        for linha in reversed(linhas):
            registro = dict(zip(_CAMPOS_REQUISICAO, linha[:-1]))
            if linha[-1]:
                registro.update(json.loads(linha[-1]))
            self._recentes.append(registro)

    def _normalizar_requisicao(self, linha: dict) -> dict:
        """Validate and normalize a request row.

        @param linha Row given to `registrar_requisicao`.
        @return Copy with `hora` filled in and the numbers converted.
        @throws KeyError A required field is missing.
        @throws TypeError The row is not a dictionary, a numeric field is not a number or an extra value is not
                JSON serializable.
        """
        if not isinstance(linha, dict):
            raise TypeError(f"request row must be a dict, got {type(linha).__name__}")
        faltando = [c for c in _CAMPOS_OBRIGATORIOS if c not in linha]
        if faltando:
            raise KeyError(f"request row missing {', '.join(faltando)}")
        normal = dict(linha)
        normal["hora"] = float(self._relogio()) if linha.get("hora") is None else self._numero("hora", linha["hora"])
        for campo in _CAMPOS_OBRIGATORIOS:
            normal[campo] = int(self._numero(campo, linha[campo]))
        for campo in _CAMPOS_OPCIONAIS:
            valor = linha.get(campo)
            normal[campo] = None if valor is None else self._numero(campo, valor)
        if "reingestao" in linha and not isinstance(linha["reingestao"], bool):
            raise TypeError(f"reingestao must be a bool, got {type(linha['reingestao']).__name__}")
        json.dumps({k: v for k, v in normal.items() if k not in _CAMPOS_REQUISICAO})
        return normal

    @staticmethod
    def _numero(campo: str, valor) -> float:
        """Convert a numeric value, refusing anything that is not a number.

        @param campo Field name, for the error message.
        @param valor Received value.
        @return The value as a float.
        @throws TypeError Not a number (bool is refused too).
        """
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise TypeError(f"field {campo} must be a number, got {type(valor).__name__}")
        return float(valor)

    def _agregados(self, agora: float) -> dict:
        """Compute the dashboard aggregates over the last N requests (the caller holds the memory lock).

        @param agora Current time.
        @return `{"amostra": n, "p95_total_ms", "p95_ttft_ms", "requisicoes_por_minuto", "taxa_reaproveitamento_cache",
                "taxa_reingestao", "mtp_aceitacao_media"}`, each value None when there is no data for it. The cache
                reuse rate is sum(reaproveitado) / sum(prompt). The re-ingestion rate is the share of the requests with
                a prompt that read the whole prompt again (`reingestao` from the engine, or `reaproveitado == 0` when it
                is absent).
        @llmdoc Requests per minute count every request of the last minute, without the limit of N.
        """
        limite = agora - 60.0
        while self._horas_ultimo_minuto and self._horas_ultimo_minuto[0] < limite:
            self._horas_ultimo_minuto.popleft()
        recentes = list(self._recentes)
        soma_prompt = sum(r["prompt"] for r in recentes)
        soma_cache = sum(r["reaproveitado"] for r in recentes)
        com_prompt = [r for r in recentes if r["prompt"] > 0]
        reingestoes = sum(1 for r in com_prompt if r.get("reingestao", r["reaproveitado"] == 0))
        mtp = [r["mtp_aceitacao"] for r in recentes if r["mtp_aceitacao"] is not None]
        return {
            "amostra": len(recentes),
            "p95_total_ms": _p95([r["duracao_ms"] for r in recentes if r["duracao_ms"] is not None]),
            "p95_ttft_ms": _p95([r["ttft_ms"] for r in recentes if r["ttft_ms"] is not None]),
            "requisicoes_por_minuto": sum(1 for h in self._horas_ultimo_minuto if h <= agora),
            "taxa_reaproveitamento_cache": soma_cache / soma_prompt if soma_prompt > 0 else None,
            "taxa_reingestao": reingestoes / len(com_prompt) if com_prompt else None,
            "mtp_aceitacao_media": sum(mtp) / len(mtp) if mtp else None,
        }

    def _laco_gravacao(self) -> None:
        """Flush at every interval until `fechar()`.

        @llmdoc A write failure goes to the log and to `erro_gravacao` of `instantaneo()`; the pending data returns to
                the queue and is tried again in the next cycle.
        """
        while not self._parar.wait(self._intervalo_gravacao_s):
            try:
                self.descarregar()
            except sqlite3.Error:
                _registrador.exception("failed to write metrics to %s", self._caminho)

    def _descarregar_sob_trava(self) -> None:
        """Write the pending data and run the maintenance (the caller holds the database lock).

        @throws sqlite3.Error The write, the rollup or the maintenance failed.
        @llmdoc One transaction for samples and requests; rollups, retention and size run right after it. Data goes
                back to the queue only when its own transaction failed: after the commit, a later failure must not
                write it twice. The seconds still to roll up are kept until a rollup succeeds.
        """
        with self._trava_memoria:
            amostras = self._pendentes_amostras
            requisicoes = self._pendentes_requisicoes
            self._pendentes_amostras = {}
            self._pendentes_requisicoes = []
        agora = float(self._relogio())
        c = self._conexao
        try:
            if amostras or requisicoes:
                c.execute("BEGIN")
                c.executemany(
                    "INSERT INTO amostras_segundo (nome, t, soma, contagem, maximo) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(nome, t) DO UPDATE SET soma = soma + excluded.soma, "
                    "contagem = contagem + excluded.contagem, maximo = MAX(maximo, excluded.maximo)",
                    [(n, t, b[0], b[1], b[2]) for (n, t), b in amostras.items()],
                )
                c.executemany(
                    "INSERT INTO requisicoes (hora, status, prompt, reaproveitado, saida, tok_s, duracao_ms, "
                    "ttft_ms, mtp_aceitacao, extras) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [self._linha_banco(r) for r in requisicoes],
                )
                c.execute("COMMIT")
                self._segundos_a_rolar.update(t for (_, t) in amostras)
                amostras, requisicoes = {}, []
            self._rolar(agora, self._segundos_a_rolar)
            self._segundos_a_rolar.clear()
            if agora - self._ultima_manutencao >= _INTERVALO_MANUTENCAO_S:
                self._manter(agora)
                self._ultima_manutencao = agora
        except sqlite3.Error as erro:
            if c.in_transaction:
                c.execute("ROLLBACK")
            with self._trava_memoria:
                for chave, balde in amostras.items():
                    atual = self._pendentes_amostras.get(chave)
                    if atual is None:
                        self._pendentes_amostras[chave] = balde
                    else:
                        atual[0] += balde[0]
                        atual[1] += balde[1]
                        atual[2] = max(atual[2], balde[2])
                self._pendentes_requisicoes[:0] = requisicoes
                self._ultimo_erro = f"{type(erro).__name__}: {erro}"
            raise
        with self._trava_memoria:
            self._ultimo_erro = None

    @staticmethod
    def _linha_banco(r: dict) -> tuple:
        """Convert a normalized request into the tuple of the INSERT.

        @param r Normalized request.
        @return Tuple in column order, with the extra keys as JSON (or None).
        """
        extras = {k: v for k, v in r.items() if k not in _CAMPOS_REQUISICAO}
        return tuple(r[c] for c in _CAMPOS_REQUISICAO) + (json.dumps(extras, ensure_ascii=False) if extras else None,)

    def _rolar(self, agora: float, segundos_gravados: set[int]) -> None:
        """Close the 1 min and 1 h rollups that are due and redo the buckets hit by late samples.

        @param agora Current time.
        @param segundos_gravados Seconds of the samples written since the last rollup that succeeded.
        @llmdoc A minute closes when `agora` passes its end plus a slack of 2 s; an hour closes when all of its minutes
                did. A late sample (before the closed point, within the raw retention) recomputes its minute and hour.
        """
        c = self._conexao
        limite_minuto = (int(math.floor(agora - _FOLGA_ROLLUP_S)) // 60) * 60
        if self._minuto_feito is None:
            (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_segundo").fetchone()
            self._minuto_feito = limite_minuto if primeiro is None else min((int(primeiro) // 60) * 60, limite_minuto)
        piso_bruto = agora - self._retencao["amostras_segundo"]
        minutos_refazer = sorted({
            (t // 60) * 60 for t in segundos_gravados if t < self._minuto_feito and t >= piso_bruto
        })
        c.execute("BEGIN")
        try:
            sql_minuto = (
                "INSERT OR REPLACE INTO amostras_minuto (nome, t, soma, contagem, maximo) "
                "SELECT nome, (t / 60) * 60, SUM(soma), SUM(contagem), MAX(maximo) FROM amostras_segundo "
                "WHERE t >= ? AND t < ? GROUP BY nome, (t / 60) * 60"
            )
            for m in minutos_refazer:
                c.execute(sql_minuto, (m, m + 60))
            if limite_minuto > self._minuto_feito:
                c.execute(sql_minuto, (self._minuto_feito, limite_minuto))
                self._minuto_feito = limite_minuto

            limite_hora = (self._minuto_feito // 3600) * 3600
            if self._hora_feita is None:
                (primeiro,) = c.execute("SELECT MIN(t) FROM amostras_minuto").fetchone()
                self._hora_feita = limite_hora if primeiro is None else min((int(primeiro) // 3600) * 3600, limite_hora)
            horas_refazer = sorted({(m // 3600) * 3600 for m in minutos_refazer if m < self._hora_feita})
            sql_hora = (
                "INSERT OR REPLACE INTO amostras_hora (nome, t, soma, contagem, maximo) "
                "SELECT nome, (t / 3600) * 3600, SUM(soma), SUM(contagem), MAX(maximo) FROM amostras_minuto "
                "WHERE t >= ? AND t < ? GROUP BY nome, (t / 3600) * 3600"
            )
            for h in horas_refazer:
                c.execute(sql_hora, (h, h + 3600))
            if limite_hora > self._hora_feita:
                c.execute(sql_hora, (self._hora_feita, limite_hora))
                self._hora_feita = limite_hora
            c.execute("COMMIT")
        except sqlite3.Error:
            c.execute("ROLLBACK")
            raise

    def _manter(self, agora: float) -> None:
        """Apply the retention of each table, sample the file size and renew the storage measurement.

        @param agora Current time.
        @llmdoc Runs at most once per minute. The file size is stored once per hour and kept for the longest retention.
        """
        c = self._conexao
        c.execute("BEGIN")
        try:
            for tabela in ("amostras_segundo", "amostras_minuto", "amostras_hora"):
                c.execute(f"DELETE FROM {tabela} WHERE t < ?", (int(agora - self._retencao[tabela]),))
            c.execute("DELETE FROM requisicoes WHERE hora < ?", (agora - self._retencao["requisicoes"],))
            c.execute("DELETE FROM tamanho_banco WHERE t < ?", (int(agora - max(self._retencao.values())),))
            if agora - self._ultima_amostra_tamanho >= _INTERVALO_TAMANHO_S:
                c.execute(
                    "INSERT OR REPLACE INTO tamanho_banco (t, bytes) VALUES (?, ?)",
                    (int(agora), self._bytes_arquivo()),
                )
                self._ultima_amostra_tamanho = agora
            c.execute("COMMIT")
        except sqlite3.Error:
            c.execute("ROLLBACK")
            raise
        medida = self._medir_armazenamento(agora)
        with self._trava_memoria:
            self._armazenamento = medida

    def _bytes_arquivo(self) -> int:
        """Add the sizes of the database file and of its WAL, which holds part of the data between checkpoints.

        @return Size in bytes.
        """
        total = 0
        for sufixo in ("", "-wal"):
            caminho = self._caminho + sufixo
            if os.path.exists(caminho):
                total += os.path.getsize(caminho)
        return total

    def _medir_armazenamento(self, agora: float) -> dict:
        """Measure size, rows per table and growth per day (the caller holds the database lock).

        @param agora Current time.
        @return Dictionary described in `armazenamento()`.
        @llmdoc The growth compares the current size with the oldest sample of the last 7 days; with less than 1 h
                between them it is None instead of an extrapolation.
        """
        c = self._conexao
        linhas = {}
        ultimas_24h = {}
        for tabela in _TABELAS:
            coluna = "hora" if tabela == "requisicoes" else "t"
            (linhas[tabela],) = c.execute(f"SELECT COUNT(*) FROM {tabela}").fetchone()
            (ultimas_24h[tabela],) = c.execute(
                f"SELECT COUNT(*) FROM {tabela} WHERE {coluna} >= ?", (agora - 86400,)
            ).fetchone()
        bytes_agora = self._bytes_arquivo()
        crescimento = None
        antiga = c.execute(
            "SELECT t, bytes FROM tamanho_banco WHERE t >= ? ORDER BY t LIMIT 1", (int(agora - 7 * 86400),)
        ).fetchone()
        if antiga is not None and agora - antiga[0] >= 3600:
            crescimento = (bytes_agora - antiga[1]) * 86400.0 / (agora - antiga[0])
        return {
            "bytes": bytes_agora,
            "linhas": linhas,
            "linhas_ultimas_24h": ultimas_24h,
            "crescimento_bytes_dia": crescimento,
            "retencao_s": dict(self._retencao),
            "medido_em": agora,
        }


def _p95(valores: list[float]) -> float | None:
    """Compute the 95th percentile by the nearest-rank method.

    @param valores Numeric values.
    @return The P95, or None for an empty list.
    """
    if not valores:
        return None
    ordenados = sorted(valores)
    return ordenados[max(0, math.ceil(0.95 * len(ordenados)) - 1)]
