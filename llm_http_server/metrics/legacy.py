"""Migration of metrics databases written before the schema had English names.

Responsibilities:
- Find the tables of the old schema in an open database.
- Move their rows to the current tables, renaming the metrics, the extra request fields and the end reasons.

The names in this module are the ones stored in the old files; they appear nowhere else in the package.

@package llm_http_server.metrics.legacy
@llmdoc Everything runs in one transaction: an interrupted migration leaves the old tables as they were, and the next
        start does it again.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

_SAMPLE_TABLES = {"amostras_segundo": "samples_second", "amostras_minuto": "samples_minute",
                  "amostras_hora": "samples_hour"}
_REQUESTS_TABLE = "requisicoes"
_SIZE_TABLE = "tamanho_banco"

_FIELDS = {
    "adiante": "ahead", "cancelado": "cancelled", "codigo_recusa": "refusal_code",
    "diagnostico_ferramentas": "tool_diagnostics", "disco_escrita_mb_s": "disk_write_mb_s",
    "disco_leitura_mb_s": "disk_read_mb_s", "duracao_ms": "duration_ms", "engram_espera_ms": "engram_wait_ms",
    "engram_faltas": "engram_misses", "erro": "error", "espera_entrada_ms": "entry_wait_ms", "faixas": "ranges",
    "fatias": "slices", "fatias_recusadas": "refused_slices", "fila": "queue", "fim": "end", "fim_ms": "end_ms",
    "gpu_mem_compartilhada_gb": "gpu_mem_shared_gb", "gpu_mem_dedicada_gb": "gpu_mem_dedicated_gb",
    "gpu_uso_pct": "gpu_usage_pct", "ids_distintos": "distinct_ids", "indice": "index", "inicio": "start",
    "inicio_ms": "start_ms",
    "liberado_ms": "released_ms", "linhas": "rows", "motivo": "reason", "mtp_aceitacao": "mtp_acceptance",
    "npu_uso_pct": "npu_usage_pct", "paginas": "pages", "pedacos": "chunks", "pedacos_feitos": "chunks_done",
    "por_pedaco": "per_chunk",
    "potencia_w": "power_w", "preaquecimento_engram": "engram_prewarm", "preparo_ms": "setup_ms",
    "ram_usada_gb": "ram_used_gb", "reingestao": "reingestion", "temperatura": "temperature",
    "tempo_por_token_ms": "time_per_token_ms", "ttft_com_preparo_ms": "ttft_with_setup_ms", "vaga": "slot",
}
"""Old name to current name of the metrics and of the extra request fields."""

_REASONS = {"cancelada": "cancelled", "chamada": "tool_call", "erro": "error", "fim_turno": "end_turn",
            "parada": "stop_sequence"}
"""Old value to current value of the end reason of a request."""


def _rename_keys(value: Any) -> Any:
    """Rename the keys of a decoded JSON value, at every depth.

    @param value Decoded JSON value.
    @return Copy with the current names.
    """
    if isinstance(value, dict):
        return {_FIELDS.get(key, key): _rename_keys(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rename_keys(item) for item in value]
    return value


def _current_extras(text: str | None) -> str | None:
    """Rename the extra fields of a request row.

    @param text JSON object stored in the `extras` column, or None.
    @return JSON object with the current names, or None.
    """
    if text is None:
        return None
    extras = _rename_keys(json.loads(text))
    if isinstance(extras.get("reason"), str):
        extras["reason"] = _REASONS.get(extras["reason"], extras["reason"])
    return json.dumps(extras, ensure_ascii=False)


def _old_tables(connection: sqlite3.Connection) -> set[str]:
    """List the tables of the old schema that the database still has.

    @param connection Open connection.
    @return Table names.
    """
    present = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return present & {*_SAMPLE_TABLES, _REQUESTS_TABLE, _SIZE_TABLE}


def migrate(connection: sqlite3.Connection) -> bool:
    """Move the rows of an old database to the current tables and drop the old ones.

    @param connection Open connection, in autocommit mode, whose current tables already exist.
    @return True when there was something to migrate.
    @throws sqlite3.Error The migration failed and was undone.
    @throws ValueError An `extras` column does not hold valid JSON; the migration was undone.
    @llmdoc A file used again by an old version after the migration has both sets of tables: samples of the same
            instant are merged and the requests are appended.
    """
    c = connection
    if not _old_tables(c):
        return False
    c.execute("BEGIN IMMEDIATE")
    try:
        old_tables = _old_tables(c)  # Another process may have migrated the file while this one waited.
        c.create_function("current_name", 1, lambda name: _FIELDS.get(name, name), deterministic=True)
        for old, new in _SAMPLE_TABLES.items():
            if old in old_tables:
                c.execute(
                    f"INSERT INTO {new} (name, t, total, count, maximum) "
                    f"SELECT current_name(nome), t, soma, contagem, maximo FROM {old} WHERE true "
                    f"ON CONFLICT(name, t) DO UPDATE SET total = total + excluded.total, "
                    f"count = count + excluded.count, maximum = MAX(maximum, excluded.maximum)"
                )
        if _REQUESTS_TABLE in old_tables:
            rows = c.execute(
                "SELECT hora, status, prompt, reaproveitado, saida, tok_s, duracao_ms, ttft_ms, mtp_aceitacao, extras "
                f"FROM {_REQUESTS_TABLE} ORDER BY id"
            )
            c.executemany(
                "INSERT INTO requests (time, status, prompt, reused, output, tok_s, duration_ms, ttft_ms, "
                "mtp_acceptance, extras) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (row[:-1] + (_current_extras(row[-1]),) for row in rows),
            )
        if _SIZE_TABLE in old_tables:
            c.execute(f"INSERT OR IGNORE INTO database_size (t, bytes) SELECT t, bytes FROM {_SIZE_TABLE}")
        for table in old_tables:
            c.execute(f"DROP TABLE {table}")
        c.execute("COMMIT")
    except BaseException:
        c.execute("ROLLBACK")
        raise
    return bool(old_tables)
