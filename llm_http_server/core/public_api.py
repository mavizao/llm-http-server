"""Public (English) names of the JSON keys and enumerated values the server answers.

Responsibilities:
- Hold the single map from internal key (Portuguese) to public key, used by `/api/*`, the metrics stream, `/health`,
  the extras of `/v1/models` and the metrics extension of the OpenAI usage chunk.
- Hold the single map of enumerated values (engine state, switch phase, request reason, cache mode, attachment
  category) and translate them only at known paths.
- Describe the engine capabilities in public form.

The code keeps internal keys and values in Portuguese: engine state, queue, catalog, registry (whose SQLite files
already exist on disk), switch state files and engine protocols. The conversion happens only on the way out, so no
internal comparison and no stored file changes.

@package llm_http_server.core.public_api
@llmdoc A key outside the map goes out as it is, which is how English telemetry added by an engine passes through.
        Values are translated by path, never by a loose key name, because the same internal key (`estado`, `fase`,
        `modo`, `motivo`) carries different domains in different places.
"""

from __future__ import annotations

from typing import Any

from ..contract import Capacidades, Motor

CHAVES_API: dict[str, str] = {
    "estado": "state", "fila": "queue", "em_curso": "in_flight", "contexto": "context",
    "contexto_usado": "context_used", "contexto_max": "max_context", "modelo": "model", "modelos": "models",
    "modelo_nome": "model_name", "modelo_ativo": "active_model", "vaga": "slot", "vagas": "slots",
    "requisicao_atual": "current_request", "motor_real": "real_engine", "cache_prefixo": "prefix_cache",
    "sequencias": "sequences", "lote": "batch", "partida_motor": "engine_start", "gdn_mxfp4_modo": "gdn_mxfp4_mode",
    "gdn_mxfp4_modos": "gdn_mxfp4_modes", "progresso": "progress", "consumidos": "consumed",
    "tokens_prompt": "prompt_tokens", "tokens_saida": "output_tokens", "passos": "steps",
    "drafts_aceitos": "accepted_drafts", "aceitacao": "acceptance", "idade_ms": "age_ms", "encerrando": "closing",
    "nome": "name", "familia": "family", "familia_ui": "ui_family", "arquitetura": "architecture",
    "camadas": "layers", "oculto": "hidden", "especialistas": "experts", "hc_posto": "hc_rank",
    "pasta_pesos": "weights_dir", "dll_pasta": "dll_dir", "modo": "mode", "rota_lote": "batch_route",
    "descricao": "description", "ativo": "active", "disponivel": "available", "berco": "cradle",
    "producao": "production", "perfis": "profiles", "perfis_indisponiveis": "unavailable_profiles",
    "indisponiveis": "unavailable", "padrao": "default", "producao_padrao": "default_production", "lado": "side",
    "trocavel": "switchable", "em_prova": "on_trial", "perfil": "profile", "perfil_ativo": "active_profile",
    "perfil_rotulo": "profile_label", "perfil_origem": "profile_origin", "rotulo": "label", "catalogado": "cataloged",
    "casado_por_dll": "matched_by_dll", "troca": "switch", "troca_modelo": "model_switch",
    "troca_habilitada": "switch_enabled", "em_andamento": "in_progress", "fase": "phase", "erro": "error",
    "motivo": "reason", "atualizado_em": "updated_at", "ja_ativo": "already_active", "aceito": "accepted",
    "sessao": "session", "residente_pid": "resident_pid", "contaminado": "contaminated", "ultimo_erro": "last_error",
    "trava_gpu": "gpu_lock", "requisicoes_na_troca": "requests_in_switch",
    "liberar_apos_ocioso_s": "release_after_idle_s", "intervalo_cessao_s": "yield_interval_s", "cessao": "yield",
    "instante": "timestamp", "opcoes_retiradas_lote": "batch_removed_options",
    "programas_justapostos": "juxtaposed_programs", "posicao_guardada": "saved_position",
    "reaproveitamentos": "reuses", "reaproveitamentos_radix_cross_vaga": "radix_cross_slot_reuses",
    "tokens_reaproveitados": "reused_tokens", "invalidacoes": "invalidations",
    "ultimo_motivo_invalidacao": "last_invalidation_reason", "origem": "origin", "prefixo": "prefix",
    "posicoes_por_vaga": "positions_per_slot", "nos_radix": "radix_nodes", "capacidade": "capacity",
    "ocupadas": "occupied", "passos_lote": "batch_steps", "sequencias_por_passo": "sequences_per_step",
    "linhas": "rows", "falha": "failure", "politica_lote_npu": "npu_batch_policy",
    "blocos_agrupados_d0": "grouped_blocks_d0", "instantaneo": "snapshot", "razao_tokens": "token_ratio",
    "tempo_no_ar_s": "uptime_s", "fontes_sistema": "system_sources", "vazao_ao_vivo": "live_throughput",
    "agora": "now", "metricas": "metrics", "agregados": "aggregates", "armazenamento": "storage",
    "erro_gravacao": "write_error", "ultimo": "last", "serie": "series", "amostra": "sample_count",
    "requisicoes_por_minuto": "requests_per_minute", "taxa_reaproveitamento_cache": "cache_reuse_rate",
    "taxa_reingestao": "reingestion_rate", "reingestao": "reingestion", "mtp_aceitacao_media": "mtp_acceptance_mean",
    "linhas_ultimas_24h": "rows_last_24h", "crescimento_bytes_dia": "growth_bytes_per_day",
    "retencao_s": "retention_s", "medido_em": "measured_at", "amostras_segundo": "samples_second",
    "amostras_minuto": "samples_minute", "amostras_hora": "samples_hour", "requisicoes": "requests",
    "carga": "loaded_at", "ultima_hora": "last_hour", "ultimas_24h": "last_24h", "desde_carga": "since_load",
    "gerados": "generated", "prefill_novo": "new_prefill", "em_cache": "cached", "fonte": "source",
    "intervalo_s": "interval_s", "pedidos": "requests", "inicio": "start", "fim": "end",
    "ram_usada_gb": "ram_used_gb", "gpu_uso_pct": "gpu_usage_pct", "gpu_mem_dedicada_gb": "gpu_mem_dedicated_gb",
    "gpu_mem_compartilhada_gb": "gpu_mem_shared_gb", "potencia_w": "power_w", "disco_leitura_mb_s": "disk_read_mb_s",
    "disco_escrita_mb_s": "disk_write_mb_s", "npu_uso_pct": "npu_usage_pct",
    "tempo_por_token_ms": "time_per_token_ms", "mtp_aceitacao": "mtp_acceptance", "duracao_ms": "duration_ms",
    "engram_faltas": "engram_misses", "engram_espera_ms": "engram_wait_ms", "preparo_ms": "setup_ms",
    "ttft_com_preparo_ms": "ttft_with_setup_ms", "hora": "time", "reaproveitado": "reused", "saida": "output",
    "espera_entrada_ms": "entry_wait_ms", "diagnostico_ferramentas": "tool_diagnostics",
    "preaquecimento_engram": "engram_prewarm", "pedacos": "chunks", "pedacos_feitos": "chunks_done",
    "cancelado": "cancelled", "adiante": "ahead", "por_pedaco": "per_chunk", "indice": "index",
    "ids_distintos": "distinct_ids", "faixas": "ranges", "fatias": "slices", "fatias_recusadas": "refused_slices",
    "codigo_recusa": "refusal_code", "liberado_ms": "released_ms", "inicio_ms": "start_ms", "fim_ms": "end_ms",
    "categoria": "category", "extensao": "extension", "linguagem": "language", "tamanho_bytes": "size_bytes",
    "paginas": "pages", "caracteres": "characters", "caracteres_originais": "original_characters",
    "truncado": "truncated", "tokens_estimados": "estimated_tokens", "extrator": "extractor", "texto": "text",
    "temperatura": "temperature",
}
"""Internal key to public key. Two internal names share a public name only when they never appear in the same
dictionary (`requisicoes` and `pedidos` both become `requests`)."""

VALORES_PUBLICOS_EN: dict[str, dict[str, str]] = {
    "estado_motor": {
        "ocioso": "idle", "lendo": "reading", "gerando": "generating", "fila": "queued", "erro": "error",
        "entrando": "admitting", "concluindo": "finishing",
    },
    "fase_troca": {
        "ocioso": "idle", "iniciando": "starting", "preparando": "preparing", "pausando_atual": "pausing_current",
        "instalando_destino": "installing_target", "subindo_destino": "starting_target", "trocando": "switching",
        "aguardando_saude": "waiting_for_health", "concluido": "done", "erro": "error", "expirado": "expired",
        "preparando_config": "preparing_config", "reiniciando_worker": "restarting_worker",
        "aguardando_worker": "waiting_for_worker", "reiniciando_http": "restarting_http",
    },
    "motivo_requisicao": {
        "fim_turno": "end_turn", "max_tokens": "max_tokens", "parada": "stop_sequence", "chamada": "tool_call",
        "erro": "error", "cancelada": "cancelled",
    },
    "sessao_motor_real": {
        "ausente": "absent", "preparando": "preparing", "pronta": "ready",
    },
    "modo_motor": {
        "sessao_continua": "continuous_session", "troca_por_requisicao": "session_per_request",
        "sessao_aberta": "open_session", "lote": "batch",
    },
    "modo_cache_prefixo": {
        "vaga": "slot", "sessao": "session",
    },
    "motivo_invalidacao": {
        "erro": "error", "troca_nova": "new_exchange", "base_zero": "base_zero", "recusa": "refusal",
        "interrupcao": "interruption", "fim_troca": "exchange_end", "radix_externo": "external_radix",
    },
    "categoria_anexo": {
        "codigo": "code", "texto": "text",
    },
    "extrator_anexo": {
        "texto": "text", "interno": "internal",
    },
}
"""Public value of each internal enumerated value, by field."""

Caminhos = tuple[tuple[tuple[str, ...], str], ...]
"""Pairs (path of internal keys, field of VALORES_PUBLICOS_EN); `[]` in a path is each item of a list."""

CAMINHOS_ESTADO: Caminhos = (
    (("estado",), "estado_motor"),
    (("sequencias", "[]", "estado"), "estado_motor"),
    (("motor_real", "sessao"), "sessao_motor_real"),
    (("motor_real", "modo"), "modo_motor"),
    (("modelo_ativo", "modo"), "modo_motor"),
    (("cache_prefixo", "modo"), "modo_cache_prefixo"),
    (("cache_prefixo", "ultimo_motivo_invalidacao"), "motivo_invalidacao"),
    (("lote", "prefixo", "ultimo_motivo_invalidacao"), "motivo_invalidacao"),
    (("troca_modelo", "fase"), "fase_troca"),
)
"""Enumerated values of the engine state."""
CAMINHOS_CATALOGO: Caminhos = (
    (("troca", "fase"), "fase_troca"),
    (("modelos", "[]", "modelo_ativo", "modo"), "modo_motor"),
)
"""Enumerated values of `GET /api/modelos`."""
CAMINHOS_TROCA: Caminhos = ((("fase",), "fase_troca"), (("troca", "fase"), "fase_troca"))
"""Enumerated values of `GET /api/modelo/troca` and of the answer of `POST /api/modelo/trocar`."""
CAMINHOS_REQUISICOES: Caminhos = ((("[]", "motivo"), "motivo_requisicao"),)
"""Enumerated values of `GET /api/requisicoes`."""
CAMINHOS_ANEXO: Caminhos = ((("categoria",), "categoria_anexo"), (("extrator",), "extrator_anexo"))
"""Enumerated values of `POST /api/anexos/extrair`."""
CAMINHOS_MODELOS_OPENAI: Caminhos = ((("[]", "modelo_ativo", "modo"), "modo_motor"),)
"""Enumerated values of the `data` list of `GET /v1/models`."""

MIDIAS_PUBLICAS = {"imagem": "images", "video": "video", "pdf": "pdf"}
"""Public name of each media type in `capabilities.media`."""


def chaves_em_ingles(objeto: Any) -> Any:
    """Convert the keys of a response body to their public names.

    @param objeto Body ready for `json.dumps`.
    @return Copy with the keys translated at every depth; tuples become lists.
    @llmdoc Never changes the object received, which may be shared internal state.
    """
    if isinstance(objeto, dict):
        return {(CHAVES_API.get(chave, chave) if isinstance(chave, str) else chave): chaves_em_ingles(valor)
                for chave, valor in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [chaves_em_ingles(valor) for valor in objeto]
    return objeto


def valor_publico_en(campo: str, valor: Any) -> Any:
    """Return the public value of an internal enumerated value.

    @param campo Field of VALORES_PUBLICOS_EN.
    @param valor Internal value.
    @return Public value; anything outside the map comes back unchanged.
    @throws KeyError Unknown field, which is a programming error.
    """
    mapa = VALORES_PUBLICOS_EN[campo]
    return mapa.get(valor, valor) if isinstance(valor, str) else valor


def _traduzir_caminho(objeto: Any, caminho: tuple[str, ...], campo: str) -> Any:
    """Translate the value at the end of a path, copying only the containers on the way.

    @param objeto Current point of the body.
    @param caminho Remaining steps.
    @param campo Field of VALORES_PUBLICOS_EN.
    @return Object with the value translated, or the same object when the path does not exist in it.
    """
    if not caminho:
        return valor_publico_en(campo, objeto)
    passo, resto = caminho[0], caminho[1:]
    if passo == "[]":
        if isinstance(objeto, (list, tuple)):
            return [_traduzir_caminho(item, resto, campo) for item in objeto]
        return objeto
    if isinstance(objeto, dict) and passo in objeto:
        copia = dict(objeto)
        copia[passo] = _traduzir_caminho(objeto[passo], resto, campo)
        return copia
    return objeto


def valores_em_ingles(objeto: Any, caminhos: Caminhos) -> Any:
    """Translate the enumerated values of a body that still has internal keys.

    @param objeto Body with internal keys.
    @param caminhos One of the CAMINHOS_* constants.
    @return Copy with the values translated. Call it before `chaves_em_ingles`: the paths use internal keys.
    """
    for caminho, campo in caminhos:
        objeto = _traduzir_caminho(objeto, caminho, campo)
    return objeto


def publicar(objeto: Any, caminhos: Caminhos = ()) -> Any:
    """Translate values and keys of a response body.

    @param objeto Body with internal keys.
    @param caminhos Paths of its enumerated values.
    @return Public body.
    """
    return chaves_em_ingles(valores_em_ingles(objeto, caminhos))


def capacidades_publicas(motor: Motor) -> dict[str, Any]:
    """Describe the engine capabilities for the web pages and API clients.

    @param motor Engine.
    @return The `capabilities` block of the public state.
    @throws ValueError Invalid sampling configuration of the engine (`padroes_amostragem`).
    """
    capacidades: Capacidades = motor.capacidades
    return {
        "media": [publico for interno, publico in MIDIAS_PUBLICAS.items() if interno in capacidades.midias],
        "parameters": sorted(capacidades.parametros),
        "default_thinking": capacidades.raciocinio_padrao,
        "thinking_efforts": list(capacidades.esforcos_raciocinio),
        "thinking_effort_labels": dict(capacidades.rotulos_esforco),
        "default_max_tokens": capacidades.max_tokens_padrao,
        "max_output_tokens": capacidades.saida_maxima,
        "default_sampling": {"thinking": chaves_em_ingles(motor.padroes_amostragem(True)),
                             "non_thinking": chaves_em_ingles(motor.padroes_amostragem(False))},
    }
