/**
 * @file Migration of what older versions saved in the browser, before the storage had English names.
 *
 * Responsibilities:
 * - Move the saved preferences (theme, dashboard mode, history window) and the saved chats to the current keys.
 * - Rename the fields and the enumerated values of the saved chats, without touching what the user or the model wrote.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.LegacyStorage`. `session.js` calls it before reading any saved value, so load it first. The
 *         names in this file are the ones the older versions stored; they appear nowhere else in the pages.
 */
'use strict';

(() => {
  // Old suffix to current suffix, with the values that changed too.
  const PREFERENCES = {
    tema: ['theme', { claro: 'light', escuro: 'dark' }],
    modo: ['mode', { basico: 'basic', avancado: 'advanced' }],
    janela: ['range', {}],
    'chat.ativa': ['chat.active', {}],
    'chat.versao_padroes': ['chat.defaults_version', {}],
  };
  const OLD_CHATS = 'chat.conversas';
  const CHATS = 'chat.conversations';
  const FIELDS = {
    anexos: 'attachments', cache_prefixo_disponivel: 'prefix_cache_available', caracteres: 'characters',
    caracteres_originais: 'original_characters', carregando: 'loading', categoria: 'category', compactado: 'compacted',
    conteudo: 'content', criada: 'created', duracao_ms: 'duration_ms', erro: 'error', extensao: 'extension',
    extrator: 'extractor', linguagem: 'language', medicao_separada: 'separate_measurement', mensagens: 'messages',
    metricas: 'metrics', modo_raciocinio: 'thinking_mode', motivo: 'reason', mtp_aceitacao: 'mtp_acceptance',
    nome: 'name', paginas: 'pages', papel: 'role', parar: 'stop', preparo_ms: 'setup_ms',
    primeira_resposta_ms: 'first_answer_ms', primeiro_trecho_ms: 'first_chunk_ms', raciocinio: 'thinking',
    sistema: 'system', tamanho_bytes: 'size_bytes', temperatura: 'temperature',
    temperatura_personalizada: 'custom_temperature', texto: 'text', titulo: 'title', tokens_estimados: 'estimated_tokens',
    tokens_prompt: 'prompt_tokens', tokens_reaproveitados: 'reused_tokens', tokens_saida: 'output_tokens',
    truncado: 'truncated', ttft_com_preparo_ms: 'ttft_with_setup_ms',
  };
  // Current field to the values that changed in it.
  const VALUES = {
    category: { codigo: 'code', imagem: 'image', texto: 'text' },
    reason: { interrompida: 'interrupted' },
    thinking_mode: { desligado: 'off' },
    title: { 'Nova conversa': 'New chat' },
  };

  /**
   * Rename the fields of a saved value, at every depth.
   * @param {*} value Value read from the JSON.
   * @returns {*} Copy with the current names.
   * @llmdoc Texts change only in the fields listed in `VALUES`; what the user or the model wrote is never one of them.
   */
  function convert(value) {
    if (Array.isArray(value)) return value.map(convert);
    if (!value || typeof value !== 'object') return value;
    const converted = {};
    for (const [oldName, item] of Object.entries(value)) {
      const name = Object.hasOwn(FIELDS, oldName) ? FIELDS[oldName] : oldName;
      const values = typeof item === 'string' && Object.hasOwn(VALUES, name) ? VALUES[name] : {};
      converted[name] = typeof item === 'string' && Object.hasOwn(values, item) ? values[item] : convert(item);
    }
    return converted;
  }

  /**
   * Move the saved chats to the current key.
   * @param {string} prefix Storage prefix of the product.
   * @returns {void}
   * @throws {Error} The old chats are unreadable or the storage refused the new ones; the old ones stay as they were.
   * @llmdoc The old copy leaves before the new one is written, because both may not fit in the quota together, and comes back
   *         when the write fails. Chats that an old version saved after the migration join the current ones, except the
   *         empty ones it creates by itself.
   */
  function migrateChats(prefix) {
    const oldKey = `${prefix}.${OLD_CHATS}`;
    const key = `${prefix}.${CHATS}`;
    const oldText = localStorage.getItem(oldKey);
    if (oldText === null) return;
    const saved = convert(JSON.parse(oldText));
    const old = Array.isArray(saved) ? saved.filter((chat) => chat && typeof chat === 'object') : [];
    const currentText = localStorage.getItem(key);
    const current = currentText === null ? null : JSON.parse(currentText);
    const known = new Set((current || []).map((chat) => chat && chat.id));
    const chats = current
      ? [...current, ...old.filter((chat) => !known.has(chat.id) && Array.isArray(chat.messages) && chat.messages.length)]
      : old;
    localStorage.removeItem(oldKey);
    try {
      localStorage.setItem(key, JSON.stringify(chats));
    } catch (error) {
      localStorage.setItem(oldKey, oldText);
      throw error;
    }
  }

  /**
   * Move everything an older version saved to the current keys.
   * @param {string} prefix Storage prefix of the product.
   * @returns {void}
   * @llmdoc Does nothing when there is nothing old or the browser blocks the storage. A value already saved under the
   *         current key wins over the old one. A failure goes to the console and the next page load tries again.
   */
  function migrate(prefix) {
    try {
      if (!window.localStorage) return;
    } catch (error) {
      return; // Blocked by the browser settings: there is nothing to migrate.
    }
    try {
      migrateChats(prefix);
      for (const [oldSuffix, [suffix, values]] of Object.entries(PREFERENCES)) {
        const old = localStorage.getItem(`${prefix}.${oldSuffix}`);
        if (old === null) continue;
        if (localStorage.getItem(`${prefix}.${suffix}`) === null) {
          localStorage.setItem(`${prefix}.${suffix}`, Object.hasOwn(values, old) ? values[old] : old);
        }
        localStorage.removeItem(`${prefix}.${oldSuffix}`);
      }
    } catch (error) {
      console.error('Could not migrate what an older version saved in this browser:', error);
    }
  }

  window.LegacyStorage = Object.freeze({ migrate });
})();
