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
   * Join the chats an old version saved to the current ones.
   * @param {Array<Object>} current Chats under the current key.
   * @param {Array<Object>} old Converted chats of the old key.
   * @param {boolean} keepEmpty Whether a chat without messages is kept.
   * @returns {Array<Object>} Current chats, with what only the old key had.
   * @llmdoc An old version may go on writing after the migration, in a tab that was already open. A chat that only grew
   *         there gives its new messages to the current one; a chat whose messages differ is kept twice. After the first migration, an
   *         empty chat is only the one an old version creates by itself.
   */
  function joinChats(current, old, keepEmpty) {
    const joined = current.slice();
    const texts = (chat) => (Array.isArray(chat.messages) ? chat.messages : [])
      .map((message) => JSON.stringify([message && message.role, message && message.content]));
    const startsWith = (long, short) => short.every((text, index) => text === long[index]);
    for (const chat of old) {
      const oldTexts = texts(chat);
      if (!oldTexts.length && !keepEmpty) continue;
      const index = joined.findIndex((item) => item && item.id === chat.id);
      if (index < 0) {
        joined.push(chat);
        continue;
      }
      const currentTexts = texts(joined[index]);
      if (startsWith(currentTexts, oldTexts)) continue;
      if (startsWith(oldTexts, currentTexts)) {
        joined[index] = { ...joined[index], messages: [...(joined[index].messages || []), ...chat.messages.slice(currentTexts.length)] };
      } else joined.splice(index + 1, 0, { ...chat, id: `${chat.id}-old-${Date.now().toString(36)}` });
    }
    return joined;
  }

  /**
   * Return the `sessionStorage`.
   * @returns {Storage|null} Storage of this tab, or null when the browser blocks it.
   * @llmdoc Only the move of a chat larger than the free space needs it.
   */
  function sessionStore() {
    try {
      return window.sessionStorage || null;
    } catch (error) {
      return null;
    }
  }

  /**
   * Move the saved chats to the current key.
   * @param {string} prefix Storage prefix of the product.
   * @returns {void}
   * @throws {Error} The old chats are unreadable or the storage refused some of them, which stay under the old key.
   * @llmdoc A chat only leaves the old key after it is under the new one. When both copies do not fit in the quota together,
   *         the chats move in smaller and smaller groups, each one giving back the space the next one needs. A single chat
   *         larger than the free space waits in the `sessionStorage`, which has its own quota, while it changes keys.
   */
  function migrateChats(prefix) {
    const oldKey = `${prefix}.${OLD_CHATS}`;
    const key = `${prefix}.${CHATS}`;
    const session = sessionStore();
    const waiting = session && session.getItem(oldKey);
    const oldText = localStorage.getItem(oldKey);
    if (oldText === null && waiting === null) return;
    let left = oldText === null ? [] : JSON.parse(oldText);
    if (!Array.isArray(left)) throw new Error(`${oldKey} is not a list of chats`);
    const parked = waiting === null ? [] : JSON.parse(waiting);
    left = [...parked, ...left];
    const currentText = localStorage.getItem(key);
    let current = currentText === null ? [] : JSON.parse(currentText);
    if (!Array.isArray(current)) throw new Error(`${key} is not a list of chats`);
    const keepEmpty = currentText === null;

    const writeLeft = (chats) => {
      if (chats.length) localStorage.setItem(oldKey, JSON.stringify(chats));
      else localStorage.removeItem(oldKey);
    };
    const move = (group) => {
      const joined = joinChats(current, group.map(convert), keepEmpty);
      const others = left.filter((chat) => !group.includes(chat));
      try {
        localStorage.setItem(key, JSON.stringify(joined));
      } catch (error) {
        if (group.length > 1) {
          const half = Math.ceil(group.length / 2);
          move(group.slice(0, half));
          move(group.slice(half));
          return;
        }
        // One chat larger than the free space: it has to leave the old key first.
        if (!session) throw error;
        session.setItem(oldKey, JSON.stringify(left.filter((chat) => group.includes(chat) || parked.includes(chat))));
        writeLeft(others);
        try {
          localStorage.setItem(key, JSON.stringify(joined));
        } catch (stillFull) {
          writeLeft(left); // If another tab took the space, the copy in `sessionStorage` is used on the next load.
          session.removeItem(oldKey);
          throw stillFull;
        }
      }
      current = joined;
      left = others;
      writeLeft(left);
      if (session) session.removeItem(oldKey);
    };
    left = left.filter((chat) => chat && typeof chat === 'object');
    move(left);
  }

  /**
   * Move everything an older version saved to the current keys.
   * @param {string} prefix Storage prefix of the product.
   * @returns {void}
   * @llmdoc Does nothing when there is nothing old or the browser blocks the storage. A value already saved under the
   *         current key wins over the old one. Each value moves by itself: a failure goes to the console, does not stop the
   *         others and is tried again on the next page load.
   */
  function migrate(prefix) {
    try {
      if (!window.localStorage) return;
    } catch (error) {
      return; // Blocked by the browser settings: there is nothing to migrate.
    }
    const attempt = (step) => {
      try {
        step();
      } catch (error) {
        console.error('Could not migrate what an older version saved in this browser:', error);
      }
    };
    attempt(() => migrateChats(prefix));
    for (const [oldSuffix, [suffix, values]] of Object.entries(PREFERENCES)) {
      attempt(() => {
        const old = localStorage.getItem(`${prefix}.${oldSuffix}`);
        if (old === null) return;
        if (localStorage.getItem(`${prefix}.${suffix}`) === null) {
          localStorage.setItem(`${prefix}.${suffix}`, Object.hasOwn(values, old) ? values[old] : old);
        }
        localStorage.removeItem(`${prefix}.${oldSuffix}`);
      });
    }
  }

  window.LegacyStorage = Object.freeze({ migrate });
})();
