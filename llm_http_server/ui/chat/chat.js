/**
 * Behavior of the chat page (`GET /chat`).
 *
 * Responsibilities:
 * - Keep several chats in the `localStorage`, each one with its own system instruction and settings (output limit,
 *   temperature, stop sequences and thinking preference), listed on the side by date; thinking and output limit also have
 *   quick selectors below the composer.
 * - Bring the chats saved by older versions to the current format when they are loaded.
 * - Show the thinking collapsed and apart from the answer, in the stream and in the history, from the
 *   `reasoning_content` the server already separates; resending reasoning is a separate, opt-in setting per chat.
 * - Send `POST /v1/chat/completions` with `stream: true` and `stream_options.include_usage`, read the events through the
 *   `ReadableStream` of `fetch` and render the text as safe Markdown as it arrives.
 * - Offer attachments: text, code and PDF files, extracted by the server, and images, videos and scanned PDF files, sent
 *   inline and only when `capabilities.media` declares them.
 * - Offer stop (button or Esc), regenerate the last answer and edit the last message of the user.
 * - Show the prefill and decode rates measured by the engine in a discreet line per answer, with the details collapsed;
 *   read `GET /api/state` for the engine state and the prefill progress.
 * - Scroll by itself only while the user is at the end of the chat, with a button to go back to the latest message.
 * - Always show the active model and profile, and let the user switch them, with confirmation and progress in the shared
 *   dialog.
 * - With `?demo=1`, load sample chats in memory and simulate the stream, without calling the server or writing to the
 *   `localStorage`.
 *
 * @package llm_http_server.ui.chat
 * @llmdoc Depends on `markdown.js` (`window.MarkdownRenderer`), `../common/session.js` (`window.SessionApp`: brand,
 *         storage keys and 401), `../common/selector.js` (`window.SelectorApp`) and `../common/modal.js`
 *         (`window.ModalApp`).
 */
(function () {
  'use strict';

  const BRAND = window.SessionApp.brand;
  const CONVERSATIONS_KEY = window.SessionApp.key('chat.conversations');
  const ACTIVE_KEY = window.SessionApp.key('chat.active');
  const THEME_KEY = window.SessionApp.key('theme');
  const DEFAULTS_VERSION_KEY = window.SessionApp.key('chat.defaults_version');
  const CURRENT_DEFAULTS_VERSION = '3';
  // Defaults that older versions wrote in every chat, by the version recorded in the browser ('' = none).
  const OLD_MAX_TOKENS = { '': 1024, 2: 16384 };
  const OLD_TEMPERATURE = 0.0;
  const OLD_FIXED_TEMPERATURES = { thinking: 1.0, direct: 0.7 };
  const DEFAULT_PARAMETERS = {
    system: '',
    max_tokens: null,
    temperature: 0.7,
    custom_temperature: false,
    stop: []
  };
  const DEFAULT_TITLE = 'New chat';
  const LOCALIDADE = 'en-US';
  const ENGINE_MODE_LABELS = {
    continuous_session: 'continuous session',
    session_per_request: 'session per request',
    open_session: 'open session',
    batch: 'batch'
  };
  const UNKNOWN_ENGINE_MODE_LABEL = 'other';
  // Separator between model ID and profile ID in the options of the profile dropdown (`<model>|<profile>`); no model or
  // profile ID has this character.
  const MODEL_PROFILE_SEPARATOR = '|';
  const IDLE_STATE_INTERVAL_MS = 3000;
  const ACTIVE_STATE_INTERVAL_MS = 400;
  const END_DISTANCE_PX = 80;
  const DRAWER_WIDTH = window.matchMedia('(max-width: 899px)');
  const ICONS = {
    copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
    regenerate: '<path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v5h-5"/>',
    edit: '<path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>',
    erase: '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/>',
    alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>'
  };
  const SUGGESTIONS = [
    ['Explain a concept', 'How does prefix caching work in a language model?',
      'Explain, with a simple example, how prefix caching works in language models.'],
    ['Write code', 'Python function that summarizes a CSV',
      'Write a Python function that reads a CSV and returns the mean of each numeric column.'],
    ['Compare options', 'Table with SQLite, PostgreSQL and MySQL',
      'Build a table comparing SQLite, PostgreSQL and MySQL for a small system.'],
    ['Review a text', 'Grammar, clarity and tone',
      'Review the following text, fixing the grammar and making it clearer:\n\n']
  ];
  const QUICK_LIMITS = [1024, 2048, 4096, 8192, 16384];
  const EFFORT_ORDER = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
  const EFFORT_LABELS = { minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'Extra-high', max: 'Maximum' };
  const THINKING_END_DISTANCE_PX = 24;
  const EXTRACTED_FIELDS = ['name', 'category', 'extension', 'language', 'size_bytes', 'pages', 'characters',
    'original_characters', 'truncated', 'estimated_tokens', 'extractor', 'text'];

  const { render: renderMarkdown, advanceBoundary } = window.MarkdownRenderer;
  // What each Markdown region shows: `{text, prefix, fixedNodes, inProgress}` (see `updateMarkdown`).
  const drawnMarkdown = new WeakMap();
  // Copy buttons showing a result: button to `{label, timer}` (see `copyText`).
  const copyNotices = new WeakMap();
  const elements = {
    main: document.getElementById('main-area'),
    dropZone: document.getElementById('drop-zone'),
    messages: document.getElementById('messages'),
    scroll: document.getElementById('chat-scroll'),
    goToEnd: document.getElementById('go-to-end'),
    conversationsPanel: document.getElementById('chats-panel'),
    sidebarVeil: document.getElementById('sidebar-veil'),
    parametersPanel: document.getElementById('settings-panel'),
    conversationTitle: document.getElementById('chat-title'),
    demoBadge: document.getElementById('demo-badge'),
    modelBadge: document.getElementById('model-badge'),
    profileBadge: document.getElementById('profile-badge'),
    cacheSummary: document.getElementById('cache-summary'),
    openConversations: document.getElementById('open-chats'),
    openParameters: document.getElementById('open-settings'),
    parametersSummary: document.getElementById('settings-summary'),
    quickThinking: document.getElementById('quick-thinking'),
    quickMaxTokens: document.getElementById('quick-max-tokens'),
    list: document.getElementById('chat-list'),
    input: document.getElementById('input'),
    composer: document.getElementById('composer'),
    attachButton: document.getElementById('attach-button'),
    fileInput: document.getElementById('file-input'),
    attachmentList: document.getElementById('attachment-list'),
    attachmentError: document.getElementById('attachment-error'),
    keyboardShortcut: document.getElementById('keyboard-shortcut'),
    dropHelp: document.getElementById('drop-help'),
    limitHint: document.getElementById('limit-hint'),
    send: document.getElementById('send-button'),
    stop: document.getElementById('stop-button'),
    new: document.getElementById('new-chat-button'),
    theme: document.getElementById('theme-button'),
    engineState: document.getElementById('engine-state'),
    stateText: document.getElementById('state-text'),
    progress: document.getElementById('engine-progress'),
    progressLabel: document.getElementById('progress-label'),
    progressTime: document.getElementById('progress-time'),
    progressTrack: document.getElementById('progress-track'),
    progressBar: document.getElementById('progress-bar'),
    system: document.getElementById('param-system'),
    maxTokens: document.getElementById('param-max-tokens'),
    thinking: document.getElementById('param-thinking'),
    thinkingHistory: document.getElementById('param-thinking-history'),
    thinkingHistoryCurrent: document.getElementById('thinking-history-current'),
    thinkingHistoryAll: document.getElementById('thinking-history-all'),
    thinkingHistoryHint: document.getElementById('thinking-history-hint'),
    temperature: document.getElementById('param-temperature'),
    temperatureOutput: document.getElementById('temperature-output'),
    stopField: document.getElementById('param-stop')
  };
  const SHORTCUTS_TEXT = elements.keyboardShortcut.innerHTML;
  const ACCEPTED_DOCUMENTS = elements.fileInput.accept;
  const modelSelectorUI = elements.modelBadge ? window.SelectorApp.create(elements.modelBadge, {
    ariaLabel: 'Active model',
    withDot: true,
    emptyText: 'Model…',
    menuMinWidth: 240,
    onChoose: function (chosen) {
      if (state.multiEngine) chooseServedModel(chosen);
      else requestModelSwitch(chosen);
    }
  }) : null;
  const profileSelectorUI = elements.profileBadge ? window.SelectorApp.create(elements.profileBadge, {
    ariaLabel: 'Slots and context profile',
    withDot: false,
    emptyText: 'Profile…',
    menuMinWidth: 260,
    onChoose: function (chosen) {
      const position = chosen.indexOf(MODEL_PROFILE_SEPARATOR);
      if (position > 0) {
        const change = state.multiEngine ? requestModelLoad : requestModelSwitch;
        change(chosen.slice(0, position), chosen.slice(position + 1));
      }
    }
  }) : null;
  const ATTACHMENT_LIMIT_BYTES = 25 * 1024 * 1024;
  const MEDIA_LIMIT_BYTES = 24 * 1024 * 1024;
  const TOTAL_MEDIA_LIMIT_BYTES = 42 * 1024 * 1024;
  const HISTORY_MEDIA_BUDGET_BYTES = 32 * 1024 * 1024;
  const IMAGE_MIMES = {
    'image/png': '.png',
    'image/jpeg': '.jpg',
    'image/jpg': '.jpg',
    'image/webp': '.webp',
    'image/gif': '.gif'
  };
  const IMAGE_EXTS = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif'
  };
  const VIDEO_MIMES = {
    'video/mp4': '.mp4',
    'video/webm': '.webm',
    'video/quicktime': '.mov'
  };
  const VIDEO_EXTS = {
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime'
  };
  // Name in `capabilities.media` of each attachment category sent inline.
  const CATEGORY_MEDIA = { image: 'images', video: 'video', pdf_visual: 'pdf' };
  const MEDIA_NAMES = { images: 'images', video: 'videos', pdf: 'scanned PDF files' };

  const state = {
    conversations: [],
    activeId: null,
    controller: null,
    generating: false,
    sending: null,
    model: '',
    modelName: '',
    realStateModelId: '',
    activeModel: null,
    capabilities: null,
    historicoDoModelo: null,
    media: new Set(),
    efforts: null,
    maxOutput: 32000,
    catalogModels: [],
    lastCatalogMs: 0,
    remoteSwitchActive: false,
    activeProfile: null,
    multiEngine: false,
    chosenModel: '',
    ultimoEstadoDosMotores: null,
    switchEnabled: false,
    switchingModel: null,
    pendingAttachments: [],
    dragDepth: 0,
    prefixCache: null,
    stateTimer: null,
    editingIndex: -1,
    storedText: null,
    savedPrints: new Map(),
    bancoDeGravacao: null,
    gravacaoAgendada: null,
    respostaPendente: null,
    pasted: true,
    demo: new URLSearchParams(window.location.search).has('demo')
  };

  /**
   * Generate a short and unique identifier for a chat.
   *
   * @return {string} Random identifier with a time prefix.
   * @llmdoc Not cryptographic; it only tells the chats of one browser apart.
   */
  function generateId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  /**
   * Create a stroke SVG icon from the `ICONS` catalog.
   *
   * @param {string} name Key in `ICONS`.
   * @return {SVGElement} Decorative icon (`aria-hidden`).
   * @throws {Error} When the name is not in the catalog.
   * @llmdoc The drawings are constants of this script; no external text enters the `innerHTML`.
   */
  function createIcon(name) {
    if (!ICONS[name]) {
      throw new Error('Unknown icon: ' + name);
    }
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.classList.add('icon');
    svg.innerHTML = ICONS[name];
    return svg;
  }

  /**
   * Return the temperature the server uses when the request does not send one.
   *
   * @param {string|undefined} thinkingMode Thinking preference (`off`, an effort or empty).
   * @return {number|null} Default from `capabilities.default_sampling`; null until the capabilities arrive.
   * @llmdoc With an empty preference, `capabilities.default_thinking` decides which of the two defaults applies.
   */
  function defaultModeTemperature(thinkingMode) {
    const capabilities = state.capabilities || {};
    const thinks = thinkingMode === 'off' ? false : Boolean(thinkingMode || capabilities.default_thinking);
    const block = (capabilities.default_sampling || {})[thinks ? 'thinking' : 'non_thinking'];
    return block && Number.isFinite(block.temperature) ? block.temperature : null;
  }

  /**
   * Return the temperature text shown next to the slider.
   *
   * @param {Object} conversation Chat.
   * @return {string} Value with two decimals, or `server default` while the server has not reported its default.
   * @llmdoc The slider still needs a position, so only the text tells that the value is not known yet.
   */
  function describeTemperature(conversation) {
    if (!conversation.custom_temperature && defaultModeTemperature(effectiveThinkingMode(conversation)) === null) {
      return 'server default';
    }
    return Number(conversation.temperature).toFixed(2);
  }

  /**
   * Return the thinking preference of a chat that the loaded engine accepts.
   *
   * @param {Object} conversation Chat.
   * @return {string} `off`, an effort, or `''` for the server default.
   * @llmdoc An effort saved with another engine and missing from `capabilities.thinking_efforts` counts as the default.
   *         Before the capabilities arrive, the saved value is kept.
   */
  function effectiveThinkingMode(conversation) {
    const mode = conversation.thinking_mode || '';
    if (!mode || mode === 'off' || !state.efforts) return mode;
    return state.efforts.includes(mode) ? mode : '';
  }

  /**
   * Normalize an output limit read from the storage or from the settings.
   *
   * @param {*} value Raw value.
   * @return {number|null} Integer from 1 up, or null for the server default (also for an invalid value).
   * @llmdoc The upper limit depends on the loaded engine and is applied by `effectiveOutputLimit`.
   */
  function normalizeMaxTokens(value) {
    const integer = value === null || value === undefined || value === '' ? NaN : Number(value);
    return Number.isInteger(integer) && integer >= 1 ? integer : null;
  }

  /**
   * Return the output limit a chat sends to the loaded engine.
   *
   * @param {Object} conversation Chat.
   * @return {number|null} Limit, reduced to `capabilities.max_output_tokens`; null for the server default.
   * @llmdoc The saved limit stays as it is, so it is whole again with an engine that accepts it.
   */
  function effectiveOutputLimit(conversation) {
    const limit = normalizeMaxTokens(conversation.max_tokens);
    return limit === null ? null : Math.min(limit, state.maxOutput);
  }

  /**
   * Fill a thinking selector with the server default, "off" and the efforts the engine accepts.
   *
   * @param {HTMLSelectElement} selector Quick selector or the one of the settings.
   * @param {boolean} short True for the short labels of the quick selector.
   * @param {Object} conversation Chat whose preference is selected.
   * @return {void}
   * @llmdoc The efforts come from `capabilities.thinking_efforts`. Until they arrive, the saved effort is offered alone, so
   *         reading the settings back does not erase it. An engine may name its efforts in
   *         `capabilities.thinking_effort_labels`. The options are only rebuilt when they change.
   */
  function fillThinkingOptions(selector, short, conversation) {
    const capabilities = state.capabilities;
    const saved = conversation.thinking_mode;
    const efforts = (state.efforts || (saved && saved !== 'off' ? [saved] : [])).slice()
      .sort(function (a, b) { return EFFORT_ORDER.indexOf(a) - EFFORT_ORDER.indexOf(b); });
    const defaultValue = !capabilities ? (short ? 'Default' : 'Server default')
      : short ? (capabilities.default_thinking ? 'Default (thinking)' : 'Default (no thinking)')
        : (capabilities.default_thinking ? 'Server default (on)' : 'Server default (off)');
    const engineLabels = (capabilities && capabilities.thinking_effort_labels) || {};
    const options = [['', defaultValue], ['off', short ? 'No thinking' : 'Off']].concat(efforts.map(function (effort) {
      if (engineLabels[effort]) return [effort, engineLabels[effort] + (short ? ' thinking' : '')];
      const label = EFFORT_LABELS[effort] || effort;
      return [effort, short ? label + ' thinking' : label + ' (' + effort + ')'];
    }));
    const signature = JSON.stringify(options);
    if (selector.dataset.signature !== signature) {
      selector.dataset.signature = signature;
      selector.replaceChildren.apply(selector, options.map(function ([value, text]) { return new Option(text, value); }));
    }
    selector.value = effectiveThinkingMode(conversation);
  }

  /**
   * Tell whether the loaded engine reads an attachment category.
   *
   * @param {string} category `image`, `video` or `pdf_visual`.
   * @return {boolean} True when `capabilities.media` declares its type.
   * @llmdoc False until the capabilities arrive: nothing is offered before the engine says it can read it.
   */
  function supportsMedia(category) {
    return readsMedia(CATEGORY_MEDIA[category]);
  }

  /**
   * Tell whether the model reads a kind of media.
   *
   * @param {string} media Name in `capabilities.media`.
   * @return {boolean} True when it does.
   * @llmdoc Also true while the capabilities of the chosen model are unknown: the server refuses what the model does not read,
   *         instead of the page dropping it in silence.
   */
  function readsMedia(media) {
    return !state.media || state.media.has(media);
  }

  /**
   * Return the keyboard and attachment hint below the composer.
   *
   * @return {string} HTML built only from constants.
   * @llmdoc The attachment part follows `capabilities.media`.
   */
  function shortcutsText() {
    const items = ['images', 'video'].filter(readsMedia);
    return SHORTCUTS_TEXT + (items.length
      ? ' · drop or paste ' + items.join(', ') + ', PDF or text' : ' · drag or attach text, code or PDF');
  }

  /**
   * Adjust everything that offers attachments to the media the engine reads.
   *
   * @return {void}
   * @llmdoc Covers the `accept` of the file picker, the button, the drop area and the hint. Paste and drop are checked
   *         file by file in `attachFiles`.
   */
  function updateMediaControls() {
    const images = readsMedia('images');
    const videos = readsMedia('video');
    const accept = [];
    if (images) accept.push.apply(accept, Object.keys(IMAGE_MIMES).concat(Object.keys(IMAGE_EXTS)));
    if (videos) accept.push.apply(accept, Object.keys(VIDEO_MIMES).concat(Object.keys(VIDEO_EXTS)));
    elements.fileInput.accept = accept.concat(ACCEPTED_DOCUMENTS).join(',');
    const visuals = [images ? 'Images' : '', videos ? (images ? 'videos' : 'Videos') : ''].filter(Boolean);
    const withMedia = visuals.length > 0 || readsMedia('pdf');
    elements.dropHelp.textContent = (visuals.length ? visuals.join(', ') + ', text' : 'Text') +
      ', source code or PDF files' + (withMedia
      ? ' (up to 24 MiB per media file, 42 MiB of media in total, 25 MiB per document)' : ' (up to 25 MiB)');
    elements.attachButton.title = 'Attach ' + (images ? 'an image, ' : 'a ') + (videos ? 'video, ' : '') + 'text, code or PDF file';
    if (!state.generating) elements.keyboardShortcut.innerHTML = shortcutsText();
  }

  /**
   * Apply the `capabilities` of the engine state to the page.
   *
   * @param {Object|undefined} capabilities Block `{media, thinking_efforts, thinking_effort_labels, default_thinking,
   *        default_max_tokens, max_output_tokens, default_sampling}`.
   * @return {void}
   * @llmdoc The state is read several times per second and the capabilities are fixed for the life of the engine, so the
   *         page is only touched when they change (first read, or another engine after a switch).
   */
  function applyCapabilities(capabilities) {
    if (!capabilities || typeof capabilities !== 'object') return;
    if (JSON.stringify(capabilities) === JSON.stringify(state.capabilities)) return;
    state.capabilities = capabilities;
    state.media = new Set(Array.isArray(capabilities.media) ? capabilities.media : []);
    state.efforts = Array.isArray(capabilities.thinking_efforts) ? capabilities.thinking_efforts : [];
    state.maxOutput = Number.isInteger(capabilities.max_output_tokens) ? capabilities.max_output_tokens : Infinity;
    if (Number.isFinite(state.maxOutput)) elements.maxTokens.max = String(state.maxOutput);
    else elements.maxTokens.removeAttribute('max');
    const defaultValue = capabilities.default_max_tokens;
    if (Number.isInteger(defaultValue) && Number.isFinite(state.maxOutput)) {
      elements.maxTokens.placeholder = 'Server default (up to ' + formatNumber(defaultValue, 0) + ')';
      elements.limitHint.textContent = 'Total output tokens, thinking included. Leave blank for the server default (up to ' +
        formatNumber(defaultValue, 0) + ', capped to free context). The largest limit is ' +
        formatNumber(state.maxOutput, 0) + '.';
    } else {
      elements.maxTokens.placeholder = 'Server default';
      elements.limitHint.textContent = 'Total output tokens, thinking included. Leave blank for the server default.';
    }
    updateMediaControls();
    if (getActiveConversation()) renderParameters();
  }

  /**
   * Mark the capabilities as unknown, for a model that is not loaded.
   *
   * @return {void}
   * @llmdoc Unknown is not "none": the saved effort and the media of the chat stay for when the model is loaded again.
   */
  function forgetCapabilities() {
    if (state.media === null) return;
    state.capabilities = null;
    state.media = null;
    state.efforts = null;
    state.maxOutput = Infinity;
    elements.maxTokens.removeAttribute('max');
    elements.maxTokens.placeholder = 'Server default';
    elements.limitHint.textContent = 'Total output tokens, thinking included. Leave blank for the server default.';
    updateMediaControls();
    if (getActiveConversation()) renderParameters();
  }

  /**
   * Bring a saved chat to the current format.
   *
   * @param {Object} saved Chat as it is in the local storage.
   * @param {string|null} version Version of the defaults recorded in the browser; null skips the change of defaults.
   * @return {Object} Chat with every field the page uses.
   * @llmdoc Older versions wrote their default values in every chat, so a value equal to one of them was not a choice of
   *         the user: the output limit goes back to null and the temperature to the server default. Without the
   *         `custom_temperature` mark, any other temperature was chosen and is kept.
   */
  function migrateConversation(saved, version) {
    const mode = typeof saved.thinking_mode === 'string' ? saved.thinking_mode : '';
    const maxTokens = normalizeMaxTokens(saved.max_tokens);
    const maxWasDefault = version !== null && maxTokens !== null && maxTokens === OLD_MAX_TOKENS[version];
    const temperature = typeof saved.temperature === 'number' ? saved.temperature : NaN;
    const same = function (value) { return Math.abs(temperature - value) <= 1e-6; };
    let custom = Number.isFinite(temperature);
    if (typeof saved.custom_temperature === 'boolean') {
      custom = custom && saved.custom_temperature;
    } else if (same(OLD_FIXED_TEMPERATURES.direct) || (version === '' && same(OLD_TEMPERATURE)) ||
        (mode && mode !== 'off' && same(OLD_FIXED_TEMPERATURES.thinking))) {
      custom = false;
    }
    const conversation = Object.assign({}, DEFAULT_PARAMETERS, saved, {
      id: typeof saved.id === 'string' && saved.id ? saved.id : generateId(),
      title: typeof saved.title === 'string' && saved.title ? saved.title : DEFAULT_TITLE,
      system: typeof saved.system === 'string' ? saved.system : '',
      max_tokens: maxWasDefault ? null : maxTokens,
      temperature: custom ? Math.min(2, Math.max(0, temperature)) : DEFAULT_PARAMETERS.temperature,
      custom_temperature: custom,
      stop: Array.isArray(saved.stop) ? saved.stop : [],
      messages: Array.isArray(saved.messages) ? saved.messages : []
    });
    if (mode) {
      conversation.thinking_mode = mode;
    } else {
      delete conversation.thinking_mode;
    }
    const historico = saved.thinking_history;
    if (typeof historico?.model === 'string' && historico.model && normalizarHistoricoRaciocinio(historico.scope) !== 'none') {
      conversation.thinking_history = { model: historico.model, scope: historico.scope };
    } else delete conversation.thinking_history;
    return conversation;
  }

  /**
   * Load the chats and the active one from the `localStorage`, or the sample ones in demo mode.
   *
   * @return {void}
   * @llmdoc Unreadable content is reported on the console and the list starts empty. Without a saved chat it creates one.
   *         The version in `DEFAULTS_VERSION_KEY` makes the change of defaults happen only once.
   */
  function loadConversations() {
    if (state.demo) {
      state.conversations = buildDemoConversations();
      state.activeId = state.conversations[0].id;
      return;
    }
    const storedVersion = readStored(DEFAULTS_VERSION_KEY) || '';
    const migrate = storedVersion !== CURRENT_DEFAULTS_VERSION;
    const raw = readStored(CONVERSATIONS_KEY);
    if (raw) {
      try {
        const read = JSON.parse(raw);
        if (Array.isArray(read)) {
          const valid = read.filter(function (c) { return c && typeof c === 'object'; });
          // A null limit only exists where "blank = server default" already worked: the other limits and temperatures of
          // that browser were chosen by the user, even without a recorded version.
          const noStoredDefaults = !storedVersion && valid.some(function (c) { return c.max_tokens === null; });
          const version = migrate && !noStoredDefaults ? storedVersion : null;
          state.conversations = valid.map(function (c) { return migrateConversation(c, version); });
        } else {
          state.conversations = [];
        }
      } catch (error) {
        console.error('Saved chats are unreadable; starting from scratch.', error);
        state.conversations = [];
      }
    }
    try {
      localStorage.setItem(DEFAULTS_VERSION_KEY, CURRENT_DEFAULTS_VERSION);
    } catch (_quotaError) {
      // Without quota for one more key, the migration runs again on the next load; saveConversations handles the compaction.
    }
    markSaved(raw);
    state.activeId = readStored(ACTIVE_KEY);
    if (!state.conversations.length) {
      createConversation();
    } else {
      if (!getActiveConversation()) {
        state.activeId = state.conversations[0].id;
      }
      if (migrate) {
        saveConversations();
      }
    }
  }

  /**
   * Read a saved value.
   *
   * @param {string} key Storage key.
   * @return {string|null} Saved text, or null when there is none or the browser blocks the storage.
   * @llmdoc The page works without storage; only the history does not survive a reload.
   */
  function readStored(key) {
    try {
      return localStorage.getItem(key);
    } catch (_blocked) {
      return null;
    }
  }

  /**
   * Tell whether the browser blocks the storage of this page.
   *
   * @return {boolean} True when it cannot even be read.
   * @llmdoc Tells a blocked storage from a full one, which can still be read.
   */
  function storageBlocked() {
    try {
      localStorage.getItem(CONVERSATIONS_KEY);
      return false;
    } catch (_blocked) {
      return true;
    }
  }

  /**
   * Summarize a chat to find out later whether this tab changed it.
   *
   * @param {Object} conversation Chat.
   * @return {Object} Normalized JSON and references to the media strings.
   * @llmdoc Field order and the displayed server temperature are not edits. Keeping references avoids copying media into
   *         the JSON while still distinguishing attachments with different content and the same size.
   */
  function fingerprint(conversation) {
    const normalizada = conversation ? migrateConversation(conversation, null) : null;
    const campos = normalizada && Object.fromEntries(Object.keys(normalizada).sort().map(function (campo) {
      return [campo, normalizada[campo]];
    }));
    const midias = [];
    const texto = JSON.stringify(campos, function (key, value) {
      if (key !== 'data_url' || typeof value !== 'string') return value;
      midias.push(value);
      return value.length;
    });
    return {
      texto, midias,
      igual: function (outra) {
        return Boolean(outra && texto === outra.texto && midias.length === outra.midias.length &&
          midias.every(function (midia, indice) { return midia === outra.midias[indice]; }));
      }
    };
  }

  /**
   * Remember the chats as they are now in the storage and in this tab.
   *
   * @param {string|null} text Text of the storage.
   * @return {void}
   * @llmdoc Common base of the comparison made by `absorbStored`.
   */
  function markSaved(text, conversas = state.conversations) {
    state.storedText = text;
    state.savedPrints = new Map(conversas.map(function (c) { return [c.id, fingerprint(c)]; }));
  }

  /**
   * Read the chats of a storage text by identifier.
   *
   * @param {string|null} text Text of the storage.
   * @return {Map<string, Object>|null} Chats, or null when the text is not a list of chats.
   * @llmdoc Used on both sides of the comparison of `absorbStored`.
   */
  function chatsById(text) {
    try {
      const list = JSON.parse(text);
      if (!Array.isArray(list)) return null;
      return new Map(list.filter(function (c) { return c && typeof c === 'object' && c.id; })
        .map(function (c) { return [c.id, c]; }));
    } catch (_unreadable) {
      return null;
    }
  }

  /**
   * Bring into this tab what another tab saved since the last read or write.
   *
   * @return {boolean} True when some chat was added, updated or removed here.
   * @llmdoc Uses the last shared history as the baseline. Divergent local versions get a new ID, leaving the remote
   *         version at the original ID. An editor, an answer in progress or a draft keeps its original context.
   */
  function absorbStored() {
    const text = readStored(CONVERSATIONS_KEY);
    if (text === null || text === state.storedText) return false;
    const theirs = chatsById(text);
    if (!theirs) return false;
    const base = chatsById(state.storedText) || new Map();
    const same = function (a, b) { return fingerprint(a).igual(fingerprint(b)); };
    const mine = new Map(state.conversations.map(function (c) { return [c.id, c]; }));
    const novas = [];
    let changed = false;
    const kept = state.conversations.filter(function (conversation) {
      const id = conversation.id;
      const active = id === state.activeId;
      const their = theirs.get(id);
      const anterior = base.get(id);
      if (same(their, anterior)) return true;
      const digitando = active && (elements.input.value !== '' || state.pendingAttachments.length > 0);
      const emUso = active && (state.generating || state.editingIndex >= 0 || digitando);
      const alteradaAqui = !fingerprint(conversation).igual(state.savedPrints.get(id));
      if ((emUso || alteradaAqui) && !same(their, conversation)) {
        // Keep the same object: the streaming response and message editor may still be using it.
        conversation.id = generateId();
        conversation.title += ' (local copy)';
        // A new chat must not inherit permission to resend copied reasoning.
        delete conversation.thinking_history;
        if (active) state.activeId = conversation.id;
        if (digitando) {
          showAttachmentError(their
            ? 'This chat changed in another tab. Your draft and attachments are in a local copy with the original context.'
            : 'This chat was deleted in another tab. Your draft and attachments are in a local copy.');
        }
        if (their) novas.push(migrateConversation(their, null));
        changed = true;
        return true;
      }
      changed = true;
      if (!their) return false;
      Object.keys(conversation).forEach(function (key) { delete conversation[key]; });
      Object.assign(conversation, migrateConversation(their, null));
      return true;
    });
    theirs.forEach(function (their, id) {
      if (!mine.has(id) && !same(their, base.get(id))) novas.push(migrateConversation(their, null));
    });
    if (novas.length) {
      changed = true;
      kept.push.apply(kept, novas);
      kept.sort(function (a, b) { return (b.created || 0) - (a.created || 0); });
    }
    const touched = state.savedPrints;
    state.conversations = kept;
    markSaved(text);
    // Only versions acknowledged by storage become clean. Local copies stay dirty until written.
    kept.forEach(function (c) {
      if (!theirs.has(c.id) || !same(theirs.get(c.id), c)) state.savedPrints.set(c.id, touched.get(c.id));
    });
    if (!getActiveConversation()) {
      if (kept.length) state.activeId = kept[0].id;
      else createConversation();
    }
    return changed;
  }

  /**
   * Queue a history write behind the other tabs of the same session.
   * @return {Promise<void>} Resolves after the write or a visible storage error.
   * @llmdoc An IndexedDB read-write transaction serializes the synchronous localStorage read/merge/write, including on
   *         HTTP origins without Web Locks. The history format stays unchanged, and rapid edits share a pending write.
   */
  function saveConversations() {
    if (state.demo) return Promise.resolve();
    if (state.gravacaoAgendada) return state.gravacaoAgendada;
    if (!state.bancoDeGravacao) {
      state.bancoDeGravacao = new Promise(function (resolve, reject) {
        const abertura = window.indexedDB.open(CONVERSATIONS_KEY + '.writes', 1);
        abertura.onupgradeneeded = function () { abertura.result.createObjectStore('history'); };
        abertura.onsuccess = function () { resolve(abertura.result); };
        abertura.onerror = function () { reject(abertura.error); };
        abertura.onblocked = function () { reject(new Error('History synchronization is blocked')); };
      });
    }
    state.gravacaoAgendada = state.bancoDeGravacao.then(function (banco) {
      return new Promise(function (resolve, reject) {
        // The request runs under the exclusive transaction. localStorage writes are synchronous.
        const transacao = banco.transaction('history', 'readwrite');
        transacao.onabort = function () { reject(transacao.error); };
        transacao.objectStore('history').get(0).onsuccess = function () {
          state.gravacaoAgendada = null;
          try {
            gravarConversas();
            resolve();
          } catch (erro) {
            reject(erro);
          }
        };
      });
    }).catch(function (erro) {
      state.bancoDeGravacao = null;
      state.gravacaoAgendada = null;
      console.warn('Could not synchronize chat history:', erro);
      showAttachmentError('The browser did not allow safe history synchronization. Your changes are still in this tab.');
    });
    return state.gravacaoAgendada;
  }

  /**
   * Merge and write history while holding the browser's shared write transaction.
   * @return {void}
   * @llmdoc An in-flight answer remains in memory only. Under quota pressure, save compacted attachments and report it.
   */
  function gravarConversas() {
    const antes = fingerprint(getActiveConversation());
    const mudou = absorbStored();
    const conversas = state.respostaPendente ? state.conversations.map(function (c) {
      return c.messages.includes(state.respostaPendente) ? Object.assign({}, c, {
        messages: c.messages.filter(function (m) { return m !== state.respostaPendente; })
      }) : c;
    }) : state.conversations;
    try {
      const text = JSON.stringify(conversas);
      localStorage.setItem(CONVERSATIONS_KEY, text);
      markSaved(text, conversas);
      localStorage.setItem(ACTIVE_KEY, state.activeId || '');
    } catch (error) {
      try {
        const compact = conversas.map(function (c) {
          return Object.assign({}, c, {
            messages: (c.messages || []).map(function (m) {
              if (!Array.isArray(m.attachments) || !m.attachments.length) return m;
              return Object.assign({}, m, {
                attachments: m.attachments.map(function (a) {
                  if (a.category === 'image' || a.category === 'video' || a.category === 'pdf_visual') {
                    const noData = Object.assign({}, a, { compacted: true });
                    delete noData.data_url;
                    return noData;
                  }
                  return Object.assign({}, a, { text: (a.text || '').slice(0, 8000), truncated: true });
                })
              });
            })
          });
        });
        const compactText = JSON.stringify(compact);
        localStorage.setItem(CONVERSATIONS_KEY, compactText);
        // Full attachments are still local changes relative to the compacted data shared with other tabs.
        markSaved(compactText, compact);
        localStorage.setItem(ACTIVE_KEY, state.activeId || '');
        showAttachmentError('The storage of the browser is full. The attachments of every chat, the newest included, were saved without their media and with shortened text; this page keeps them until it is reloaded.');
      } catch (error2) {
        console.warn('Could not save the whole history to localStorage:', error2);
        showAttachmentError(storageBlocked()
          ? 'The browser is blocking the storage of this page: the chats are lost when it is closed or reloaded.'
          : 'The storage of the browser is full and this chat could not be saved. Delete older chats to free space.');
      }
    }
    if (mudou) redesenharAposSincronizacao(antes);
  }

  /**
   * Refresh the history after merging, without interrupting a streaming answer or wiping a message editor.
   * @param {Object} antes Fingerprint of the active chat before the merge.
   * @return {void}
   * @llmdoc The composer stays attached to its original chat or to the local copy created by the merge.
   */
  function redesenharAposSincronizacao(antes) {
    if (state.generating || state.editingIndex >= 0 || fingerprint(getActiveConversation()).igual(antes)) {
      renderList();
      renderizarHistoricoRaciocinio();
    } else renderAll();
  }

  /**
   * Return the open chat.
   *
   * @return {Object|undefined} Active chat, or `undefined` when the identifier does not exist.
   * @llmdoc Looks for `state.activeId`.
   */
  function getActiveConversation() {
    return state.conversations.find(function (conversation) { return conversation.id === state.activeId; });
  }

  /**
   * Create a chat at the top of the list and open it.
   *
   * @return {Object} New chat.
   * @llmdoc Inherits the settings of the active chat; thinking starts without a preference.
   */
  function createConversation() {
    const base = getActiveConversation() || DEFAULT_PARAMETERS;
    const conversation = {
      id: generateId(),
      title: DEFAULT_TITLE,
      created: Date.now(),
      system: base.system,
      max_tokens: normalizeMaxTokens(base.max_tokens),
      temperature: base.temperature,
      custom_temperature: base.custom_temperature,
      stop: base.stop.slice(),
      messages: []
    };
    state.conversations.unshift(conversation);
    state.activeId = conversation.id;
    state.editingIndex = -1;
    saveConversations();
    return conversation;
  }

  /**
   * Delete a chat and open another one, or create one when the list becomes empty.
   *
   * @param {string} id Identifier of the chat.
   * @return {void}
   * @llmdoc Does nothing during a generation, so the answer in progress is not lost. Deleting another chat redraws only the
   *         list, so a message being edited in the open one keeps its draft.
   */
  function deleteConversation(id) {
    if (state.generating) {
      return;
    }
    state.conversations = state.conversations.filter(function (conversation) { return conversation.id !== id; });
    if (state.activeId !== id) {
      saveConversations();
      renderList();
      return;
    }
    state.editingIndex = -1;
    state.activeId = state.conversations.length ? state.conversations[0].id : null;
    if (!state.conversations.length) {
      createConversation();
    }
    saveConversations();
    renderAll();
  }

  /**
   * Return the date group of a chat in the side list.
   *
   * @param {number} created Creation time in milliseconds since the epoch.
   * @return {string} "Today", "Yesterday", "Previous 7 days", "Previous 30 days" or "Older".
   * @llmdoc A chat without a date (old history) goes to "Older".
   */
  function labelGroup(created) {
    if (!Number.isFinite(created)) return 'Older';
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const days = Math.floor((today.getTime() - new Date(created).setHours(0, 0, 0, 0)) / 86400000);
    if (days <= 0) return 'Today';
    if (days === 1) return 'Yesterday';
    if (days < 7) return 'Previous 7 days';
    if (days < 30) return 'Previous 30 days';
    return 'Older';
  }

  /**
   * Redraw the side list of chats, grouped by creation date.
   *
   * @return {void}
   * @llmdoc The titles enter as `textContent`. Deleting asks for confirmation in the shared dialog.
   */
  function renderList() {
    elements.list.replaceChildren();
    elements.conversationTitle.textContent = getActiveConversation()?.title || DEFAULT_TITLE;
    document.title = (getActiveConversation()?.title || 'Chat') + ' · ' + BRAND.name;
    let previousGroup = '';
    state.conversations.forEach(function (conversation) {
      const group = labelGroup(conversation.created);
      if (group !== previousGroup) {
        const label = document.createElement('li');
        label.className = 'chat-group';
        label.setAttribute('role', 'presentation');
        label.textContent = group;
        elements.list.appendChild(label);
        previousGroup = group;
      }
      const item = document.createElement('li');
      item.className = 'chat-item' + (conversation.id === state.activeId ? ' active' : '');
      const title = document.createElement('button');
      title.type = 'button';
      title.className = 'chat-title';
      title.disabled = state.generating;
      title.textContent = conversation.title;
      title.title = conversation.title;
      if (conversation.id === state.activeId) title.setAttribute('aria-current', 'true');
      const erase = document.createElement('button');
      erase.type = 'button';
      erase.className = 'erase';
      erase.title = 'Delete chat';
      erase.setAttribute('aria-label', 'Delete chat: ' + conversation.title);
      erase.disabled = state.generating;
      erase.appendChild(createIcon('erase'));
      erase.addEventListener('click', function (event) {
        event.stopPropagation();
        window.ModalApp.confirm({
          title: 'Delete chat',
          message: 'Delete the chat "' + conversation.title + '"? Its messages are removed from this browser.',
          confirmLabel: 'Delete',
          danger: true
        }).then(function (confirmed) {
          if (confirmed) deleteConversation(conversation.id);
        });
      });
      item.append(title, erase);
      title.addEventListener('click', function () {
        if (state.generating) return;
        showPanel('');
        if (conversation.id === state.activeId) return;
        state.activeId = conversation.id;
        state.editingIndex = -1;
        saveConversations();
        renderAll();
      });
      elements.list.appendChild(item);
    });
  }

  /**
   * Describe in one line the settings that have no quick selector.
   *
   * @param {Object} conversation Active chat.
   * @return {string} Summary such as "temperature 0.70 · system instruction set", or "More settings" when all are default.
   * @llmdoc Only what differs from the default. The button opens the settings dialog.
   */
  function describeParameters(conversation) {
    const parts = [];
    if (conversation.custom_temperature) {
      parts.push('temperature ' + formatNumber(conversation.temperature, 2));
    }
    if (conversation.system.trim()) parts.push('system instruction set');
    if (conversation.stop.length) parts.push(conversation.stop.length + (conversation.stop.length === 1 ? ' stop sequence' : ' stop sequences'));
    return parts.length ? parts.join(' · ') : 'More settings';
  }

  /**
   * Sync the quick selectors of thinking and output limit with the chat.
   *
   * @param {Object} conversation Active chat.
   * @return {void}
   * @llmdoc The first limit (`""`) is the server default and sends nothing. The others are `QUICK_LIMITS`, the largest
   *         output of the engine and the value typed in the settings, if any.
   */
  function renderQuickControls(conversation) {
    fillThinkingOptions(elements.quickThinking, true, conversation);
    const effectiveLimit = effectiveOutputLimit(conversation);
    const limits = Array.from(new Set(QUICK_LIMITS.concat(state.maxOutput, effectiveLimit === null ? [] : effectiveLimit)))
      .filter(function (limit) { return Number.isFinite(limit) && limit <= state.maxOutput; })
      .sort(function (a, b) { return a - b; });
    const defaultValue = state.capabilities && state.capabilities.default_max_tokens;
    const defaultOption = document.createElement('option');
    defaultOption.value = '';
    defaultOption.textContent = Number.isInteger(defaultValue) ? 'Default (up to ' + formatNumber(defaultValue, 0) + ' tokens)' : 'Default limit';
    const options = [defaultOption].concat(limits.map(function (limit) {
      const option = document.createElement('option');
      option.value = String(limit);
      option.textContent = formatNumber(limit, 0) + ' tokens';
      return option;
    }));
    elements.quickMaxTokens.replaceChildren.apply(elements.quickMaxTokens, options);
    elements.quickMaxTokens.value = effectiveLimit !== null ? String(effectiveLimit) : '';
  }

  /**
   * Normalize a reasoning history preference from storage or the settings.
   * @param {*} valor Preference to check.
   * @return {string} `none`, `current` or `all`.
   * @llmdoc Old chats and unrecognized preferences never opt in.
   */
  function normalizarHistoricoRaciocinio(valor) {
    return valor === 'current' || valor === 'all' ? valor : 'none';
  }

  /**
   * Get the exact model ID the request will use.
   * @return {string} Model ID, or an empty string if no destination is known.
   * @llmdoc Use the same destination for routing, consent, capability checks and reasoning provenance.
   */
  function destinoDaRequisicao() {
    return (state.multiEngine && state.chosenModel) || state.modelName;
  }

  /**
   * Resolve the explicit history support for the request destination.
   * @return {Object|null} Model capabilities, or null when the destination has not reported support.
   * @llmdoc Never borrows capabilities from another model while the catalog, router and engine states catch up.
   */
  function capacidadesDoHistoricoRaciocinio() {
    const modelo = destinoDaRequisicao();
    const historico = state.historicoDoModelo;
    return modelo && historico?.modelo === modelo ? historico : null;
  }

  /**
   * Record the history capabilities reported for a specific model.
   * @param {string} modelo Model ID from the state response, not the catalog fallback.
   * @param {Object|undefined} capacidades Capabilities for that ID only.
   * @return {void}
   * @llmdoc An absent or non-boolean flag is not support. Avoid rewriting the control on every poll.
   */
  function atualizarCapacidadesDoHistorico(modelo, capacidades) {
    const anterior = state.historicoDoModelo;
    const history = capacidades?.thinking_history === true;
    const scope = history && capacidades?.preserve_thinking === true;
    if (anterior && anterior.modelo === modelo && anterior.history === history && anterior.scope === scope) return;
    state.historicoDoModelo = { modelo, history, scope };
    renderizarHistoricoRaciocinio();
  }

  /**
   * Read the consent for the exact model that would receive the request.
   * @param {Object|undefined} conversa Chat to check.
   * @return {string} `none`, `current` or `all`.
   * @llmdoc A model change never transfers consent. An explicit choice for another model replaces the old choice.
   */
  function consentimentoDoHistorico(conversa) {
    const modelo = destinoDaRequisicao();
    const historico = conversa?.thinking_history;
    return modelo && historico?.model === modelo ? normalizarHistoricoRaciocinio(historico.scope) : 'none';
  }

  /**
   * Show the saved reasoning history preference and the choices the model can honor.
   * @return {void}
   * @llmdoc An unavailable choice stays saved, but its hint says that no reasoning is sent. It can still be turned off.
   */
  function renderizarHistoricoRaciocinio() {
    const modo = consentimentoDoHistorico(getActiveConversation());
    const capacidades = capacidadesDoHistoricoRaciocinio();
    elements.thinkingHistoryAll.disabled = !capacidades?.history;
    elements.thinkingHistoryCurrent.disabled = !capacidades?.scope;
    elements.thinkingHistory.value = modo;
    let aviso = 'This does not change what you see in the chat. ';
    if (!capacidades?.history) aviso += 'No reasoning is sent: this model has not reported support.';
    else if (modo === 'current' && !capacidades.scope) aviso += 'No reasoning is sent: this model cannot limit it to the current turn.';
    else if (modo === 'current') aviso += 'A new user message starts a new turn, so it sends no earlier reasoning.';
    else if (modo === 'all') aviso += 'Only reasoning recorded for this model in this chat can be sent.';
    else aviso += 'No reasoning is sent.';
    elements.thinkingHistoryHint.textContent = aviso;
  }

  /**
   * Save an explicit change of the current chat's reasoning history preference.
   * @return {void}
   * @llmdoc Separate from other settings so a redraw, send or model change cannot opt a chat in.
   */
  function salvarHistoricoRaciocinio() {
    const conversa = getActiveConversation();
    const modo = normalizarHistoricoRaciocinio(elements.thinkingHistory.value);
    const capacidades = capacidadesDoHistoricoRaciocinio();
    if (!conversa || (modo === 'all' && !capacidades?.history) || (modo === 'current' && !capacidades?.scope)) {
      renderizarHistoricoRaciocinio();
      return;
    }
    if (modo === 'none') delete conversa.thinking_history;
    else conversa.thinking_history = { model: destinoDaRequisicao(), scope: modo };
    renderizarHistoricoRaciocinio();
    saveConversations();
  }

  /**
   * Fill the settings dialog with the values of the active chat.
   *
   * @return {void}
   * @llmdoc The stop sequences show one per line, and a blank limit means the server default.
   */
  function renderParameters() {
    const conversation = getActiveConversation();
    if (!conversation.custom_temperature) {
      conversation.temperature = defaultModeTemperature(effectiveThinkingMode(conversation)) ?? DEFAULT_PARAMETERS.temperature;
    }
    const limit = effectiveOutputLimit(conversation);
    elements.system.value = conversation.system;
    elements.maxTokens.value = limit !== null ? String(limit) : '';
    fillThinkingOptions(elements.thinking, false, conversation);
    renderizarHistoricoRaciocinio();
    elements.temperature.value = conversation.temperature;
    elements.temperatureOutput.textContent = describeTemperature(conversation);
    elements.stopField.value = conversation.stop.join('\n');
    elements.parametersSummary.textContent = describeParameters(conversation);
    renderQuickControls(conversation);
  }

  /**
   * Read the settings dialog and save its values in the active chat.
   *
   * @param {Event} [event] Input event of one of the controls.
   * @return {void}
   * @llmdoc A blank limit goes back to the server default; one outside `1..max_output_tokens` is refused and the field shows
   *         the last valid value. The temperature only becomes a choice of the user when the slider itself moves; until then
   *         it follows the default of the thinking mode.
   */
  function readParameters(event) {
    const conversation = getActiveConversation();
    conversation.system = elements.system.value;
    const limitText = elements.maxTokens.value.trim();
    const badInput = Boolean(elements.maxTokens.validity && elements.maxTokens.validity.badInput);
    if (!badInput && limitText === '') {
      conversation.max_tokens = null;
    } else if (/^\d+$/.test(limitText)) {
      const maxTokens = Number(limitText);
      if (maxTokens >= 1 && maxTokens <= state.maxOutput) {
        if (maxTokens !== effectiveOutputLimit(conversation)) conversation.max_tokens = maxTokens;
      } else {
        elements.maxTokens.value = conversation.max_tokens !== null ? String(conversation.max_tokens) : '';
      }
    } else {
      elements.maxTokens.value = conversation.max_tokens !== null ? String(conversation.max_tokens) : '';
    }
    if (elements.thinking.value) {
      conversation.thinking_mode = elements.thinking.value;
    } else {
      delete conversation.thinking_mode;
    }
    const defaultTemp = defaultModeTemperature(effectiveThinkingMode(conversation));
    if (event && event.target === elements.temperature) {
      const read = parseFloat(elements.temperature.value);
      if (Number.isFinite(read)) {
        conversation.temperature = Math.min(2, Math.max(0, read));
        conversation.custom_temperature = defaultTemp === null || Math.abs(conversation.temperature - defaultTemp) > 1e-6;
      }
    } else if (!conversation.custom_temperature && defaultTemp !== null) {
      conversation.temperature = defaultTemp;
      elements.temperature.value = defaultTemp;
    }
    elements.temperatureOutput.textContent = describeTemperature(conversation);
    conversation.stop = elements.stopField.value.split('\n').filter(function (line) { return line.length > 0; });
    elements.parametersSummary.textContent = describeParameters(conversation);
    renderQuickControls(conversation);
    saveConversations();
  }

  /**
   * Format a number with fixed decimals in the `LOCALIDADE` format.
   *
   * @param {number} value Number.
   * @param {number} decimals Decimals.
   * @return {string} Formatted number (for example "311.6" or "4,096"), or a dash when it is missing.
   * @llmdoc Never invents a value: a missing one becomes "—".
   */
  function formatNumber(value, decimals) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
      return '—';
    }
    return Number(value).toLocaleString(LOCALIDADE, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  }

  /**
   * Format a duration in milliseconds as "850 ms" or "3.42 s".
   *
   * @param {number} ms Duration in milliseconds.
   * @return {string} Readable duration, or a dash when it is missing.
   * @llmdoc Below 1 s it shows whole milliseconds.
   */
  function formatDuration(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) {
      return '—';
    }
    return ms < 1000 ? formatNumber(ms, 0) + ' ms' : formatNumber(ms / 1000, 2) + ' s';
  }

  /**
   * Create the "Name value" piece of a metric in the summary line.
   *
   * @param {string} name Short name of the metric.
   * @param {string} value Formatted value.
   * @param {string} explanation Text of the `title`, with the meaning of the measurement.
   * @param {boolean} [main=false] Highlights the value (engine rates).
   * @return {HTMLElement} `span.metric` element.
   * @llmdoc Used only by `buildMetrics`.
   */
  function createMetricChunk(name, value, explanation, main = false) {
    const chunk = document.createElement('span');
    chunk.className = 'metric' + (main ? ' main-rate' : '');
    chunk.title = explanation;
    const bold = document.createElement('b');
    bold.textContent = value;
    chunk.append(name + ' ', bold);
    return chunk;
  }

  /**
   * Build the metrics line shown below an answer.
   *
   * @param {Object} metrics Metrics saved in the message.
   * @return {HTMLElement} `details` with the summary line and the grid of details, or a `div` without details.
   * @llmdoc Sums up prefill, decode, total time and MTP acceptance; tokens, TTFT and cache stay in the collapsed grid. A
   *         missing rate shows "—" with the explanation in the `title`, never an estimate.
   */
  function buildMetrics(metrics) {
    const fields = [
      ['Prompt tokens', formatNumber(metrics.prompt_tokens, 0)],
      ['Prefix cache', metrics.prefix_cache_available === false || state.prefixCache === false ? 'not available' : formatNumber(metrics.reused_tokens, 0)],
      ['Output tokens', formatNumber(metrics.output_tokens, 0)],
      ['Setup', formatDuration(metrics.setup_ms)],
      [metrics.separate_measurement ? 'Prefill → 1st token' : 'Initial time (legacy)', formatDuration(metrics.ttft_ms)],
      ['Engine → 1st token', formatDuration(metrics.ttft_with_setup_ms)],
      ['Send → 1st chunk', formatDuration(metrics.first_chunk_ms)],
      ['Send → answer shown', formatDuration(metrics.first_answer_ms)]
    ].filter((field) => field[1] !== '—');
    const reasons = { stop: 'Completed', length: 'Output limit', interrupted: 'Stopped' };
    if (metrics.reason) {
      fields.push(['Finish', reasons[metrics.reason] || metrics.reason]);
    }

    const container = document.createElement(fields.length ? 'details' : 'div');
    container.className = 'metrics';
    const line = document.createElement(fields.length ? 'summary' : 'div');
    if (!fields.length) line.className = 'metrics-row';
    line.title = 'Metrics for this response';
    for (const [name, measure, explanation] of [
      ['Prefill', metrics.prefill_tok_s, 'Prompt reading by the engine, without the request setup.'],
      ['Decode', metrics.decode_tok_s, 'Generation by the engine after the first token.']
    ]) {
      const available = Number.isFinite(measure) && measure > 0;
      line.appendChild(createMetricChunk(name, available ? formatNumber(measure, 1) + ' tok/s' : '—',
        available ? explanation : 'No measurement recorded for this response.', available));
    }
    if (metrics.mtp_acceptance !== undefined && metrics.mtp_acceptance !== null) {
      line.appendChild(createMetricChunk('MTP', formatNumber(metrics.mtp_acceptance * 100, 0) + '%',
        'Acceptance rate of the tokens proposed by MTP.'));
    }
    if (Number.isFinite(metrics.duration_ms) && metrics.duration_ms >= 0) {
      line.appendChild(createMetricChunk('Total', formatDuration(metrics.duration_ms), 'From sending to the end of the stream in this browser.'));
    }
    if (metrics.reason === 'length' || metrics.reason === 'interrupted') {
      const badge = document.createElement('span');
      badge.className = 'end-badge';
      badge.textContent = metrics.reason === 'length' ? 'cut at the limit' : 'stopped';
      line.appendChild(badge);
    }
    container.appendChild(line);
    if (fields.length) {
      const grid = document.createElement('div');
      grid.className = 'metric-grid';
      fields.forEach(function (field) {
        const chunk = document.createElement('span');
        const value = document.createElement('b');
        value.textContent = field[1];
        chunk.append(field[0], value);
        grid.appendChild(chunk);
      });
      container.appendChild(grid);
      container.addEventListener('toggle', function () {
        if (container.open) grid.scrollIntoView({ block: 'nearest' });
      });
    }
    return container;
  }

  /**
   * Create a small action button of a message.
   *
   * @param {string} label Text of the button.
   * @param {Function} action Function called on click.
   * @param {string} [icon] Optional key of `ICONS`, shown before the label.
   * @return {HTMLButtonElement} Button, with its label in `span.label`.
   * @llmdoc Used by copy, regenerate, edit and the actions of the edit box.
   */
  function createMiniButton(label, action, icon) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button-mini';
    if (icon) button.appendChild(createIcon(icon));
    const text = document.createElement('span');
    text.className = 'label';
    text.textContent = label;
    button.appendChild(text);
    button.addEventListener('click', action);
    return button;
  }

  /**
   * Append rendered Markdown to an element without touching the nodes it already has.
   *
   * @param {HTMLElement} element Target.
   * @param {string} text Markdown text.
   * @return {void}
   * @llmdoc The nodes become direct children of the element, as with `innerHTML`: the styles select them that way.
   */
  function appendMarkdown(element, text) {
    const model = document.createElement('template');
    model.innerHTML = renderMarkdown(text);
    element.appendChild(model.content);
  }

  /**
   * Show a Markdown text in an element, redrawing only what may have changed while it streams.
   *
   * @param {HTMLElement} element Region of the thinking or of the answer.
   * @param {string} text Whole text received so far.
   * @param {boolean} inProgress The text is still growing.
   * @return {void}
   * @llmdoc While it streams, the nodes of the finished blocks stay in the page (and keep the user's selection) and only the
   *         last block is rendered again, so the cost of a frame does not grow with the answer. A text that did not change
   *         costs nothing. The end of the stream renders everything once more.
   */
  function updateMarkdown(element, text, inProgress) {
    const previous = drawnMarkdown.get(element);
    if (previous && previous.text === text && previous.inProgress === inProgress) return;
    const full = text.replace(/\r\n?/g, '\n');
    const continues = inProgress && previous && previous.inProgress && full.startsWith(previous.prefix);
    const start = continues ? previous.prefix.length : 0;
    let fixedNodes = continues ? previous.fixedNodes : 0;
    while (element.childNodes.length > fixedNodes) element.lastChild.remove();
    const boundary = inProgress ? advanceBoundary(full, start) : 0;
    if (boundary > start) {
      appendMarkdown(element, full.slice(start, boundary));
      fixedNodes = element.childNodes.length;
    }
    appendMarkdown(element, full.slice(boundary));
    drawnMarkdown.set(element, { text: text, prefix: full.slice(0, boundary), fixedNodes: fixedNodes, inProgress: inProgress });
  }

  /**
   * Update the separate regions of answer and thinking.
   *
   * @param {HTMLElement} body Body of the message, with the `details` and the region of the answer.
   * @param {{answer: string, thinking: string}} parts Answer (`content`) and thinking (`reasoning_content`), already
   *        separated by the server.
   * @param {boolean} [inProgress=false] The answer is still arriving; without a final answer the label becomes "Thinking…".
   * @return {void}
   * @llmdoc Keeps the same `details`, so the user's choice to expand it survives the stream. While it streams, the thinking
   *         box follows its own end until the user scrolls it up, and again when the user goes back to the end. The box is
   *         only measured while it is open and its text changed, because reading `scrollHeight` forces a layout.
   */
  function renderAnswerParts(body, parts, inProgress = false) {
    const section = body.querySelector('details');
    const box = section.querySelector('.thinking-text');
    const follow = inProgress && section.open && drawnMarkdown.get(box)?.text !== parts.thinking &&
      box.scrollHeight - box.scrollTop - box.clientHeight < THINKING_END_DISTANCE_PX;
    const isThinking = inProgress && !parts.answer.trim();
    section.hidden = !parts.thinking.trim();
    section.classList.toggle('is-thinking', isThinking);
    section.querySelector('summary').textContent = isThinking ? 'Thinking…' : 'Thoughts';
    updateMarkdown(box, parts.thinking, inProgress);
    if (follow) box.scrollTop = box.scrollHeight;
    updateMarkdown(body.querySelector('.answer-text'), parts.answer, inProgress);
  }

  /**
   * Build the element of a message.
   *
   * @param {Object} message Message `{role, content, thinking?, metrics?, error?}`; for the assistant, `content` is the
   *        final answer and `thinking` the `reasoning_content` of the server.
   * @param {number} index Position of the message in the chat.
   * @param {number} total Number of messages of the chat.
   * @return {HTMLElement} Element with avatar (assistant) and a column with the body and the footer of actions and metrics.
   * @llmdoc Only the last message of the user can be edited, and only the last answer can be regenerated. `.body` is what
   *         `requestAnswer` updates during the stream.
   */
  function buildMessage(message, index, total) {
    const block = document.createElement('div');
    block.className = 'message ' + message.role + (message.error ? ' error' : '');
    const author = document.createElement('div');
    author.className = 'author';
    author.textContent = message.role === 'user' ? 'You' : (message.error ? 'Error' : BRAND.name);
    block.appendChild(author);
    if (message.role === 'assistant') {
      const avatar = document.createElement('span');
      avatar.className = 'avatar';
      avatar.setAttribute('aria-hidden', 'true');
      avatar.textContent = message.error ? '!' : BRAND.letter;
      block.appendChild(avatar);
    }
    const column = document.createElement('div');
    column.className = 'message-column';
    const body = document.createElement('div');
    body.className = 'body';
    column.appendChild(body);
    block.appendChild(column);

    const lastUserMessage = lastUserIndex();
    if (message.role === 'user' && index === state.editingIndex) {
      body.classList.add('edit');
      const field = document.createElement('textarea');
      field.rows = 4;
      field.value = message.content;
      field.setAttribute('aria-label', 'Edit message');
      field.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          saveEdit(index, field.value);
        } else if (event.key === 'Escape') {
          state.editingIndex = -1;
          renderMessages();
        }
      });
      const actions = document.createElement('div');
      actions.className = 'actions';
      const save = createMiniButton('Save and resend', function () { saveEdit(index, field.value); });
      save.classList.add('primary');
      actions.append(
        createMiniButton('Cancel', function () { state.editingIndex = -1; renderMessages(); }),
        save
      );
      body.append(field, actions);
      setTimeout(function () { field.focus(); field.setSelectionRange(field.value.length, field.value.length); }, 0);
      return block;
    }

    const parts = message.role === 'assistant' && !message.error
      ? { answer: message.content, thinking: typeof message.thinking === 'string' ? message.thinking : '' } : null;
    if (parts === null) {
      if (message.error) body.appendChild(createIcon('alert'));
      if (message.role === 'user' && Array.isArray(message.attachments) && message.attachments.length) {
        body.appendChild(buildMessageAttachments(message.attachments));
      }
      if (message.content) {
        const text = document.createElement('span');
        text.textContent = message.content;
        body.appendChild(text);
      }
    } else {
      const section = document.createElement('details');
      section.className = 'thinking';
      const thinkingText = document.createElement('div');
      thinkingText.className = 'thinking-text';
      section.append(document.createElement('summary'), thinkingText);
      section.addEventListener('toggle', function () {
        if (section.open && section.closest('.in-progress')) thinkingText.scrollTop = thinkingText.scrollHeight;
      });
      const answer = document.createElement('div');
      answer.className = 'answer-text';
      body.append(section, answer);
      renderAnswerParts(body, parts);
      if (!parts.answer.trim() && ['length', 'max_tokens'].includes(message.metrics?.reason)) {
        answer.classList.add('limit-notice');
        answer.textContent = 'The output limit was reached before a final answer. In Settings, raise the token limit or turn thinking off. Then regenerate the response.';
      } else if (!state.generating && !parts.answer.trim() && !parts.thinking.trim()) {
        answer.textContent = message.metrics?.reason === 'interrupted' ? 'Stopped before the answer arrived.' : 'The engine finished without sending text.';
        answer.classList.add('no-answer');
      }
    }

    const actions = document.createElement('div');
    actions.className = 'actions';
    if (!state.generating) {
      if (message.role === 'user' && index === lastUserMessage) {
        actions.appendChild(createMiniButton('Edit', function () {
          state.editingIndex = index;
          renderMessages();
        }, 'edit'));
      }
      if (message.role === 'assistant' && index === total - 1) {
        if (parts && parts.answer) {
          actions.appendChild(createMiniButton('Copy', function (event) {
            copyText(parts.answer, event.currentTarget);
          }, 'copy'));
        }
        actions.appendChild(createMiniButton('Regenerate', function () { regenerate(message); }, 'regenerate'));
      }
    }
    if (actions.childNodes.length || message.metrics) {
      const footer = document.createElement('div');
      footer.className = 'message-footer';
      if (actions.childNodes.length) footer.appendChild(actions);
      if (message.metrics) footer.appendChild(buildMetrics(message.metrics));
      column.appendChild(footer);
    }
    return block;
  }

  /**
   * Return the index of the last message of the user in the active chat.
   *
   * @return {number} Index, or -1 when there is none.
   * @llmdoc Base of the edit and regenerate actions.
   */
  function lastUserIndex() {
    const messages = getActiveConversation().messages;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === 'user') {
        return i;
      }
    }
    return -1;
  }

  /**
   * Build the empty state of a chat: greeting, suggestions and hint.
   *
   * @return {HTMLElement} `.empty` element.
   * @llmdoc A click on a suggestion only fills the composer (`data-suggestion`, handled by delegation); nothing is sent.
   */
  function buildEmptyState() {
    const empty = document.createElement('div');
    empty.className = 'empty';
    const avatar = document.createElement('span');
    avatar.className = 'avatar';
    avatar.setAttribute('aria-hidden', 'true');
    avatar.textContent = BRAND.letter;
    const title = document.createElement('h2');
    title.textContent = 'How can I help?';
    const text = document.createElement('p');
    text.textContent = 'Chat with ' + BRAND.name + '. History stays only in this browser.';
    const grid = document.createElement('div');
    grid.className = 'suggestions';
    SUGGESTIONS.forEach(function ([label, description, prompt]) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'suggestion';
      button.dataset.suggestion = prompt;
      const strong = document.createElement('strong');
      strong.textContent = label;
      const detail = document.createElement('span');
      detail.textContent = description;
      button.append(strong, detail);
      grid.appendChild(button);
    });
    const tooltip = document.createElement('p');
    tooltip.className = 'tooltip-empty';
    tooltip.textContent = 'Click a suggestion to fill in the message box. In Settings you can adjust thinking and the response limit.';
    empty.append(avatar, title, text, grid, tooltip);
    return empty;
  }

  /**
   * Scroll to the end of the chat and mark the user as following it.
   *
   * @return {void}
   * @llmdoc Instant scroll, so it does not fight the text that keeps arriving.
   */
  function scrollToEnd() {
    elements.scroll.scrollTop = elements.scroll.scrollHeight;
    state.pasted = true;
    elements.goToEnd.hidden = true;
  }

  /**
   * Redraw every message of the active chat.
   *
   * @param {boolean} [forceEnd=false] Scroll to the end even if the user had scrolled up (another chat, new message).
   * @return {void}
   * @llmdoc Without `forceEnd` it only scrolls when the user was at the end. An empty chat shows the empty state.
   */
  function renderMessages(forceEnd = false) {
    const conversation = getActiveConversation();
    const position = elements.scroll.scrollTop;
    elements.messages.replaceChildren();
    if (!conversation.messages.length) {
      elements.messages.appendChild(buildEmptyState());
      scrollToEnd();
      return;
    }
    conversation.messages.forEach(function (message, index) {
      const block = buildMessage(message, index, conversation.messages.length);
      if (state.generating && index === conversation.messages.length - 1) {
        block.hidden = true;
        elements.messages.appendChild(elements.progress);
      }
      elements.messages.appendChild(block);
    });
    if (forceEnd || state.pasted) {
      scrollToEnd();
    } else {
      elements.scroll.scrollTop = position;
    }
  }

  /**
   * Redraw list, settings and messages.
   *
   * @return {void}
   * @llmdoc Called when another chat opens, or after creating and deleting; the chat always opens at its end.
   */
  function renderAll() {
    renderList();
    renderParameters();
    renderMessages(true);
  }

  /**
   * Copy a text to the clipboard and show the result on the button.
   *
   * @param {string} text Text to copy.
   * @param {HTMLElement} button Button that shows "Copied" (in its `span.label`, when there is one).
   * @return {void}
   * @llmdoc Outside a secure context, where `navigator.clipboard` does not exist, it uses `execCommand('copy')`. A second
   *         click while the result is on screen restarts its time and still gives the original label back.
   */
  function copyText(text, button) {
    const target = button.querySelector('.label') || button;
    const warn = function (result) {
      const onScreen = copyNotices.get(button);
      const label = onScreen ? onScreen.label : target.textContent;
      if (onScreen) clearTimeout(onScreen.timer);
      target.textContent = result;
      copyNotices.set(button, { label: label, timer: setTimeout(function () {
        target.textContent = label;
        copyNotices.delete(button);
      }, 1200) });
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        function () { warn('Copied'); },
        function () { warn('Failed'); }
      );
      return;
    }
    const helper = document.createElement('textarea');
    helper.value = text;
    helper.style.position = 'fixed';
    helper.style.opacity = '0';
    document.body.appendChild(helper);
    helper.select();
    const copied = document.execCommand('copy');
    helper.remove();
    warn(copied ? 'Copied' : 'Failed');
  }

  /**
   * Update the visible phase, before and while the answer arrives.
   * @param {string} text Observed phase.
   * @param {number|null} [fraction=null] Fraction reported by the engine; null leaves the bar indeterminate.
   * @return {void}
   * @llmdoc The clock is the time since this tab sent the message; it says nothing about the prefill fraction.
   */
  function updateProgress(text, fraction = null) {
    if (!state.sending) return;
    if (elements.progressLabel.textContent !== text) elements.progressLabel.textContent = text;
    elements.progressTime.textContent = formatDuration(performance.now() - state.sending.start);
    elements.progressTrack.dataset.indeterminate = String(fraction === null);
    elements.progressBar.style.width = fraction === null ? '' : `${Math.max(0, Math.min(1, fraction)) * 100}%`;
  }

  /**
   * Format a size in bytes (`B`, `KB` or `MB`).
   *
   * @param {number} bytes Number of bytes.
   * @return {string} Formatted text.
   * @llmdoc Used by the pending attachments and by the sent messages.
   */
  function formatByteSize(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return '';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return formatNumber(bytes / 1024, 1) + ' KB';
    return formatNumber(bytes / (1024 * 1024), 1) + ' MB';
  }

  /**
   * Show or hide the attachment notice above the composer.
   *
   * @param {string} message Text; an empty string hides the notice.
   * @return {void}
   * @llmdoc The user can close it with the × button.
   */
  function showAttachmentError(message) {
    elements.attachmentError.replaceChildren();
    if (!message) {
      elements.attachmentError.hidden = true;
      return;
    }
    const text = document.createElement('span');
    text.textContent = message;
    const close = document.createElement('button');
    close.type = 'button';
    close.setAttribute('aria-label', 'Close attachment notice');
    close.textContent = '×';
    close.addEventListener('click', function () { showAttachmentError(''); });
    elements.attachmentError.append(text, close);
    elements.attachmentError.hidden = false;
  }

  /**
   * Classify a `File` as visual media (`image` or `video`), or `null` for documents.
   *
   * @param {File} file File that was chosen, dropped or pasted.
   * @return {{category: string, mime: string, extension: string, name: string}|null} Data of the media, or `null`.
   * @llmdoc Only recognizes the type; `supportsMedia` tells whether the engine reads it. Normalizes `image/jpg` to
   *         `image/jpeg` and names a pasted image that has no name.
   */
  function classifyMediaFile(file) {
    const rawType = String(file.type || '').trim().toLowerCase();
    const originalName = String(file.name || '').trim();
    const ext = originalName.includes('.') ? '.' + originalName.split('.').pop().toLowerCase() : '';
    if (Object.prototype.hasOwnProperty.call(IMAGE_MIMES, rawType)) {
      const mime = rawType === 'image/jpg' ? 'image/jpeg' : rawType;
      const extFinal = ext || IMAGE_MIMES[rawType];
      return {
        category: 'image',
        mime: mime,
        extension: extFinal,
        name: originalName || ('pasted-image' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(IMAGE_EXTS, ext)) {
      return {
        category: 'image',
        mime: IMAGE_EXTS[ext],
        extension: ext,
        name: originalName || ('image' + ext)
      };
    }
    if (Object.prototype.hasOwnProperty.call(VIDEO_MIMES, rawType)) {
      const extFinal = ext || VIDEO_MIMES[rawType];
      return {
        category: 'video',
        mime: rawType,
        extension: extFinal,
        name: originalName || ('video' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(VIDEO_EXTS, ext)) {
      return {
        category: 'video',
        mime: VIDEO_EXTS[ext],
        extension: ext,
        name: originalName || ('video' + ext)
      };
    }
    return null;
  }

  /**
   * Return the short type label of an attachment.
   *
   * @param {Object} attachment Attachment.
   * @return {string} `IMG`, `VIDEO`, `PDF`, the language or the extension.
   * @llmdoc Shared by the pending attachments and by the messages.
   */
  function labelAttachmentType(attachment) {
    if (attachment.category === 'image') return 'IMG';
    if (attachment.category === 'video') return 'VIDEO';
    if (attachment.category === 'pdf' || attachment.category === 'pdf_visual') return 'PDF';
    return attachment.language || attachment.extension?.replace(/^\./, '') || 'FILE';
  }

  /**
   * Sum up the data of an attachment for its chip.
   *
   * @param {Object} attachment Attachment, returned by the server or read in the browser.
   * @return {string} For example `4 pages · 6,240 chars`, `scanned PDF · 1.2 MB` or `12.4 KB`.
   * @llmdoc Keeps the chips compact and still shows the approximate size sent to the context.
   */
  function summarizeAttachmentMeta(attachment) {
    const parts = [];
    if (attachment.category === 'pdf_visual') {
      parts.push('scanned PDF');
    } else if (attachment.category === 'pdf' && Number.isFinite(attachment.pages)) {
      parts.push(attachment.pages + (attachment.pages === 1 ? ' page' : ' pages'));
    }
    if (Number.isFinite(attachment.characters)) {
      parts.push(formatNumber(attachment.characters, 0) + ' chars');
    } else if (Number.isFinite(attachment.size_bytes)) {
      parts.push(formatByteSize(attachment.size_bytes));
    }
    return parts.join(' · ');
  }

  /**
   * Build the attachment cards inside the bubble of the user.
   *
   * @param {Array<Object>} attachments Attachments saved in the message.
   * @return {HTMLElement} `.message-attachments` container.
   * @llmdoc Images and videos show a preview; text attachments stay collapsed in a `<details>`. Media compacted by
   *         `saveConversations` shows a note in place of the preview.
   */
  function buildMessageAttachments(attachments) {
    const list = document.createElement('div');
    list.className = 'message-attachments';
    attachments.forEach(function (attachment) {
      if (attachment.category === 'image' || attachment.category === 'video' || attachment.category === 'pdf_visual') {
        const card = document.createElement('div');
        card.className = 'media-attachment';
        if (attachment.category === 'image') {
          if (attachment.data_url) {
            const img = document.createElement('img');
            img.className = 'message-thumbnail';
            img.src = attachment.data_url;
            img.alt = attachment.name || 'Attached image';
            card.appendChild(img);
          } else {
            const warning = document.createElement('span');
            warning.className = 'media-attachment-compacted';
            warning.textContent = 'Image preview cleared from local storage';
            card.appendChild(warning);
          }
        } else if (attachment.category === 'video') {
          if (attachment.data_url) {
            const vid = document.createElement('video');
            vid.className = 'message-thumbnail';
            vid.src = attachment.data_url;
            vid.controls = true;
            vid.muted = true;
            vid.playsInline = true;
            vid.preload = 'metadata';
            card.appendChild(vid);
          } else {
            const warning = document.createElement('span');
            warning.className = 'media-attachment-compacted';
            warning.textContent = 'Video preview cleared from local storage';
            card.appendChild(warning);
          }
        }
        const legend = document.createElement('div');
        legend.className = 'media-attachment-caption';
        const badge = document.createElement('span');
        badge.className = 'attachment-chip-type';
        badge.textContent = labelAttachmentType(attachment);
        const name = document.createElement('span');
        name.className = 'attachment-chip-name';
        name.textContent = attachment.name;
        const meta = document.createElement('span');
        meta.className = 'attachment-chip-meta';
        meta.textContent = summarizeAttachmentMeta(attachment);
        legend.append(badge, name, meta);
        card.appendChild(legend);
        list.appendChild(card);
        return;
      }
      const detail = document.createElement('details');
      detail.className = 'message-attachment';
      const summary = document.createElement('summary');
      const badge = document.createElement('span');
      badge.className = 'attachment-chip-type';
      badge.textContent = labelAttachmentType(attachment);
      const name = document.createElement('span');
      name.className = 'attachment-chip-name';
      name.textContent = attachment.name;
      const meta = document.createElement('span');
      meta.className = 'attachment-chip-meta';
      meta.textContent = summarizeAttachmentMeta(attachment);
      summary.append(badge, name, meta);
      if (attachment.truncated) {
        const warning = document.createElement('span');
        warning.className = 'attachment-chip-notice';
        warning.textContent = 'truncated';
        summary.appendChild(warning);
      }
      const preview = document.createElement('pre');
      preview.className = 'attachment-preview';
      preview.textContent = attachment.text || '';
      detail.append(summary, preview);
      list.appendChild(detail);
    });
    return list;
  }

  /**
   * Redraw the chips of the pending attachments above the composer.
   *
   * @return {void}
   * @llmdoc Also updates the send button.
   */
  function renderPendingAttachments() {
    elements.attachmentList.replaceChildren();
    if (!state.pendingAttachments.length) {
      elements.attachmentList.hidden = true;
      updateComposer();
      return;
    }
    state.pendingAttachments.forEach(function (attachment) {
      const chip = document.createElement('div');
      chip.className = 'attachment-chip' + (attachment.loading ? ' loading' : '');
      chip.dataset.category = attachment.category || 'text';
      if (attachment.category === 'image' && attachment.data_url) {
        const thumb = document.createElement('img');
        thumb.className = 'attachment-chip-thumbnail';
        thumb.src = attachment.data_url;
        thumb.alt = attachment.name;
        chip.appendChild(thumb);
      } else if (attachment.category === 'video' && attachment.data_url) {
        const thumbVid = document.createElement('video');
        thumbVid.className = 'attachment-chip-thumbnail';
        thumbVid.src = attachment.data_url;
        thumbVid.muted = true;
        thumbVid.playsInline = true;
        thumbVid.preload = 'metadata';
        chip.appendChild(thumbVid);
      }
      const type = document.createElement('span');
      type.className = 'attachment-chip-type';
      type.textContent = labelAttachmentType(attachment);
      const name = document.createElement('span');
      name.className = 'attachment-chip-name';
      name.textContent = attachment.name;
      name.title = attachment.name;
      const meta = document.createElement('span');
      meta.className = 'attachment-chip-meta';
      const loadingLabel = (attachment.category === 'image' || attachment.category === 'video') ? 'Reading…' : 'Extracting…';
      meta.textContent = attachment.loading ? loadingLabel : summarizeAttachmentMeta(attachment);
      chip.append(type, name, meta);
      if (attachment.truncated) {
        const warning = document.createElement('span');
        warning.className = 'attachment-chip-notice';
        warning.title = 'Text truncated at the server limit (' + formatNumber(attachment.original_characters, 0) + ' original characters)';
        warning.textContent = 'truncated';
        chip.appendChild(warning);
      }
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'attachment-chip-remove';
      remove.title = 'Remove attachment';
      remove.setAttribute('aria-label', 'Remove ' + attachment.name);
      remove.textContent = '×';
      remove.addEventListener('click', function () {
        state.pendingAttachments = state.pendingAttachments.filter(function (item) { return item.id !== attachment.id; });
        renderPendingAttachments();
      });
      chip.appendChild(remove);
      elements.attachmentList.appendChild(chip);
    });
    elements.attachmentList.hidden = false;
    updateComposer();
  }

  /**
   * Read a `File` as a data URI (`data:<mime>;base64,...`).
   *
   * @param {File} file File that was chosen, dropped or pasted.
   * @param {string} [forcedMime] MIME type that replaces the one of the browser, which is sometimes generic.
   * @return {Promise<string>} Data URI, good for the preview and for the API.
   * @throws {Error} When the browser cannot read the file.
   * @llmdoc `FileReader` handles large binary files without overflowing the stack.
   */
  function readFileDataURL(file, forcedMime) {
    return new Promise(function (resolve, reject) {
      const reader = new FileReader();
      reader.onload = function () {
        let raw = String(reader.result || '');
        if (forcedMime) {
          const comma = raw.indexOf(',');
          if (comma >= 0) {
            raw = 'data:' + forcedMime + ';base64,' + raw.slice(comma + 1);
          }
        }
        resolve(raw);
      };
      reader.onerror = function () { reject(new Error('Failed to read ' + (file.name || 'file'))); };
      reader.readAsDataURL(file);
    });
  }

  /**
   * Read a `File` as plain base64, without the `data:` prefix.
   *
   * @param {File} file File that was chosen or dropped.
   * @return {Promise<string>} Base64 content.
   * @throws {Error} When the browser cannot read the file.
   * @llmdoc Format of the body of `POST /api/attachments/extract`.
   */
  async function readFileBase64(file) {
    const raw = await readFileDataURL(file);
    const comma = raw.indexOf(',');
    return comma >= 0 ? raw.slice(comma + 1) : raw;
  }

  /**
   * Pick the fields of an attachment from the answer of `POST /api/attachments/extract`.
   *
   * @param {Object} data JSON body of the answer.
   * @return {Object} The fields of `EXTRACTED_FIELDS` that came in the answer.
   * @llmdoc A field missing in the answer does not overwrite the local one.
   */
  function pickExtractedFields(data) {
    const picked = {};
    EXTRACTED_FIELDS.forEach(function (field) {
      if (data && data[field] !== undefined) picked[field] = data[field];
    });
    return picked;
  }

  /**
   * Process the files that were chosen, dropped or pasted.
   *
   * @param {FileList|Array<File>} fileList Files.
   * @return {Promise<void>} Resolves when every file has been processed.
   * @llmdoc Images and videos are read in the browser; the others go to `POST /api/attachments/extract`. A PDF without extractable
   *         text (422) becomes `pdf_visual`, sent inline. Each of these three needs its type in `capabilities.media`;
   *         otherwise the file is refused with the reason. A PDF with text and scanned pages is also sent inline when the model
   *         reads them and it fits; if not, its text goes, with a note in each scanned page. The demo reads text files in the browser and refuses PDF
   *         files, so nothing leaves the page.
   */
  async function attachFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length || state.generating) return;
    showAttachmentError('');
    const errors = [];
    for (const file of files) {
      const media = classifyMediaFile(file);
      if (media) {
        if (!supportsMedia(media.category)) {
          errors.push(media.name + ': the loaded model does not read ' + MEDIA_NAMES[CATEGORY_MEDIA[media.category]] + '.');
          continue;
        }
        if (file.size > MEDIA_LIMIT_BYTES) {
          errors.push(media.name + ': exceeds the 24 MiB media limit.');
          continue;
        }
        if (totalPendingMediaBytes() + file.size > TOTAL_MEDIA_LIMIT_BYTES) {
          errors.push(media.name + ': exceeds the 42 MiB total media limit.');
          continue;
        }
        const mediaId = generateId();
        const mediaItem = {
          id: mediaId,
          name: media.name,
          category: media.category,
          mime: media.mime,
          extension: media.extension,
          size_bytes: file.size,
          data_url: '',
          loading: true
        };
        state.pendingAttachments.push(mediaItem);
        renderPendingAttachments();
        try {
          const dataUrl = await readFileDataURL(file, media.mime);
          const mediaTarget = state.pendingAttachments.find(function (a) { return a.id === mediaId; });
          if (mediaTarget) {
            mediaTarget.data_url = dataUrl;
            mediaTarget.loading = false;
          }
        } catch (error) {
          state.pendingAttachments = state.pendingAttachments.filter(function (a) { return a.id !== mediaId; });
          errors.push(media.name + ': ' + (error.message || 'failed to read media'));
        }
        renderPendingAttachments();
        continue;
      }

      if (file.size > ATTACHMENT_LIMIT_BYTES) {
        errors.push(file.name + ': exceeds the 25 MiB limit.');
        continue;
      }
      const id = generateId();
      const isPdf = file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf';
      const item = {
        id: id,
        name: file.name,
        category: isPdf ? 'pdf' : 'text',
        extension: file.name.includes('.') ? '.' + file.name.split('.').pop().toLowerCase() : '',
        size_bytes: file.size,
        loading: true
      };
      state.pendingAttachments.push(item);
      renderPendingAttachments();
      try {
        if (state.demo) {
          if (isPdf) throw new Error('the demo does not read PDF files, because it never calls the server');
          const text = await file.text();
          if (text.includes('\0')) throw new Error('binary file');
          const demoTarget = state.pendingAttachments.find(function (a) { return a.id === id; });
          if (demoTarget) Object.assign(demoTarget, { text: text, characters: text.length, loading: false });
          renderPendingAttachments();
          continue;
        }
        const contentBase64 = await readFileBase64(file);
        const answer = await window.SessionApp.fetch('/api/attachments/extract', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: file.name,
            mime_type: file.type || '',
            content_base64: contentBase64
          })
        });
        const data = await answer.json().catch(function () {
          if (answer.ok) throw new Error('Could not read the extraction response');
          return null;
        });
        if (!answer.ok) {
          const errorMessage = String(data?.error || '');
          const scannedPdf = isPdf && answer.status === 422 &&
            errorMessage.toLowerCase().includes('without extractable text');
          if (scannedPdf && !supportsMedia('pdf_visual')) {
            throw new Error('scanned PDF without extractable text; the loaded model does not read scanned PDF files');
          }
          if (scannedPdf) {
            if (file.size > MEDIA_LIMIT_BYTES) {
              throw new Error('scanned PDF exceeds the 24 MiB visual limit');
            }
            if (totalPendingMediaBytes() + file.size > TOTAL_MEDIA_LIMIT_BYTES) {
              throw new Error('total media exceeds the 42 MiB request limit');
            }
          } else {
            throw new Error(errorMessage || ('HTTP ' + answer.status));
          }
        }
        const sendInline = !answer.ok || (data?.scanned_pages > 0 && supportsMedia('pdf_visual') &&
          file.size <= MEDIA_LIMIT_BYTES && totalPendingMediaBytes() + file.size <= TOTAL_MEDIA_LIMIT_BYTES);
        if (!sendInline && typeof data?.text !== 'string') throw new Error('The extraction response did not contain text');
        const target = state.pendingAttachments.find(function (a) { return a.id === id; });
        if (target) {
          Object.assign(target, sendInline ? {
            category: 'pdf_visual',
            mime: 'application/pdf',
            data_url: 'data:application/pdf;base64,' + contentBase64
          } : pickExtractedFields(data), { loading: false });
        }
      } catch (error) {
        state.pendingAttachments = state.pendingAttachments.filter(function (a) { return a.id !== id; });
        errors.push(file.name + ': ' + (error.message || 'extraction failed'));
      }
      renderPendingAttachments();
    }
    if (errors.length) {
      showAttachmentError(errors.join(' · '));
    }
  }

  /**
   * Format an extracted attachment as a block of the prompt.
   *
   * @param {Object} attachment Attachment with its extracted text.
   * @return {string} Block with a header and a safe fence.
   * @llmdoc The fence is longer than any run of backticks in the content.
   */
  function formatAttachmentForPrompt(attachment) {
    const text = String(attachment.text || '');
    const crases = text.match(/`{3,}/g) || [];
    const fenceSize = crases.reduce(function (m, s) { return Math.max(m, s.length + 1); }, 3);
    const fence = '`'.repeat(fenceSize);
    const details = [];
    if (attachment.category === 'pdf') {
      details.push('PDF');
      if (Number.isFinite(attachment.pages)) details.push(attachment.pages + (attachment.pages === 1 ? ' page' : ' pages'));
    } else if (attachment.language) {
      details.push(attachment.language);
    } else {
      details.push('text');
    }
    if (Number.isFinite(attachment.characters)) details.push(attachment.characters + ' characters');
    if (attachment.truncated) details.push('truncated');
    const lang = attachment.language && attachment.language !== 'text' ? attachment.language : '';
    return `[Attachment: ${attachment.name} (${details.join(', ')})]\n${fence}${lang}\n${text}\n${fence}`;
  }

  /**
   * Tell whether an attachment is visual media, sent inline as base64.
   *
   * @param {Object} attachment Attachment.
   * @return {boolean} True for `image`, `video` and `pdf_visual`.
   * @llmdoc Single classification for the size budget of `attachFiles` and `buildApiMessages`.
   */
  function isVisualAttachment(attachment) {
    return Boolean(attachment && (attachment.category === 'image' || attachment.category === 'video' || attachment.category === 'pdf_visual'));
  }

  /**
   * Tell whether an attachment still has content the loaded engine can receive.
   *
   * @param {Object} attachment Attachment of a saved message.
   * @return {boolean} False for media whose data left the storage, or of a type the engine does not read.
   * @llmdoc Media that fails here goes to the engine only as a text note. A text attachment always goes.
   */
  function hasEngineContent(attachment) {
    return !isVisualAttachment(attachment) || (Boolean(attachment.data_url) && supportsMedia(attachment.category));
  }

  /**
   * Estimate the decoded size of a visual attachment.
   *
   * @param {Object} attachment Visual attachment.
   * @return {number} Bytes.
   * @llmdoc Measured on the base64 when it is there, which is the real cost in the request body; otherwise `size_bytes`.
   */
  function estimateMediaBytes(attachment) {
    if (!attachment) return 0;
    if (typeof attachment.data_url === 'string' && attachment.data_url) {
      const idx = attachment.data_url.indexOf(',');
      const b64 = idx >= 0 ? attachment.data_url.slice(idx + 1) : attachment.data_url;
      const padding = b64.endsWith('==') ? 2 : (b64.endsWith('=') ? 1 : 0);
      return Math.max(0, Math.floor((b64.length * 3) / 4) - padding);
    }
    return Number.isFinite(attachment.size_bytes) && attachment.size_bytes > 0 ? attachment.size_bytes : 0;
  }

  /**
   * Add the bytes of the visual media pending in the composer.
   *
   * @return {number} Decoded bytes.
   * @llmdoc Lets the page refuse a file before sending a message above `TOTAL_MEDIA_LIMIT_BYTES`.
   */
  function totalPendingMediaBytes() {
    return state.pendingAttachments.reduce(function (acc, attachment) {
      return isVisualAttachment(attachment) ? acc + estimateMediaBytes(attachment) : acc;
    }, 0);
  }

  /**
   * Return the text that stands for a media item left out of the request.
   *
   * @param {Object} attachment Visual attachment whose content is not sent this time.
   * @return {string} `[Previously attached image: <name>]`, or the same for a video or a PDF.
   * @llmdoc Keeps old turns from blocking the chat with a 400 or 413, and still tells the model there was something there.
   */
  function omittedMediaSummary(attachment) {
    const label = attachment.category === 'image'
      ? 'image'
      : attachment.category === 'video'
        ? 'video'
        : attachment.category === 'pdf_visual'
          ? 'PDF'
          : 'media';
    return '[Previously attached ' + label + ': ' + (attachment.name || label) + ']';
  }

  /**
   * Join attachments and typed text in the content sent to the API.
   *
   * @param {Object} message Saved message.
   * @param {Set<Object>|null} [allowedMedia] Visual attachments that fit the budget and that the engine reads.
   * @return {string|Array<Object>} Text, or the list of OpenAI parts (`image_url`, `video_url`, `file`, `text`) when there
   *         is visual media to send.
   * @llmdoc Without media the content stays a plain string, the form every engine accepts.
   */
  function buildApiUserContent(message, allowedMedia) {
    if (!Array.isArray(message.attachments) || !message.attachments.length) {
      return message.content;
    }
    const mediaParts = [];
    const textBlocks = [];
    message.attachments.forEach(function (attachment) {
      const allowed = !allowedMedia || allowedMedia.has(attachment);
      if (attachment.category === 'image' && attachment.data_url && allowed) {
        mediaParts.push({ type: 'image_url', image_url: { url: attachment.data_url } });
      } else if (attachment.category === 'video' && attachment.data_url && allowed) {
        mediaParts.push({ type: 'video_url', video_url: { url: attachment.data_url } });
      } else if (attachment.category === 'pdf_visual' && attachment.data_url && allowed) {
        mediaParts.push({ type: 'file', file: { filename: attachment.name, file_data: attachment.data_url } });
      } else if (isVisualAttachment(attachment)) {
        textBlocks.push(omittedMediaSummary(attachment));
      } else {
        textBlocks.push(formatAttachmentForPrompt(attachment));
      }
    });
    const userText = (message.content || '').trim();
    if (userText) {
      textBlocks.push(userText);
    }
    if (!mediaParts.length) {
      return textBlocks.join('\n\n');
    }
    const finalText = textBlocks.join('\n\n');
    if (finalText) {
      mediaParts.push({ type: 'text', text: finalText });
    }
    return mediaParts;
  }

  /**
   * Fit the height of the composer to the text and enable the send button when there is text or a ready attachment.
   *
   * @return {void}
   * @llmdoc The maximum height comes from the CSS. Sending is blocked while an attachment is being read.
   */
  function updateComposer() {
    const input = elements.input;
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 'px';
    const loadingAttachment = state.pendingAttachments.some(function (a) { return a.loading; });
    const hasReadyAttachment = state.pendingAttachments.some(function (a) { return !a.loading; });
    const blocked = state.generating || Boolean(state.switchingModel);
    elements.send.disabled = blocked || loadingAttachment || (!input.value.trim() && !hasReadyAttachment);
    elements.attachButton.disabled = blocked;
    updateModelSelectorFromState();
  }

  /**
   * Turn the generation mode of the page on or off.
   *
   * @param {boolean} active True during the generation.
   * @return {void}
   * @llmdoc Swaps Send and Stop, changes the hint, locks the chat list and reads `/api/state` more often.
   */
  function setGenerating(active) {
    state.generating = active;
    renderList();
    elements.send.hidden = active;
    elements.stop.hidden = !active;
    elements.new.disabled = active;
    elements.progress.hidden = !active;
    document.body.classList.toggle('generating', active);
    elements.keyboardShortcut.innerHTML = active ? 'Generating… <kbd>Esc</kbd> to stop' : shortcutsText();
    if (!active) state.sending = null;
    updateComposer();
    scheduleStatePoll(0);
  }

  /**
   * Resolve the reasoning history policy for this request.
   * @param {Object} conversa Chat being sent.
   * @return {string} `none`, `current` or `all`, filtered by the destination's capabilities.
   * @llmdoc Before sending reasoning, also check for any unseen change or deletion from another tab. Never send from a
   *         stale version while the storage event is pending; the normal synchronization then reconciles the chats.
   */
  function historicoRaciocinioEfetivo(conversa) {
    const modo = consentimentoDoHistorico(conversa);
    const capacidades = capacidadesDoHistoricoRaciocinio();
    if (modo === 'none' || !capacidades?.history || (modo === 'current' && !capacidades.scope)) return 'none';
    if (!state.demo) {
      const texto = readStored(CONVERSATIONS_KEY);
      if (texto !== state.storedText) {
        const anterior = chatsById(state.storedText)?.get(conversa.id);
        const gravadas = chatsById(texto);
        if (!gravadas || !fingerprint(anterior).igual(fingerprint(gravadas.get(conversa.id)))) return 'none';
      }
    }
    return modo;
  }

  /**
   * Build the message list in the OpenAI format.
   *
   * @param {Object} conversation Active chat.
   * @param {string} historico Effective reasoning history policy for this request.
   * @param {string} modelo Destination model ID; only reasoning recorded for this ID is eligible.
   * @return {Array<Object>} Messages `{role, content}`, with the system instruction first when there is one.
   * @llmdoc Errors are left out. Reasoning is included only for eligible assistant answers in this chat. Media is chosen
   *         from the newest to the oldest: the last message of the user may use the whole request limit, and the history
   *         only what is left of `HISTORY_MEDIA_BUDGET_BYTES`. Media the loaded engine does not read goes as a text note.
   */
  function buildApiMessages(conversation, historico, modelo) {
    const list = [];
    if (conversation.system.trim()) {
      list.push({ role: 'system', content: conversation.system });
    }
    const valid = conversation.messages.filter(function (message) { return !message.error; });
    const allowedMedia = new Set();
    let lastUserIdx = -1;
    for (let i = valid.length - 1; i >= 0; i -= 1) {
      if (valid[i].role === 'user') {
        lastUserIdx = i;
        break;
      }
    }
    let accumulatedBytes = 0;
    for (let i = valid.length - 1; i >= 0; i -= 1) {
      const message = valid[i];
      if (message.role !== 'user' || !Array.isArray(message.attachments) || !message.attachments.length) {
        continue;
      }
      const ceiling = i === lastUserIdx ? TOTAL_MEDIA_LIMIT_BYTES : HISTORY_MEDIA_BUDGET_BYTES;
      for (let j = message.attachments.length - 1; j >= 0; j -= 1) {
        const attachment = message.attachments[j];
        if (!isVisualAttachment(attachment) || !hasEngineContent(attachment)) continue;
        const size = estimateMediaBytes(attachment);
        if (accumulatedBytes + size <= ceiling) {
          allowedMedia.add(attachment);
          accumulatedBytes += size;
        }
      }
    }
    valid.forEach(function (message, i) {
      const content = message.role === 'user'
        ? buildApiUserContent(message, allowedMedia)
        : message.content;
      const item = { role: message.role, content: content };
      const incluir = historico === 'all' || (historico === 'current' && lastUserIdx !== -1 && i > lastUserIdx);
      const cortadoSemResposta = ['length', 'max_tokens'].includes(message.metrics?.reason) &&
        !(typeof content === 'string' && content.trim());
      if (incluir && modelo && message.thinking_model === modelo && message.role === 'assistant' &&
          !cortadoSemResposta && message !== state.respostaPendente && message.metrics?.reason !== 'interrupted' &&
          typeof message.thinking === 'string' && message.thinking.trim()) {
        item.reasoning_content = message.thinking;
      }
      list.push(item);
    });
    return list;
  }

  /**
   * Interpret an SSE block and update the accumulator of the answer.
   *
   * @param {string} block Whole SSE block, without the final empty line.
   * @param {Object} accumulator State of the answer in progress.
   * @return {boolean} True when `[DONE]` arrived.
   * @throws {Error} When the server sends an `error` object in the stream.
   * @llmdoc Reads `delta.content`, `delta.reasoning_content`, `finish_reason`, `usage` and, when the server sends them, the
   *         engine metrics in the extension of the brand (`<extension key>.metrics`).
   */
  function parseSSEBlock(block, accumulator) {
    const data = block.split('\n')
      .filter(function (line) { return line.indexOf('data:') === 0; })
      .map(function (line) { return line.slice(5).replace(/^ /, ''); })
      .join('\n');
    if (!data) {
      return false;
    }
    if (data.trim() === '[DONE]') {
      return true;
    }
    const chunk = JSON.parse(data);
    if (typeof chunk.id === 'string') accumulator.id = chunk.id;
    if (chunk.error) {
      throw new Error(chunk.error.message || JSON.stringify(chunk.error));
    }
    const choice = chunk.choices && chunk.choices[0];
    if (choice) {
      const delta = choice.delta || {};
      const raciocinio = typeof delta.reasoning_content === 'string' ? delta.reasoning_content : '';
      if ((delta.content || raciocinio) && accumulator.firstChunk === null) {
        accumulator.firstChunk = performance.now();
      }
      accumulator.thinking += raciocinio;
      if (delta.content) {
        accumulator.text += delta.content;
      }
      if (choice.finish_reason) {
        accumulator.reason = choice.finish_reason;
      }
    }
    if (chunk.usage) {
      accumulator.usage = chunk.usage;
    }
    const engineMetrics = chunk[BRAND.extensionKey] && chunk[BRAND.extensionKey].metrics;
    if (engineMetrics) {
      accumulator.engineMetrics = engineMetrics;
    }
    return false;
  }

  /**
   * Join the metrics of an answer from `usage`, the engine metrics and the local clock.
   *
   * @param {Object} accumulator Final state of the answer.
   * @return {Object} `{prompt_tokens, reused_tokens, output_tokens, decode_tok_s, ttft_ms, duration_ms, ...}`.
   * @llmdoc The rates come from the engine; the browser clock only measures what was shown and the total duration. The result
   *         keeps the internal keys because it is saved in the history.
   */
  function consolidateMetrics(accumulator) {
    const usage = accumulator.usage || {};
    const engine = accumulator.engineMetrics || {};
    const end = accumulator.end;
    const details = usage.prompt_tokens_details || {};
    const outputTokens = usage.completion_tokens;
    const metrics = {
      prompt_tokens: usage.prompt_tokens,
      reused_tokens: details.cached_tokens !== undefined ? details.cached_tokens : engine.reused_tokens,
      output_tokens: outputTokens,
      separate_measurement: true,
      prefix_cache_available: state.prefixCache,
      prefill_tok_s: engine.prefill_tok_s ?? null,
      decode_tok_s: engine.decode_tok_s ?? null,
      setup_ms: engine.setup_ms ?? null,
      ttft_ms: engine.ttft_ms ?? null,
      ttft_with_setup_ms: engine.ttft_with_setup_ms ?? null,
      first_chunk_ms: accumulator.firstChunk === null ? null : accumulator.firstChunk - accumulator.start,
      first_answer_ms: accumulator.firstAnswer === null ? null : accumulator.firstAnswer - accumulator.start,
      duration_ms: end - accumulator.start,
      reason: accumulator.interrupted ? 'interrupted' : accumulator.reason
    };
    if (engine.mtp_acceptance !== undefined) {
      metrics.mtp_acceptance = engine.mtp_acceptance;
    }
    return metrics;
  }

  /**
   * Build the request of a chat.
   *
   * @param {Object} conversation Chat to send.
   * @return {Object} OpenAI body, without the fields the user left at the server default.
   * @llmdoc `max_tokens` is left out when the limit is blank and `temperature` when the user did not change it. "Off" sends
   *         only `enable_thinking=false`; an effort also turns thinking on explicitly. History scope is only sent along with
   *         eligible reasoning.
   */
  function buildApiRequest(conversation) {
    const destino = destinoDaRequisicao();
    const historico = historicoRaciocinioEfetivo(conversation);
    const requestBody = {
      messages: buildApiMessages(conversation, historico, destino),
      stream: true,
      stream_options: { include_usage: true }
    };
    if (capacidadesDoHistoricoRaciocinio()?.scope && requestBody.messages.some(m => 'reasoning_content' in m)) {
      requestBody.chat_template_kwargs = { preserve_thinking: historico === 'all' };
    }
    if (destino) requestBody.model = destino;
    if (conversation.custom_temperature) {
      requestBody.temperature = conversation.temperature;
    }
    const limit = effectiveOutputLimit(conversation);
    if (limit !== null) {
      requestBody.max_tokens = limit;
    }
    if (conversation.stop.length) {
      requestBody.stop = conversation.stop;
    }
    const mode = effectiveThinkingMode(conversation);
    if (mode === 'off') {
      requestBody.enable_thinking = false;
    } else if (mode) {
      requestBody.enable_thinking = true;
      requestBody.reasoning_effort = mode;
    }
    return requestBody;
  }

  /**
   * Open the stream of the answer: the real request, or the simulated reader in demo mode.
   *
   * @param {Object} requestBody Body built by `buildApiRequest`.
   * @param {AbortSignal} signal Signal of the generation.
   * @return {Promise<{read: Function}>} Reader with the contract of `ReadableStreamDefaultReader`.
   * @throws {Error} When the server answers with an error status ("HTTP <status>: <detail>").
   * @llmdoc The only place that calls the generation route; the demo mode never reaches it.
   */
  async function openAnswerStream(requestBody, signal) {
    if (state.demo) {
      return createDemoReader(signal, requestBody);
    }
    const answer = await window.SessionApp.fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream',
        ...(requestBody.model ? { 'X-Exact-Model': '1' } : {}) },
      body: JSON.stringify(requestBody),
      signal: signal
    });
    if (!answer.ok) {
      const errorText = await answer.text();
      let detail = errorText;
      try {
        const json = JSON.parse(errorText);
        detail = (json.error && json.error.message) || errorText;
      } catch (ignored) {
        detail = errorText;
      }
      throw new Error('HTTP ' + answer.status + ': ' + detail);
    }
    return answer.body.getReader();
  }

  /**
   * Ask the model for an answer to the active chat and show it as it arrives.
   *
   * @return {Promise<void>} Resolves when the answer ends, is stopped or fails.
   * @llmdoc The message of the assistant is only saved at the end; stopping keeps the partial text, marked as stopped. A
   *         stream that ends without `[DONE]` or `finish_reason` was cut: the partial text stays, followed by an error. The
   *         page follows the text only while `state.pasted` (user at the end of the chat).
   */
  async function requestAnswer() {
    const conversation = getActiveConversation();
    readParameters();
    // The tab stays with the model it showed when it sent its first message, even if the server unloads it later.
    if (state.multiEngine && !state.chosenModel) state.chosenModel = state.modelName;
    const requestBody = buildApiRequest(conversation);
    const message = { role: 'assistant', content: '', thinking: '', thinking_model: requestBody.model };
    const accumulator = {
      text: '', thinking: '', reason: null, usage: null, engineMetrics: null, id: null,
      start: performance.now(), firstChunk: null, firstAnswer: null, end: null, interrupted: false
    };
    state.sending = accumulator;
    state.editingIndex = -1;
    state.respostaPendente = message;
    conversation.messages.push(message);
    setGenerating(true);
    updateProgress('Sending to the server…');
    renderMessages(true);
    const messageBlock = elements.messages.lastElementChild;
    messageBlock.classList.add('in-progress');
    const visualBody = messageBlock.querySelector('.body');

    let framePending = false;
    const updateVisual = function () {
      framePending = false;
      if (state.sending !== accumulator) return;
      const parts = { answer: accumulator.text, thinking: accumulator.thinking };
      const hasAnswer = Boolean(parts.answer.trim());
      messageBlock.hidden = !hasAnswer && !parts.thinking.trim();
      elements.progress.hidden = hasAnswer;
      renderAnswerParts(visualBody, parts, true);
      if (hasAnswer && accumulator.firstAnswer === null) {
        accumulator.firstAnswer = performance.now();
        updateProgress('Receiving the response…');
      } else if (accumulator.firstAnswer === null && accumulator.firstChunk !== null) {
        updateProgress('Generating · waiting for the final answer…');
      }
      if (state.pasted) {
        scrollToEnd();
      }
    };

    state.controller = new AbortController();
    try {
      const reader = await openAnswerStream(requestBody, state.controller.signal);
      const decoder = new TextDecoder();
      let buffer = '';
      let hasFinished = false;
      while (!hasFinished) {
        const read = await reader.read();
        if (read.done) {
          break;
        }
        buffer += decoder.decode(read.value, { stream: true }).replace(/\r\n?/g, '\n');
        let separator = buffer.indexOf('\n\n');
        while (separator !== -1) {
          const block = buffer.slice(0, separator);
          buffer = buffer.slice(separator + 2);
          if (parseSSEBlock(block, accumulator)) {
            hasFinished = true;
            break;
          }
          separator = buffer.indexOf('\n\n');
        }
        if (accumulator.firstAnswer === null && accumulator.text.trim()) {
          updateVisual();
        } else if (!framePending) {
          framePending = true;
          requestAnimationFrame(updateVisual);
        }
      }
      buffer += decoder.decode();
      if (!hasFinished && buffer.trim()) {
        try {
          hasFinished = parseSSEBlock(buffer, accumulator);
        } catch (error) {
          // Half an event: the connection was cut in the middle of it, which the check below reports.
          if (!(error instanceof SyntaxError)) throw error;
        }
      }
      if (!hasFinished && !accumulator.reason) {
        throw new Error('Connection closed before completion');
      }
    } catch (error) {
      if (error.name === 'AbortError') {
        accumulator.interrupted = true;
      } else {
        accumulator.end = performance.now();
        accumulator.interrupted = true;
        message.content = accumulator.text;
        message.thinking = accumulator.thinking;
        if (!message.content && !message.thinking) {
          conversation.messages.pop();
        } else {
          message.metrics = consolidateMetrics(accumulator);
        }
        conversation.messages.push({ role: 'assistant', content: error.message, error: true });
        return finishAnswer(conversation);
      }
    }
    accumulator.end = performance.now();
    message.content = accumulator.text;
    message.thinking = accumulator.thinking;
    if (accumulator.firstAnswer === null && message.content.trim()) {
      accumulator.firstAnswer = performance.now();
    }
    message.metrics = consolidateMetrics(accumulator);
    return finishAnswer(conversation);
  }

  /**
   * Set the title as soon as the first message enters the history.
   * @param {Object} conversation Chat that got the message.
   * @return {void}
   * @llmdoc A chat that already has a title keeps it when the message is edited or the answer regenerated.
   */
  function updateTitle(conversation) {
    if (conversation.title !== DEFAULT_TITLE) return;
    const first = conversation.messages.find(function (message) { return message.role === 'user'; });
    if (!first) return;
    const text = (first.content || '').replace(/\s+/g, ' ').trim();
    if (text) {
      conversation.title = text.slice(0, 48);
    } else if (Array.isArray(first.attachments) && first.attachments.length) {
      conversation.title = ('Attachment: ' + first.attachments[0].name).slice(0, 48);
    }
  }

  /**
   * Close the cycle of an answer: save and redraw.
   * @param {Object} conversation Chat that got the answer.
   * @return {Promise<void>} Resolves once the history write has been handled.
   * @llmdoc Also names an old chat that still had the default title. Keeps the reading position when the user scrolled up.
   */
  async function finishAnswer(conversation) {
    state.controller = null;
    state.respostaPendente = null;
    updateTitle(conversation);
    await saveConversations();
    setGenerating(false);
    renderList();
    renderMessages();
  }

  /**
   * Reconcile unseen storage writes before acting on the active chat.
   * @return {boolean} True if the active chat still has the same ID and context.
   * @llmdoc A draft or message editor keeps its original context in a private copy. Regeneration must instead stop if the
   *         active chat changed, so it cannot regenerate a different answer or chat.
   */
  function sincronizarAntesDeResponder() {
    if (state.demo) return true;
    const antes = fingerprint(getActiveConversation());
    if (!absorbStored()) return true;
    redesenharAposSincronizacao(antes);
    return fingerprint(getActiveConversation()).igual(antes);
  }

  /**
   * Send the text of the composer as a new message of the user.
   *
   * @return {void}
   * @llmdoc Ignores an empty message and a generation in progress. A pending attachment the engine no longer reads (the model
   *         was switched after it was attached) stops the sending with a notice, instead of being dropped in silence.
   */
  function send() {
    const text = elements.input.value;
    const loadingAttachment = state.pendingAttachments.some(function (a) { return a.loading; });
    const readyAttachments = state.pendingAttachments.filter(function (a) { return !a.loading; });
    if (state.generating || loadingAttachment || (!text.trim() && !readyAttachments.length)) {
      return;
    }
    if (state.multiEngine && !state.modelName) {
      showAttachmentError('Choose a model before sending a message.');
      return;
    }
    const refused = readyAttachments.find(function (a) { return isVisualAttachment(a) && !supportsMedia(a.category); });
    if (refused) {
      showAttachmentError(refused.name + ': the loaded model does not read ' +
        MEDIA_NAMES[CATEGORY_MEDIA[refused.category]] + '. Remove it to send the message.');
      return;
    }
    const contextoIgual = sincronizarAntesDeResponder();
    const conversation = getActiveConversation();
    state.editingIndex = -1;
    const userMessage = { role: 'user', content: text };
    if (readyAttachments.length) {
      userMessage.attachments = readyAttachments.map(function (a) {
        const saved = {
          name: a.name,
          category: a.category,
          extension: a.extension,
          language: a.language,
          size_bytes: a.size_bytes,
          pages: a.pages ?? null,
          characters: a.characters,
          original_characters: a.original_characters,
          truncated: Boolean(a.truncated),
          text: a.text
        };
        if (a.mime) saved.mime = a.mime;
        if (a.data_url) saved.data_url = a.data_url;
        return saved;
      });
    }
    conversation.messages.push(userMessage);
    state.pendingAttachments = [];
    if (contextoIgual) showAttachmentError('');
    renderPendingAttachments();
    updateTitle(conversation);
    elements.conversationTitle.textContent = conversation.title;
    elements.input.value = '';
    updateComposer();
    saveConversations();
    renderList();
    requestAnswer();
  }

  /**
   * Discard the last answer (or error) and ask again.
   *
   * @param {Object} resposta Message attached to the regenerate button when it was rendered.
   * @return {void}
   * @llmdoc Removes everything after the last message of the user, unless the chat changed in another tab.
   */
  function regenerate(resposta) {
    if (state.generating) {
      return;
    }
    const contextoIgual = sincronizarAntesDeResponder();
    const conversation = getActiveConversation();
    if (!contextoIgual || conversation?.messages.at(-1) !== resposta) {
      showAttachmentError('This chat changed in another tab. Review the current chat before regenerating.');
      return;
    }
    const index = lastUserIndex();
    if (index < 0) {
      return;
    }
    conversation.messages.length = index + 1;
    saveConversations();
    requestAnswer();
  }

  /**
   * Save the edit of the last message of the user and send the chat again.
   *
   * @param {number} index Index of the edited message.
   * @param {string} text New content.
   * @return {void}
   * @llmdoc Cuts the answers that came after the edited message. Does nothing during a generation. An empty text is only
   *         accepted with an attachment that will really be sent.
   */
  function saveEdit(index, text) {
    if (state.generating || state.editingIndex !== index) return;
    sincronizarAntesDeResponder();
    const conversation = getActiveConversation();
    const targetMessage = conversation?.messages[index];
    if (targetMessage?.role !== 'user' || index !== lastUserIndex()) return;
    const attachments = Array.isArray(targetMessage.attachments) ? targetMessage.attachments : [];
    if (!text.trim() && !attachments.some(hasEngineContent)) {
      if (attachments.length) showAttachmentError('Write a message: the media attached to this one can no longer be sent.');
      return;
    }
    targetMessage.content = text;
    conversation.messages.length = index + 1;
    state.editingIndex = -1;
    saveConversations();
    requestAnswer();
  }

  /**
   * Abort the request in progress.
   *
   * @return {void}
   * @llmdoc The `AbortError` is handled in `requestAnswer`, which keeps the partial text.
   */
  function stop() {
    if (state.controller) {
      state.controller.abort();
    }
  }

  /**
   * Schedule the next read of `/api/state`.
   *
   * @param {number} delayMs Delay.
   * @return {void}
   * @llmdoc Cancels the previous schedule; the interval is short during a generation and long at rest.
   */
  function scheduleStatePoll(delayMs) {
    clearTimeout(state.stateTimer);
    state.stateTimer = setTimeout(pollState, delayMs);
  }

  /**
   * Translate the mode of the engine (`active_model.mode`) for the tooltip.
   *
   * @param {string} mode `continuous_session`, `session_per_request`, `open_session` or `batch`.
   * @return {string} Label of `ENGINE_MODE_LABELS`, or a generic one for an unknown mode.
   * @llmdoc An internal identifier never reaches the page.
   */
  function labelEngineMode(mode) {
    return Object.prototype.hasOwnProperty.call(ENGINE_MODE_LABELS, mode) ? ENGINE_MODE_LABELS[mode]
      : UNKNOWN_ENGINE_MODE_LABEL;
  }

  /**
   * Translate the weights mode (`gdn_mxfp4_mode`) for the state indicator and for the tooltip.
   *
   * @param {number|undefined} mode Code from 0 to 6, or missing.
   * @return {{short: string, long: string}} Short label (indicator) and description (tooltip).
   * @llmdoc A code outside the table shows as an unknown mode.
   */
  function labelWeightsMode(mode) {
    const labels = {
      0: { short: 'standard mode', long: 'standard (GDN projections in INT8)' },
      1: { short: 'fast mode', long: 'fast (GDN projections in MXFP4)' },
      2: { short: 'fast mode (sem_ab)', long: 'fast sem_ab (GDN projections in MXFP4, b and a gates in INT8)' },
      3: { short: 'fast mode (out)', long: 'fast out (only the GDN out_proj in MXFP4)' },
      4: { short: 'fast mode (out_miolo)', long: 'fast out_miolo (GDN out_proj in MXFP4 except the edge layers)' },
      5: { short: 'fast mode (qsa_sem_ab)', long: 'fast qsa_sem_ab (GDN sem_ab, QSA and MTP in MXFP4)' },
      6: { short: 'fast mode (qsa_sem_ab_moe_int8)', long: 'fast qsa_sem_ab_moe_int8 (GDN sem_ab, QSA and MTP dense in MXFP4, MTP MoE in INT8)' }
    };
    return labels[mode] || { short: 'unknown weights mode', long: 'unknown (mode ' + mode + ')' };
  }

  /**
   * Update the selection and the lock of the model dropdown.
   *
   * @return {void}
   * @llmdoc Locked during a generation, during a switch (this page's or another one's) and without support in the server. A
   *         server with several models needs no switch support: the choice only changes the `model` of the next messages.
   *         A model that left the memory is shown but not selected, so choosing it again loads it.
   */
  function updateModelSelectorFromState() {
    if (!modelSelectorUI) return;
    const switching = Boolean(state.switchingModel);
    const missing = state.multiEngine && !switching && Boolean(state.modelName) &&
      !((state.ultimoEstadoDosMotores || {}).loaded_models || []).includes(state.modelName);
    modelSelectorUI.setVisualState({ switching: switching });
    modelSelectorUI.setDisabled(
      state.demo || state.generating || switching || state.remoteSwitchActive ||
      (state.multiEngine ? !state.catalogModels.some(function (modelo) {
        return (missing || modelo.id !== state.modelName) && modelo.available !== false;
      }) : !state.switchEnabled || state.catalogModels.length < 2)
    );
    const wantedValue = switching ? state.switchingModel.target : missing ? '' : state.modelName;
    modelSelectorUI.setValue(wantedValue || '', missing ? state.modelName + ' (not loaded)' : state.modelName || 'Model…');
    updateProfileSelector();
  }

  /**
   * Fill and lock the profile dropdown with the profiles of the loaded model, marking the live one.
   *
   * @return {void}
   * @llmdoc The live profile is `active_profile` of `/api/state`, and "(not in catalog)" follows its `cataloged`, not the
   *         catalog of the browser, which may be late right after a switch; that profile gets its own option, so it is never
   *         hidden. A profile that cannot be switched to is disabled ("(in validation)" with `on_trial`). The dropdown only
   *         unlocks with at least one target other than the live profile.
   */
  function updateProfileSelector() {
    if (!profileSelectorUI) return;
    const activeModel = (state.modelName && state.catalogModels.find(function (m) { return m.id === state.modelName; })) ||
      state.catalogModels.find(function (m) { return m.active; }) || null;
    const live = state.activeProfile;
    const switching = Boolean(state.switchingModel);
    const cataloged = !live || !live.id || live.cataloged !== false;
    const liveLabel = (live && (live.label || live.id)) || '';
    const liveValue = activeModel && live && live.id ? activeModel.id + MODEL_PROFILE_SEPARATOR + live.id : '';
    let targets = 0;
    const groups = state.catalogModels.filter(function (model) {
      return activeModel ? model.id === activeModel.id : Boolean(model.active);
    }).map(function (model) {
      const profiles = Array.isArray(model.profiles) ? model.profiles : [];
      const options = profiles.map(function (profile) {
        const value = model.id + MODEL_PROFILE_SEPARATOR + profile.id;
        const off = !profile.switchable && value !== liveValue;
        if (!off && value !== liveValue) targets += 1;
        const tooltipParts = [];
        const slotNumber = Number(profile.slots);
        const ctxNum = Number(profile.context);
        if (profile.slots !== undefined && profile.slots !== null && Number.isFinite(slotNumber) &&
            profile.context !== undefined && profile.context !== null && Number.isFinite(ctxNum)) {
          tooltipParts.push(formatNumber(slotNumber, 0) +
            (slotNumber === 1 ? ' concurrent request, ' : ' concurrent requests, ') +
            formatNumber(ctxNum, 0) + ' tokens each (prompt + output)');
        }
        return {
          value: value,
          text: (profile.label || profile.id) + (profile.switchable ? '' : profile.on_trial ? ' (in validation)' : ' (not switchable)'),
          detail: '',
          tooltip: tooltipParts.join(' · '),
          off: off
        };
      });
      if (liveValue && !options.some(function (o) { return o.value === liveValue; })) {
        options.push({ value: liveValue, text: liveLabel + (cataloged ? '' : ' (not in catalog)'), detail: '', tooltip: '', off: false });
      }
      return { label: '', options: options };
    }).filter(function (group) { return group.options.length; });
    if (!groups.length) {
      groups.push({ label: '', options: [{ value: '', text: liveLabel || 'Profile unknown', detail: '', tooltip: '', off: false }] });
    }
    profileSelectorUI.setOptions(groups);
    const wanted = switching && state.switchingModel.profile
      ? state.switchingModel.target + MODEL_PROFILE_SEPARATOR + state.switchingModel.profile : liveValue;
    profileSelectorUI.setValue(wanted, liveLabel || 'Profile unknown');
    const profileTitle = liveLabel
      ? 'Active profile: ' + liveLabel + ' per slot' + (cataloged ? '' : ' (not declared by any production of this model)') +
        (targets ? '\nSelect another profile of this model to switch; the model selector switches models.'
          : '\nNo other switchable profile is registered.')
      : 'Active profile not reported by the engine';
    profileSelectorUI.setVisualState({
      cataloged: cataloged,
      switching: switching,
      title: profileTitle
    });
    profileSelectorUI.setDisabled(
      state.demo || state.generating || switching || state.remoteSwitchActive || targets < 1 ||
      !(state.multiEngine || state.switchEnabled)
    );
  }

  /**
   * Record the switch in progress and lock dropdowns and composer while its dialog is open.
   *
   * @param {string} target ID of the target model.
   * @param {string|null} profile ID of the target profile, or null for the default one of the model.
   * @param {Promise} promise Promise of the dialog (`ModalApp.switchModel` or `followSwitch`).
   * @param {HTMLElement|null} [focusOrigin=null] Trigger that opened the dialog; gets the focus back when it is enabled.
   * @return {Promise<void>} Resolves after the dialog closes and the catalog and the state are read again.
   * @llmdoc Progress, ending and error stay in the dialog; here there is only `state.switchingModel`, which the dropdowns
   *         show.
   */
  async function trackSwitchInModal(target, profile, promise, focusOrigin) {
    state.switchingModel = { target: target, profile: profile };
    updateModelSelectorFromState();
    updateComposer();
    try {
      await promise;
    } finally {
      state.switchingModel = null;
      updateModelSelectorFromState();
      updateComposer();
      if (focusOrigin && focusOrigin.isConnected && !focusOrigin.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focusOrigin.focus({ preventScroll: true });
      }
      await pollModelCatalog();
      if (focusOrigin && focusOrigin.isConnected && !focusOrigin.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focusOrigin.focus({ preventScroll: true });
      }
      scheduleStatePoll(0);
    }
  }

  /**
   * Open the progress of a switch in progress that this chat did not ask for.
   *
   * @param {Object|undefined} modelSwitch `model_switch` of `/api/state` or `switch` of `/api/models`.
   * @return {void}
   * @llmdoc `ModalApp.followSwitch` opens neither over another dialog nor twice for one switch.
   */
  function followRunningSwitch(modelSwitch) {
    if (state.demo || state.switchingModel || !modelSwitch || !modelSwitch.in_progress) return;
    const promise = window.ModalApp.followSwitch(modelSwitch);
    if (promise) trackSwitchInModal(modelSwitch.model || modelSwitch.production, modelSwitch.profile || null, promise);
  }

  /**
   * Fill the model dropdown from the answer of `GET /api/models`.
   *
   * @param {Object} catalog Body of `/api/models`.
   * @return {void}
   * @llmdoc Also gives the dialog the time limit of a switch, and opens the progress of one that is running.
   */
  function applyModelCatalog(catalog) {
    if (!catalog || !Array.isArray(catalog.models)) return;
    window.ModalApp.setDeadline(catalog.switch_timeout_s);
    const ultimo = state.ultimoEstadoDosMotores;
    const modelos = catalog.models.slice();
    if (state.multiEngine && ultimo) {
      // A switch controller may only list residents. The router also publishes the IDs it can load.
      const conhecidos = new Set(modelos.map(function (modelo) { return modelo.id; }));
      for (const id of ultimo.catalog_models || []) {
        if (!conhecidos.has(id)) modelos.push({ id, name: id, loaded: (ultimo.loaded_models || []).includes(id) });
      }
    }
    state.catalogModels = modelos;
    state.lastCatalogMs = Date.now();
    state.switchEnabled = Boolean(catalog.switch_enabled);
    const chosenModel = state.multiEngine ? state.chosenModel : '';
    if (catalog.active_profile && !chosenModel) state.activeProfile = catalog.active_profile;
    if (modelSelectorUI) {
      modelSelectorUI.setOptions(modelos.map(function (item) {
        return {
          value: item.id,
          text: item.name + (item.available === false ? ' (unavailable)'
            : state.multiEngine && item.loaded === false ? ' (not loaded)' : ''),
          detail: item.precision || '',
          tooltip: item.description || '',
          off: item.available === false && !item.active
        };
      }));
    }
    const currentModel = state.multiEngine ? chosenModel || rotaPrincipal(ultimo) : catalog.active_model;
    if (currentModel) {
      const changed = currentModel !== state.modelName;
      state.model = currentModel;
      state.modelName = currentModel;
      if (changed) atualizarCapacidadesDoHistorico('');
    }
    updateModelSelectorFromState();
    followRunningSwitch(catalog.switch);
  }

  /**
   * Read `GET /api/models` to update the catalog and the state of the switch.
   *
   * @return {Promise<void>} Resolves after the update, or after a transient failure is ignored.
   * @llmdoc In demo mode it uses a local catalog.
   */
  async function pollModelCatalog() {
    if (state.demo) {
      applyModelCatalog({
        active_model: 'sample-model',
        active_profile: { id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'sample-4x64k', cataloged: true },
        switch_enabled: false,
        models: [
          { id: 'sample-model', name: 'Sample model', active: true, available: true,
            profiles: [{ id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'sample-4x64k', switchable: true }] },
          { id: 'sample-model-large', name: 'Sample model large', active: false, available: true }
        ],
        switch: { in_progress: false, phase: 'idle' }
      });
      return;
    }
    try {
      const answer = await window.SessionApp.fetch('/api/models', { cache: 'no-store' });
      if (answer.ok) {
        applyModelCatalog(await answer.json());
      }
    } catch (ignored) {
      /* Network failure while the HTTP server restarts: the periodic read tries again. */
    }
  }

  /**
   * Choose which model of a server with several models answers the next messages of this tab.
   *
   * @param {string} modelId ID of the chosen model.
   * @return {void}
   * @llmdoc Between loaded models nothing changes in the server; one that is not loaded opens the load dialog. The choice
   *         stays when the model is unloaded: the next message gets the refusal of the server, and never goes to another
   *         model.
   */
  function chooseServedModel(modelId) {
    if (!modelId || state.generating) return;
    if (!((state.ultimoEstadoDosMotores || {}).loaded_models || []).includes(modelId)) {
      requestModelLoad(modelId, null);
      return;
    }
    state.chosenModel = modelId;
    applyEngineState(state.ultimoEstadoDosMotores);
    scheduleStatePoll(0);
  }

  /**
   * Open the dialog that loads a model, or changes the profile of a loaded one, in a server with several models.
   *
   * @param {string} modelId ID of the model.
   * @param {string|null} profileId ID of the profile (for example `1x262144`), or null for the choice of the server.
   * @return {Promise<void>} Resolves after the dialog closes. A loaded model answers the next messages of this tab.
   * @llmdoc Shares with the switch the lock of the dropdowns and of the composer (`trackSwitchInModal`).
   */
  async function requestModelLoad(modelId, profileId) {
    if (state.generating || state.switchingModel || state.demo || window.ModalApp.isOpen()) {
      updateModelSelectorFromState();
      return;
    }
    const entry = state.catalogModels.find(function (m) { return m.id === modelId; }) || {};
    const profile = (entry.profiles || []).find(function (p) { return p.id === profileId; }) || {};
    const focusOrigin = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const load = window.ModalApp.loadModel({
      model: modelId, loaded: (state.ultimoEstadoDosMotores || {}).loaded_models || [], models: state.catalogModels,
      profile: profileId || undefined, profileLabel: profile.label
    }).then(function (change) { if (change.model) state.chosenModel = change.model; });
    await trackSwitchInModal(modelId, profileId, load, focusOrigin);
  }

  /**
   * Resolve the primary route without using engine metadata as a request destination.
   * @param {Object|null} dados Router snapshot.
   * @return {string} Loaded primary route, configured cold-start route, or no route.
   * @llmdoc Matches the router: prefer the configured route among the loaded models, then the first loaded route.
   */
  function rotaPrincipal(dados) {
    const filas = dados?.loaded_models || [];
    const padrao = dados?.configured_default_model || '';
    return filas.find(function (id) { return id.toLowerCase() === padrao.toLowerCase(); }) || filas[0] || padrao;
  }

  /**
   * Show the state of the chosen model in place of the primary one, in a server with several models.
   *
   * @param {Object} data Body of `/api/state`.
   * @return {Object} The same body, with the model fields, the capabilities and the profile of the chosen model.
   * @llmdoc The capabilities of a model that is not loaded are unknown, so they come out empty (`forgetCapabilities`).
   */
  function viewChosenModel(data) {
    const chosen = state.chosenModel;
    if (!state.multiEngine || !chosen) return data;
    const own = (data.models_state || {})[chosen];
    if (!own) {
      const entry = state.catalogModels.find(function (m) { return m.id === chosen; });
      return Object.assign({}, data, {
        model: chosen, model_name: (entry && entry.name) || chosen, active_model: { id: chosen }, chosen_not_loaded: true,
        active_profile: { id: null, label: '' }, capabilities: {},
        gdn_mxfp4: false, gdn_mxfp4_mode: null, context_used: 0, primary_max_context: null, prefix_cache: null
      });
    }
    const primary = rotaPrincipal(data) === chosen;
    return Object.assign({}, data, own, {
      capabilities: (data.capabilities_by_model || {})[chosen],
      primary_max_context: own.max_context,
      active_profile: primary ? data.active_profile : {
        id: own.slots + 'x' + own.max_context,
        label: own.slots + (own.slots === 1 ? ' slot × ' : ' slots × ') + formatNumber(own.max_context, 0) + ' tokens'
      }
    });
  }

  /**
   * Open the switch dialog for another model or another profile.
   *
   * @param {string} targetModel ID of the chosen model; in a profile switch, the active one.
   * @param {string|null} [targetProfile=null] ID of the chosen profile (for example `1x262144`), or null for the default one
   *        of the other model.
   * @return {Promise<void>} Resolves after the dialog closes (canceled, refused, done or with an error).
   * @llmdoc The dialog shows origin, target and the production that will load, and warns that the engine drops the context it
   *         keeps for this chat.
   */
  async function requestModelSwitch(targetModel, targetProfile) {
    const profile = targetProfile || null;
    const sameModel = targetModel === state.modelName;
    const sameProfile = !profile || (state.activeProfile && state.activeProfile.id === profile);
    if (!targetModel || (sameModel && sameProfile) || state.generating || state.switchingModel ||
        state.remoteSwitchActive || state.demo || window.ModalApp.isOpen()) {
      updateModelSelectorFromState();
      return;
    }
    const catalogModel = state.catalogModels.find(function (m) { return m.id === targetModel; }) || null;
    const targetProfiles = (catalogModel && Array.isArray(catalogModel.profiles)) ? catalogModel.profiles : [];
    const chosenProfile = profile ? targetProfiles.find(function (p) { return p.id === profile; }) || null
      : targetProfiles.find(function (p) { return p.default; }) || null;
    const live = state.activeProfile || {};
    const focusOrigin = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    await trackSwitchInModal(targetModel, profile, window.ModalApp.switchModel({
      title: sameModel ? 'Switch profile' : 'Switch model',
      origin: { model: state.modelName, profileLabel: live.label || live.id || null, production: live.production || null },
      target: { model: targetModel, profile: profile,
        profileLabel: !profile && catalogModel && catalogModel.largest_context_on_switch
          ? 'largest context that fits in memory' : chosenProfile ? chosenProfile.label : null,
        production: chosenProfile ? chosenProfile.production : null },
      observation: 'The context kept in the engine for this chat is dropped; the chat history in this browser stays.'
    }), focusOrigin);
  }

  /**
   * Read `/api/state` and update the indicator of the header and the prefill progress.
   *
   * @return {Promise<void>} Resolves after the update and the next schedule.
   * @llmdoc Also decides when to read the catalog again: first load, end of a switch, another live model or 15 s since the
   *         last read. A route that does not answer shows "Engine unavailable" without interrupting the chat, or "Restarting
   *         HTTP" while a switch is in progress. In demo mode it applies a fixed state and does not repeat.
   */
  async function pollState() {
    if (state.demo) {
      applyEngineState({
        state: 'idle', max_context: 65536, model: 'sample-model', model_name: 'Sample model',
        active_model: { id: 'sample-model', name: 'Sample model' },
        capabilities: {
          media: ['images', 'video', 'pdf'], default_thinking: false, thinking_efforts: ['xhigh', 'medium', 'low'],
          default_max_tokens: 16384, max_output_tokens: 32000, thinking_history: true, preserve_thinking: true,
          default_sampling: { thinking: { temperature: 1.0 }, non_thinking: { temperature: 0.7 } }
        }
      });
      return;
    }
    try {
      const answer = await window.SessionApp.fetch('/api/state', { cache: 'no-store' });
      if (!answer.ok) {
        throw new Error('HTTP ' + answer.status);
      }
      const stateData = await answer.json();
      const switchActiveNow = Boolean(stateData && stateData.model_switch && stateData.model_switch.in_progress);
      const switchFinished = state.remoteSwitchActive && !switchActiveNow;
      state.remoteSwitchActive = switchActiveNow;
      const knewMultiEngine = state.multiEngine;
      applyEngineState(stateData);
      const activeEntry = state.catalogModels.find(function (m) { return m.active; }) || null;
      const modelChanged = state.multiEngine
        ? !knewMultiEngine || state.catalogModels.some(function (m) { return Boolean(m.loaded) !== (stateData.loaded_models || []).includes(m.id); })
        : Boolean(activeEntry && state.realStateModelId && activeEntry.id !== state.realStateModelId);
      const catalogExpired = !state.generating && (Date.now() - state.lastCatalogMs >= 15000);
      if (!state.catalogModels.length || switchFinished || (!state.generating && modelChanged) || catalogExpired) {
        await pollModelCatalog();
      }
    } catch (error) {
      atualizarCapacidadesDoHistorico('');
      const switchSince = window.ModalApp.switchInProgressSince();
      if (switchSince !== null) {
        const seconds = Math.max(1, Math.round((Date.now() - switchSince) / 1000));
        elements.engineState.dataset.state = 'queued';
        elements.stateText.textContent = 'Restarting HTTP (' + seconds + ' s)…';
      } else {
        elements.engineState.dataset.state = 'unavailable';
        elements.stateText.textContent = 'Engine unavailable';
        elements.engineState.title = 'Engine unavailable';
        updateProgress('No engine update; waiting for the stream…');
      }
    }
    const nextMs = state.generating ? ACTIVE_STATE_INTERVAL_MS
      : (state.switchingModel ? 1500 : IDLE_STATE_INTERVAL_MS);
    scheduleStatePoll(nextMs);
  }

  /**
   * Apply the engine state to the page.
   *
   * @param {Object} data Body of `/api/state`.
   * @return {void}
   * @llmdoc Updates capabilities, live profile, model names, indicator, tooltip and tab title, and opens the progress of a
   *         switch in progress. The phase of the request only changes during a generation of this tab, and until the server
   *         accepts the message (first event with its `id`) it stays at "Sending", whatever the engine is doing for others.
   *         In a server with several models, everything shown is of the model chosen in this tab (`viewChosenModel`).
   */
  function applyEngineState(data) {
    state.multiEngine = data.multi_engine === true;
    state.ultimoEstadoDosMotores = state.multiEngine ? data : null;
    data = viewChosenModel(data);
    const stateName = data.state || 'unknown';
    const engineStart = (data.engine_start && typeof data.engine_start === 'object') ? data.engine_start : null;
    const starting = Boolean(engineStart && engineStart.phase === 'starting');
    elements.engineState.dataset.state = starting ? 'queued' : stateName;
    // Label of each public `state` of the engine.
    const labels = { idle: 'Engine ready', queued: 'Engine busy', reading: 'Reading prompt', generating: 'Generating', error: 'Engine error' };
    let text = starting ? 'Engine starting' : (labels[stateName] || 'State not reported');
    if (data.active_profile && typeof data.active_profile === 'object') {
      state.activeProfile = data.active_profile;
    }
    if (state.multiEngine && !Object.keys(data.capabilities || {}).length) forgetCapabilities();
    else applyCapabilities(data.capabilities);
    if (data.chosen_not_loaded) {
      text += ' · model not loaded';
    }
    const weightsMode = labelWeightsMode(data.gdn_mxfp4_mode);
    if (data.gdn_mxfp4 === true) {
      text += ' · ' + weightsMode.short;
    }
    if (data.queue) {
      text += ' · queue ' + data.queue;
    }
    if (Number.isFinite(data.context_used) && data.context_used > 0 && Number.isFinite(data.max_context)) {
      text += ' · context ' + formatNumber(data.context_used, 0) + '/' + formatNumber(data.max_context, 0);
    }
    const active = (data.active_model && typeof data.active_model === 'object') ? data.active_model : null;
    const realStateId = String((active && active.id) || data.model || data.model_name || (active && active.name) || '');
    state.realStateModelId = realStateId;
    const stateActiveEntry = state.catalogModels.find(function (m) { return m.active; }) || null;
    const modelId = state.multiEngine ? state.chosenModel || rotaPrincipal(data)
      : realStateId || (stateActiveEntry && stateActiveEntry.id) || state.modelName;
    const modelName = data.model_name || (active && active.name) || (stateActiveEntry && stateActiveEntry.name) || modelId ||
      'the model';
    state.modelName = modelId;
    state.model = modelId;
    state.activeModel = active;
    if (state.multiEngine) {
      const roteador = state.ultimoEstadoDosMotores;
      atualizarCapacidadesDoHistorico(modelId, (roteador.loaded_models || []).includes(modelId)
        ? roteador.capabilities_by_model?.[modelId] : undefined);
    } else {
      atualizarCapacidadesDoHistorico(realStateId, data.capabilities);
    }
    if (modelSelectorUI && !state.catalogModels.length) {
      modelSelectorUI.setOptions([{ value: modelId, text: modelName, off: false }]);
    }
    const cssFamily = (active && (active.ui_family || active.id)) || String(modelId).toLowerCase();
    elements.modelBadge.dataset.family = String(cssFamily).toLowerCase();
    const tooltipLines = [!modelId ? 'Active model not reported by the engine'
      : 'Active model: ' + (modelName !== modelId ? modelName + ' (' + modelId + ')' : modelId)];
    if (active) {
      const dims = [];
      if (active.layers) dims.push(active.layers + ' layers');
      if (active.hidden) dims.push('hidden=' + active.hidden);
      if (active.experts) dims.push(active.experts + ' experts' + (active.top_k ? ' top-' + active.top_k : ''));
      if (dims.length) tooltipLines.push('Architecture: ' + dims.join(' · '));
      if (active.weights_dir) tooltipLines.push('Weights: ' + active.weights_dir);
      if (active.dll_dir || active.dll) tooltipLines.push('Build: ' + [active.dll_dir, active.dll].filter(Boolean).join('\\'));
      if (active.mode) tooltipLines.push('Mode: ' + labelEngineMode(active.mode) + (active.slots ? ' (' + active.slots + ' slots)' : '') + (active.batch_route ? ' · ' + active.batch_route : ''));
    }
    if (state.media && state.media.size) {
      tooltipLines.push('Reads: ' + Array.from(state.media, function (media) { return MEDIA_NAMES[media] || media; }).join(', '));
    }
    if (Number.isInteger(data.gdn_mxfp4_mode)) {
      tooltipLines.push('Weights mode: ' + weightsMode.long);
    }
    const perSlotMaxContext = (data.multi_engine === true)
      ? (Number.isFinite(data.primary_max_context) && data.primary_max_context > 0 ? data.primary_max_context : null)
      : data.max_context;
    if (Number.isFinite(perSlotMaxContext)) {
      tooltipLines.push('Max context: ' + formatNumber(perSlotMaxContext, 0) + ' tokens per slot');
    }
    if (state.activeProfile && state.activeProfile.label) {
      tooltipLines.push('Profile: ' + state.activeProfile.label + (state.activeProfile.cataloged !== false ? '' : ' (not in catalog)'));
    }
    if (engineStart && engineStart.phase === 'failed') {
      tooltipLines.push('Engine start failed: ' + (engineStart.error || 'no message'));
    } else if (engineStart && engineStart.phase === 'deferred') {
      tooltipLines.push('Engine start deferred' + (engineStart.reason ? ': ' + engineStart.reason : ''));
    }
    if (modelSelectorUI) {
      modelSelectorUI.setVisualState({ title: tooltipLines.join('\n') });
    }
    updateModelSelectorFromState();
    followRunningSwitch(data.model_switch);
    elements.input.placeholder = 'Message ' + modelName + '…';
    const currentConversation = getActiveConversation();
    const baseTitle = (currentConversation && currentConversation.title) ? currentConversation.title : 'Chat';
    const tabTitle = baseTitle + ' · ' + modelName;
    if (document.title !== tabTitle) {
      document.title = tabTitle;
    }
    elements.stateText.textContent = text;
    elements.engineState.title = text + ' · model ' + modelName;
    if (data.prefix_cache?.available === true) {
      state.prefixCache = true;
      elements.cacheSummary.textContent = 'History saved in this browser. Prefix cache active in the engine.';
    } else if (data.prefix_cache?.available === false) {
      state.prefixCache = false;
      elements.cacheSummary.textContent = 'History saved only in this browser. No prefix cache between messages.';
    }
    const sending = state.sending;
    if (!sending || state.demo) return;
    const current = data.current_request;
    if (sending.firstAnswer !== null) {
      updateProgress('Receiving the response…');
    } else if (sending.firstChunk !== null) {
      updateProgress('Generating · waiting for the final answer…');
    } else if (!sending.id) {
      updateProgress('Sending to the server…');
    } else if (starting) {
      updateProgress('Starting the engine with ' + modelId +
        (state.activeProfile && state.activeProfile.label ? ' · ' + state.activeProfile.label : '') +
        ' after the server restart (weights already loaded)…');
    } else if (data.real_engine?.session === 'preparing') {
      updateProgress('Opening the engine session for ' + modelId +
        (state.activeProfile && state.activeProfile.label ? ' · ' + state.activeProfile.label : '') +
        '… (weights already loaded)');
    } else if (current?.id !== sending.id) {
      updateProgress(data.queue > 0 ? 'In the engine queue…' : 'Waiting for inference to start…');
    } else if (stateName === 'queued' && data.real_engine) {
      updateProgress('Opening the engine session for ' + modelId +
        (state.activeProfile && state.activeProfile.label ? ' · ' + state.activeProfile.label : '') +
        '… (weights already loaded)');
    } else if (stateName === 'reading') {
      const fraction = Number.isFinite(current.progress) ? current.progress : null;
      updateProgress(fraction === null ? 'Reading the prompt…' : `Reading the prompt · ${formatNumber(fraction * 100, 0)}%`, fraction);
    } else if (stateName === 'generating') {
      updateProgress('Generating · waiting for the first chunk…');
    } else {
      updateProgress('Waiting for the request stream…');
    }
  }

  /**
   * Apply the saved theme (dark by default) and prepare the toggle.
   *
   * @return {void}
   * @llmdoc The dashboard and the login page use the same key.
   */
  function startTheme() {
    const stored = readStored(THEME_KEY);
    document.documentElement.dataset.theme = stored === 'light' ? 'light' : 'dark';
    elements.theme.addEventListener('click', function () {
      const nextTheme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
      document.documentElement.dataset.theme = nextTheme;
      try {
        localStorage.setItem(THEME_KEY, nextTheme);
      } catch (_blocked) { /* The browser does not store: valid only in this tab. */ }
    });
  }

  /**
   * Open the chat drawer (narrow screen) or the settings dialog, or close both.
   * @param {string} panel `conversations`, `parameters` or empty to close.
   * @return {void}
   * @llmdoc On a wide screen the list is always visible (see `toggleSidebar`). The native dialog keeps the focus inside and
   *         closes with Escape.
   */
  function showPanel(panel) {
    const drawerOpen = panel === 'conversations' && DRAWER_WIDTH.matches;
    document.body.classList.toggle('sidebar-open', drawerOpen);
    if (DRAWER_WIDTH.matches) elements.openConversations.setAttribute('aria-expanded', String(drawerOpen));
    const dialog = elements.parametersPanel;
    if (panel === 'parameters' && !dialog.open) dialog.showModal();
    if (panel !== 'parameters' && dialog.open) dialog.close();
    elements.openParameters.setAttribute('aria-expanded', String(dialog.open));
  }

  /**
   * Show or hide the chat list: a drawer on a narrow screen, a collapsible column on a wide one.
   *
   * @return {void}
   * @llmdoc The `aria-expanded` of the button follows the real visibility.
   */
  function toggleSidebar() {
    if (DRAWER_WIDTH.matches) {
      const open = !document.body.classList.contains('sidebar-open');
      if (open) renderList();
      showPanel(open ? 'conversations' : '');
      return;
    }
    const collapsed = document.body.classList.toggle('sidebar-collapsed');
    elements.openConversations.setAttribute('aria-expanded', String(!collapsed));
  }

  /**
   * Tell whether an element accepts typed text by itself.
   *
   * @param {EventTarget|null} target Target of the event, or `document.activeElement`.
   * @return {boolean} `true` for `input`, `textarea` and `contenteditable`.
   * @llmdoc Leaves `<select>` out on purpose: typing right after choosing a model or a thinking mode goes to the composer
   *         instead of being swallowed by the dropdown.
   */
  function isEditableField(target) {
    if (!target || target.nodeType !== 1) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA';
  }

  /**
   * Move the focus to the composer when the user starts typing outside an editable field.
   *
   * @param {KeyboardEvent} event `keydown` of the document.
   * @return {void}
   * @llmdoc Acts during the `keydown`, so the pressed key itself already enters the composer, including dead keys, IME,
   *         `AltGr` on Windows, `Backspace` with a draft and `Ctrl/Cmd+V`. Leaves alone editable fields, open dialogs and
   *         dropdowns, the space bar, navigation keys and system shortcuts.
   */
  function redirectTypingToInput(event) {
    if (event.defaultPrevented) return;
    if (!elements.input || elements.input.disabled || elements.input.readOnly) return;
    if (elements.parametersPanel && elements.parametersPanel.open) return;
    if (window.ModalApp && window.ModalApp.isOpen()) return;
    if (window.SelectorApp && window.SelectorApp.anyOpen()) return;
    if (document.querySelector('dialog[open]')) return;
    if (isEditableField(event.target) || isEditableField(document.activeElement)) return;

    const key = event.key;
    if (!key) return;

    const isPaste = (event.ctrlKey || event.metaKey) && !event.altKey && key.toLowerCase() === 'v';
    const withoutShortcut = !event.metaKey && ((!event.ctrlKey && !event.altKey) || (event.ctrlKey && event.altKey));
    const isCharacter = withoutShortcut && (
      (key.length === 1 && key !== ' ') ||
      key === 'Dead' ||
      key === 'Process'
    );
    const isEraseDraft = !event.ctrlKey && !event.metaKey && !event.altKey &&
      key === 'Backspace' && elements.input.value.length > 0;

    if (!isCharacter && !isEraseDraft && !isPaste) return;

    if (document.body.classList.contains('sidebar-open')) {
      showPanel('');
    }
    elements.input.focus();
  }

  /**
   * Bind every event of the page.
   *
   * @return {void}
   * @llmdoc Enter sends and Shift+Enter breaks the line (an IME composition does not send). Esc stops the generation or closes
   *         the drawer, except with the shared dialog open, which owns the key. A pasted image is attached when the engine
   *         reads images; otherwise the text of the clipboard, if any, is pasted as usual.
   */
  function bindEvents() {
    window.addEventListener('beforeunload', function (event) {
      if (!state.gravacaoAgendada) return;
      event.preventDefault();
      event.returnValue = true;
    });
    window.addEventListener('storage', function (event) {
      if (event.key !== CONVERSATIONS_KEY || state.demo) return;
      const antes = fingerprint(getActiveConversation());
      if (absorbStored()) redesenharAposSincronizacao(antes);
    });
    elements.composer.addEventListener('submit', function (event) {
      event.preventDefault();
      send();
    });
    elements.input.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        send();
      }
    });
    elements.input.addEventListener('input', updateComposer);
    elements.attachButton.addEventListener('click', function () {
      if (!state.generating) elements.fileInput.click();
    });
    elements.fileInput.addEventListener('change', function () {
      const files = elements.fileInput.files;
      if (files && files.length) {
        attachFiles(files);
      }
      elements.fileInput.value = '';
    });
    elements.input.addEventListener('paste', function (event) {
      const dt = event.clipboardData;
      if (!dt) return;
      const pastedImages = [];
      if (dt.items && dt.items.length) {
        Array.from(dt.items).forEach(function (item) {
          if (item.kind === 'file' && item.type && item.type.startsWith('image/')) {
            const file = item.getAsFile();
            if (file) pastedImages.push(file);
          }
        });
      }
      if (pastedImages.length && supportsMedia('image')) {
        event.preventDefault();
        attachFiles(pastedImages);
        return;
      }
      const items = dt.files;
      const plainText = dt.getData('text/plain');
      if (items && items.length && !plainText) {
        event.preventDefault();
        attachFiles(items);
      }
    });
    const hasFiles = function (event) {
      const types = event.dataTransfer && event.dataTransfer.types;
      return Boolean(types && Array.from(types).includes('Files'));
    };
    document.addEventListener('dragover', function (event) {
      if (hasFiles(event)) {
        event.preventDefault();
        event.dataTransfer.dropEffect = (state.generating || state.switchingModel) ? 'none' : 'copy';
      }
    });
    document.addEventListener('drop', function (event) {
      if (hasFiles(event)) {
        event.preventDefault();
      }
    });
    elements.main.addEventListener('dragenter', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      if (state.generating || state.switchingModel) return;
      state.dragDepth += 1;
      elements.dropZone.hidden = false;
    });
    elements.main.addEventListener('dragover', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = (state.generating || state.switchingModel) ? 'none' : 'copy';
    });
    elements.main.addEventListener('dragleave', function (event) {
      if (!hasFiles(event)) return;
      state.dragDepth = Math.max(0, state.dragDepth - 1);
      if (state.dragDepth === 0) {
        elements.dropZone.hidden = true;
      }
    });
    elements.main.addEventListener('drop', function (event) {
      if (!hasFiles(event)) return;
      event.preventDefault();
      state.dragDepth = 0;
      elements.dropZone.hidden = true;
      if (!state.generating && !state.switchingModel && event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length) {
        attachFiles(event.dataTransfer.files);
      }
    });
    elements.stop.addEventListener('click', stop);
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') {
        if (event.defaultPrevented || elements.parametersPanel.open ||
            window.ModalApp.isOpen()) return;
        if (document.body.classList.contains('sidebar-open')) {
          showPanel('');
        } else if (state.generating) {
          event.preventDefault();
          stop();
        }
        return;
      }
      redirectTypingToInput(event);
    });
    elements.openConversations.addEventListener('click', toggleSidebar);
    elements.sidebarVeil.addEventListener('click', function () { showPanel(''); });
    DRAWER_WIDTH.addEventListener('change', function () {
      document.body.classList.remove('sidebar-open');
      elements.openConversations.setAttribute('aria-expanded',
        String(!DRAWER_WIDTH.matches && !document.body.classList.contains('sidebar-collapsed')));
    });
    elements.openParameters.addEventListener('click', function () { showPanel('parameters'); });
    elements.parametersSummary.addEventListener('click', function () { showPanel('parameters'); });
    elements.quickThinking.addEventListener('change', function () {
      elements.thinking.value = elements.quickThinking.value;
      readParameters();
    });
    elements.quickMaxTokens.addEventListener('change', function () {
      elements.maxTokens.value = elements.quickMaxTokens.value;
      readParameters();
    });
    elements.parametersPanel.addEventListener('close', function () { elements.openParameters.setAttribute('aria-expanded', 'false'); });
    elements.parametersPanel.addEventListener('click', function (event) {
      if (event.target === elements.parametersPanel) showPanel('');
    });
    elements.new.addEventListener('click', function () {
      if (state.generating) {
        return;
      }
      createConversation();
      showPanel('');
      renderAll();
      elements.input.focus();
    });
    elements.thinkingHistory.addEventListener('change', salvarHistoricoRaciocinio);
    [elements.system, elements.maxTokens, elements.temperature, elements.stopField, elements.thinking].forEach(function (field) {
      field.addEventListener('input', readParameters);
    });
    elements.messages.addEventListener('click', function (event) {
      const button = event.target.closest('.copy-code');
      if (button) {
        const code = button.closest('.code-block').querySelector('code');
        copyText(code.textContent, button);
        return;
      }
      const suggestion = event.target.closest('[data-suggestion]');
      if (suggestion) {
        elements.input.value = suggestion.dataset.suggestion;
        updateComposer();
        elements.input.focus();
        elements.input.setSelectionRange(elements.input.value.length, elements.input.value.length);
      }
    });
    elements.scroll.addEventListener('scroll', function () {
      const scroll = elements.scroll;
      state.pasted = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < END_DISTANCE_PX;
      elements.goToEnd.hidden = state.pasted;
    }, { passive: true });
    elements.goToEnd.addEventListener('click', scrollToEnd);
    new ResizeObserver(function () {
      if (state.pasted) scrollToEnd();
    }).observe(elements.scroll);
  }

  /**
   * Build the sample chats of the demo mode.
   *
   * @return {Array<Object>} Chats in the saved format, the first one with thinking, code, a table and metrics.
   * @llmdoc Only to check the interface; nothing here is saved.
   */
  function buildDemoConversations() {
    const now = Date.now();
    const day = 86400000;
    const base = {
      system: '',
      max_tokens: DEFAULT_PARAMETERS.max_tokens,
      temperature: DEFAULT_PARAMETERS.temperature,
      custom_temperature: false,
      stop: []
    };
    const thinking = 'The user wants to understand prefix caching. I should explain the idea, show a short ' +
      'Python example and compare the costs in a table.';
    const answer = 'The **prefix cache** keeps the attention state (the *K* and *V* matrices) of tokens that were already read. ' +
      'When a new message starts with the same text, the engine skips reading that part and only processes what is new.\n\n' +
      '### How it works\n\n' +
      '1. The prompt is split into fixed-size blocks.\n' +
      '2. Each block gets a key from the content of the previous tokens.\n' +
      '3. On the next request, blocks with a known key are reused.\n\n' +
      '```python\ndef reuse(prefix, cache):\n    """Return how many prefix tokens are already cached."""\n' +
      '    read = 0\n    for block in split(prefix, size=256):\n        if hash(block) not in cache:\n            break\n' +
      '        read += len(block)\n    return read\n```\n\n' +
      '| Scenario | Tokens read | Time to 1st token |\n|:--|--:|--:|\n' +
      '| No cache | 4,096 | 2.10 s |\n| Partial cache | 1,024 | 0.58 s |\n| Full cache | 12 | 0.04 s |\n\n' +
      '> The gain depends on the start of the prompt being **identical**: changing one comma at the beginning invalidates everything after it.\n\n' +
      'In long chats, this avoids rereading the history on every message; `cached_tokens` in `usage` measures the reuse.';
    const metrics = {
      prompt_tokens: 412, output_tokens: 286, separate_measurement: true, prefix_cache_available: false,
      prefill_tok_s: 1873.4, decode_tok_s: 31.6, setup_ms: 42, ttft_ms: 231, ttft_with_setup_ms: 273,
      first_chunk_ms: 301, first_answer_ms: 2150, duration_ms: 9310, reason: 'stop', mtp_acceptance: 0.71
    };
    return [
      Object.assign({ id: 'demo-1', title: 'How prefix caching works', created: now, messages: [
        { role: 'user', content: 'Explain, with a simple example, how prefix caching works in language models.' },
        { role: 'assistant', content: answer, thinking: thinking, metrics: metrics },
        { role: 'user', content: 'And what is the most common block size?' },
        { role: 'assistant', thinking: 'Short answer.', content: 'It is usually between **16 and 256 tokens**. Smaller blocks reuse more, but cost more metadata.',
          metrics: Object.assign({}, metrics, { prompt_tokens: 734, output_tokens: 41, prefill_tok_s: 1921.0, decode_tok_s: 33.2, duration_ms: 1840, mtp_acceptance: 0.74 }) }
      ] }, base),
      Object.assign({ id: 'demo-2', title: 'Table comparing databases', created: now - day, messages: [] }, base),
      Object.assign({ id: 'demo-3', title: 'Proposal text review', created: now - 3 * day, messages: [] }, base),
      Object.assign({ id: 'demo-4', title: 'PowerShell backup script', created: now - 40 * day, messages: [] }, base)
    ];
  }

  /**
   * Wait, rejecting with `AbortError` if the generation is stopped before the end.
   *
   * @param {number} ms Interval in milliseconds.
   * @param {AbortSignal} signal Signal of the generation.
   * @return {Promise<void>} Resolves at the end of the interval.
   * @throws {DOMException} `AbortError` when the signal is aborted.
   * @llmdoc Used only by the simulated reader.
   */
  function waitFor(ms, signal) {
    return new Promise(function (resolve, reject) {
      let timer = null;
      const abort = function () {
        clearTimeout(timer);
        reject(new DOMException('Generation stopped', 'AbortError'));
      };
      if (signal.aborted) {
        abort();
        return;
      }
      timer = setTimeout(function () {
        signal.removeEventListener('abort', abort);
        resolve();
      }, ms);
      signal.addEventListener('abort', abort, { once: true });
    });
  }

  /**
   * Create a reader that simulates the stream of the server in demo mode.
   *
   * @param {AbortSignal} signal Signal of the generation (stopping interrupts the simulation).
   * @param {Object} requestBody Body built by `buildApiRequest`; the last question is quoted in the answer.
   * @return {{read: Function}} Reader with the contract of `ReadableStreamDefaultReader`.
   * @llmdoc Simulates the reading of the prompt with a progress bar, thinking, an answer in Markdown, `usage` and the metrics
   *         extension. The numbers are made up and nothing leaves the browser.
   */
  function createDemoReader(signal, requestBody) {
    const encoder = new TextEncoder();
    const id = 'demo-' + generateId();
    const last = requestBody.messages.filter(function (m) { return m.role === 'user'; }).pop() || { content: '' };
    const parts = Array.isArray(last.content) ? last.content : [{ type: 'text', text: last.content }];
    const question = parts.map(function (part) { return part.type === 'text' ? part.text : '[attachment]'; })
      .join(' ').replace(/\s+/g, ' ').trim().slice(0, 90);
    const thinking = 'This is a simulated answer. I will organize the main points, give an example and close with a short table.';
    const answer = '**Demo** answer for: _' + question + '_\n\n' +
      'Nothing was sent to the engine. This text shows how the interface behaves during the stream:\n\n' +
      '- the text arrives in chunks and scrolling follows while you are at the bottom;\n' +
      '- if you scroll up, scrolling stops and the **Latest** button appears;\n' +
      '- the stop button (or `Esc`) stops and keeps the partial text.\n\n' +
      '```js\nconst rate = tokens / seconds;\nconsole.log(`${rate.toFixed(1)} tok/s`);\n```\n\n' +
      '| Phase | Simulated |\n|:--|:-:|\n| Prompt reading | yes |\n| Generation | yes |\n';
    const sse = function (object) { return 'data: ' + JSON.stringify(object) + '\n\n'; };
    const delta = function (field, text) {
      return sse({ id: id, choices: [{ index: 0, delta: { [field]: text }, finish_reason: null }] });
    };
    const chunks = function (text) { return text.match(/\S+\s*|\s+/g) || []; };
    const queue = [{ delay: 0, text: sse({ id: id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] }) }];
    chunks(thinking).forEach(function (p, i) { queue.push({ delay: i ? 45 : 120, text: delta('reasoning_content', p) }); });
    chunks(answer).forEach(function (p, i) { queue.push({ delay: i ? 35 : 200, text: delta('content', p) }); });
    const output = queue.length;
    queue.push({ delay: 60, text: sse({ id: id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }) });
    queue.push({ delay: 10, text: sse({ id: id, choices: [], usage: { prompt_tokens: 128, completion_tokens: output, prompt_tokens_details: { cached_tokens: 0 } },
      [BRAND.extensionKey]: { metrics: { prefill_tok_s: 1650.0, decode_tok_s: 28.4, setup_ms: 40, ttft_ms: 210, ttft_with_setup_ms: 250, mtp_acceptance: 0.68 } } }) });
    queue.push({ delay: 0, text: 'data: [DONE]\n\n' });
    let index = 0;
    let promptRead = false;
    return {
      read: async function () {
        if (!promptRead) {
          promptRead = true;
          for (let step = 0; step <= 10; step++) {
            updateProgress('Reading the prompt · ' + step * 10 + '% (demo)', step / 10);
            await waitFor(110, signal);
          }
        }
        if (index >= queue.length) return { done: true, value: undefined };
        const item = queue[index++];
        await waitFor(item.delay, signal);
        return { done: false, value: encoder.encode(item.text) };
      }
    };
  }

  startTheme();
  loadConversations();
  elements.demoBadge.hidden = !state.demo;
  elements.openConversations.setAttribute('aria-expanded', String(!DRAWER_WIDTH.matches));
  bindEvents();
  renderAll();
  updateComposer();
  pollModelCatalog();
  scheduleStatePoll(0);
})();
