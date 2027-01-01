/**
 * @file Logic of the engine dashboard: event stream, data normalization and drawing of every block.
 *
 * Responsibilities:
 * - Subscribe to `GET /api/metrics` (one event per second with `snapshot`, `state` and `live_throughput`), reconnect with
 *   a growing delay and keep the "Live" indicator.
 * - Read `GET /api/history?window=`, `GET /api/requests` and `GET /api/models` periodically.
 * - Fill the top bar, state strip, live chart of prefill and decode per second (per request and, in a batch, per slot and
 *   in total), last request, resident weights, prefix cache, hardware cards (hidden without data), advanced groups,
 *   history chart, context arc, request table, token mix, storage and alerts.
 * - Show a missing metric as "—" with its source in the tooltip, never as zero. In the live chart the curves draw idle
 *   slots, and slots in the other phase, continuously at `0 tok/s`, while the `now` numbers and the top bar only read
 *   measured samples of active requests.
 * - Show the active model and profile (slots × context) and let the user load, unload or switch them in the dropdowns
 *   (`SelectorApp`), with confirmation and progress in the shared dialog (`ModalApp`); a switch or an engine start in
 *   progress takes the place of the state.
 *
 * @package llm_http_server.ui.dashboard
 * @llmdoc Depends on `Charts` (charts.js), `SessionApp` (../common/session.js), `ModalApp` (../common/modal.js) and
 *         `SelectorApp` (../common/selector.js). Numbers use the `en-US` format. With `?example=1` in a local file,
 *         `sample_data.js` replaces `EventSource` and `fetch` with a simulator before this file runs; the code here does
 *         not know whether the data is real.
 */
'use strict';

(() => {
  const LANGUAGE = 'en-US';
  const MODEL_PROFILE_SEPARATOR = '|';
  const SPARK_WINDOW_S = 120;
  const LIVE_WINDOW_MAX_S = 180;
  const LIVE_WINDOW_MIN_S = 30;
  const HISTORY_BUCKET_S = { '15m': 5, '1h': 15, '6h': 60, '24h': 300, '7d': 1800, '30d': 7200 };
  const RANGE_DURATION_S = { '15m': 900, '1h': 3600, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000 };

  const SOURCES = {
    decode_tok_s: 'engine: decode rate of the finished request',
    prefill_tok_s: 'engine: prefill_tok_s of the last request',
    request_prefill_tok_s: 'engine: prefill_tok_s at the end of the request (computed prompt tokens per second of prefill, reused ones excluded)',
    ttft_ms: 'engine: ttft_ms at the end of the request',
    time_per_token_ms: 'engine: time_per_token_ms at the end of the request',
    mtp_acceptance: 'engine: mtp_acceptance at the end of the request',
    gpu_usage_pct: 'system collector: GPU load',
    gpu_mem_dedicated_gb: 'system collector: dedicated GPU memory in use',
    gpu_mem_shared_gb: 'system collector: shared GPU memory in use',
    gpu_mem_total_gb: 'system collector: total dedicated GPU memory',
    gpu_temp_c: 'system collector: GPU temperature',
    power_w: 'system collector: GPU power',
    cpu_pct: 'system collector: total processor time',
    ram_used_gb: 'system collector: physical memory in use',
    ram_total_gb: 'system collector: total physical memory',
    disk_read_mb_s: 'system collector: physical disk read counter',
    disk_write_mb_s: 'system collector: physical disk write counter',
    npu_usage_pct: 'system collector: NPU load',
    queue: 'server: queue depth in state.queue',
    context_used: 'engine: state.context_used',
    live_throughput: 'server: live_throughput in the /api/metrics SSE (per-second token counts of each request)',
  };

  const CARDS = [
    {
      id: 'ram', title: 'System RAM', main: 'ram_used_gb', unit: 'GB', decimals: 1,
      secondary: [{ name: 'ram_total_gb', label: 'of', unit: 'GB', decimals: 0 }],
      series: [{ name: 'ram_used_gb', color: '--series-1' }], min: 0,
    },
    {
      id: 'gpu', title: 'GPU load', main: 'gpu_usage_pct', unit: '%', decimals: 0,
      series: [{ name: 'gpu_usage_pct', color: '--series-1' }], min: 0, max: 100, fixedMax: true,
    },
    {
      id: 'memory', title: 'GPU memory', unit: 'GB', decimals: 1, type: 'memory',
      series: [{ name: 'gpu_mem_dedicated_gb', color: '--series-1' }, { name: 'gpu_mem_shared_gb', color: '--series-2', fill: false }], min: 0,
    },
    {
      id: 'temperature', title: 'GPU temp', main: 'gpu_temp_c', unit: '°C', decimals: 1,
      series: [{ name: 'gpu_temp_c', color: '--series-5' }],
    },
    {
      id: 'power', title: 'GPU power', main: 'power_w', unit: 'W', decimals: 1,
      series: [{ name: 'power_w', color: '--series-4' }], min: 0,
    },
    {
      id: 'cpu', title: 'CPU', main: 'cpu_pct', unit: '%', decimals: 0,
      series: [{ name: 'cpu_pct', color: '--series-3' }], min: 0, max: 100, fixedMax: true,
    },
    {
      id: 'disk', title: 'Disk read', main: 'disk_read_mb_s', unit: 'MB/s', decimals: 0,
      secondary: [{ name: 'disk_write_mb_s', label: 'write', unit: 'MB/s', decimals: 0 }],
      series: [{ name: 'disk_read_mb_s', color: '--series-1' }, { name: 'disk_write_mb_s', color: '--series-5', fill: false }], min: 0,
    },
    {
      id: 'npu', title: 'NPU', main: 'npu_usage_pct', unit: '%', decimals: 0,
      series: [{ name: 'npu_usage_pct', color: '--series-2' }], min: 0, max: 100, fixedMax: true,
    },
  ];

  const GROUPS = [
    {
      title: 'Last request · throughput',
      lines: [
        { label: 'Decode', get: () => ofLast('tok_s'), unit: 'tok/s', decimals: 1, source: SOURCES.decode_tok_s },
        { label: 'Prefill', get: () => ofLast('prefill_tok_s'), unit: 'tok/s', decimals: 0, source: SOURCES.prefill_tok_s },
        { label: 'Requests per minute', get: () => requestsPerMinute(), unit: 'req/min', decimals: 0, source: 'registry: requests finished in the last minute' },
      ],
    },
    {
      title: 'Latency',
      lines: [
        { label: 'Prefill to 1st token', get: () => ofLast('ttft_ms'), unit: 'ms', decimals: 0, source: SOURCES.ttft_ms },
        { label: 'Time per token', get: () => ofLast('time_per_token_ms'), unit: 'ms', decimals: 1, source: SOURCES.time_per_token_ms },
        { label: 'P95 total', get: () => durationPercentile(0.95), unit: 's', decimals: 2, source: 'computed from /api/requests: duration_ms of recent requests' },
      ],
    },
    {
      title: 'Last request · processing',
      lines: [
        { label: 'Prompt tokens computed', get: () => lastReingestion(), unit: 'tokens', decimals: 0, source: 'computed from /api/requests: prompt minus reused prefix' },
        { label: 'MTP acceptance', get: () => asPercent(ofLast('mtp_acceptance')), unit: '%', decimals: 1, source: SOURCES.mtp_acceptance },
      ],
    },
    {
      title: 'Capacity',
      lines: [
        { label: 'Memory in use', get: () => last('ram_used_gb'), unit: () => (Number.isFinite(last('ram_total_gb')) ? `of ${format(last('ram_total_gb'), 0)} GB` : 'GB'), decimals: 1, source: SOURCES.ram_used_gb },
        { label: 'Queue depth', get: () => queueDepth(), unit: 'requests', decimals: 0, source: SOURCES.queue },
        { label: 'Context in use', get: () => number(panel.engineState && panel.engineState.context_used), unit: 'tokens', decimals: 0, source: SOURCES.context_used },
      ],
    },
  ];

  // Label of each public `state` of the engine.
  const STATE_LABELS = { idle: 'Idle', reading: 'Prefill', generating: 'Decode', queued: 'Queued', error: 'Error' };

  /** Label and tooltip of the weights mode, by the code in `gdn_mxfp4_mode`. */
  const WEIGHT_MODES = {
    0: ['Standard', 'Standard mode: GDN projections in INT8'],
    1: ['Fast · GDN MXFP4', 'Fast mode: GDN projections in MXFP4 (W4A16), same weights'],
    2: ['Fast · sem_ab', 'Fast sem_ab: GDN projections in MXFP4 with the b and a gates in INT8, same weights'],
    3: ['Fast · out', 'Fast out: only the GDN out_proj in MXFP4, same weights'],
    4: ['Fast · out_miolo', 'Fast out_miolo: GDN out_proj in MXFP4 except the edge layers, same weights'],
    5: ['Fast · qsa_sem_ab', 'Fast qsa_sem_ab: GDN sem_ab, QSA and MTP in MXFP4, same weights'],
    6: ['Fast · qsa_sem_ab_moe_int8', 'Fast qsa_sem_ab_moe_int8: GDN sem_ab, QSA and MTP dense in MXFP4, MTP MoE in INT8'],
  };

  const panel = {
    systemSources: {},
    lastValues: {},
    serverSeries: {},
    localSeries: {},
    now: Date.now() / 1000,
    engineState: null,
    modelCatalog: null,
    chosenModel: '',
    recentSwitchSSE: false,
    uptime: null,
    requests: null,
    requestsFailure: null,
    seen: null,
    history: null,
    historyFailure: null,
    aggregates: {},
    range: '1h',
    historyLoadedAt: 0,
    ratio: null,
    ratioRange: 'hour',
    storage: null,
    alerts: [],
    throughput: null,
    live: null,
    liveGeometry: null,
    liveHighlight: null,
    liveMouse: null,
    tooltipsHtml: new WeakMap(),
    throughputGeometry: null,
    throughputHighlight: null,
    modelSelector: null,
    profileSelector: null,
  };

  const connection = { source: null, attempts: 0, lastMessage: 0, reconnect: null, state: 'disconnected' };

  /**
   * Shortcut for `document.getElementById`.
   * @param {string} id Element id.
   * @returns {HTMLElement} Element.
   * @throws {Error} When the page has no such id (the HTML was assembled wrong).
   * @llmdoc Fails out loud instead of going on with null and breaking later.
   */
  function el(id) {
    const element = document.getElementById(id);
    if (!element) throw new Error(`Element #${id} missing from the dashboard`);
    return element;
  }

  /**
   * Convert a value to a finite number or null.
   * @param {*} v Raw value.
   * @returns {number|null} Finite number, or null for a missing one.
   * @llmdoc Base of the rule "missing never becomes zero"; a numeric string is accepted.
   */
  function number(v) {
    if (v === null || v === undefined || typeof v === 'boolean' || (typeof v === 'string' && !v.trim())) return null;
    const n = typeof v === 'number' ? v : Number(v);
    return Number.isFinite(n) ? n : null;
  }

  /**
   * Format a number with fixed decimals; a missing one becomes "—".
   * @param {number|null} v Value.
   * @param {number} decimals Decimals.
   * @returns {string} Formatted text.
   * @llmdoc Used by every number on the page.
   */
  function format(v, decimals) {
    if (!Number.isFinite(v)) return '—';
    return v.toLocaleString(LANGUAGE, { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  }

  /**
   * Format token counts in compact form (k and M).
   * @param {number|null} v Count.
   * @returns {string} For example `8.2k`, `1.30M` or `—`.
   * @llmdoc Token mix, prefix cache and prompt columns.
   */
  function formatTokens(v) {
    if (!Number.isFinite(v)) return '—';
    if (Math.abs(v) >= 1e6) return `${format(v / 1e6, 2)}M`;
    if (Math.abs(v) >= 1e4) return `${format(v / 1e3, 1)}k`;
    return format(v, 0);
  }

  /**
   * Format bytes as B, KB, MB or GB.
   * @param {number|null} v Bytes.
   * @returns {string} Text with its unit, or `—`.
   * @llmdoc History storage block.
   */
  function formatBytes(v) {
    if (!Number.isFinite(v)) return '—';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    let x = v;
    while (Math.abs(x) >= 1024 && i < units.length - 1) { x /= 1024; i += 1; }
    return `${format(x, i ? 1 : 0)} ${units[i]}`;
  }

  /**
   * Format a duration in seconds.
   * @param {number|null} s Seconds.
   * @returns {string} For example `3 d 4 h`, `2 h 05 min`, `12 min 30 s` or `—`.
   * @llmdoc Uptime in the top bar and age of the last request.
   */
  function formatDuration(s) {
    if (!Number.isFinite(s) || s < 0) return '—';
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    const sec = Math.floor(s % 60);
    if (d) return `${d} d ${h} h`;
    if (h) return `${h} h ${String(m).padStart(2, '0')} min`;
    if (m) return `${m} min ${String(sec).padStart(2, '0')} s`;
    return `${sec} s`;
  }

  /**
   * Format the local time with seconds.
   * @param {number} t Unix seconds.
   * @returns {string} For example `14:05:09`.
   * @llmdoc Chart tooltips, request table and alerts.
   */
  function formatTime(t) {
    return new Date(t * 1000).toLocaleTimeString(LANGUAGE, { hour12: false });
  }

  /**
   * Convert an instant (seconds, milliseconds or ISO text) to Unix seconds.
   * @param {*} v Raw instant.
   * @returns {number|null} Unix seconds, or null.
   * @llmdoc Accepts the three forms because the engines write their timestamps differently.
   */
  function instant(v) {
    if (typeof v === 'string' && !/^\d+(\.\d+)?$/.test(v)) {
      const ms = Date.parse(v);
      return Number.isFinite(ms) ? ms / 1000 : null;
    }
    const n = number(v);
    if (n === null) return null;
    return n > 1e12 ? n / 1000 : n;
  }

  /**
   * Escape text for HTML.
   * @param {*} v Value.
   * @returns {string} Escaped text.
   * @llmdoc Every server string goes through here before it reaches `innerHTML`.
   */
  function escape(v) {
    return String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  /**
   * Build the HTML of a number, with its source in the tooltip when it is missing.
   * @param {number|null} v Value.
   * @param {number} decimals Decimals.
   * @param {string} source Source of the metric, shown when it is missing.
   * @param {string} [cssClass] Extra classes.
   * @returns {string} `<span>` with the number, or with "—" and a `title`.
   * @llmdoc The only way to show a number in HTML built as text.
   */
  function numberHtml(v, decimals, source, cssClass = '') {
    if (!Number.isFinite(v)) return `<span class="num absent ${cssClass}" title="No data. Source: ${escape(source)}">—</span>`;
    return `<span class="num ${cssClass}">${format(v, decimals)}</span>`;
  }

  /**
   * Fill an element with a number, or with "—" and the source in the tooltip.
   * @param {HTMLElement} target Element.
   * @param {number|null} v Value.
   * @param {number} decimals Decimals.
   * @param {string} source Source for the tooltip.
   * @returns {void}
   * @llmdoc The only way to show a number in an existing element.
   */
  function setNumber(target, v, decimals, source) {
    const absent = !Number.isFinite(v);
    target.textContent = absent ? '—' : format(v, decimals);
    target.classList.toggle('absent', absent);
    target.title = absent ? `No data. Source: ${source}` : '';
  }

  /**
   * Convert a series into a list of `{t, v}` points in time order.
   * @param {*} list Pairs `[t, v, ...]`; anything after the value is ignored.
   * @returns {Array<{t:number, v:(number|null)}>} Points; empty when there is no list.
   * @llmdoc Reads both the snapshot (`[t, value]`) and the history (`[t, mean, maximum]`).
   */
  function normalizeSeries(list) {
    if (!Array.isArray(list)) return [];
    return list.filter(Array.isArray).map((item) => ({ t: instant(item[0]), v: number(item[1]) }))
      .filter((p) => p.t !== null).sort((a, b) => a.t - b.t);
  }

  /**
   * Convert the `snapshot` of the event stream into last value and series by metric name.
   * @param {Object} snapshot `{now, metrics: {name: {last, timestamp, series}}, aggregates, storage}`.
   * @returns {Object<string, {value: (number|null), series: Array, measuredAt: (number|null)}>} Metrics by name.
   * @llmdoc `measuredAt` lets the caller drop a value the collector stopped updating.
   */
  function normalizeSnapshot(snapshot) {
    const output = {};
    const metrics = snapshot.metrics && typeof snapshot.metrics === 'object' ? snapshot.metrics : {};
    for (const [name, item] of Object.entries(metrics)) {
      if (!item || typeof item !== 'object') continue;
      const series = normalizeSeries(item.series);
      output[name] = { value: number(item.last), series, measuredAt: instant(item.timestamp) ?? series.at(-1)?.t ?? null };
    }
    return output;
  }

  /**
   * Last value of a metric.
   * @param {string} name Metric name.
   * @returns {number|null} Value, or null when it is missing.
   * @llmdoc Single access to the values of the last event.
   */
  function last(name) {
    return connection.state === 'live' && name in panel.lastValues ? panel.lastValues[name] : null;
  }

  /**
   * 120 s series of a metric: the one of the server, or the one collected in the browser when the server has none.
   * @param {string} name Metric name.
   * @returns {Array<{t:number, v:(number|null)}>} Points.
   * @llmdoc The local series covers a metric that only brings its last value.
   */
  function series(name) {
    const fromServer = panel.serverSeries[name];
    if (fromServer && fromServer.length) return fromServer;
    return panel.localSeries[name] || [];
  }

  /**
   * Convert a fraction (0 to 1) to a percentage; a value above 1 is already a percentage.
   * @param {number|null} v Fraction or percentage.
   * @returns {number|null} Percentage.
   * @llmdoc The MTP acceptance arrives as a fraction.
   */
  function asPercent(v) {
    if (!Number.isFinite(v)) return null;
    return v <= 1 ? v * 100 : v;
  }

  /**
   * Requests finished in the last minute.
   * @returns {number|null} Requests per minute, or null without a live connection.
   * @llmdoc Throughput group of the advanced mode. Counted by the server: the list of `/api/requests` only has the last ones.
   */
  function requestsPerMinute() {
    return connection.state === 'live' ? number(panel.aggregates.requests_per_minute) : null;
  }

  /**
   * Percentile of the total duration of recent requests, in seconds.
   * @param {number} p Percentile from 0 to 1.
   * @returns {number|null} Duration in seconds, or null without data.
   * @llmdoc Nearest rank method over the list of `/api/requests`.
   */
  function durationPercentile(p) {
    if (!panel.requests) return null;
    const durations = panel.requests.map((r) => number(r.duration_ms)).filter(Number.isFinite).sort((a, b) => a - b);
    if (!durations.length) return null;
    return durations[Math.min(durations.length - 1, Math.ceil(p * durations.length) - 1)] / 1000;
  }

  /**
   * Prompt tokens the last request had to compute (prompt minus reused).
   * @returns {number|null} Tokens, or null without data.
   * @llmdoc Processing group of the advanced mode.
   */
  function lastReingestion() {
    const r = lastFinished();
    if (!r) return null;
    const p = number(r.prompt);
    const a = number(r.reused);
    return p === null || a === null ? null : p - a;
  }

  /**
   * Queue depth: `state.queue`, or the `queue` metric.
   * @returns {number|null} Requests waiting.
   * @llmdoc Queue pill and capacity group.
   */
  function queueDepth() {
    const fromState = number(panel.engineState && panel.engineState.queue);
    return fromState !== null ? fromState : last('queue');
  }

  /* ---------------- First assembly ---------------- */

  /**
   * Create the hardware cards from `CARDS`, all hidden until a sample arrives.
   * @returns {void}
   * @llmdoc Runs once; `renderCards` shows only the ones with data.
   */
  function buildCards() {
    el('card-grid').innerHTML = CARDS.map((c) => `
      <article class="card card-hw" id="card-${c.id}" hidden>
        <h3>${escape(c.title)}</h3>
        <div class="main-metric"><span class="value num" data-role="value">—</span><span class="unit">${escape(c.unit)}</span>
          <span class="secondary-metric" data-role="secondary"></span></div>
        <canvas class="sparkline" data-role="spark"></canvas>
      </article>`).join('');
  }

  /**
   * Create the groups of the advanced mode from `GROUPS`.
   * @returns {void}
   * @llmdoc Runs once; `renderGroups` updates the values.
   */
  function buildGroups() {
    el('group-grid').innerHTML = GROUPS.map((g, gi) => `
      <article class="card">
        <h3>${escape(g.title)}</h3>
        <ul class="lines">${g.lines.map((l, li) => `
          <li><span class="label">${escape(l.label)}</span>
          <span><span class="value num" id="group-${gi}-${li}">—</span><span class="unit" id="group-${gi}-${li}-u"></span></span></li>`).join('')}
        </ul>
      </article>`).join('');
  }

  /* ---------------- Live throughput ---------------- */

  /**
   * Map model-local slots to the dashboard's flat slot order.
   * @param {Object|null} estado Engine state.
   * @returns {Map<string, {indice: number, modelo: string, cache: *}>|null} Flat slots, or null for a single engine.
   * @llmdoc Sequences and throughput share the router's `model:slot` identifier. Two models can both have a slot zero.
   */
  function mapaDasVagas(estado) {
    if (estado?.multi_engine !== true) return null;
    const vagas = new Map();
    for (const modelo of estado.loaded_models || []) {
      const motor = estado.models_state?.[modelo];
      const quantidade = number(motor?.slots);
      if (!Number.isInteger(quantidade) || quantidade < 1) continue;
      const cache = motor.prefix_cache?.positions_per_slot ?? motor.active_model?.radix_cache?.positions_per_slot;
      for (let local = 0; local < quantidade; local += 1) {
        vagas.set(`${modelo}:${local}`, { indice: vagas.size, modelo, cache: Array.isArray(cache) ? cache[local] : null });
      }
    }
    return vagas;
  }

  /**
   * Resolve a slot from a single engine or from the router.
   * @param {*} valor Raw slot identifier.
   * @param {Map|null} vagas Flat slots for the router.
   * @returns {number|null} Dashboard slot index when known.
   * @llmdoc An unknown model or slot does not fall back to another model's slot.
   */
  function indiceDaVaga(valor, vagas) {
    return vagas ? vagas.get(valor)?.indice ?? null : number(valor);
  }

  /**
   * Convert a request of `live_throughput` into prefill and decode series.
   * @param {Object} raw Request (`id`, `slot`, `active`, `start`, `end`, `series` of `[t, prefill, decode]`).
   * @param {Map|null} vagas Flat slots for the router.
   * @returns {Object} Request with `prefill` and `decode` as `{t, v}` points.
   * @llmdoc A null point stays null, and a request without a slot keeps `slot` null instead of falling on the first slot.
   */
  function normalizeLiveRequest(raw, vagas = null) {
    const rawSeries = Array.isArray(raw.series) ? raw.series : [];
    return {
      id: raw.id, slot: indiceDaVaga(raw.slot, vagas), modelo: vagas?.get(raw.slot)?.modelo,
      active: raw.active === true, phase: raw.phase,
      start: instant(raw.start), end: instant(raw.end),
      prefillTokens: number(raw.prefill_tokens), decodeTokens: number(raw.decode_tokens),
      prefill: rawSeries.map((p) => ({ t: instant(p[0]), v: number(p[1]) })).filter((p) => p.t !== null),
      decode: rawSeries.map((p) => ({ t: instant(p[0]), v: number(p[2]) })).filter((p) => p.t !== null),
    };
  }

  /**
   * Last measured value of a series within the last seconds.
   * @param {Array<{t:number, v:(number|null)}>} points Series.
   * @param {number} until Reference instant.
   * @param {number} [maxAge] Largest accepted age, in seconds.
   * @returns {number|null} Value, or null.
   * @llmdoc "Now" of the live chart and decode of the top bar; an old point does not count as current.
   */
  function recentValue(points, until, maxAge = 3) {
    for (let i = points.length - 1; i >= 0; i -= 1) {
      if (until - points[i].t > maxAge) return null;
      if (Number.isFinite(points[i].v)) return points[i].v;
    }
    return null;
  }

  /**
   * Return a stable and distinct color for a slot (CSS palette up to 8 slots, computed HSL above that).
   * @param {number} slot Physical slot index, from 0.
   * @returns {string} Color for a canvas or an inline style.
   * @llmdoc Slot 1 and slot 9 never share a color in profiles with more than 8 slots.
   */
  function slotColor(slot) {
    if (Number.isInteger(slot) && slot >= 0 && slot < 8) {
      return Charts.color(`--slot-${slot + 1}`);
    }
    const idx = Math.max(0, Math.floor(Number(slot) || 0));
    const hue = (idx * 137.508 + 24) % 360;
    const light = document.documentElement.dataset.theme === 'light';
    return `hsl(${Math.round(hue)}, 66%, ${light ? 42 : 60}%)`;
  }

  /**
   * Shorten long request identifiers, so they do not wrap in the header of the live chart.
   * @param {*} id Raw identifier.
   * @returns {string} The identifier when it has up to 14 characters, or its start with an ellipsis.
   * @llmdoc Keeps the header at a stable height between an active request and the last finished one.
   */
  function shortenRequestId(id) {
    const text = String(id ?? '');
    return text.length > 14 ? `${text.slice(0, 12)}…` : text;
  }

  /**
   * Join the prefill or decode points of every request of the window that ran on one slot.
   * @param {Array<Object>} requests Normalized recent requests, active and finished.
   * @param {number} slot Physical slot index.
   * @param {'prefill'|'decode'} measure Series to extract.
   * @param {number} start Start of the visible window.
   * @param {number} end End of the visible window.
   * @returns {Array<{t:number, v:number}>} Finite points in time order, adding the ones that fall on the same tick.
   * @llmdoc Keeps the series of a slot continuous when it ends one turn and starts another right after; a null value never
   *         overwrites a measurement of the same instant.
   */
  function joinSlotPoints(requests, slot, measure, start, end) {
    const perMs = new Map();
    for (const p of requests) {
      if (p.slot !== slot) continue;
      for (const pt of p[measure]) {
        if (pt.t < start - 1 || pt.t > end + 1 || !Number.isFinite(pt.v)) continue;
        const key = Math.round(pt.t * 1000);
        const current = perMs.get(key);
        perMs.set(key, { t: current ? current.t : pt.t, v: (current ? current.v : 0) + pt.v });
      }
    }
    return [...perMs.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Build a continuous time grid over `[start, end]` that keeps every real tick of the sampler.
   * @param {number} start Start of the visible window (Unix seconds).
   * @param {number} end End of the visible window (Unix seconds).
   * @param {number} intervalS Interval of the sampler, in seconds (at least 0.25).
   * @param {Array<{t:number}>} rawTotal Raw points of `live_throughput.total`.
   * @param {Array<Object>} requests Normalized requests of the window.
   * @returns {Array<number>} Strictly increasing instants, without holes above `2.1 * intervalS`.
   * @llmdoc Normal jitter of the sampler (up to `2.1 * intervalS`) never becomes a zero. A synthetic `0` only enters at the
   *         end when there is no recent real tick, and at the start when there is a real hole before the first one, which
   *         avoids a false ramp in the moving window and an empty chart after an idle period.
   */
  function buildLiveTimeGrid(start, end, intervalS, rawTotal, requests) {
    const step = Number.isFinite(intervalS) && intervalS >= 0.25 ? intervalS : 1;
    const perMs = new Map();
    const include = (t) => {
      if (!Number.isFinite(t) || t < start || t > end) return;
      const key = Math.round(t * 1000);
      if (!perMs.has(key)) perMs.set(key, t);
    };
    for (const p of rawTotal) include(p.t);
    for (const p of requests) {
      for (const pt of p.prefill) include(pt.t);
      for (const pt of p.decode) include(pt.t);
    }
    const measuredTimes = [...perMs.values()].sort((a, b) => a - b);
    const basePoints = [];
    if (!measuredTimes.length) {
      basePoints.push(start);
      if (end > start + 0.05) basePoints.push(end);
    } else {
      if (measuredTimes[0] - start > step * 2.1) basePoints.push(start);
      for (const t of measuredTimes) basePoints.push(t);
      if (end - measuredTimes[measuredTimes.length - 1] > step * 2.1) basePoints.push(end);
    }
    const grid = [];
    for (let i = 0; i < basePoints.length; i += 1) {
      const current = basePoints[i];
      if (i > 0) {
        const previous = basePoints[i - 1];
        const delta = current - previous;
        if (delta > step * 2.1) {
          const divisions = Math.ceil(delta / step);
          for (let j = 1; j < divisions; j += 1) {
            grid.push(previous + (delta * j) / divisions);
          }
        }
      }
      grid.push(current);
    }
    return grid;
  }

  /**
   * Project a sparse series on the time grid, filling with `0` the seconds without activity in that phase.
   * @param {Array<{t:number, v:(number|null)}>} points Measured points.
   * @param {Array<number>} timeGrid Instants built by `buildLiveTimeGrid`.
   * @returns {Array<{t:number, v:number}>} Series with a finite value at every instant of the grid.
   * @llmdoc For the curves of the live chart, and for the table and the tooltip that mirror them. The numbers (`Decode now`,
   *         `Prefill now` and the top bar) do not use it: they read only measured samples of active requests.
   */
  function fillSeriesWithZero(points, timeGrid) {
    const perMs = new Map();
    for (const pt of points) {
      if (!pt || !Number.isFinite(pt.t) || !Number.isFinite(pt.v)) continue;
      perMs.set(Math.round(pt.t * 1000), pt.v);
    }
    return timeGrid.map((t) => {
      const v = perMs.get(Math.round(t * 1000));
      return { t, v: Number.isFinite(v) ? v : 0 };
    });
  }

  /**
   * Add the finite values of several requests second by second.
   * @param {Array<Object>} requests Normalized requests.
   * @param {'prefill'|'decode'} measure Series to add.
   * @param {number} start Start of the visible window.
   * @param {number} end End of the visible window.
   * @returns {Array<{t:number, v:number}>} Total in time order.
   * @llmdoc Gives the `Total` line when the event has no `live_throughput.total`, and the series of the active requests
   *         (`prefillActive` and `decodeActive`), which never include finished ones.
   */
  function sumSeriesByTime(requests, measure, start, end) {
    const sums = new Map();
    for (const p of requests) {
      for (const pt of p[measure]) {
        if (pt.t < start - 1 || pt.t > end + 1 || !Number.isFinite(pt.v)) continue;
        const key = Math.round(pt.t * 1000);
        const current = sums.get(key);
        sums.set(key, { t: current ? current.t : pt.t, v: (current ? current.v : 0) + pt.v });
      }
    }
    return [...sums.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Decide what the live chart shows: the requests in flight, the last finished one or the zero line of every slot.
   * @returns {Object|null} `{mode, requests, multi, totalSlots, activeSlots, start, end, intervalS, prefill: [series],
   *          decode: [series], prefillRef, decodeRef, prefillActive, decodeActive}` or null. `*Ref` is the drawn series (total
   *          or single request) and `*Active` the measured one of the active requests only, without synthetic zeros.
   * @llmdoc An engine with more than one slot always keeps the view with the dashed `Total` and one line per slot in its
   *         fixed color, even with 0 or 1 active request, so the chart does not change shape between turns. Without
   *         `state.slots`, that view needs more than one active request. `end` includes the most recent real tick, because
   *         the snapshot is read slightly before the throughput. Without a live connection it returns null.
   */
  function buildLive() {
    const v = panel.throughput;
    if (connection.state !== 'live' || !v || !Array.isArray(v.requests)) return null;
    const engineSlots = Math.max(0, Math.floor(number(panel.engineState?.slots) ?? 0));
    const multipleBySlots = engineSlots > 1;
    if (!v.requests.length && !multipleBySlots) return null;
    const vagas = mapaDasVagas(panel.engineState);
    const requests = v.requests.map((p) => normalizeLiveRequest(p, vagas));
    const active = requests.filter((p) => p.active).sort((a, b) => (a.slot ?? Infinity) - (b.slot ?? Infinity));
    const finished = requests.filter((p) => !p.active && p.end !== null).sort((a, b) => b.end - a.end);
    const mode = active.length ? 'live' : (finished.length ? 'last' : 'idle');
    const show = active.length ? active : (finished.length ? [finished[0]] : []);
    if (mode !== 'idle' && !show[0]) return null;
    const multi = multipleBySlots || show.length > 1;
    const totalSlots = multipleBySlots ? engineSlots : show.length;
    const activeSlots = new Set(active.map((p) => p.slot).filter((idx) => Number.isInteger(idx)));
    const rawTotal = (Array.isArray(v.total) ? v.total : [])
      .map((p) => ({ t: instant(p[0]), p: number(p[1]), d: number(p[2]) }))
      .filter((p) => p.t !== null);
    let realMaxTick = -Infinity;
    for (const p of rawTotal) if (p.t > realMaxTick) realMaxTick = p.t;
    for (const p of requests) {
      for (const pt of p.prefill) if (pt.t > realMaxTick) realMaxTick = pt.t;
      for (const pt of p.decode) if (pt.t > realMaxTick) realMaxTick = pt.t;
    }
    const baseEnd = mode === 'last' ? Math.max(panel.now, show[0].end) : panel.now;
    const end = Number.isFinite(realMaxTick) ? Math.max(baseEnd, realMaxTick) : baseEnd;
    const oldest = show.length ? Math.min(...show.map((p) => p.start ?? end)) : end;
    const start = Math.min(end - LIVE_WINDOW_MIN_S, Math.max(oldest - 1, end - LIVE_WINDOW_MAX_S));
    const intervalS = Math.max(0.25, number(v.interval_s) ?? 1);
    const rawPrefillTotal = rawTotal.length
      ? rawTotal.map((p) => ({ t: p.t, v: p.p }))
      : sumSeriesByTime(requests, 'prefill', start, end);
    const rawDecodeTotal = rawTotal.length
      ? rawTotal.map((p) => ({ t: p.t, v: p.d }))
      : sumSeriesByTime(requests, 'decode', start, end);
    const timeGrid = buildLiveTimeGrid(start, end, intervalS, rawTotal, requests);
    const buildSeries = (measure, defaultValue, rawTotalSeries) => {
      if (!multi) {
        const basePoints = rawTotalSeries.length ? rawTotalSeries : show[0][measure];
        return [{
          label: show[0].id,
          color: Charts.color(defaultValue),
          points: fillSeriesWithZero(basePoints, timeGrid),
          width: 2,
        }];
      }
      const series = [{
        label: 'Total', color: Charts.color('--text-2'), width: 1.8, dashed: true, total: true,
        points: fillSeriesWithZero(rawTotalSeries, timeGrid),
      }];
      if (multipleBySlots) {
        for (let slot = 0; slot < engineSlots; slot += 1) {
          series.push({
            label: `Slot ${slot + 1}`,
            slot,
            active: activeSlots.has(slot),
            color: slotColor(slot),
            points: fillSeriesWithZero(joinSlotPoints(requests, slot, measure, start, end), timeGrid),
            width: activeSlots.has(slot) ? 2.1 : 1.5,
          });
        }
        // An active request without a slot index also gets its line, so it never disappears from the chart.
        show.forEach((p, idxExtra) => {
          if (!Number.isInteger(p.slot) || p.slot < 0 || p.slot >= engineSlots) {
            series.push({
              label: String(p.id || `Req ${idxExtra + 1}`),
              slot: null,
              active: p.active,
              color: slotColor(engineSlots + idxExtra),
              points: fillSeriesWithZero(p[measure], timeGrid),
              width: 2,
            });
          }
        });
      } else {
        show.forEach((p, idx) => {
          const vIdx = Number.isInteger(p.slot) && p.slot >= 0 ? p.slot : idx;
          series.push({
            label: Number.isInteger(p.slot) ? `Slot ${p.slot + 1}` : String(p.id || `Request ${idx + 1}`),
            slot: p.slot,
            active: p.active,
            color: slotColor(vIdx),
            points: fillSeriesWithZero(p[measure], timeGrid),
            width: 2,
          });
        });
      }
      return series;
    };
    const prefill = buildSeries('prefill', '--series-2', rawPrefillTotal);
    const decode = buildSeries('decode', '--series-1', rawDecodeTotal);
    // The "now" numbers and the top bar read only active requests, never the ones that just finished.
    const prefillActive = sumSeriesByTime(active, 'prefill', -Infinity, Infinity);
    const decodeActive = sumSeriesByTime(active, 'decode', -Infinity, Infinity);
    const porModelo = new Map();
    for (const pedido of active) {
      if (pedido.modelo === undefined) continue;
      if (!porModelo.has(pedido.modelo)) porModelo.set(pedido.modelo, []);
      porModelo.get(pedido.modelo).push(pedido);
    }
    const decodeAtivosPorModelo = new Map(Array.from(porModelo, ([modelo, pedidos]) =>
      [modelo, sumSeriesByTime(pedidos, 'decode', -Infinity, Infinity)]));
    return {
      mode, requests: show, multi, totalSlots, activeSlots, start, end, intervalS, prefill, decode,
      prefillRef: prefill[0], decodeRef: decode[0],
      prefillActive, decodeActive, decodeAtivosPorModelo,
    };
  }

  /**
   * Current decode rate: the batch total or the only request in flight, measured in the last 3 s.
   * @param {string|null} [modelo=null] Model for the top bar, or null for the aggregate state strip.
   * @returns {number|null} tok/s, or null when nothing is being generated.
   * @llmdoc Only active requests contribute. A model without a rate never borrows another model's rate.
   */
  function decodeNow(modelo = null) {
    const live = panel.live;
    if (!live || live.mode !== 'live' || connection.state !== 'live') return null;
    const pontos = modelo === null ? live.decodeActive : live.decodeAtivosPorModelo.get(modelo);
    return pontos ? recentValue(pontos, panel.now) : null;
  }

  /**
   * Draw the live prefill and decode charts side by side, with legend, "now" numbers and data table.
   * @returns {void}
   * @llmdoc Two canvases over the same time window, each with its own vertical scale. While a request is active, the last
   *         prefill rate stays on screen (the prefill has ended, but it is still the rate of that request), and the decode
   *         rate only counts if it was measured in the last 3 s. Without requests it says so; without a live connection it
   *         shows "Telemetry disconnected" and nothing of the last event as current; with the engine idle it shows the last
   *         finished request and its age. Keeps the geometry of both charts for the tooltip.
   */
  function renderLivePanel() {
    const live = panel.live = buildLive();
    const empty = el('empty-live');
    if (!live) {
      hideLiveTooltip();
      empty.style.display = 'grid';
      empty.textContent = connection.state !== 'live' ? 'Telemetry disconnected: no live data.'
        : panel.throughput ? 'No request in flight.' : 'Waiting for live_throughput from /api/metrics…';
      const emptySubtitle = el('live-subtitle');
      emptySubtitle.textContent = 'per second';
      emptySubtitle.title = '';
      // Placeholders in the numbers and in the legend keep the height of the header.
      el('live-now').innerHTML =
        `<span><i style="background: var(--series-2)"></i>Prefill ${numberHtml(null, 0, SOURCES.live_throughput)} <small>tok/s now</small></span>` +
        `<span><i style="background: var(--series-1)"></i>Decode ${numberHtml(null, 1, SOURCES.live_throughput)} <small>tok/s now</small></span>` +
        `<span class="tokens">${numberHtml(null, 0, SOURCES.live_throughput)} <small>prompt tokens computed</small> · ` +
        `${numberHtml(null, 0, SOURCES.live_throughput)} <small>generated</small></span>`;
      const expectedSlots = Math.max(0, Math.floor(number(panel.engineState?.slots) ?? 0));
      el('live-legend').innerHTML = expectedSlots > 1
        ? Array.from({ length: expectedSlots }, (_, idx) => `<span class="legend-idle"><i style="background: ${escape(slotColor(idx))}"></i>Slot ${idx + 1}</span>`).join('') +
          '<span><i class="brand-total"></i>Total</span>'
        : '<span><i style="background: var(--series-2)"></i>Prefill</span><span><i style="background: var(--series-1)"></i>Decode</span>';
      const emptyBase = { start: panel.now - LIVE_WINDOW_MIN_S, end: panel.now, gapS: 2.2 };
      panel.liveGeometry = {
        prefill: Charts.drawPanels(el('live-chart-prefill'), { ...emptyBase, panels: [{ title: 'Prefill tok/s', series: [] }] }),
        decode: Charts.drawPanels(el('live-chart-decode'), { ...emptyBase, panels: [{ title: 'Decode tok/s', series: [] }] }),
      };
      el('live-data').innerHTML = '<tr><td colspan="3">No data.</td></tr>';
      return;
    }
    empty.style.display = 'none';
    const n = live.requests.length;
    const subtitle = el('live-subtitle');
    if (live.mode === 'live') {
      subtitle.textContent = `per second · ${live.multi ? `${n} of ${live.totalSlots} slots busy` : `request ${shortenRequestId(live.requests[0].id)}`}`;
      subtitle.title = live.multi ? '' : `request ${live.requests[0].id}`;
    } else if (live.mode === 'last') {
      // `now` comes from the snapshot, read before the throughput: the end may be a fraction of a second after it.
      subtitle.textContent = `last ${shortenRequestId(live.requests[0].id)} · ${formatDuration(Math.max(0, panel.now - (live.requests[0].end ?? live.end)))} ago`;
      subtitle.title = `last request ${live.requests[0].id}`;
    } else {
      subtitle.textContent = `per second · 0 of ${live.totalSlots} slots busy`;
      subtitle.title = '';
    }
    const ref = live.mode === 'last' ? (live.requests[0].end ?? live.end) : panel.now;
    const prefillNow = live.mode === 'live'
      ? recentValue(live.prefillActive, ref, Infinity)
      : (live.mode === 'last' ? recentValue(live.requests[0].prefill, ref, Infinity) : null);
    const currentDecode = live.mode === 'live'
      ? recentValue(live.decodeActive, ref, 3)
      : (live.mode === 'last' ? recentValue(live.requests[0].decode, ref, Infinity) : null);
    const add = (tokensField) => (live.requests.length
      ? live.requests.reduce((s, p) => (s === null || p[tokensField] === null ? null : s + p[tokensField]), 0)
      : null);
    const showTotalNow = live.mode === 'live' && live.multi;
    const nowLabel = live.mode === 'last' ? 'at end' : 'now';
    el('live-now').innerHTML =
      `<span>${showTotalNow ? '<i class="brand-total"></i>' : '<i style="background: var(--series-2)"></i>'}Prefill ${numberHtml(prefillNow, 0, SOURCES.live_throughput)} <small>tok/s ${nowLabel}${showTotalNow ? ', total' : ''}</small></span>` +
      `<span>${showTotalNow ? '<i class="brand-total"></i>' : '<i style="background: var(--series-1)"></i>'}Decode ${numberHtml(currentDecode, 1, SOURCES.live_throughput)} <small>tok/s ${nowLabel}${showTotalNow ? ', total' : ''}</small></span>` +
      `<span class="tokens">${numberHtml(add('prefillTokens'), 0, SOURCES.live_throughput)} <small>prompt tokens computed</small> · ` +
      `${numberHtml(add('decodeTokens'), 0, SOURCES.live_throughput)} <small>generated</small></span>`;
    el('live-legend').innerHTML = live.multi
      ? [...live.prefill.slice(1), live.prefill[0]].map((s) => (s.total
        ? `<span><i class="brand-total"></i>${escape(s.label)}</span>`
        : `<span class="${s.active ? '' : 'legend-idle'}"><i style="background: ${escape(s.color)}"></i>${escape(s.label)}</span>`)).join('')
      : '<span><i style="background: var(--series-2)"></i>Prefill</span><span><i style="background: var(--series-1)"></i>Decode</span>';
    drawLiveCanvases();
    if (el('live-data').closest('details').open) renderLiveData();
    updateLiveTooltip();
  }

  /**
   * Draw the two canvases of the live chart from `panel.live` and keep their geometry for the tooltip.
   * @returns {void}
   * @llmdoc The mouse only moves the guide line, so it calls this and not `renderLivePanel`, which also rebuilds the series,
   *         the numbers, the legend and the table.
   */
  function drawLiveCanvases() {
    const live = panel.live;
    if (!live) return;
    const base = { start: live.start, end: live.end, gapS: Math.max(2.2, live.intervalS * 2.2), highlightT: panel.liveHighlight };
    panel.liveGeometry = {
      prefill: Charts.drawPanels(el('live-chart-prefill'), { ...base, panels: [{ title: 'Prefill tok/s', series: live.prefill }] }),
      decode: Charts.drawPanels(el('live-chart-decode'), { ...base, panels: [{ title: 'Decode tok/s', series: live.decode }] }),
    };
  }

  /**
   * Make a function that runs a drawing at most once per frame of the screen.
   * @param {Function} draw Drawing, without parameters.
   * @returns {{schedule: Function, cancel: Function}} `schedule` asks for the next frame, `cancel` gives it up.
   * @llmdoc The mouse sends more movements than the screen has frames.
   */
  function oncePerFrame(draw) {
    let frame = 0;
    return {
      schedule() {
        if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); });
      },
      cancel() {
        cancelAnimationFrame(frame);
        frame = 0;
      },
    };
  }

  const liveFrame = oncePerFrame(drawLiveCanvases);
  const throughputFrame = oncePerFrame(renderThroughput);

  /**
   * Show the HTML of a tooltip, writing it only when it changed.
   * @param {HTMLElement} tooltip Tooltip.
   * @param {string} html Safe HTML.
   * @returns {void}
   * @llmdoc The mouse moves many times over the same point of the chart.
   */
  function showTooltipHtml(tooltip, html) {
    if (panel.tooltipsHtml.get(tooltip) !== html) {
      tooltip.innerHTML = html;
      panel.tooltipsHtml.set(tooltip, html);
    }
    tooltip.style.display = 'block';
  }

  /**
   * Fill the data table of the live chart, its accessible alternative.
   * @returns {void}
   * @llmdoc One row per second of the main series (single request or batch total), newest first; runs only while open.
   */
  function renderLiveData() {
    const live = panel.live;
    if (!live) { el('live-data').innerHTML = '<tr><td colspan="3">No data.</td></tr>'; return; }
    const prefill = new Map(Charts.pointsInWindow(live.prefillRef.points, live.start, live.end).map((p) => [p.t, p.v]));
    const decode = new Map(Charts.pointsInWindow(live.decodeRef.points, live.start, live.end).map((p) => [p.t, p.v]));
    const times = [...new Set([...prefill.keys(), ...decode.keys()])].sort((a, b) => b - a);
    const lines = times.filter((t) => Number.isFinite(prefill.get(t)) || Number.isFinite(decode.get(t)));
    el('live-data').innerHTML = lines.map((t) => `<tr><td class="num">${formatTime(t)}</td>` +
      `<td class="num">${format(prefill.get(t) ?? null, 0)}</td><td class="num">${format(decode.get(t) ?? null, 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data.</td></tr>';
  }

  /**
   * Show the tooltip of the live chart at the second closest to the mouse, with the guide line in both charts.
   * @param {'prefill'|'decode'} side Canvas that got the mouse.
   * @param {number} clientX Horizontal position of the mouse in the window.
   * @returns {void}
   * @llmdoc Lists time, prefill and decode (in a batch, the total and each slot, up to 8). It is positioned inside the common
   *         frame, so the edges of the column do not cut it.
   */
  function showLiveTooltip(side, clientX) {
    const g = panel.liveGeometry && panel.liveGeometry[side];
    const live = panel.live;
    const tooltip = el('live-tooltip');
    if (!g || !live) { tooltip.style.display = 'none'; return; }
    const box = el(`live-chart-${side}`).getBoundingClientRect();
    const mouseX = clientX - box.left;
    if (mouseX < g.area.left || mouseX > g.area.dir) { hideLiveTooltip(); return; }
    const t = g.start + ((mouseX - g.area.left) / (g.area.dir - g.area.left)) * (g.end - g.start);
    const near = (points) => Charts.pointsInWindow(points, g.start, g.end)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const tol = Math.max(0.6, (g.end - g.start) / 60);
    const lines = live.prefill.map((s, i) => {
      const pp = near(s.points);
      const pd = near(live.decode[i].points);
      const pf = pp && Math.abs(pp.t - t) <= tol ? pp.v : null;
      const dc = pd && Math.abs(pd.t - t) <= tol ? pd.v : null;
      return { s, pf, dc, tRef: (pp && Math.abs(pp.t - t) <= tol ? pp.t : null) ?? (pd && Math.abs(pd.t - t) <= tol ? pd.t : null) };
    });
    const tRef = lines.map((l) => l.tRef).find((x) => x !== null);
    if (tRef === undefined) { hideLiveTooltip(); return; }
    if (panel.liveHighlight !== tRef) {
      panel.liveHighlight = tRef;
      liveFrame.schedule();
    }
    let tooltipHtml = `<div class="num" style="color: var(--text-3)">${formatTime(tRef)}</div>`;
    if (live.multi) {
      const totalLine = lines.find((l) => l.s.total) || null;
      const slotLines = lines.filter((l) => !l.s.total && (l.pf !== null || l.dc !== null));
      const TOOLTIP_SLOT_LIMIT = 8;
      const slotsToShow = slotLines.length > TOOLTIP_SLOT_LIMIT
        ? [...slotLines].sort((a, b) => ((b.dc ?? 0) + (b.pf ?? 0)) - ((a.dc ?? 0) + (a.pf ?? 0))).slice(0, TOOLTIP_SLOT_LIMIT)
        : slotLines;
      const hiddenCount = Math.max(0, slotLines.length - slotsToShow.length);
      const displayed = totalLine ? [totalLine, ...slotsToShow] : slotsToShow;
      tooltipHtml += displayed
        .map((l) => `<div><span style="color: ${escape(l.s.color)}">●</span> ${escape(l.s.label)}: prefill ${numberHtml(l.pf, 0, SOURCES.live_throughput)} · decode ${numberHtml(l.dc, 1, SOURCES.live_throughput)}</div>`)
        .join('');
      if (hiddenCount > 0) {
        tooltipHtml += `<div style="color: var(--text-3)">+${hiddenCount} more slots</div>`;
      }
    } else {
      tooltipHtml += `<div><span style="color: var(--series-2)">●</span> Prefill ${numberHtml(lines[0].pf, 0, SOURCES.live_throughput)} tok/s</div>` +
        `<div><span style="color: var(--series-1)">●</span> Decode ${numberHtml(lines[0].dc, 1, SOURCES.live_throughput)} tok/s</div>`;
    }
    showTooltipHtml(tooltip, tooltipHtml);
    const frame = el('live-frame').getBoundingClientRect();
    const xLocal = (box.left - frame.left) + g.x(tRef);
    const yLocal = (box.top - frame.top) + 8;
    const left = xLocal + 12 + tooltip.offsetWidth <= frame.width - 4
      ? xLocal + 12
      : Math.max(4, xLocal - tooltip.offsetWidth - 12);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${yLocal}px`;
  }

  /**
   * Keep the mouse position over the live chart and show the tooltip there.
   * @param {'prefill'|'decode'} side Canvas that got the mouse.
   * @param {MouseEvent} event Mouse movement.
   * @returns {void}
   * @llmdoc The position is kept for `updateLiveTooltip`.
   */
  function moveLiveMouse(side, event) {
    panel.liveMouse = { side, clientX: event.clientX };
    updateLiveTooltip();
  }

  /**
   * Forget the mouse and hide the tooltip of the live chart.
   * @returns {void}
   * @llmdoc Mouse leaving the canvas.
   */
  function leaveLiveMouse() {
    panel.liveMouse = null;
    hideLiveTooltip();
  }

  /**
   * Show the tooltip of the live chart again for a mouse that did not move.
   * @returns {void}
   * @llmdoc The window of the chart moves on every event, so the second under a still mouse changes.
   */
  function updateLiveTooltip() {
    if (panel.liveMouse) showLiveTooltip(panel.liveMouse.side, panel.liveMouse.clientX);
  }

  /**
   * Hide the tooltip of the live chart and its guide line.
   * @returns {void}
   * @llmdoc Mouse outside the chart area, or no value near it.
   */
  function hideLiveTooltip() {
    el('live-tooltip').style.display = 'none';
    liveFrame.cancel();
    if (panel.liveHighlight !== null) {
      panel.liveHighlight = null;
      drawLiveCanvases();
    }
  }

  /* ---------------- Rendering ---------------- */

  /**
   * Pick the last request that ended with success.
   * @returns {Object|undefined} Most recent row with status 200.
   * @llmdoc A failed attempt is shown apart and never borrows the rates of another request.
   */
  function lastFinished() {
    return panel.requests?.find((r) => number(r.status) === 200);
  }

  /**
   * Read a value of the last successful request.
   * @param {string} name Field of the request row.
   * @returns {number|null} Measurement, or null; it never falls back to another request.
   * @llmdoc Rows written by older versions do not have every field.
   */
  function ofLast(name) {
    return number(lastFinished()?.[name]);
  }

  /**
   * Fill the last request, the resident weights and the prefix cache.
   * @returns {void}
   * @llmdoc A number that was not recorded leaves the strip. The cache comes from `state.prefix_cache`, and the reuse of the
   *         last request from its row in `/api/requests`.
   */
  function renderSummary() {
    const est = shownState();
    const modelo = est?.multi_engine === true ? getDashboardLiveModel(est, panel.modelCatalog).id : null;
    const pedidos = modelo === null ? panel.requests : panel.requests?.filter((pedido) => pedido.model === modelo);
    const r = pedidos?.find((pedido) => number(pedido.status) === 200);
    const h = instant(r?.time);
    el('last-hour').textContent = panel.requestsFailure ? 'history not updating' : r ? (h === null ? 'no time' : formatTime(h)) : 'none yet';
    const attempt = pedidos?.[0];
    const warning = el('last-attempt');
    warning.hidden = !attempt || attempt === r;
    if (!warning.hidden) {
      warning.textContent = `Latest attempt ${attempt.status === 499 ? 'was cancelled' : 'failed'}${r ? '; showing the last successful one.' : '.'}`;
    }
    const valor = (campo) => number(r?.[campo]);
    const data = [['Decode', valor('tok_s'), 1, 'tok/s'], ['Prefill', valor('prefill_tok_s'), 0, 'tok/s'],
      ['TTFT (prefill)', valor('ttft_ms'), 0, 'ms'], ['Swap setup', valor('setup_ms'), 0, 'ms'],
      ['TTFT (engine)', valor('ttft_with_setup_ms'), 0, 'ms'], ['Output', valor('output'), 0, 'tok']];
    const present = data.filter(([, value]) => value !== null);
    el('request-summary').innerHTML = present.length
      ? present.map(([name, value, decimals, unit]) => `<div><span>${name}</span><strong class="num">${format(value, decimals)}<small>${unit}</small></strong></div>`).join('')
      : '<div class="empty">No completed request yet.</div>';

    const engine = est?.real_engine;
    let residentText;
    if (!engine) {
      residentText = est ? 'No resident (simulated engine)' : '—';
    } else if (engine.resident_pid === null || engine.resident_pid === undefined) {
      residentText = engine.contaminated === true
        ? 'Worker unavailable · held after failure'
        : 'Worker unavailable · PID pending';
    } else {
      const status = engine.contaminated === true
        ? 'held after failure'
        : engine.contaminated === false
          ? 'verified via channel'
          : 'channel not read yet';
      residentText = `PID ${engine.resident_pid} · ${status}`;
    }
    el('resident-weights').textContent = residentText;
    renderCache(est?.prefix_cache, r);
  }

  /**
   * Fill the prefix cache (KV) card.
   * @param {Object|undefined} cache `state.prefix_cache`.
   * @param {Object|undefined} r Last finished request.
   * @returns {void}
   * @llmdoc On: mode, reuse of the last request, nodes of the Radix tree, slots holding a prefix and totals since the load.
   *         Off: "Off" with the reason of the server in the tooltip. Without the block: "—" (the engine does not report it).
   */
  function renderCache(cache, r) {
    const tag = el('cache-tag');
    const main = el('prefix-cache');
    const detail = el('cache-detail');
    el('card-cache').title = cache?.origin ? `Enabled by ${cache.origin}` : cache?.reason || '';
    if (!cache || typeof cache.available !== 'boolean') {
      tag.textContent = '—';
      tag.dataset.level = '';
      main.textContent = 'Not reported by the engine';
      detail.textContent = '';
      return;
    }
    tag.textContent = cache.available ? 'On' : 'Off';
    tag.dataset.level = cache.available ? 'ok' : '';
    if (!cache.available) {
      main.textContent = 'Off in the current profile';
      detail.textContent = 'Every request recomputes the full prompt.';
      return;
    }
    const prompt = number(r?.prompt);
    const reused = number(r?.reused);
    main.innerHTML = r && prompt !== null && reused !== null
      ? `Last request: <span class="num">${format(reused, 0)}</span> of <span class="num">${format(prompt, 0)}</span> prompt tokens reused` +
        (prompt > 0 ? ` <small>(${format((reused / prompt) * 100, 0)}%)</small>` : '')
      : 'Last request: —';
    const parts = [cache.mode === 'slot' ? 'Radix tree, per slot' : cache.mode === 'session' ? 'Session prefix' : 'Prefix reuse'];
    const positions = Array.isArray(cache.positions_per_slot) ? cache.positions_per_slot.map(number) : null;
    if (number(cache.radix_nodes) !== null) parts.push(`${format(number(cache.radix_nodes), 0)} Radix nodes`);
    if (positions) parts.push(`${positions.filter((p) => p > 0).length}/${positions.length} slots holding a prefix`);
    else if (number(cache.saved_position) !== null) parts.push(`${formatTokens(number(cache.saved_position))} tokens stored`);
    if (number(cache.reuses) !== null) {
      parts.push(`${format(number(cache.reuses), 0)} hits · ${formatTokens(number(cache.reused_tokens))} tokens since load`);
    }
    detail.textContent = parts.join(' · ');
  }

  /**
   * Extract the ID and the display name of the live model from the engine state or from the catalog.
   * @param {Object|null} est State of the event stream.
   * @param {Object|null} catalog Catalog of `GET /api/models`.
   * @returns {{id: string, name: string}} ID and name, empty when missing.
   * @llmdoc The state is the truth in real time; the catalog only fills what it lacks.
   */
  function getDashboardLiveModel(est, catalog) {
    const active = est && est.active_model && typeof est.active_model === 'object' ? est.active_model : null;
    const filas = est?.multi_engine === true ? est.loaded_models : null;
    const padrao = String(est?.configured_default_model || '').toLowerCase();
    const rota = filas?.length ? (est.rotaExibida || filas.find((id) => id.toLowerCase() === padrao) || filas[0]) : null;
    const rawId = rota || (active && active.id) || (est && (est.model || est.model_name)) ||
      (catalog && catalog.active_model) || '';
    let id = String(rawId);
    let name = String((est && est.model_name) || (active && active.name) || id);
    if (!id && catalog && Array.isArray(catalog.models)) {
      const catalogModel = catalog.models.find((m) => m.active) || null;
      if (catalogModel && catalogModel.id) {
        id = String(catalogModel.id);
        name = String(catalogModel.name || catalogModel.id);
      }
    }
    return { id, name };
  }

  /**
   * State shown in the top bar and in the summary: the one of the engine or, in a server with several models, the one of the
   * model chosen in this tab.
   * @returns {Object|null} `panel.engineState`, with the fields of the chosen model on top of it.
   * @llmdoc A chosen model that was unloaded gives way to the primary one, and comes back when it is loaded again.
   */
  function shownState() {
    const est = panel.engineState;
    if (est?.multi_engine !== true) return est;
    const principal = getDashboardLiveModel(est, panel.modelCatalog).id;
    const modelo = est.models_state?.[panel.chosenModel] ? panel.chosenModel : principal;
    const own = est.models_state?.[modelo];
    if (!own) return est;
    return {
      ...est,
      ...own,
      rotaExibida: modelo,
      model: modelo,
      active_model: { ...own.active_model, id: modelo },
      prefix_cache: own.prefix_cache,
      real_engine: own.real_engine,
      gdn_mxfp4_mode: own.gdn_mxfp4_mode,
      engine_start: own.engine_start,
      engine_version: own.engine_version,
      active_profile: modelo === principal ? est.active_profile : {
        id: `${own.slots}x${own.max_context}`,
        label: `${own.slots} ${own.slots === 1 ? 'slot' : 'slots'} × ${format(own.max_context, 0)} tokens`,
      },
    };
  }

  /**
   * Tell whether the engine or the connection prevents a switch right now.
   * @param {Object|null} est Live engine state.
   * @returns {boolean} `true` when the dropdowns must stay locked.
   * @llmdoc Unlocked in `idle` and also in `error` without active requests (a switch is the way to recover the engine);
   *         locked without the event stream, with requests running or waiting, and during a start or another switch.
   */
  function engineBusyForSwitch(est) {
    if (!est || connection.state !== 'live') return true;
    if (est.state !== 'idle' && est.state !== 'error') return true;
    if (Number(est.in_flight) > 0 || Number(est.queue) > 0) return true;
    if (est.model_switch && est.model_switch.in_progress) return true;
    if (est.engine_start && est.engine_start.phase === 'starting') return true;
    return false;
  }

  /**
   * Update the model (`#top-model`) and profile (`#top-profile`) dropdowns of the top bar.
   * @returns {void}
   * @llmdoc Without the event stream both show "Offline" and are locked. The model dropdown lists every model, and the
   *         profile one only the profiles of the loaded model (`<model>|<profile>`). With several models on the server, the
   *         model dropdown chooses which loaded model is shown or loads another one, so it needs no switch support and no
   *         idle engine.
   */
  function renderTopSelectors() {
    const modelSelect = panel.modelSelector;
    const profileSelect = panel.profileSelector;
    if (!modelSelect || !profileSelect) return;

    const est = shownState();
    const catalog = panel.modelCatalog;
    const multiEngine = Boolean(est && est.multi_engine === true);
    const online = connection.state === 'live' || Boolean(window.EXAMPLE_APP);
    const models = catalog && Array.isArray(catalog.models) ? catalog.models : [];
    const liveModel = getDashboardLiveModel(est, catalog);
    // With nothing in memory, the state still names the default model; it is not live and must be possible to choose.
    const nothingLoaded = multiEngine && !(est.loaded_models || []).length;
    const liveId = nothingLoaded ? '' : liveModel.id;
    const liveName = nothingLoaded ? 'No model loaded' : liveModel.name;
    const hasSwitchSSE = Boolean(est && est.model_switch && typeof est.model_switch === 'object');
    const modelSwitch = hasSwitchSSE
      ? (est.model_switch.in_progress ? est.model_switch : null)
      : (catalog && catalog.switch && catalog.switch.in_progress ? catalog.switch : null);
    const switching = Boolean(modelSwitch);
    const busy = engineBusyForSwitch(est);
    const canSwitchBase = !window.EXAMPLE_APP && online && !switching && !multiEngine &&
      Boolean(catalog && catalog.switch_enabled) && !busy;
    const canChooseModel = multiEngine ? !window.EXAMPLE_APP && online : canSwitchBase;

    let modelTargets = 0;
    const modelOptions = models.map((item) => {
      const notLoaded = multiEngine && !(est.loaded_models || []).includes(item.id);
      const off = item.available === false && item.id !== liveId;
      if (!off && item.id !== liveId) modelTargets += 1;
      return {
        value: item.id,
        text: item.name + (item.available === false ? ' (unavailable)' : notLoaded ? ' (not loaded)' : ''),
        detail: item.precision || '',
        tooltip: item.description || '',
        off,
      };
    });
    if (liveId && !modelOptions.some((o) => o.value === liveId)) {
      modelOptions.unshift({ value: liveId, text: liveName || liveId, detail: '', tooltip: '', off: false });
    }
    if (!modelOptions.length) {
      modelOptions.push({ value: '', text: online ? (liveName || '—') : 'Offline', detail: '', tooltip: '', off: false });
    }
    modelSelect.setOptions(modelOptions);
    const displayedModel = switching && modelSwitch.model ? modelSwitch.model : liveId;
    modelSelect.setValue(
      online ? displayedModel : '',
      online ? (displayedModel || liveName || '—') : 'Offline'
    );
    const activeCatalogModel = models.find((m) => m.id === liveId) || models.find((m) => m.active) || null;
    const modelHint = !online
      ? 'Disconnected from the engine stream'
      : activeCatalogModel && activeCatalogModel.description
        ? `Active model: ${liveName || liveId}\n${activeCatalogModel.description}`
        : liveId
          ? `Active model: ${liveName || liveId}`
          : nothingLoaded ? 'No model in memory; select one to load it' : 'Active model not reported by the engine';
    modelSelect.setVisualState({
      switching,
      dot: !online || (est && est.state === 'error') ? 'error' : 'default',
      title: modelHint,
    });
    modelSelect.setDisabled(!canChooseModel || modelTargets < 1);

    const live = (est && est.active_profile) || (catalog && catalog.active_profile) || null;
    const liveLabel = (live && (live.label || live.id)) || '';
    const cataloged = !live || !live.id || live.cataloged !== false;
    const baseModelId = liveId || (activeCatalogModel ? activeCatalogModel.id : '');
    const liveValue = baseModelId && live && live.id ? `${baseModelId}${MODEL_PROFILE_SEPARATOR}${live.id}` : '';
    let profileTargets = 0;

    const profileGroups = models.filter((m) => m.id === baseModelId || (!baseModelId && m.active)).map((m) => {
      const profiles = Array.isArray(m.profiles) ? m.profiles : [];
      const options = profiles.map((p) => {
        const value = `${m.id}${MODEL_PROFILE_SEPARATOR}${p.id}`;
        const off = !p.switchable && value !== liveValue;
        if (!off && value !== liveValue) profileTargets += 1;
        return {
          value,
          text: (p.label || p.id) + (p.switchable ? '' : p.on_trial ? ' (in validation)' : ' (not switchable)'),
          detail: '',
          tooltip: `${p.slots} concurrent requests, ${format(p.context, 0)} tokens each`,
          off,
        };
      });
      if (liveValue && !options.some((o) => o.value === liveValue)) {
        options.push({
          value: liveValue,
          text: liveLabel + (cataloged ? '' : ' (not in catalog)'),
          detail: '',
          tooltip: '',
          off: false,
        });
      }
      return { label: '', options };
    }).filter((g) => g.options.length > 0);

    if (!profileGroups.length) {
      profileGroups.push({
        label: '',
        options: [{
          value: liveValue,
          text: online ? (liveLabel || '—') : 'Offline',
          detail: '',
          tooltip: '',
          off: false,
        }],
      });
    }
    profileSelect.setOptions(profileGroups);
    const displayedProfile = switching && modelSwitch.model && modelSwitch.profile
      ? `${modelSwitch.model}${MODEL_PROFILE_SEPARATOR}${modelSwitch.profile}`
      : liveValue;
    profileSelect.setValue(
      online ? displayedProfile : '',
      online ? (liveLabel || '—') : 'Offline'
    );
    const profileHint = !online
      ? 'Disconnected from the engine stream'
      : liveLabel
        ? `Active profile: ${liveLabel} per slot${cataloged ? '' : ' (not declared by any production of this model)'}` +
          (profileTargets ? '\nSelect another profile of this model to switch; the model selector switches models.'
            : '\nNo other switchable profile is registered.')
        : 'Active profile not reported by the engine. Source: active_profile of the state';
    profileSelect.setVisualState({
      cataloged: !online || cataloged,
      switching,
      title: profileHint,
    });
    const canResize = canChooseModel && multiEngine && !nothingLoaded && !engineBusyForSwitch(est);
    profileSelect.setDisabled(!(canSwitchBase || canResize) || profileTargets < 1);
    el('top-memory').hidden = !(multiEngine && liveId);
    el('unload-model').disabled = !canChooseModel;
    el('unload-model').title = `Unload ${liveId} from memory`;
  }

  /**
   * Read `GET /api/models` to fill the dropdowns and the time limit of a switch.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the last catalog (the server may be restarting in a switch). Does nothing with sample data.
   */
  async function loadModelCatalog() {
    if (window.EXAMPLE_APP) return;
    try {
      panel.modelCatalog = await fetchJSON('/api/models');
      window.ModalApp.setDeadline(panel.modelCatalog.switch_timeout_s);
    } catch (error) {
      console.error('Failed to read /api/models', error);
    }
    renderTopSelectors();
    if (panel.modelCatalog && panel.modelCatalog.switch && panel.modelCatalog.switch.in_progress) {
      const promise = window.ModalApp.followSwitch(panel.modelCatalog.switch);
      if (promise) promise.then(loadModelCatalog);
    }
  }

  /**
   * Handle the choice in the model dropdown: show another loaded model, load one that is not in memory, or switch the only
   * one of the server.
   * @param {string} modelId ID of the chosen model.
   * @returns {Promise<void>}
   * @llmdoc With several models, showing a loaded one changes nothing in the server: each request says its own `model`.
   */
  async function chooseModel(modelId) {
    const est = panel.engineState;
    if (!(est && est.multi_engine === true)) {
      requestDashboardSwitch(modelId, null);
      return;
    }
    const loaded = est.loaded_models || [];
    if (loaded.includes(modelId)) {
      panel.chosenModel = modelId;
    } else {
      await changeLoadedModels(() => window.ModalApp.loadModel({ model: modelId, loaded, models: catalogModels() }));
    }
    renderTop();
    renderSummary();
  }

  /**
   * Models of the last `GET /api/models`.
   * @returns {Object[]} Catalog items, empty before the first answer.
   */
  function catalogModels() {
    return (panel.modelCatalog && panel.modelCatalog.models) || [];
  }

  /**
   * Run a dialog that loads, resizes or unloads a model, and read the catalog again after it.
   * @param {function(): Promise<{result: string, model?: string}>} openDialog Opens the dialog.
   * @returns {Promise<void>}
   * @llmdoc Does nothing with another dialog open. A loaded model becomes the one this tab shows.
   */
  async function changeLoadedModels(openDialog) {
    if (window.ModalApp.isOpen()) return;
    const change = await openDialog();
    if (change.model) panel.chosenModel = change.model;
    if (change.result !== 'cancelled') await loadModelCatalog();
  }

  /**
   * Handle the choice in the profile dropdown: resize the shown model, or switch the only one of the server.
   * @param {string} modelId ID of the model.
   * @param {string} profileId ID of the profile (for example `4x65536`).
   * @returns {Promise<void>}
   */
  async function chooseProfile(modelId, profileId) {
    const est = panel.engineState;
    if (!(est && est.multi_engine === true)) {
      requestDashboardSwitch(modelId, profileId);
      return;
    }
    const models = catalogModels();
    const profiles = (models.find((m) => m.id === modelId) || {}).profiles || [];
    const profile = profiles.find((p) => p.id === profileId) || {};
    await changeLoadedModels(() => window.ModalApp.loadModel({
      model: modelId, loaded: est.loaded_models || [], models, profile: profileId, profileLabel: profile.label,
    }));
    renderTop();
    renderSummary();
  }

  /**
   * Ask for a model or profile switch through the shared dialog, which confirms, sends the request and follows it.
   * @param {string} targetModel ID of the chosen model.
   * @param {string|null} [targetProfile=null] ID of the chosen profile (for example `4x65536`), or `null` for the default
   *        one of the model.
   * @returns {Promise<void>}
   * @llmdoc Same route and same dialog as the chat. After the dialog closes, the catalog is read again, so the dropdowns
   *         show what the server really runs.
   */
  async function requestDashboardSwitch(targetModel, targetProfile = null) {
    const est = panel.engineState;
    const catalog = panel.modelCatalog;
    const { id: sourceModel } = getDashboardLiveModel(est, catalog);
    const live = (est && est.active_profile) || (catalog && catalog.active_profile) || null;
    const profile = targetProfile || null;
    const sameModel = Boolean(sourceModel && targetModel === sourceModel);
    const sameProfile = !profile || Boolean(live && live.id === profile);
    if (!targetModel || (sameModel && sameProfile) || window.EXAMPLE_APP ||
        engineBusyForSwitch(est) || window.ModalApp.isOpen()) {
      renderTopSelectors();
      return;
    }
    const models = catalog && Array.isArray(catalog.models) ? catalog.models : [];
    const catalogModel = models.find((m) => m.id === targetModel) || null;
    const targetProfiles = catalogModel && Array.isArray(catalogModel.profiles) ? catalogModel.profiles : [];
    const profileObj = profile
      ? targetProfiles.find((p) => p.id === profile) || null
      : targetProfiles.find((p) => p.default) || null;
    await window.ModalApp.switchModel({
      title: sameModel ? 'Switch profile' : 'Switch model',
      origin: {
        model: sourceModel || null,
        profileLabel: live ? (live.label || live.id || null) : null,
        production: live ? live.production : null,
      },
      target: {
        model: targetModel,
        profile,
        profileLabel: !profile && catalogModel && catalogModel.largest_context_on_switch
          ? 'largest context that fits in memory' : profileObj ? profileObj.label : profile,
        production: profileObj ? profileObj.production : null,
      },
    });
    await loadModelCatalog();
    renderTopSelectors();
  }

  /**
   * Open the progress of a switch in progress that this page did not ask for, and reload the catalog when it ends.
   * @returns {void}
   * @llmdoc Runs on every event. `ModalApp.followSwitch` opens neither over another dialog nor twice for one switch.
   */
  function followRunningSwitch() {
    const est = panel.engineState;
    if (window.EXAMPLE_APP || !est || !est.model_switch) return;
    const inProgressNow = Boolean(est.model_switch.in_progress);
    const finished = Boolean(panel.recentSwitchSSE) && !inProgressNow;
    panel.recentSwitchSSE = inProgressNow;
    if (finished) {
      loadModelCatalog();
      return;
    }
    const promise = window.ModalApp.followSwitch(est.model_switch);
    if (promise) promise.then(loadModelCatalog);
  }

  /**
   * Update the top bar: versions, model, profile, weights mode, state, tok/s and uptime.
   * @returns {void}
   * @llmdoc The engine version is optional in the state; without it, only the one of the HTTP server is shown. The decode rate is the one of the live chart. The weights mode comes from `gdn_mxfp4_mode`; without it, "—".
   */
  function renderTop() {
    const est = shownState();
    const modelo = est?.multi_engine === true ? getDashboardLiveModel(est, panel.modelCatalog).id : null;
    renderTopSelectors();
    if (est && est.server_version) {
      el('versions').textContent = [est.engine_version, `HTTP server ${est.server_version}`].filter(Boolean).join(' · ');
      el('versions').title = est.engine_version ? 'Versions of the loaded engine and of the HTTP server' : 'Version of the HTTP server';
    }
    const weightsMode = el('top-weights-mode');
    const code = est?.gdn_mxfp4_mode;
    const mode = Number.isInteger(code) ? (WEIGHT_MODES[code] || ['Unknown', `Unknown weights mode ${code}`]) : null;
    weightsMode.textContent = mode ? mode[0] : '—';
    weightsMode.title = mode ? mode[1] : 'No data. Source: gdn_mxfp4_mode of the state';
    weightsMode.style.color = Number.isInteger(code) && code !== 0 ? 'var(--highlight)' : '';
    const stateName = est && est.state;
    const topState = el('top-state');
    const modelSwitch = est && est.model_switch && est.model_switch.in_progress ? est.model_switch : null;
    const engineStart = est && est.engine_start ? est.engine_start : null;
    topState.textContent = modelSwitch ? `Switching to ${modelSwitch.model || modelSwitch.production}${modelSwitch.profile_label ? ` · ${modelSwitch.profile_label}` : ''}`
      : engineStart && engineStart.phase === 'starting' ? 'Engine starting'
        : stateName ? (STATE_LABELS[stateName] || stateName) : '—';
    topState.style.color = stateName === 'error' ? 'var(--danger)' : stateName === 'generating' ? 'var(--highlight)' : stateName === 'reading' ? 'var(--series-2)' : '';
    setNumber(el('top-tok'), decodeNow(modelo), 1, SOURCES.live_throughput);
    const uptime = panel.uptime ? panel.uptime.seconds + (Date.now() / 1000 - panel.uptime.receivedAt) : null;
    el('top-uptime').textContent = formatDuration(uptime);
    el('top-uptime').classList.toggle('absent', uptime === null);
    el('top-uptime').title = uptime === null ? 'No data. Source: server, uptime_s in the /api/metrics SSE' : '';
  }

  /**
   * Update the state pills, the progress bar and the caption.
   * @returns {void}
   * @llmdoc Prefill uses the progress of the prompt; decode uses the token progress when the engine reports it, otherwise the
   *         bar is indeterminate. In a batch with more than one busy slot, the caption counts the slots by phase.
   */
  function renderModelState() {
    const est = panel.engineState || {};
    const name = est.state;
    const queue = queueDepth();
    document.querySelectorAll('#pills .pill').forEach((p) => {
      const target = p.dataset.state;
      p.classList.toggle('active', target === name || (target === 'queued' && queue > 0));
    });
    el('queue-pill').textContent = queue > 0 ? `· ${queue}` : '';
    const req = est.current_request || null;
    const sequences = Array.isArray(est.sequences) ? est.sequences : [];
    const progress = req ? number(req.progress) : null;
    const tokens = req ? number(name === 'generating' ? req.output_tokens : req.tokens) : null;
    const bar = el('progress-bar');
    const box = el('progress');
    const progressActive = ['reading', 'generating', 'queued'].includes(name);
    let legend;
    // The track always keeps its place, so the page does not jump between idle and busy.
    box.hidden = false;
    box.dataset.active = progressActive ? 'yes' : 'no';
    box.dataset.indeterminate = 'no';
    if ((name === 'reading' || name === 'generating') && sequences.length > 1) {
      const reading = sequences.filter((s) => s.state === 'admitting' || s.state === 'reading').length;
      box.dataset.indeterminate = 'yes';
      bar.style.width = '0';
      legend = `${sequences.length} of ${number(est.slots) ?? '—'} slots busy · ${reading} prefill · ${sequences.length - reading} decode`;
    } else if (name === 'reading' || name === 'generating') {
      const rate = name === 'generating' ? decodeNow() : null;
      if (progress === null) box.dataset.indeterminate = 'yes';
      bar.style.width = `${Math.round(Math.max(0, Math.min(1, progress ?? 0)) * 100)}%`;
      legend = (name === 'reading' ? 'Prefill' : 'Decode') +
        (tokens !== null ? ` · ${format(tokens, 0)} ${name === 'reading' ? 'prompt tokens' : 'tokens generated'}` : '') +
        (rate !== null ? ` · ${format(rate, 1)} tok/s` : '') +
        (progress !== null ? ` · <span class="num">${format(progress * 100, 0)}%</span>` : '');
    } else if (name === 'queued') {
      bar.style.width = '0';
      legend = est.real_engine?.session === 'preparing' ? 'Preparing the engine swap · weights already resident'
        : `Queued · ${numberHtml(queue, 0, SOURCES.queue)} waiting`;
    } else if (name === 'error') {
      bar.style.width = '0';
      legend = `<span style="color: var(--danger)">${escape(est.real_engine?.last_error?.split('\n')[0].slice(0, 180) || est.message || est.error || 'Engine error')}</span>`;
    } else if (name === 'idle') {
      bar.style.width = '0';
      legend = `Ready${number(est.slots) > 1 ? ` · ${est.slots} slots` : ''}`;
    } else {
      bar.style.width = '0';
      legend = '<span class="absent" title="No data. Source: state in the /api/metrics SSE">no engine state</span>';
    }
    const legendEl = el('progress-legend');
    legendEl.innerHTML = legend;
    legendEl.title = legendEl.textContent || '';
    renderSlotGrid(est, sequences);
  }

  /**
   * Render the strip with every slot of the engine.
   * @param {Object} est Current engine state.
   * @param {Array<Object>} sequences Active requests by slot (`est.sequences`).
   * @returns {void}
   * @llmdoc Each slot shows its fixed color, its state (`Prefill`, `Decode`, `Busy` or `Idle`) and its current rate, or the KV
   *         tokens it still holds. Without the event stream it says "Offline" and shows nothing of the last event as
   *         current. Hidden with a single slot.
   */
  function renderSlotGrid(est, sequences) {
    const grid = document.getElementById('slot-grid');
    if (!grid) return;
    const slotCount = Math.max(0, Math.floor(number(est.slots) ?? 0));
    if (slotCount <= 1) {
      grid.hidden = true;
      grid.innerHTML = '';
      return;
    }
    grid.hidden = false;
    const connected = connection.state === 'live';
    const vagas = mapaDasVagas(est);
    const bySlot = new Map();
    const liveBySlot = new Map();
    if (connected) {
      for (const s of sequences) {
        const idx = indiceDaVaga(s?.slot, vagas);
        if (Number.isInteger(idx) && idx >= 0 && idx < slotCount) bySlot.set(idx, s);
      }
      const liveRequests = Array.isArray(panel.throughput?.requests)
        ? panel.throughput.requests.map((p) => normalizeLiveRequest(p, vagas)) : [];
      for (const p of liveRequests) {
        if (p.active && Number.isInteger(p.slot) && p.slot >= 0 && p.slot < slotCount) liveBySlot.set(p.slot, p);
      }
    }
    const posCache = !connected ? [] : vagas ? Array.from(vagas.values(), (vaga) => vaga.cache)
      : Array.isArray(est.prefix_cache?.positions_per_slot) ? est.prefix_cache.positions_per_slot
        : Array.isArray(est.active_model?.radix_cache?.positions_per_slot) ? est.active_model.radix_cache.positions_per_slot : [];
    const items = [];
    for (let i = 0; i < slotCount; i += 1) {
      const seq = bySlot.get(i) || null;
      const pv = liveBySlot.get(i) || null;
      const cssColor = slotColor(i);
      const kvPos = number(posCache[i]);
      let phase = 'idle';
      let phaseLabel = connected ? 'Idle' : 'Offline';
      let detail = connected
        ? (kvPos !== null && kvPos > 0 ? `${formatTokens(kvPos)} KV cached` : 'empty')
        : 'disconnected';
      if (connected && (seq || pv)) {
        const estSeq = seq?.state || pv?.phase || '';
        const isPrefill = estSeq === 'admitting' || estSeq === 'reading' || estSeq === 'prefill';
        const isDecode = estSeq === 'generating' || estSeq === 'finishing' || estSeq === 'decode';
        if (isPrefill) {
          phase = 'reading';
          phaseLabel = 'Prefill';
        } else if (isDecode) {
          phase = 'generating';
          phaseLabel = 'Decode';
        } else {
          phase = 'preparing';
          phaseLabel = 'Busy';
        }
        const decodeRate = pv ? recentValue(pv.decode, panel.now, 3) : null;
        const prefillRate = pv ? recentValue(pv.prefill, panel.now, 3) : null;
        const outputTok = number(seq?.output_tokens) ?? pv?.decodeTokens;
        const promptTok = number(seq?.tokens) ?? pv?.prefillTokens;
        const parts = [];
        if (isPrefill) {
          if (prefillRate !== null) parts.push(`${format(prefillRate, 0)} tok/s`);
          if (promptTok !== null && promptTok > 0) parts.push(`${formatTokens(promptTok)} prompt`);
        } else if (isDecode) {
          if (decodeRate !== null) parts.push(`${format(decodeRate, 1)} tok/s`);
          if (outputTok !== null && outputTok > 0) parts.push(`${format(outputTok, 0)} out`);
          else if (promptTok !== null && promptTok > 0) parts.push(`${formatTokens(promptTok)} prompt`);
        } else {
          if (promptTok !== null && promptTok > 0) parts.push(`${formatTokens(promptTok)} prompt`);
        }
        detail = parts.length
          ? parts.join(' · ')
          : (kvPos !== null && kvPos > 0 ? `${formatTokens(kvPos)} KV cached` : 'active');
      }
      items.push(
        `<div class="slot-item" data-slot="${i}" data-phase="${phase}" style="--slot-color: ${escape(cssColor)}">` +
          `<span class="slot-dot" aria-hidden="true"></span>` +
          `<span class="slot-name">Slot ${i + 1}</span>` +
          `<span class="slot-phase">${phaseLabel}</span>` +
          `<span class="slot-detail num" title="${escape(detail)}">${escape(detail)}</span>` +
        '</div>'
      );
    }
    grid.innerHTML = items.join('');
  }

  /**
   * Update value, secondary text and sparkline of each hardware card, hiding the ones without a sample.
   * @returns {void}
   * @llmdoc The section title lists the hidden cards, with the reason of the collector (`system_sources[].reason`) in the
   *         tooltip. GPU memory adds the dedicated and the shared counters and needs both; a collector that does not cover
   *         the shared one shows the dedicated memory, with the total when there is one.
   */
  function renderCards() {
    const hiddenCards = [];
    for (const c of CARDS) {
      const card = el(`card-${c.id}`);
      const valueEl = card.querySelector('[data-role="value"]');
      const secondary = card.querySelector('[data-role="secondary"]');
      const main = c.type === 'memory' ? 'gpu_mem_dedicated_gb' : c.main;
      const withoutShared = c.type === 'memory' && !Number.isFinite(last('gpu_mem_shared_gb')) &&
        !('gpu_mem_shared_gb' in panel.systemSources);
      const available = c.type === 'memory' && !withoutShared
        ? Number.isFinite(last(main)) && Number.isFinite(last('gpu_mem_shared_gb'))
        : Number.isFinite(last(main));
      card.hidden = !available;
      if (!available) {
        const missing = c.type === 'memory' && Number.isFinite(last(main)) ? 'gpu_mem_shared_gb' : main;
        hiddenCards.push({ title: c.title, reason: panel.systemSources[missing]?.reason || 'no recent sample' });
        continue;
      }
      if (withoutShared) {
        setNumber(valueEl, last(main), 1, SOURCES.gpu_mem_dedicated_gb);
        const total = last('gpu_mem_total_gb');
        secondary.innerHTML = Number.isFinite(total) ? `of ${numberHtml(total, 0, SOURCES.gpu_mem_total_gb)}` : '';
      } else if (c.type === 'memory') {
        const dedicated = last('gpu_mem_dedicated_gb');
        const shared = last('gpu_mem_shared_gb');
        setNumber(valueEl, dedicated + shared, 1, `${SOURCES.gpu_mem_dedicated_gb}; ${SOURCES.gpu_mem_shared_gb}`);
        secondary.innerHTML = `ded ${numberHtml(dedicated, 1, SOURCES.gpu_mem_dedicated_gb)} · sh ${numberHtml(shared, 1, SOURCES.gpu_mem_shared_gb)}`;
      } else {
        const v = last(c.main);
        setNumber(valueEl, v, c.decimals, SOURCES[c.main]);
        secondary.innerHTML = (c.secondary || []).map((s) =>
          `${escape(s.label)} ${numberHtml(last(s.name), s.decimals, SOURCES[s.name])}${s.label === 'of' ? '' : ` ${escape(s.unit)}`}`).join(' · ');
      }
      Charts.drawSparkline(card.querySelector('[data-role="spark"]'), c.series.map((s) => ({
        points: series(s.name), color: Charts.color(s.color), fill: s.fill,
      })), {
        now: panel.now, windowS: SPARK_WINDOW_S, min: c.min, max: c.max, fixedMax: c.fixedMax,
      });
    }
    const note = el('hidden-hardware');
    if (connection.state !== 'live') {
      note.textContent = 'telemetry disconnected';
      note.title = '';
    } else {
      note.textContent = hiddenCards.length ? `hidden, no data: ${hiddenCards.map((e) => e.title).join(', ')}` : '';
      note.title = hiddenCards.map((e) => `${e.title}: ${e.reason}`).join('\n');
    }
  }

  /**
   * Update the values of the advanced groups.
   * @returns {void}
   * @llmdoc Runs only in the advanced mode; the groups are hidden in the basic one.
   */
  function renderGroups() {
    GROUPS.forEach((g, gi) => g.lines.forEach((l, li) => {
      setNumber(el(`group-${gi}-${li}`), l.get(), l.decimals, l.source);
      el(`group-${gi}-${li}-u`).textContent = typeof l.unit === 'function' ? l.unit() : l.unit;
    }));
  }

  /**
   * Draw the context arc and the "used of maximum" text.
   * @returns {void}
   * @llmdoc Uses `state.context_used` and `max_context`; without them, "—" and an empty track.
   */
  function renderContext() {
    const est = panel.engineState || {};
    const used = number(est.context_used) ?? last('context_used');
    const maximum = number(est.max_context);
    const fraction = used !== null && maximum ? used / maximum : null;
    Charts.drawArc(el('context-arc'), fraction);
    setNumber(el('context-pct'), fraction === null ? null : fraction * 100, 1, 'engine: state.context_used and max_context');
    el('context-detail').innerHTML = `${numberHtml(used, 0, SOURCES.context_used)} of ${numberHtml(maximum, 0, 'engine: state.max_context')}`;
  }

  /**
   * Draw the throughput of finished requests over the chosen window.
   * @returns {void}
   * @llmdoc Two panels over one time axis, prefill above decode, each with its own scale; a hole above 2.5 buckets becomes a
   *         gap. Keeps the geometry for the tooltip.
   */
  function renderThroughput() {
    const empty = el('empty-throughput');
    const h = panel.history;
    const canvas = el('throughput-chart');
    const panels = (prefill, decode) => [
      { title: 'Prefill tok/s', series: [{ points: prefill, color: Charts.color('--series-2'), fill: true }] },
      { title: 'Decode tok/s', series: [{ points: decode, color: Charts.color('--series-1'), fill: true }] },
    ];
    if (!h) {
      empty.style.display = 'grid';
      empty.textContent = panel.historyFailure ? `Failed to read /api/history: ${panel.historyFailure}` : 'Loading history…';
      Charts.drawPanels(canvas, {
        start: panel.now - RANGE_DURATION_S[panel.range], end: panel.now,
        gapS: HISTORY_BUCKET_S[panel.range] * 2.5, panels: panels([], []),
      });
      panel.throughputGeometry = null;
      return;
    }
    const decode = h.series.decode_tok_s || [];
    const prefill = h.series.prefill_tok_s || [];
    const hasData = decode.some((p) => Number.isFinite(p.v)) || prefill.some((p) => Number.isFinite(p.v));
    empty.style.display = hasData && !panel.historyFailure ? 'none' : 'grid';
    empty.classList.toggle('over-data', hasData);
    empty.textContent = !panel.historyFailure ? 'No decode or prefill history in this window.'
      : `Failed to read /api/history: ${panel.historyFailure}${hasData ? '. The chart stopped at the last data read.' : ''}`;
    panel.throughputGeometry = Charts.drawPanels(canvas, {
      start: h.start, end: h.end, gapS: h.bucketS * 2.5, highlightT: panel.throughputHighlight,
      panels: panels(prefill, decode),
    });
  }

  /**
   * Fill the table of the history with the same buckets as the chart.
   * @returns {void}
   * @llmdoc A series missing in a bucket stays empty; the time is the start of the bucket.
   */
  function renderThroughputData() {
    const series = panel.history?.series || {};
    const decode = new Map((series.decode_tok_s || []).map(({ t, v }) => [t, v]));
    const prefill = new Map((series.prefill_tok_s || []).map(({ t, v }) => [t, v]));
    const times = [...new Set([...decode.keys(), ...prefill.keys()])].sort((a, b) => b - a);
    el('throughput-data').innerHTML = times.map((t) => `<tr><td>${new Date(t * 1000).toLocaleString(LANGUAGE, { hour12: false })}</td>` +
      `<td>${format(decode.get(t), 1)}</td><td>${format(prefill.get(t), 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data in this window.</td></tr>';
  }

  /**
   * Fill the table of recent requests.
   * @returns {void}
   * @llmdoc The prefill rate is the `prefill_tok_s` the engine measured (computed tokens only). Without it the cell shows "—"
   *         with the source; it is never derived from the TTFT.
   */
  function renderRequests() {
    const body = el('requests-table');
    const list = panel.requests;
    el('requests-count').textContent = list ? String(list.length) : '—';
    if (!list) {
      body.innerHTML = `<tr><td colspan="10" class="empty-table">${panel.requestsFailure ? `Failed to read /api/requests: ${escape(panel.requestsFailure)}` : 'Waiting for /api/requests…'}</td></tr>`;
      return;
    }
    if (!list.length) {
      body.innerHTML = '<tr><td colspan="10" class="empty-table">No requests recorded yet.</td></tr>';
    } else {
      const source = 'registry: /api/requests';
      body.innerHTML = list.map((r) => {
        const t = instant(r.time);
        const status = r.status;
        const statusClass = Number(status) === 200 ? 'ok' : (Number(status) >= 400 ? 'error' : 'other');
        const mtp = asPercent(number(r.mtp_acceptance));
        const duration = number(r.duration_ms);
        const ttft = number(r.ttft_ms);
        return `<tr>
          <td class="num">${t === null ? '—' : formatTime(t)}</td>
          <td><span class="status ${statusClass}">${escape(status ?? '—')}</span></td>
          <td>${numberHtml(number(r.prompt), 0, source)}</td>
          <td>${numberHtml(number(r.reused), 0, source)}</td>
          <td>${numberHtml(number(r.output), 0, source)}</td>
          <td>${numberHtml(number(r.prefill_tok_s), 0, SOURCES.request_prefill_tok_s)}</td>
          <td>${numberHtml(number(r.tok_s), 1, source)}</td>
          <td>${numberHtml(ttft, 0, source)}${ttft === null ? '' : ' ms'}</td>
          <td>${numberHtml(mtp, 0, source)}${Number.isFinite(mtp) ? '%' : ''}</td>
          <td>${numberHtml(duration === null ? null : duration / 1000, 2, source)}${duration === null ? '' : ' s'}</td>
        </tr>`;
      }).join('');
    }
  }

  /**
   * Pick the token mix of a window.
   * @param {Object|null} ratio `token_ratio` of the event stream.
   * @param {string} range `hour`, `day` or `load`.
   * @returns {Object|null} Block `{generated, new_prefill, cached}`, or null.
   * @llmdoc The internal window names match the `data-ratio` of the buttons.
   */
  function ratioBlock(ratio, range) {
    if (!ratio) return null;
    const keys = { hour: 'last_hour', day: 'last_24h', load: 'since_load' };
    return ratio[keys[range]] || null;
  }

  /**
   * Draw the split bar and the legend of the token mix.
   * @returns {void}
   * @llmdoc Generated, computed prefill and prefill from the cache, with the count and the share of each.
   */
  function renderRatio() {
    const block = ratioBlock(panel.ratio, panel.ratioRange);
    const parts = [
      { name: 'Generated', value: number(block && block.generated), color: '--series-1' },
      { name: 'Prefill computed', value: number(block && block.new_prefill), color: '--series-2' },
      { name: 'Prefill from cache', value: number(block && block.cached), color: '--series-3' },
    ];
    const total = parts.every((p) => p.value !== null) ? parts.reduce((s, p) => s + p.value, 0) : null;
    const source = 'registry: token_ratio in the /api/metrics SSE';
    el('ratio-bar').innerHTML = total ? parts.map((p) => `<span style="width:${(p.value / total) * 100}%; background: var(${p.color})" title="${p.name}: ${format(p.value, 0)}"></span>`).join('') : '';
    el('ratio-bar').title = block ? '' : `No data. Source: ${source}`;
    el('ratio-legend').innerHTML = parts.map((p) => `<div><span><i style="background: var(${p.color})"></i>${p.name}</span>
      <span>${Number.isFinite(p.value) ? `<span class="num">${formatTokens(p.value)}</span>` : numberHtml(null, 0, source)}
      <span class="unit">${total ? format((p.value / total) * 100, 1) + '%' : ''}</span></span></div>`).join('');
  }

  /**
   * Fill size, request retention and measured growth of the history storage.
   * @returns {void}
   * @llmdoc Uses only what the registry measured, without estimating a future size from the retention.
   */
  function renderStorage() {
    const a = panel.storage || {};
    const source = 'registry: snapshot.storage in the /api/metrics SSE';
    const size = number(a.bytes);
    const retentionSeconds = number(a.retention_s?.requests);
    const retention = retentionSeconds === null ? null : retentionSeconds / 86400;
    const growth = number(a.growth_bytes_per_day);
    const line = (label, text, absent) => `<li><span class="label">${label}</span><span class="value num ${absent ? 'absent' : ''}" ${absent ? `title="No data. Source: ${source}"` : ''}>${text}</span></li>`;
    el('storage').innerHTML =
      line('Size', formatBytes(size), size === null) +
      line('Request retention', retention === null ? '—' : `${format(retention, 0)} days`, retention === null) +
      line('Observed growth', growth === null ? '—' : `${formatBytes(growth)}/day`, growth === null);
  }

  /**
   * List the recent alerts, newest first.
   * @returns {void}
   * @llmdoc The alerts live only in the browser (last 30).
   */
  function renderAlerts() {
    el('alerts-count').textContent = String(panel.alerts.length);
    el('alerts').innerHTML = panel.alerts.length
      ? panel.alerts.map((a) => `<li data-level="${a.level}"><span>${a.level === 'danger' ? '⛔' : '⚠'}</span><span>${escape(a.text)}</span>
          <span class="when num">${formatTime(a.when)}</span></li>`).join('')
      : '<li class="empty">No alerts.</li>';
  }

  /**
   * Redraw everything that depends on the event stream.
   * @returns {void}
   * @llmdoc Runs on every event and on theme, mode and size changes. The live chart comes before the top bar and the state
   *         strip, which read its decode rate.
   */
  function renderLive() {
    renderLivePanel();
    renderTop();
    renderModelState();
    renderSummary();
    renderCards();
    if (document.documentElement.dataset.mode === 'advanced') renderGroups();
    renderContext();
    renderRatio();
    renderStorage();
  }

  /**
   * Redraw every block, including the ones that depend on history and requests.
   * @returns {void}
   * @llmdoc A theme or mode change needs a full redraw of the canvases.
   */
  function renderAll() {
    renderLive();
    renderThroughput();
    renderRequests();
    renderAlerts();
  }

  /* ---------------- Alerts ---------------- */

  /**
   * Record an alert, or renew the one with the same key from the last 2 minutes.
   * @param {string} key Identity of the alert (for example `request-error-<id>`).
   * @param {'warning'|'danger'} level Severity.
   * @param {string} text Message.
   * @returns {void}
   * @llmdoc Keeps the same alert from filling the list every second.
   */
  function warnAbout(key, level, text) {
    const now = Date.now() / 1000;
    const existing = panel.alerts.find((a) => a.key === key && now - a.when < 120);
    if (existing) {
      existing.text = text;
      existing.when = now;
      if (level === 'danger') existing.level = 'danger';
    } else {
      panel.alerts.unshift({ key, level, text, when: now });
      panel.alerts.length = Math.min(panel.alerts.length, 30);
    }
    renderAlerts();
  }

  /**
   * Raise the alert that depends on the live event: engine in error.
   * @param {string|undefined} previousState Engine state in the previous event.
   * @returns {void}
   * @llmdoc Alerts once, on the change to `error`.
   */
  function evaluateAlerts(previousState) {
    const est = panel.engineState;
    if (est && est.state === 'error' && previousState !== 'error') {
      warnAbout(`engine-error-${Date.now()}`, 'danger', `Engine error: ${est.message || est.error || 'state "error" without a message'}.`);
    }
  }

  /**
   * Evaluate the new requests: decode rate far below the median of the previous ones, and failed requests.
   * @param {Array<Object>} list New list of `/api/requests`, newest first.
   * @returns {void}
   * @llmdoc The first load only remembers what is there. A drop means less than 75% of the median of at least 5 previous
   *         requests.
   */
  function evaluateNewRequests(list) {
    const key = (r) => String(r.id ?? `${r.time}|${r.prompt}|${r.output}`);
    if (!panel.seen) {
      panel.seen = new Set(list.map(key));
      return;
    }
    const newRequests = list.filter((r) => !panel.seen.has(key(r)));
    for (const r of newRequests.reverse()) {
      panel.seen.add(key(r));
      if (Number(r.status) >= 400) {
        warnAbout(`request-error-${key(r)}`, 'danger', `Request ended with status ${r.status}.`);
        continue;
      }
      const tok = number(r.tok_s);
      const earlier = list.filter((x) => x !== r && panel.seen.has(key(x)))
        .map((x) => number(x.tok_s)).filter(Number.isFinite).sort((a, b) => a - b);
      if (tok === null || earlier.length < 5) continue;
      const median = earlier[Math.floor(earlier.length / 2)];
      if (tok < median * 0.75) {
        warnAbout(`drop-${key(r)}`, 'warning', `Decode dropped to ${format(tok, 1)} tok/s, ${format((1 - tok / median) * 100, 0)}% below the ${format(median, 1)} tok/s median.`);
      }
    }
  }

  /* ---------------- Data ---------------- */

  /**
   * Process one event: normalize, extend the local series and redraw.
   * @param {Object} data `{snapshot, state, token_ratio, uptime_s, system_sources, live_throughput}`.
   * @returns {void}
   * @llmdoc Also reloads the catalog when the live model changes, and the requests when a generation ends.
   */
  function processPacket(data) {
    const snapshot = data.snapshot ?? {};
    const now = instant(snapshot.now) ?? Date.now() / 1000;
    panel.now = now;
    panel.systemSources = data.system_sources || {};
    panel.throughput = data.live_throughput && typeof data.live_throughput === 'object' ? data.live_throughput : null;
    const metrics = normalizeSnapshot(snapshot);
    panel.aggregates = snapshot.aggregates && typeof snapshot.aggregates === 'object' ? snapshot.aggregates : {};
    const previousState = panel.engineState && panel.engineState.state;
    const previousModel = panel.engineState ? getDashboardLiveModel(panel.engineState, null).id : '';
    panel.engineState = data.state && typeof data.state === 'object' ? data.state : null;
    panel.lastValues = {};
    panel.serverSeries = {};
    for (const [name, m] of Object.entries(metrics)) {
      const source = panel.systemSources[name];
      panel.lastValues[name] = source?.available === false || (m.measuredAt != null && now - m.measuredAt > 4)
        ? null : m.value;
      panel.serverSeries[name] = m.series;
    }
    for (const name of Object.keys(SOURCES)) {
      const list = panel.localSeries[name] || (panel.localSeries[name] = []);
      if (name in panel.lastValues && !(name in panel.systemSources) && metrics[name].measuredAt == null) {
        list.push({ t: now, v: panel.lastValues[name] });
      }
      while (list.length && list[0].t < now - SPARK_WINDOW_S - 2) list.shift();
    }

    const est = panel.engineState || {};
    const uptime = number(data.uptime_s);
    panel.uptime = uptime !== null ? { seconds: uptime, receivedAt: Date.now() / 1000 } : null;
    if (data.token_ratio) panel.ratio = data.token_ratio;
    if (snapshot.storage) panel.storage = snapshot.storage;

    renderLive();
    followRunningSwitch();
    const liveModel = getDashboardLiveModel(est, null).id;
    if (previousModel && liveModel && liveModel !== previousModel) loadModelCatalog();
    evaluateAlerts(previousState);
    if ((previousState === 'generating' || previousState === 'reading') && est.state !== previousState && est.state !== 'generating') {
      loadRequests();
    }
  }

  /**
   * Convert the answer of `/api/history` into series by name, with the window and the bucket size.
   * @param {Object} raw `{name: [[bucket start, mean, maximum]]}`.
   * @param {string} range Window that was asked.
   * @returns {{series: Object<string, Array>, start: number, end: number, bucketS: number}} Normalized history.
   * @llmdoc The bucket size is fixed per window, on the server and in `HISTORY_BUCKET_S`.
   */
  function normalizeHistory(raw, range) {
    const series = {};
    for (const [name, list] of Object.entries(raw || {})) series[name] = normalizeSeries(list);
    const end = Date.now() / 1000;
    return { series, start: end - RANGE_DURATION_S[range], end, bucketS: HISTORY_BUCKET_S[range] };
  }

  /**
   * Read JSON from a server route.
   * @param {string} url Absolute path.
   * @returns {Promise<*>} Decoded body.
   * @throws {Error} Status outside 2xx, or a body that is not JSON.
   * @llmdoc The caller shows the failure in its own block.
   */
  async function fetchJSON(url) {
    const answer = await window.SessionApp.fetch(url, { cache: 'no-store' });
    if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
    return answer.json();
  }

  /**
   * Load the history of the current window and redraw its chart.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the last valid history and shows the reason over the chart.
   */
  async function loadHistory() {
    const range = panel.range;
    panel.historyLoadedAt = Date.now() / 1000;
    try {
      const raw = await fetchJSON(`/api/history?window=${encodeURIComponent(range)}`);
      if (range !== panel.range) return;
      panel.history = normalizeHistory(raw, range);
      panel.historyFailure = null;
    } catch (error) {
      panel.historyFailure = error.message;
      console.error('Failed to read /api/history', error);
    }
    renderThroughput();
    renderThroughputData();
  }

  /**
   * Load the recent requests, evaluate the alerts and redraw the table.
   * @returns {Promise<void>}
   * @llmdoc Sorted from the newest to the oldest.
   */
  async function loadRequests() {
    try {
      const list = await fetchJSON('/api/requests');
      if (!Array.isArray(list)) throw new Error('response without a request list');
      list.sort((a, b) => (instant(b.time) ?? 0) - (instant(a.time) ?? 0));
      evaluateNewRequests(list);
      panel.requests = list;
      panel.requestsFailure = null;
    } catch (error) {
      panel.requestsFailure = error.message;
      console.error('Failed to read /api/requests', error);
    }
    renderRequests();
    renderSummary();
    if (document.documentElement.dataset.mode === 'advanced') renderGroups();
  }

  /* ---------------- Event stream ---------------- */

  /**
   * Update the connection indicator of the top bar.
   * @param {'live'|'reconnecting'|'disconnected'} state Connection state.
   * @param {string} text Displayed text.
   * @returns {void}
   * @llmdoc "Live" only shows when an event arrived less than 4 s ago.
   */
  function showConnection(state, text) {
    const lostStream = connection.state === 'live' && state !== 'live';
    connection.state = state;
    el('connection').dataset.connection = state;
    el('connection-text').textContent = text;
    if (lostStream) renderLive();
  }

  /**
   * Handle the text of one event.
   * @param {string} text `data` field.
   * @returns {void}
   * @llmdoc Invalid JSON goes to the console and does not close the connection.
   */
  function receiveEvent(text) {
    let data;
    try {
      data = JSON.parse(text);
    } catch (error) {
      console.error('Invalid SSE packet on /api/metrics', error, text);
      return;
    }
    connection.lastMessage = Date.now();
    connection.attempts = 0;
    if (connection.state !== 'live') showConnection('live', 'Live');
    processPacket(data);
  }

  /**
   * Open, or reopen, the `EventSource` of `/api/metrics`.
   * @returns {void}
   * @llmdoc Closes the previous connection; an error schedules a new attempt. An `EventSource` does not reveal the HTTP status,
   *         so an expired session is found by the periodic requests, which go through `SessionApp.fetch`.
   */
  function connect() {
    if (connection.source) connection.source.close();
    clearTimeout(connection.reconnect);
    const source = new EventSource('/api/metrics');
    connection.source = source;
    connection.lastMessage = Date.now();
    source.onmessage = (e) => receiveEvent(e.data);
    source.addEventListener('metrics', (e) => receiveEvent(e.data));
    source.onerror = () => {
      if (connection.source !== source) return;
      source.close();
      connection.source = null;
      scheduleReconnect();
    };
  }

  /**
   * Schedule a new connection attempt, after 1, 2, 4, 8 and then 10 s.
   * @returns {void}
   * @llmdoc Shows "Reconnecting in N s" in the indicator.
   */
  function scheduleReconnect() {
    clearTimeout(connection.reconnect);
    const wait = Math.min(10000, 1000 * 2 ** connection.attempts);
    connection.attempts += 1;
    showConnection(connection.attempts > 4 ? 'disconnected' : 'reconnecting', `Reconnecting in ${Math.round(wait / 1000)} s`);
    connection.reconnect = setTimeout(connect, wait);
  }

  /**
   * Watch for silence: 4 s without an event marks a delay, 8 s forces a new connection.
   * @returns {void}
   * @llmdoc Runs every second and also moves the uptime clock between events.
   */
  function watch() {
    const silence = (Date.now() - connection.lastMessage) / 1000;
    if (connection.source && silence > 8) {
      connection.source.close();
      connection.source = null;
      scheduleReconnect();
    } else if (connection.source && silence > 4 && connection.state === 'live') {
      showConnection('reconnecting', `No data for ${Math.round(silence)} s`);
    }
    renderTop();
  }

  /* ---------------- Interaction ---------------- */

  /**
   * Apply the basic or advanced mode, save the choice and redraw.
   * @param {'basic'|'advanced'} mode Chosen mode.
   * @returns {void}
   * @llmdoc The CSS hides `.advanced-only` in the basic mode; canvases that come back need a redraw.
   */
  function applyMode(mode) {
    document.documentElement.dataset.mode = mode;
    try { localStorage.setItem(window.SessionApp.key('mode'), mode); } catch (e) { /* no local storage: valid only in this tab */ }
    document.querySelectorAll('[data-mode-button]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.modeButton === mode)));
    renderAll();
  }

  /**
   * Toggle between the dark and the light theme, save the choice and redraw the charts.
   * @returns {void}
   * @llmdoc The canvas colors come from the CSS variables, read again in the redraw.
   */
  function toggleTheme() {
    const nextTheme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = nextTheme;
    try { localStorage.setItem(window.SessionApp.key('theme'), nextTheme); } catch (e) { /* no local storage: valid only in this tab */ }
    renderAll();
  }

  /**
   * Mark the active button of a toggle group.
   * @param {string} groupSelector Selector of the group.
   * @param {string} attribute Name of the `data-*` attribute (in the camelCase of dataset).
   * @param {string} value Active value.
   * @returns {void}
   * @llmdoc Windows of the history and of the token mix.
   */
  function markActive(groupSelector, attribute, value) {
    document.querySelectorAll(`${groupSelector} button`).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset[attribute] === value)));
  }

  /**
   * Show the tooltip of the history chart at the point closest to the mouse.
   * @param {MouseEvent} event Mouse movement over the canvas.
   * @returns {void}
   * @llmdoc Reads the geometry kept by `renderThroughput` and shows time, decode and prefill of the bucket.
   */
  function showThroughputTooltip(event) {
    const g = panel.throughputGeometry;
    const h = panel.history;
    const tooltip = el('throughput-tooltip');
    if (!g || !h) { tooltip.style.display = 'none'; return; }
    const box = event.currentTarget.getBoundingClientRect();
    const mouseX = event.clientX - box.left;
    if (mouseX < g.area.left || mouseX > g.area.dir) { hideThroughputTooltip(); return; }
    const t = g.start + ((mouseX - g.area.left) / (g.area.dir - g.area.left)) * (g.end - g.start);
    // Same cut as the drawing: a bucket outside the window is not in the chart, so it is not in the tooltip.
    const next = (list) => Charts.pointsInWindow(list || [], g.start, g.end)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const pd = next(h.series.decode_tok_s);
    const pp = next(h.series.prefill_tok_s);
    const ref = pp && (!pd || Math.abs(pp.t - t) < Math.abs(pd.t - t)) ? pp : pd;
    if (!ref || Math.abs(ref.t - t) > h.bucketS * 1.5) { hideThroughputTooltip(); return; }
    if (panel.throughputHighlight !== ref.t) {
      panel.throughputHighlight = ref.t;
      throughputFrame.schedule();
    }
    const when = new Date(ref.t * 1000);
    showTooltipHtml(tooltip, `<div class="num" style="color: var(--text-3)">${when.toLocaleDateString(LANGUAGE)} ${when.toLocaleTimeString(LANGUAGE, { hour: '2-digit', minute: '2-digit', hour12: false })}</div>
      <div><span style="color: var(--series-1)">●</span> decode ${numberHtml(pd && Math.abs(pd.t - ref.t) < 1 ? pd.v : null, 1, SOURCES.decode_tok_s)} tok/s</div>
      <div><span style="color: var(--series-2)">●</span> prefill ${numberHtml(pp && Math.abs(pp.t - ref.t) < 1 ? pp.v : null, 0, SOURCES.prefill_tok_s)} tok/s</div>`);
    const x = g.x(ref.t);
    tooltip.style.left = `${Math.min(x + 12, box.width - tooltip.offsetWidth - 4)}px`;
    tooltip.style.top = '12px';
  }

  /**
   * Hide the tooltip of the history chart and its guide line.
   * @returns {void}
   * @llmdoc Mouse leaving the canvas.
   */
  function hideThroughputTooltip() {
    el('throughput-tooltip').style.display = 'none';
    throughputFrame.cancel();
    if (panel.throughputHighlight !== null) {
      panel.throughputHighlight = null;
      renderThroughput();
    }
  }

  /**
   * Bind the controls, build the blocks, open the event stream and schedule the periodic reads.
   * @returns {void}
   * @llmdoc Entry point. The history reloads every 15 s in the short windows and every 60 s in the long ones, the requests
   *         every 5 s and after each generation, and the catalog every 15 s.
   */
  function start() {
    buildCards();
    buildGroups();
    panel.range = (() => { try { return localStorage.getItem(window.SessionApp.key('range')) || '1h'; } catch (e) { return '1h'; } })();
    if (!RANGE_DURATION_S[panel.range]) panel.range = '1h';
    markActive('#throughput-ranges', 'range', panel.range);
    markActive('#ratio-ranges', 'ratio', panel.ratioRange);
    document.querySelectorAll('[data-mode-button]').forEach((b) => b.addEventListener('click', () => applyMode(b.dataset.modeButton)));
    el('theme-button').addEventListener('click', toggleTheme);
    panel.modelSelector = window.SelectorApp.create(el('top-model'), {
      ariaLabel: 'Active model (select to switch)',
      withDot: true,
      emptyText: '—',
      menuMinWidth: 240,
      onChoose: chooseModel,
    });
    panel.profileSelector = window.SelectorApp.create(el('top-profile'), {
      ariaLabel: 'Slots and context profile (select to switch)',
      withDot: false,
      emptyText: '—',
      menuMinWidth: 260,
      onChoose: (chosen) => {
        const pos = chosen.indexOf(MODEL_PROFILE_SEPARATOR);
        if (pos > 0) chooseProfile(chosen.slice(0, pos), chosen.slice(pos + 1));
      },
    });
    el('unload-model').addEventListener('click', async () => {
      const shown = getDashboardLiveModel(shownState(), panel.modelCatalog).id;
      await changeLoadedModels(() => window.ModalApp.unloadModel(shown));
      renderTop();
      renderSummary();
    });
    renderTopSelectors();
    document.querySelectorAll('#throughput-ranges button').forEach((b) => b.addEventListener('click', () => {
      panel.range = b.dataset.range;
      try { localStorage.setItem(window.SessionApp.key('range'), panel.range); } catch (e) { /* valid only in this tab */ }
      markActive('#throughput-ranges', 'range', panel.range);
      panel.history = null;
      renderThroughput();
      loadHistory();
    }));
    document.querySelectorAll('#ratio-ranges button').forEach((b) => b.addEventListener('click', () => {
      panel.ratioRange = b.dataset.ratio;
      markActive('#ratio-ranges', 'ratio', panel.ratioRange);
      renderRatio();
    }));
    const throughputCanvas = el('throughput-chart');
    throughputCanvas.addEventListener('mousemove', showThroughputTooltip);
    throughputCanvas.addEventListener('mouseleave', hideThroughputTooltip);
    const canvasPrefill = el('live-chart-prefill');
    canvasPrefill.addEventListener('mousemove', (e) => moveLiveMouse('prefill', e));
    canvasPrefill.addEventListener('mouseleave', leaveLiveMouse);
    const canvasDecode = el('live-chart-decode');
    canvasDecode.addEventListener('mousemove', (e) => moveLiveMouse('decode', e));
    canvasDecode.addEventListener('mouseleave', leaveLiveMouse);
    el('live-data').closest('details').addEventListener('toggle', renderLiveData);
    let wait = null;
    window.addEventListener('resize', () => { clearTimeout(wait); wait = setTimeout(renderAll, 120); });
    if (window.EXAMPLE_APP) el('source-footer').textContent = 'sample data (simulated in the browser)';

    applyMode(document.documentElement.dataset.mode === 'advanced' ? 'advanced' : 'basic');
    connect();
    setInterval(watch, 1000);
    loadHistory();
    loadRequests();
    setInterval(loadRequests, 5000);
    loadModelCatalog();
    setInterval(loadModelCatalog, 15000);
    setInterval(() => {
      const period = RANGE_DURATION_S[panel.range] <= 3600 ? 15 : 60;
      if (Date.now() / 1000 - panel.historyLoadedAt >= period - 1) loadHistory();
    }, 15000);
  }

  start();
})();
