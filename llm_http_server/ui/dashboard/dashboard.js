/**
 * @file Logic of the engine dashboard: event stream, data normalization and drawing of every block.
 *
 * Responsibilities:
 * - Subscribe to `GET /api/metricas` (one event per second with `snapshot`, `state` and `live_throughput`), reconnect with
 *   a growing delay and keep the "Live" indicator.
 * - Read `GET /api/historico?janela=`, `GET /api/requisicoes` and `GET /api/modelos` periodically.
 * - Fill the top bar, state strip, live chart of prefill and decode per second (per request and, in a batch, per slot and
 *   in total), last request, resident weights, prefix cache, hardware cards (hidden without data), advanced groups,
 *   history chart, context arc, request table, token mix, storage and alerts.
 * - Show a missing metric as "—" with its source in the tooltip, never as zero. In the live chart the curves draw idle
 *   slots, and slots in the other phase, continuously at `0 tok/s`, while the `now` numbers and the top bar only read
 *   measured samples of active requests.
 * - Show the active model and profile (slots × context) and let the user switch either one in the dropdowns
 *   (`SeletorApp`), with confirmation and progress in the shared dialog (`ModalApp`); a switch or an engine start in
 *   progress takes the place of the state.
 *
 * @package llm_http_server.ui.dashboard
 * @llmdoc Depends on `Graficos` (charts.js), `SessaoApp` (../common/session.js), `ModalApp` (../common/modal.js) and
 *         `SeletorApp` (../common/selector.js). Numbers use the `en-US` format. With `?exemplo=1` in a local file,
 *         `sample_data.js` replaces `EventSource` and `fetch` with a simulator before this file runs; the code here does
 *         not know whether the data is real.
 */
'use strict';

(() => {
  const IDIOMA = 'en-US';
  const SEPARADOR_MODELO_PERFIL = '|';
  const JANELA_SPARK_S = 120;
  const JANELA_VIVO_MAX_S = 180;
  const JANELA_VIVO_MIN_S = 30;
  const BALDE_HISTORICO_S = { '15m': 5, '1h': 15, '6h': 60, '24h': 300, '7d': 1800, '30d': 7200 };
  const DURACAO_JANELA_S = { '15m': 900, '1h': 3600, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000 };

  const FONTES = {
    decode_tok_s: 'engine: decode rate of the finished request',
    prefill_tok_s: 'engine: prefill_tok_s of the last request',
    prefill_tok_s_requisicao: 'engine: prefill_tok_s at the end of the request (computed prompt tokens per second of prefill, reused ones excluded)',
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
    live_throughput: 'server: live_throughput in the /api/metricas SSE (per-second token counts of each request)',
  };

  const CARTOES = [
    {
      id: 'ram', titulo: 'System RAM', principal: 'ram_used_gb', unidade: 'GB', casas: 1,
      secundarias: [{ nome: 'ram_total_gb', rotulo: 'of', unidade: 'GB', casas: 0 }],
      series: [{ nome: 'ram_used_gb', cor: '--serie-1' }], min: 0,
    },
    {
      id: 'gpu', titulo: 'GPU load', principal: 'gpu_usage_pct', unidade: '%', casas: 0,
      series: [{ nome: 'gpu_usage_pct', cor: '--serie-1' }], min: 0, max: 100, maxFixo: true,
    },
    {
      id: 'memoria', titulo: 'GPU memory', unidade: 'GB', casas: 1, tipo: 'memoria',
      series: [{ nome: 'gpu_mem_dedicated_gb', cor: '--serie-1' }, { nome: 'gpu_mem_shared_gb', cor: '--serie-2', preencher: false }], min: 0,
    },
    {
      id: 'temperatura', titulo: 'GPU temp', principal: 'gpu_temp_c', unidade: '°C', casas: 1,
      series: [{ nome: 'gpu_temp_c', cor: '--serie-5' }],
    },
    {
      id: 'potencia', titulo: 'GPU power', principal: 'power_w', unidade: 'W', casas: 1,
      series: [{ nome: 'power_w', cor: '--serie-4' }], min: 0,
    },
    {
      id: 'cpu', titulo: 'CPU', principal: 'cpu_pct', unidade: '%', casas: 0,
      series: [{ nome: 'cpu_pct', cor: '--serie-3' }], min: 0, max: 100, maxFixo: true,
    },
    {
      id: 'disco', titulo: 'Disk read', principal: 'disk_read_mb_s', unidade: 'MB/s', casas: 0,
      secundarias: [{ nome: 'disk_write_mb_s', rotulo: 'write', unidade: 'MB/s', casas: 0 }],
      series: [{ nome: 'disk_read_mb_s', cor: '--serie-1' }, { nome: 'disk_write_mb_s', cor: '--serie-5', preencher: false }], min: 0,
    },
    {
      id: 'npu', titulo: 'NPU', principal: 'npu_usage_pct', unidade: '%', casas: 0,
      series: [{ nome: 'npu_usage_pct', cor: '--serie-2' }], min: 0, max: 100, maxFixo: true,
    },
  ];

  const GRUPOS = [
    {
      titulo: 'Last request · throughput',
      linhas: [
        { rotulo: 'Decode', obter: () => daUltima('tok_s'), unidade: 'tok/s', casas: 1, fonte: FONTES.decode_tok_s },
        { rotulo: 'Prefill', obter: () => daUltima('prefill_tok_s'), unidade: 'tok/s', casas: 0, fonte: FONTES.prefill_tok_s },
        { rotulo: 'Requests per minute', obter: () => requisicoesPorMinuto(), unidade: 'req/min', casas: 2, fonte: 'computed from /api/requisicoes: mean of the last 5 minutes' },
      ],
    },
    {
      titulo: 'Latency',
      linhas: [
        { rotulo: 'Prefill to 1st token', obter: () => daUltima('ttft_ms'), unidade: 'ms', casas: 0, fonte: FONTES.ttft_ms },
        { rotulo: 'Time per token', obter: () => daUltima('time_per_token_ms'), unidade: 'ms', casas: 1, fonte: FONTES.time_per_token_ms },
        { rotulo: 'P95 total', obter: () => percentilDuracao(0.95), unidade: 's', casas: 2, fonte: 'computed from /api/requisicoes: duration_ms of recent requests' },
      ],
    },
    {
      titulo: 'Last request · processing',
      linhas: [
        { rotulo: 'Prompt tokens computed', obter: () => reingestaoUltima(), unidade: 'tokens', casas: 0, fonte: 'computed from /api/requisicoes: prompt minus reused prefix' },
        { rotulo: 'MTP acceptance', obter: () => emPercentual(daUltima('mtp_acceptance')), unidade: '%', casas: 1, fonte: FONTES.mtp_acceptance },
      ],
    },
    {
      titulo: 'Capacity',
      linhas: [
        { rotulo: 'Memory in use', obter: () => ultimo('ram_used_gb'), unidade: () => (Number.isFinite(ultimo('ram_total_gb')) ? `of ${formatar(ultimo('ram_total_gb'), 0)} GB` : 'GB'), casas: 1, fonte: FONTES.ram_used_gb },
        { rotulo: 'Queue depth', obter: () => profundidadeFila(), unidade: 'requests', casas: 0, fonte: FONTES.queue },
        { rotulo: 'Context in use', obter: () => numero(painel.estadoMotor && painel.estadoMotor.context_used), unidade: 'tokens', casas: 0, fonte: FONTES.context_used },
      ],
    },
  ];

  // Label of each public `state` of the engine.
  const ROTULOS_ESTADO = { idle: 'Idle', reading: 'Prefill', generating: 'Decode', queued: 'Queued', error: 'Error' };

  /** Label and tooltip of the weights mode, by the code in `gdn_mxfp4_mode`. */
  const MODOS_PESOS = {
    0: ['Standard', 'Standard mode: GDN projections in INT8'],
    1: ['Fast · GDN MXFP4', 'Fast mode: GDN projections in MXFP4 (W4A16), same weights'],
    2: ['Fast · sem_ab', 'Fast sem_ab: GDN projections in MXFP4 with the b and a gates in INT8, same weights'],
    3: ['Fast · out', 'Fast out: only the GDN out_proj in MXFP4, same weights'],
    4: ['Fast · out_miolo', 'Fast out_miolo: GDN out_proj in MXFP4 except the edge layers, same weights'],
    5: ['Fast · qsa_sem_ab', 'Fast qsa_sem_ab: GDN sem_ab, QSA and MTP in MXFP4, same weights'],
    6: ['Fast · qsa_sem_ab_moe_int8', 'Fast qsa_sem_ab_moe_int8: GDN sem_ab, QSA and MTP dense in MXFP4, MTP MoE in INT8'],
  };

  const painel = {
    fontesSistema: {},
    ultimos: {},
    seriesServidor: {},
    seriesLocais: {},
    agora: Date.now() / 1000,
    estadoMotor: null,
    catalogoModelos: null,
    trocaSSERecente: false,
    noAr: null,
    requisicoes: null,
    falhaRequisicoes: null,
    vistas: null,
    historico: null,
    falhaHistorico: null,
    janela: '1h',
    historicoCarregadoEm: 0,
    razao: null,
    janelaRazao: 'hora',
    armazenamento: null,
    alertas: [],
    vazao: null,
    vivo: null,
    geometriaVivo: null,
    destaqueVivo: null,
    mouseVivo: null,
    htmlDicas: new WeakMap(),
    geometriaVazao: null,
    destaqueVazao: null,
    seletorModelo: null,
    seletorPerfil: null,
  };

  const conexao = { fonte: null, tentativas: 0, ultimaMensagem: 0, reconexao: null, estado: 'desconectado' };

  /**
   * Shortcut for `document.getElementById`.
   * @param {string} id Element id.
   * @returns {HTMLElement} Element.
   * @throws {Error} When the page has no such id (the HTML was assembled wrong).
   * @llmdoc Fails out loud instead of going on with null and breaking later.
   */
  function el(id) {
    const elemento = document.getElementById(id);
    if (!elemento) throw new Error(`Element #${id} missing from the dashboard`);
    return elemento;
  }

  /**
   * Convert a value to a finite number or null.
   * @param {*} v Raw value.
   * @returns {number|null} Finite number, or null for a missing one.
   * @llmdoc Base of the rule "missing never becomes zero"; a numeric string is accepted.
   */
  function numero(v) {
    if (v === null || v === undefined || typeof v === 'boolean' || (typeof v === 'string' && !v.trim())) return null;
    const n = typeof v === 'number' ? v : Number(v);
    return Number.isFinite(n) ? n : null;
  }

  /**
   * Format a number with fixed decimals; a missing one becomes "—".
   * @param {number|null} v Value.
   * @param {number} casas Decimals.
   * @returns {string} Formatted text.
   * @llmdoc Used by every number on the page.
   */
  function formatar(v, casas) {
    if (!Number.isFinite(v)) return '—';
    return v.toLocaleString(IDIOMA, { minimumFractionDigits: casas, maximumFractionDigits: casas });
  }

  /**
   * Format token counts in compact form (k and M).
   * @param {number|null} v Count.
   * @returns {string} For example `8.2k`, `1.30M` or `—`.
   * @llmdoc Token mix, prefix cache and prompt columns.
   */
  function formatarTokens(v) {
    if (!Number.isFinite(v)) return '—';
    if (Math.abs(v) >= 1e6) return `${formatar(v / 1e6, 2)}M`;
    if (Math.abs(v) >= 1e4) return `${formatar(v / 1e3, 1)}k`;
    return formatar(v, 0);
  }

  /**
   * Format bytes as B, KB, MB or GB.
   * @param {number|null} v Bytes.
   * @returns {string} Text with its unit, or `—`.
   * @llmdoc History storage block.
   */
  function formatarBytes(v) {
    if (!Number.isFinite(v)) return '—';
    const unidades = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    let x = v;
    while (Math.abs(x) >= 1024 && i < unidades.length - 1) { x /= 1024; i += 1; }
    return `${formatar(x, i ? 1 : 0)} ${unidades[i]}`;
  }

  /**
   * Format a duration in seconds.
   * @param {number|null} s Seconds.
   * @returns {string} For example `3 d 4 h`, `2 h 05 min`, `12 min 30 s` or `—`.
   * @llmdoc Uptime in the top bar and age of the last request.
   */
  function formatarDuracao(s) {
    if (!Number.isFinite(s) || s < 0) return '—';
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    const seg = Math.floor(s % 60);
    if (d) return `${d} d ${h} h`;
    if (h) return `${h} h ${String(m).padStart(2, '0')} min`;
    if (m) return `${m} min ${String(seg).padStart(2, '0')} s`;
    return `${seg} s`;
  }

  /**
   * Format the local time with seconds.
   * @param {number} t Unix seconds.
   * @returns {string} For example `14:05:09`.
   * @llmdoc Chart tooltips, request table and alerts.
   */
  function formatarHora(t) {
    return new Date(t * 1000).toLocaleTimeString(IDIOMA, { hour12: false });
  }

  /**
   * Convert an instant (seconds, milliseconds or ISO text) to Unix seconds.
   * @param {*} v Raw instant.
   * @returns {number|null} Unix seconds, or null.
   * @llmdoc Accepts the three forms because the engines write their timestamps differently.
   */
  function instante(v) {
    if (typeof v === 'string' && !/^\d+(\.\d+)?$/.test(v)) {
      const ms = Date.parse(v);
      return Number.isFinite(ms) ? ms / 1000 : null;
    }
    const n = numero(v);
    if (n === null) return null;
    return n > 1e12 ? n / 1000 : n;
  }

  /**
   * Escape text for HTML.
   * @param {*} v Value.
   * @returns {string} Escaped text.
   * @llmdoc Every server string goes through here before it reaches `innerHTML`.
   */
  function escapar(v) {
    return String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  /**
   * Build the HTML of a number, with its source in the tooltip when it is missing.
   * @param {number|null} v Value.
   * @param {number} casas Decimals.
   * @param {string} fonte Source of the metric, shown when it is missing.
   * @param {string} [classe] Extra classes.
   * @returns {string} `<span>` with the number, or with "—" and a `title`.
   * @llmdoc The only way to show a number in HTML built as text.
   */
  function htmlNumero(v, casas, fonte, classe = '') {
    if (!Number.isFinite(v)) return `<span class="num ausente ${classe}" title="No data. Source: ${escapar(fonte)}">—</span>`;
    return `<span class="num ${classe}">${formatar(v, casas)}</span>`;
  }

  /**
   * Fill an element with a number, or with "—" and the source in the tooltip.
   * @param {HTMLElement} alvo Element.
   * @param {number|null} v Value.
   * @param {number} casas Decimals.
   * @param {string} fonte Source for the tooltip.
   * @returns {void}
   * @llmdoc The only way to show a number in an existing element.
   */
  function definirNumero(alvo, v, casas, fonte) {
    const ausente = !Number.isFinite(v);
    alvo.textContent = ausente ? '—' : formatar(v, casas);
    alvo.classList.toggle('ausente', ausente);
    alvo.title = ausente ? `No data. Source: ${fonte}` : '';
  }

  /**
   * Convert a series into a list of `{t, v}` points in time order.
   * @param {*} lista Pairs `[t, v, ...]`; anything after the value is ignored.
   * @returns {Array<{t:number, v:(number|null)}>} Points; empty when there is no list.
   * @llmdoc Reads both the snapshot (`[t, value]`) and the history (`[t, mean, maximum]`).
   */
  function normalizarSerie(lista) {
    if (!Array.isArray(lista)) return [];
    return lista.filter(Array.isArray).map((item) => ({ t: instante(item[0]), v: numero(item[1]) }))
      .filter((p) => p.t !== null).sort((a, b) => a.t - b.t);
  }

  /**
   * Convert the `snapshot` of the event stream into last value and series by metric name.
   * @param {Object} retrato `{now, metrics: {name: {last, timestamp, series}}, aggregates, storage}`.
   * @returns {Object<string, {valor: (number|null), serie: Array, medidoEm: (number|null)}>} Metrics by name.
   * @llmdoc `medidoEm` lets the caller drop a value the collector stopped updating.
   */
  function normalizarInstantaneo(retrato) {
    const saida = {};
    const metricas = retrato.metrics && typeof retrato.metrics === 'object' ? retrato.metrics : {};
    for (const [nome, item] of Object.entries(metricas)) {
      if (!item || typeof item !== 'object') continue;
      const serie = normalizarSerie(item.series);
      saida[nome] = { valor: numero(item.last), serie, medidoEm: instante(item.timestamp) ?? serie.at(-1)?.t ?? null };
    }
    return saida;
  }

  /**
   * Last value of a metric.
   * @param {string} nome Metric name.
   * @returns {number|null} Value, or null when it is missing.
   * @llmdoc Single access to the values of the last event.
   */
  function ultimo(nome) {
    return conexao.estado === 'vivo' && nome in painel.ultimos ? painel.ultimos[nome] : null;
  }

  /**
   * 120 s series of a metric: the one of the server, or the one collected in the browser when the server has none.
   * @param {string} nome Metric name.
   * @returns {Array<{t:number, v:(number|null)}>} Points.
   * @llmdoc The local series covers a metric that only brings its last value.
   */
  function serie(nome) {
    const doServidor = painel.seriesServidor[nome];
    if (doServidor && doServidor.length) return doServidor;
    return painel.seriesLocais[nome] || [];
  }

  /**
   * Convert a fraction (0 to 1) to a percentage; a value above 1 is already a percentage.
   * @param {number|null} v Fraction or percentage.
   * @returns {number|null} Percentage.
   * @llmdoc The MTP acceptance arrives as a fraction.
   */
  function emPercentual(v) {
    if (!Number.isFinite(v)) return null;
    return v <= 1 ? v * 100 : v;
  }

  /**
   * Mean of requests per minute over the last 5 minutes.
   * @returns {number|null} Requests per minute, or null before the list is loaded.
   * @llmdoc Throughput group of the advanced mode.
   */
  function requisicoesPorMinuto() {
    if (!painel.requisicoes) return null;
    const limite = painel.agora - 300;
    const n = painel.requisicoes.filter((r) => (instante(r.time) ?? 0) >= limite).length;
    return n / 5;
  }

  /**
   * Percentile of the total duration of recent requests, in seconds.
   * @param {number} p Percentile from 0 to 1.
   * @returns {number|null} Duration in seconds, or null without data.
   * @llmdoc Nearest rank method over the list of `/api/requisicoes`.
   */
  function percentilDuracao(p) {
    if (!painel.requisicoes) return null;
    const duracoes = painel.requisicoes.map((r) => numero(r.duration_ms)).filter(Number.isFinite).sort((a, b) => a - b);
    if (!duracoes.length) return null;
    return duracoes[Math.min(duracoes.length - 1, Math.ceil(p * duracoes.length) - 1)] / 1000;
  }

  /**
   * Prompt tokens the last request had to compute (prompt minus reused).
   * @returns {number|null} Tokens, or null without data.
   * @llmdoc Processing group of the advanced mode.
   */
  function reingestaoUltima() {
    const r = ultimaConcluida();
    if (!r) return null;
    const p = numero(r.prompt);
    const a = numero(r.reused);
    return p === null || a === null ? null : p - a;
  }

  /**
   * Queue depth: `state.queue`, or the `queue` metric.
   * @returns {number|null} Requests waiting.
   * @llmdoc Queue pill and capacity group.
   */
  function profundidadeFila() {
    const doEstado = numero(painel.estadoMotor && painel.estadoMotor.queue);
    return doEstado !== null ? doEstado : ultimo('queue');
  }

  /* ---------------- First assembly ---------------- */

  /**
   * Create the hardware cards from `CARTOES`, all hidden until a sample arrives.
   * @returns {void}
   * @llmdoc Runs once; `renderizarCartoes` shows only the ones with data.
   */
  function montarCartoes() {
    el('grade-cartoes').innerHTML = CARTOES.map((c) => `
      <article class="cartao cartao-hw" id="cartao-${c.id}" hidden>
        <h3>${escapar(c.titulo)}</h3>
        <div class="metrica-principal"><span class="valor num" data-papel="valor">—</span><span class="unidade">${escapar(c.unidade)}</span>
          <span class="metrica-secundaria" data-papel="secundaria"></span></div>
        <canvas class="sparkline" data-papel="spark"></canvas>
      </article>`).join('');
  }

  /**
   * Create the groups of the advanced mode from `GRUPOS`.
   * @returns {void}
   * @llmdoc Runs once; `renderizarGrupos` updates the values.
   */
  function montarGrupos() {
    el('grade-grupos').innerHTML = GRUPOS.map((g, gi) => `
      <article class="cartao">
        <h3>${escapar(g.titulo)}</h3>
        <ul class="linhas">${g.linhas.map((l, li) => `
          <li><span class="rotulo">${escapar(l.rotulo)}</span>
          <span><span class="valor num" id="grupo-${gi}-${li}">—</span><span class="unidade" id="grupo-${gi}-${li}-u"></span></span></li>`).join('')}
        </ul>
      </article>`).join('');
  }

  /* ---------------- Live throughput ---------------- */

  /**
   * Convert a request of `live_throughput` into prefill and decode series.
   * @param {Object} bruto Request (`id`, `slot`, `active`, `start`, `end`, `series` of `[t, prefill, decode]`).
   * @returns {Object} Request with `prefill` and `decode` as `{t, v}` points.
   * @llmdoc A null point stays null, and a request without a slot keeps `vaga` null instead of falling on the first slot.
   */
  function normalizarPedidoVivo(bruto) {
    const serieBruta = Array.isArray(bruto.series) ? bruto.series : [];
    return {
      id: bruto.id, vaga: numero(bruto.slot), ativo: bruto.active === true, fase: bruto.phase,
      inicio: instante(bruto.start), fim: instante(bruto.end),
      prefillTokens: numero(bruto.prefill_tokens), decodeTokens: numero(bruto.decode_tokens),
      prefill: serieBruta.map((p) => ({ t: instante(p[0]), v: numero(p[1]) })).filter((p) => p.t !== null),
      decode: serieBruta.map((p) => ({ t: instante(p[0]), v: numero(p[2]) })).filter((p) => p.t !== null),
    };
  }

  /**
   * Last measured value of a series within the last seconds.
   * @param {Array<{t:number, v:(number|null)}>} pontos Series.
   * @param {number} ate Reference instant.
   * @param {number} [idadeMax] Largest accepted age, in seconds.
   * @returns {number|null} Value, or null.
   * @llmdoc "Now" of the live chart and decode of the top bar; an old point does not count as current.
   */
  function valorRecente(pontos, ate, idadeMax = 3) {
    for (let i = pontos.length - 1; i >= 0; i -= 1) {
      if (ate - pontos[i].t > idadeMax) return null;
      if (Number.isFinite(pontos[i].v)) return pontos[i].v;
    }
    return null;
  }

  /**
   * Return a stable and distinct color for a slot (CSS palette up to 8 slots, computed HSL above that).
   * @param {number} vaga Physical slot index, from 0.
   * @returns {string} Color for a canvas or an inline style.
   * @llmdoc Slot 1 and slot 9 never share a color in profiles with more than 8 slots.
   */
  function corVaga(vaga) {
    if (Number.isInteger(vaga) && vaga >= 0 && vaga < 8) {
      return Graficos.cor(`--vaga-${vaga + 1}`);
    }
    const idx = Math.max(0, Math.floor(Number(vaga) || 0));
    const matiz = (idx * 137.508 + 24) % 360;
    const claro = document.documentElement.dataset.tema === 'claro';
    return `hsl(${Math.round(matiz)}, 66%, ${claro ? 42 : 60}%)`;
  }

  /**
   * Shorten long request identifiers, so they do not wrap in the header of the live chart.
   * @param {*} id Raw identifier.
   * @returns {string} The identifier when it has up to 14 characters, or its start with an ellipsis.
   * @llmdoc Keeps the header at a stable height between an active request and the last finished one.
   */
  function encurtarIdPedido(id) {
    const texto = String(id ?? '');
    return texto.length > 14 ? `${texto.slice(0, 12)}…` : texto;
  }

  /**
   * Join the prefill or decode points of every request of the window that ran on one slot.
   * @param {Array<Object>} pedidos Normalized recent requests, active and finished.
   * @param {number} vaga Physical slot index.
   * @param {'prefill'|'decode'} medida Series to extract.
   * @param {number} inicio Start of the visible window.
   * @param {number} fim End of the visible window.
   * @returns {Array<{t:number, v:number}>} Finite points in time order, adding the ones that fall on the same tick.
   * @llmdoc Keeps the series of a slot continuous when it ends one turn and starts another right after; a null value never
   *         overwrites a measurement of the same instant.
   */
  function juntarPontosVaga(pedidos, vaga, medida, inicio, fim) {
    const porMs = new Map();
    for (const p of pedidos) {
      if (p.vaga !== vaga) continue;
      for (const pt of p[medida]) {
        if (pt.t < inicio - 1 || pt.t > fim + 1 || !Number.isFinite(pt.v)) continue;
        const chave = Math.round(pt.t * 1000);
        const atual = porMs.get(chave);
        porMs.set(chave, { t: atual ? atual.t : pt.t, v: (atual ? atual.v : 0) + pt.v });
      }
    }
    return [...porMs.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Build a continuous time grid over `[inicio, fim]` that keeps every real tick of the sampler.
   * @param {number} inicio Start of the visible window (Unix seconds).
   * @param {number} fim End of the visible window (Unix seconds).
   * @param {number} intervaloS Interval of the sampler, in seconds (at least 0.25).
   * @param {Array<{t:number}>} totalBruto Raw points of `live_throughput.total`.
   * @param {Array<Object>} pedidos Normalized requests of the window.
   * @returns {Array<number>} Strictly increasing instants, without holes above `2.1 * intervaloS`.
   * @llmdoc Normal jitter of the sampler (up to `2.1 * intervaloS`) never becomes a zero. A synthetic `0` only enters at the
   *         end when there is no recent real tick, and at the start when there is a real hole before the first one, which
   *         avoids a false ramp in the moving window and an empty chart after an idle period.
   */
  function construirGradeTempoVivo(inicio, fim, intervaloS, totalBruto, pedidos) {
    const passo = Number.isFinite(intervaloS) && intervaloS >= 0.25 ? intervaloS : 1;
    const porMs = new Map();
    const incluir = (t) => {
      if (!Number.isFinite(t) || t < inicio || t > fim) return;
      const chave = Math.round(t * 1000);
      if (!porMs.has(chave)) porMs.set(chave, t);
    };
    for (const p of totalBruto) incluir(p.t);
    for (const p of pedidos) {
      for (const pt of p.prefill) incluir(pt.t);
      for (const pt of p.decode) incluir(pt.t);
    }
    const reais = [...porMs.values()].sort((a, b) => a - b);
    const pontosBase = [];
    if (!reais.length) {
      pontosBase.push(inicio);
      if (fim > inicio + 0.05) pontosBase.push(fim);
    } else {
      if (reais[0] - inicio > passo * 2.1) pontosBase.push(inicio);
      for (const t of reais) pontosBase.push(t);
      if (fim - reais[reais.length - 1] > passo * 2.1) pontosBase.push(fim);
    }
    const grade = [];
    for (let i = 0; i < pontosBase.length; i += 1) {
      const atual = pontosBase[i];
      if (i > 0) {
        const anterior = pontosBase[i - 1];
        const delta = atual - anterior;
        if (delta > passo * 2.1) {
          const divisoes = Math.ceil(delta / passo);
          for (let j = 1; j < divisoes; j += 1) {
            grade.push(anterior + (delta * j) / divisoes);
          }
        }
      }
      grade.push(atual);
    }
    return grade;
  }

  /**
   * Project a sparse series on the time grid, filling with `0` the seconds without activity in that phase.
   * @param {Array<{t:number, v:(number|null)}>} pontos Measured points.
   * @param {Array<number>} gradeTempos Instants built by `construirGradeTempoVivo`.
   * @returns {Array<{t:number, v:number}>} Series with a finite value at every instant of the grid.
   * @llmdoc For the curves of the live chart, and for the table and the tooltip that mirror them. The numbers (`Decode now`,
   *         `Prefill now` and the top bar) do not use it: they read only measured samples of active requests.
   */
  function preencherSerieComZero(pontos, gradeTempos) {
    const porMs = new Map();
    for (const pt of pontos) {
      if (!pt || !Number.isFinite(pt.t) || !Number.isFinite(pt.v)) continue;
      porMs.set(Math.round(pt.t * 1000), pt.v);
    }
    return gradeTempos.map((t) => {
      const v = porMs.get(Math.round(t * 1000));
      return { t, v: Number.isFinite(v) ? v : 0 };
    });
  }

  /**
   * Add the finite values of several requests second by second.
   * @param {Array<Object>} pedidos Normalized requests.
   * @param {'prefill'|'decode'} medida Series to add.
   * @param {number} inicio Start of the visible window.
   * @param {number} fim End of the visible window.
   * @returns {Array<{t:number, v:number}>} Total in time order.
   * @llmdoc Gives the `Total` line when the event has no `live_throughput.total`, and the series of the active requests
   *         (`prefillAtivo` and `decodeAtivo`), which never include finished ones.
   */
  function somarSeriesPorTempo(pedidos, medida, inicio, fim) {
    const somas = new Map();
    for (const p of pedidos) {
      for (const pt of p[medida]) {
        if (pt.t < inicio - 1 || pt.t > fim + 1 || !Number.isFinite(pt.v)) continue;
        const chave = Math.round(pt.t * 1000);
        const atual = somas.get(chave);
        somas.set(chave, { t: atual ? atual.t : pt.t, v: (atual ? atual.v : 0) + pt.v });
      }
    }
    return [...somas.values()].sort((a, b) => a.t - b.t);
  }

  /**
   * Decide what the live chart shows: the requests in flight, the last finished one or the zero line of every slot.
   * @returns {Object|null} `{modo, pedidos, multi, vagasTotal, vagasAtivas, inicio, fim, intervaloS, prefill: [series],
   *          decode: [series], prefillRef, decodeRef, prefillAtivo, decodeAtivo}` or null. `*Ref` is the drawn series (total
   *          or single request) and `*Ativo` the measured one of the active requests only, without synthetic zeros.
   * @llmdoc An engine with more than one slot always keeps the view with the dashed `Total` and one line per slot in its
   *         fixed color, even with 0 or 1 active request, so the chart does not change shape between turns. Without
   *         `state.slots`, that view needs more than one active request. `fim` includes the most recent real tick, because
   *         the snapshot is read slightly before the throughput. Without a live connection it returns null.
   */
  function montarVivo() {
    const v = painel.vazao;
    if (conexao.estado !== 'vivo' || !v || !Array.isArray(v.requests)) return null;
    const vagasMotor = Math.max(0, Math.floor(numero(painel.estadoMotor?.slots) ?? 0));
    const multiPorVagas = vagasMotor > 1;
    if (!v.requests.length && !multiPorVagas) return null;
    const pedidos = v.requests.map(normalizarPedidoVivo);
    const ativos = pedidos.filter((p) => p.ativo).sort((a, b) => (a.vaga ?? Infinity) - (b.vaga ?? Infinity));
    const concluidos = pedidos.filter((p) => !p.ativo && p.fim !== null).sort((a, b) => b.fim - a.fim);
    const modo = ativos.length ? 'vivo' : (concluidos.length ? 'ultimo' : 'ocioso');
    const mostrar = ativos.length ? ativos : (concluidos.length ? [concluidos[0]] : []);
    if (modo !== 'ocioso' && !mostrar[0]) return null;
    const multi = multiPorVagas || mostrar.length > 1;
    const vagasTotal = multiPorVagas ? vagasMotor : mostrar.length;
    const vagasAtivas = new Set(ativos.map((p) => p.vaga).filter((idx) => Number.isInteger(idx)));
    const totalBruto = (Array.isArray(v.total) ? v.total : [])
      .map((p) => ({ t: instante(p[0]), p: numero(p[1]), d: numero(p[2]) }))
      .filter((p) => p.t !== null);
    let maxTickReal = -Infinity;
    for (const p of totalBruto) if (p.t > maxTickReal) maxTickReal = p.t;
    for (const p of pedidos) {
      for (const pt of p.prefill) if (pt.t > maxTickReal) maxTickReal = pt.t;
      for (const pt of p.decode) if (pt.t > maxTickReal) maxTickReal = pt.t;
    }
    const fimBase = modo === 'ultimo' ? Math.max(painel.agora, mostrar[0].fim) : painel.agora;
    const fim = Number.isFinite(maxTickReal) ? Math.max(fimBase, maxTickReal) : fimBase;
    const maisAntigo = mostrar.length ? Math.min(...mostrar.map((p) => p.inicio ?? fim)) : fim;
    const inicio = Math.min(fim - JANELA_VIVO_MIN_S, Math.max(maisAntigo - 1, fim - JANELA_VIVO_MAX_S));
    const intervaloS = Math.max(0.25, numero(v.interval_s) ?? 1);
    const totalPrefillBruto = totalBruto.length
      ? totalBruto.map((p) => ({ t: p.t, v: p.p }))
      : somarSeriesPorTempo(pedidos, 'prefill', inicio, fim);
    const totalDecodeBruto = totalBruto.length
      ? totalBruto.map((p) => ({ t: p.t, v: p.d }))
      : somarSeriesPorTempo(pedidos, 'decode', inicio, fim);
    const gradeTempos = construirGradeTempoVivo(inicio, fim, intervaloS, totalBruto, pedidos);
    const montarSeries = (medida, padrao, serieTotalBruta) => {
      if (!multi) {
        const pontosBase = serieTotalBruta.length ? serieTotalBruta : mostrar[0][medida];
        return [{
          rotulo: mostrar[0].id,
          cor: Graficos.cor(padrao),
          pontos: preencherSerieComZero(pontosBase, gradeTempos),
          largura: 2,
        }];
      }
      const series = [{
        rotulo: 'Total', cor: Graficos.cor('--texto-2'), largura: 1.8, tracejado: true, total: true,
        pontos: preencherSerieComZero(serieTotalBruta, gradeTempos),
      }];
      if (multiPorVagas) {
        for (let vaga = 0; vaga < vagasMotor; vaga += 1) {
          series.push({
            rotulo: `Slot ${vaga + 1}`,
            vaga,
            ativo: vagasAtivas.has(vaga),
            cor: corVaga(vaga),
            pontos: preencherSerieComZero(juntarPontosVaga(pedidos, vaga, medida, inicio, fim), gradeTempos),
            largura: vagasAtivas.has(vaga) ? 2.1 : 1.5,
          });
        }
        // An active request without a slot index also gets its line, so it never disappears from the chart.
        mostrar.forEach((p, idxExtra) => {
          if (!Number.isInteger(p.vaga) || p.vaga < 0 || p.vaga >= vagasMotor) {
            series.push({
              rotulo: String(p.id || `Req ${idxExtra + 1}`),
              vaga: null,
              ativo: p.ativo,
              cor: corVaga(vagasMotor + idxExtra),
              pontos: preencherSerieComZero(p[medida], gradeTempos),
              largura: 2,
            });
          }
        });
      } else {
        mostrar.forEach((p, idx) => {
          const vIdx = Number.isInteger(p.vaga) && p.vaga >= 0 ? p.vaga : idx;
          series.push({
            rotulo: Number.isInteger(p.vaga) ? `Slot ${p.vaga + 1}` : String(p.id || `Request ${idx + 1}`),
            vaga: p.vaga,
            ativo: p.ativo,
            cor: corVaga(vIdx),
            pontos: preencherSerieComZero(p[medida], gradeTempos),
            largura: 2,
          });
        });
      }
      return series;
    };
    const prefill = montarSeries('prefill', '--serie-2', totalPrefillBruto);
    const decode = montarSeries('decode', '--serie-1', totalDecodeBruto);
    // The "now" numbers and the top bar read only active requests, never the ones that just finished.
    const prefillAtivo = somarSeriesPorTempo(ativos, 'prefill', -Infinity, Infinity);
    const decodeAtivo = somarSeriesPorTempo(ativos, 'decode', -Infinity, Infinity);
    return {
      modo, pedidos: mostrar, multi, vagasTotal, vagasAtivas, inicio, fim, intervaloS, prefill, decode,
      prefillRef: prefill[0], decodeRef: decode[0],
      prefillAtivo, decodeAtivo,
    };
  }

  /**
   * Current decode rate: the batch total or the only request in flight, measured in the last 3 s.
   * @returns {number|null} tok/s, or null when nothing is being generated.
   * @llmdoc Top bar and caption of the state strip; reads only active requests (`decodeAtivo`).
   */
  function decodeAgora() {
    const vivo = painel.vivo;
    if (!vivo || vivo.modo !== 'vivo' || conexao.estado !== 'vivo') return null;
    return valorRecente(vivo.decodeAtivo, painel.agora);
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
  function renderizarVivo() {
    const vivo = painel.vivo = montarVivo();
    const vazio = el('vazio-vivo');
    if (!vivo) {
      esconderDicaVivo();
      vazio.style.display = 'grid';
      vazio.textContent = conexao.estado !== 'vivo' ? 'Telemetry disconnected: no live data.'
        : painel.vazao ? 'No request in flight.' : 'Waiting for live_throughput from /api/metricas…';
      const subtituloVazio = el('vivo-subtitulo');
      subtituloVazio.textContent = 'per second';
      subtituloVazio.title = '';
      // Placeholders in the numbers and in the legend keep the height of the header.
      el('vivo-agora').innerHTML =
        `<span><i style="background: var(--serie-2)"></i>Prefill ${htmlNumero(null, 0, FONTES.live_throughput)} <small>tok/s now</small></span>` +
        `<span><i style="background: var(--serie-1)"></i>Decode ${htmlNumero(null, 1, FONTES.live_throughput)} <small>tok/s now</small></span>` +
        `<span class="tokens">${htmlNumero(null, 0, FONTES.live_throughput)} <small>prompt tokens computed</small> · ` +
        `${htmlNumero(null, 0, FONTES.live_throughput)} <small>generated</small></span>`;
      const vagasEsp = Math.max(0, Math.floor(numero(painel.estadoMotor?.slots) ?? 0));
      el('vivo-legenda').innerHTML = vagasEsp > 1
        ? Array.from({ length: vagasEsp }, (_, idx) => `<span class="legenda-ociosa"><i style="background: ${escapar(corVaga(idx))}"></i>Slot ${idx + 1}</span>`).join('') +
          '<span><i class="marca-total"></i>Total</span>'
        : '<span><i style="background: var(--serie-2)"></i>Prefill</span><span><i style="background: var(--serie-1)"></i>Decode</span>';
      const baseVazia = { inicio: painel.agora - JANELA_VIVO_MIN_S, fim: painel.agora, buracoS: 2.2 };
      painel.geometriaVivo = {
        prefill: Graficos.desenharPaineis(el('grafico-vivo-prefill'), { ...baseVazia, paineis: [{ titulo: 'Prefill tok/s', series: [] }] }),
        decode: Graficos.desenharPaineis(el('grafico-vivo-decode'), { ...baseVazia, paineis: [{ titulo: 'Decode tok/s', series: [] }] }),
      };
      el('dados-vivo').innerHTML = '<tr><td colspan="3">No data.</td></tr>';
      return;
    }
    vazio.style.display = 'none';
    const n = vivo.pedidos.length;
    const subtitulo = el('vivo-subtitulo');
    if (vivo.modo === 'vivo') {
      subtitulo.textContent = `per second · ${vivo.multi ? `${n} of ${vivo.vagasTotal} slots busy` : `request ${encurtarIdPedido(vivo.pedidos[0].id)}`}`;
      subtitulo.title = vivo.multi ? '' : `request ${vivo.pedidos[0].id}`;
    } else if (vivo.modo === 'ultimo') {
      // `agora` comes from the snapshot, read before the throughput: the end may be a fraction of a second after it.
      subtitulo.textContent = `last ${encurtarIdPedido(vivo.pedidos[0].id)} · ${formatarDuracao(Math.max(0, painel.agora - (vivo.pedidos[0].fim ?? vivo.fim)))} ago`;
      subtitulo.title = `last request ${vivo.pedidos[0].id}`;
    } else {
      subtitulo.textContent = `per second · 0 of ${vivo.vagasTotal} slots busy`;
      subtitulo.title = '';
    }
    const ref = vivo.modo === 'ultimo' ? (vivo.pedidos[0].fim ?? vivo.fim) : painel.agora;
    const prefillAgora = vivo.modo === 'vivo'
      ? valorRecente(vivo.prefillAtivo, ref, Infinity)
      : (vivo.modo === 'ultimo' ? valorRecente(vivo.pedidos[0].prefill, ref, Infinity) : null);
    const decodeAtual = vivo.modo === 'vivo'
      ? valorRecente(vivo.decodeAtivo, ref, 3)
      : (vivo.modo === 'ultimo' ? valorRecente(vivo.pedidos[0].decode, ref, Infinity) : null);
    const somar = (campoTokens) => (vivo.pedidos.length
      ? vivo.pedidos.reduce((s, p) => (s === null || p[campoTokens] === null ? null : s + p[campoTokens]), 0)
      : null);
    const mostrarTotalAgora = vivo.modo === 'vivo' && vivo.multi;
    const rotuloAgora = vivo.modo === 'ultimo' ? 'at end' : 'now';
    el('vivo-agora').innerHTML =
      `<span>${mostrarTotalAgora ? '<i class="marca-total"></i>' : '<i style="background: var(--serie-2)"></i>'}Prefill ${htmlNumero(prefillAgora, 0, FONTES.live_throughput)} <small>tok/s ${rotuloAgora}${mostrarTotalAgora ? ', total' : ''}</small></span>` +
      `<span>${mostrarTotalAgora ? '<i class="marca-total"></i>' : '<i style="background: var(--serie-1)"></i>'}Decode ${htmlNumero(decodeAtual, 1, FONTES.live_throughput)} <small>tok/s ${rotuloAgora}${mostrarTotalAgora ? ', total' : ''}</small></span>` +
      `<span class="tokens">${htmlNumero(somar('prefillTokens'), 0, FONTES.live_throughput)} <small>prompt tokens computed</small> · ` +
      `${htmlNumero(somar('decodeTokens'), 0, FONTES.live_throughput)} <small>generated</small></span>`;
    el('vivo-legenda').innerHTML = vivo.multi
      ? [...vivo.prefill.slice(1), vivo.prefill[0]].map((s) => (s.total
        ? `<span><i class="marca-total"></i>${escapar(s.rotulo)}</span>`
        : `<span class="${s.ativo ? '' : 'legenda-ociosa'}"><i style="background: ${escapar(s.cor)}"></i>${escapar(s.rotulo)}</span>`)).join('')
      : '<span><i style="background: var(--serie-2)"></i>Prefill</span><span><i style="background: var(--serie-1)"></i>Decode</span>';
    desenharCanvasesVivo();
    if (el('dados-vivo').closest('details').open) renderizarDadosVivo();
    atualizarDicaVivo();
  }

  /**
   * Draw the two canvases of the live chart from `painel.vivo` and keep their geometry for the tooltip.
   * @returns {void}
   * @llmdoc The mouse only moves the guide line, so it calls this and not `renderizarVivo`, which also rebuilds the series,
   *         the numbers, the legend and the table.
   */
  function desenharCanvasesVivo() {
    const vivo = painel.vivo;
    if (!vivo) return;
    const base = { inicio: vivo.inicio, fim: vivo.fim, buracoS: Math.max(2.2, vivo.intervaloS * 2.2), destaqueT: painel.destaqueVivo };
    painel.geometriaVivo = {
      prefill: Graficos.desenharPaineis(el('grafico-vivo-prefill'), { ...base, paineis: [{ titulo: 'Prefill tok/s', series: vivo.prefill }] }),
      decode: Graficos.desenharPaineis(el('grafico-vivo-decode'), { ...base, paineis: [{ titulo: 'Decode tok/s', series: vivo.decode }] }),
    };
  }

  /**
   * Make a function that runs a drawing at most once per frame of the screen.
   * @param {Function} desenhar Drawing, without parameters.
   * @returns {{agendar: Function, cancelar: Function}} `agendar` asks for the next frame, `cancelar` gives it up.
   * @llmdoc The mouse sends more movements than the screen has frames.
   */
  function umaVezPorQuadro(desenhar) {
    let quadro = 0;
    return {
      agendar() {
        if (!quadro) quadro = requestAnimationFrame(() => { quadro = 0; desenhar(); });
      },
      cancelar() {
        cancelAnimationFrame(quadro);
        quadro = 0;
      },
    };
  }

  const quadroVivo = umaVezPorQuadro(desenharCanvasesVivo);
  const quadroVazao = umaVezPorQuadro(renderizarVazao);

  /**
   * Show the HTML of a tooltip, writing it only when it changed.
   * @param {HTMLElement} dica Tooltip.
   * @param {string} html Safe HTML.
   * @returns {void}
   * @llmdoc The mouse moves many times over the same point of the chart.
   */
  function mostrarHtmlDica(dica, html) {
    if (painel.htmlDicas.get(dica) !== html) {
      dica.innerHTML = html;
      painel.htmlDicas.set(dica, html);
    }
    dica.style.display = 'block';
  }

  /**
   * Fill the data table of the live chart, its accessible alternative.
   * @returns {void}
   * @llmdoc One row per second of the main series (single request or batch total), newest first; runs only while open.
   */
  function renderizarDadosVivo() {
    const vivo = painel.vivo;
    if (!vivo) { el('dados-vivo').innerHTML = '<tr><td colspan="3">No data.</td></tr>'; return; }
    const prefill = new Map(Graficos.pontosNaJanela(vivo.prefillRef.pontos, vivo.inicio, vivo.fim).map((p) => [p.t, p.v]));
    const decode = new Map(Graficos.pontosNaJanela(vivo.decodeRef.pontos, vivo.inicio, vivo.fim).map((p) => [p.t, p.v]));
    const tempos = [...new Set([...prefill.keys(), ...decode.keys()])].sort((a, b) => b - a);
    const linhas = tempos.filter((t) => Number.isFinite(prefill.get(t)) || Number.isFinite(decode.get(t)));
    el('dados-vivo').innerHTML = linhas.map((t) => `<tr><td class="num">${formatarHora(t)}</td>` +
      `<td class="num">${formatar(prefill.get(t) ?? null, 0)}</td><td class="num">${formatar(decode.get(t) ?? null, 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data.</td></tr>';
  }

  /**
   * Show the tooltip of the live chart at the second closest to the mouse, with the guide line in both charts.
   * @param {'prefill'|'decode'} lado Canvas that got the mouse.
   * @param {number} clientX Horizontal position of the mouse in the window.
   * @returns {void}
   * @llmdoc Lists time, prefill and decode (in a batch, the total and each slot, up to 8). It is positioned inside the common
   *         frame, so the edges of the column do not cut it.
   */
  function mostrarDicaVivo(lado, clientX) {
    const g = painel.geometriaVivo && painel.geometriaVivo[lado];
    const vivo = painel.vivo;
    const dica = el('dica-vivo');
    if (!g || !vivo) { dica.style.display = 'none'; return; }
    const caixa = el(`grafico-vivo-${lado}`).getBoundingClientRect();
    const xMouse = clientX - caixa.left;
    if (xMouse < g.area.esq || xMouse > g.area.dir) { esconderDicaVivo(); return; }
    const t = g.inicio + ((xMouse - g.area.esq) / (g.area.dir - g.area.esq)) * (g.fim - g.inicio);
    const perto = (pontos) => Graficos.pontosNaJanela(pontos, g.inicio, g.fim)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const tol = Math.max(0.6, (g.fim - g.inicio) / 60);
    const linhas = vivo.prefill.map((s, i) => {
      const pp = perto(s.pontos);
      const pd = perto(vivo.decode[i].pontos);
      const pf = pp && Math.abs(pp.t - t) <= tol ? pp.v : null;
      const dc = pd && Math.abs(pd.t - t) <= tol ? pd.v : null;
      return { s, pf, dc, tRef: (pp && Math.abs(pp.t - t) <= tol ? pp.t : null) ?? (pd && Math.abs(pd.t - t) <= tol ? pd.t : null) };
    });
    const tRef = linhas.map((l) => l.tRef).find((x) => x !== null);
    if (tRef === undefined) { esconderDicaVivo(); return; }
    if (painel.destaqueVivo !== tRef) {
      painel.destaqueVivo = tRef;
      quadroVivo.agendar();
    }
    let htmlDica = `<div class="num" style="color: var(--texto-3)">${formatarHora(tRef)}</div>`;
    if (vivo.multi) {
      const linhaTotal = linhas.find((l) => l.s.total) || null;
      const linhasVagas = linhas.filter((l) => !l.s.total && (l.pf !== null || l.dc !== null));
      const LIMITE_VAGAS_DICA = 8;
      const vagasExibir = linhasVagas.length > LIMITE_VAGAS_DICA
        ? [...linhasVagas].sort((a, b) => ((b.dc ?? 0) + (b.pf ?? 0)) - ((a.dc ?? 0) + (a.pf ?? 0))).slice(0, LIMITE_VAGAS_DICA)
        : linhasVagas;
      const ocultas = Math.max(0, linhasVagas.length - vagasExibir.length);
      const exibidas = linhaTotal ? [linhaTotal, ...vagasExibir] : vagasExibir;
      htmlDica += exibidas
        .map((l) => `<div><span style="color: ${escapar(l.s.cor)}">●</span> ${escapar(l.s.rotulo)}: prefill ${htmlNumero(l.pf, 0, FONTES.live_throughput)} · decode ${htmlNumero(l.dc, 1, FONTES.live_throughput)}</div>`)
        .join('');
      if (ocultas > 0) {
        htmlDica += `<div style="color: var(--texto-3)">+${ocultas} more slots</div>`;
      }
    } else {
      htmlDica += `<div><span style="color: var(--serie-2)">●</span> Prefill ${htmlNumero(linhas[0].pf, 0, FONTES.live_throughput)} tok/s</div>` +
        `<div><span style="color: var(--serie-1)">●</span> Decode ${htmlNumero(linhas[0].dc, 1, FONTES.live_throughput)} tok/s</div>`;
    }
    mostrarHtmlDica(dica, htmlDica);
    const moldura = el('moldura-vivo').getBoundingClientRect();
    const xLocal = (caixa.left - moldura.left) + g.x(tRef);
    const yLocal = (caixa.top - moldura.top) + 8;
    const esquerda = xLocal + 12 + dica.offsetWidth <= moldura.width - 4
      ? xLocal + 12
      : Math.max(4, xLocal - dica.offsetWidth - 12);
    dica.style.left = `${esquerda}px`;
    dica.style.top = `${yLocal}px`;
  }

  /**
   * Keep the mouse position over the live chart and show the tooltip there.
   * @param {'prefill'|'decode'} lado Canvas that got the mouse.
   * @param {MouseEvent} evento Mouse movement.
   * @returns {void}
   * @llmdoc The position is kept for `atualizarDicaVivo`.
   */
  function moverMouseVivo(lado, evento) {
    painel.mouseVivo = { lado, clientX: evento.clientX };
    atualizarDicaVivo();
  }

  /**
   * Forget the mouse and hide the tooltip of the live chart.
   * @returns {void}
   * @llmdoc Mouse leaving the canvas.
   */
  function sairMouseVivo() {
    painel.mouseVivo = null;
    esconderDicaVivo();
  }

  /**
   * Show the tooltip of the live chart again for a mouse that did not move.
   * @returns {void}
   * @llmdoc The window of the chart moves on every event, so the second under a still mouse changes.
   */
  function atualizarDicaVivo() {
    if (painel.mouseVivo) mostrarDicaVivo(painel.mouseVivo.lado, painel.mouseVivo.clientX);
  }

  /**
   * Hide the tooltip of the live chart and its guide line.
   * @returns {void}
   * @llmdoc Mouse outside the chart area, or no value near it.
   */
  function esconderDicaVivo() {
    el('dica-vivo').style.display = 'none';
    quadroVivo.cancelar();
    if (painel.destaqueVivo !== null) {
      painel.destaqueVivo = null;
      desenharCanvasesVivo();
    }
  }

  /* ---------------- Rendering ---------------- */

  /**
   * Pick the last request that ended with success.
   * @returns {Object|undefined} Most recent row with status 200.
   * @llmdoc A failed attempt is shown apart and never borrows the rates of another request.
   */
  function ultimaConcluida() {
    return painel.requisicoes?.find((r) => numero(r.status) === 200);
  }

  /**
   * Read a value of the last successful request.
   * @param {string} nome Field of the request row.
   * @returns {number|null} Measurement, or null; it never falls back to another request.
   * @llmdoc Rows written by older versions do not have every field.
   */
  function daUltima(nome) {
    return numero(ultimaConcluida()?.[nome]);
  }

  /**
   * Fill the last request, the resident weights and the prefix cache.
   * @returns {void}
   * @llmdoc A number that was not recorded leaves the strip. The cache comes from `state.prefix_cache`, and the reuse of the
   *         last request from its row in `/api/requisicoes`.
   */
  function renderizarResumo() {
    const r = ultimaConcluida();
    const h = instante(r?.time);
    el('ultima-hora').textContent = painel.falhaRequisicoes ? 'history not updating' : r ? (h === null ? 'no time' : formatarHora(h)) : 'none yet';
    const tentativa = painel.requisicoes?.[0];
    const aviso = el('ultima-tentativa');
    aviso.hidden = !tentativa || tentativa === r;
    if (!aviso.hidden) {
      aviso.textContent = `Latest attempt ${tentativa.status === 499 ? 'was cancelled' : 'failed'}; showing the last successful one.`;
    }
    const dados = [['Decode', daUltima('tok_s'), 1, 'tok/s'], ['Prefill', daUltima('prefill_tok_s'), 0, 'tok/s'],
      ['TTFT (prefill)', daUltima('ttft_ms'), 0, 'ms'], ['Swap prep', daUltima('setup_ms'), 0, 'ms'],
      ['TTFT (engine)', daUltima('ttft_with_setup_ms'), 0, 'ms'], ['Output', daUltima('output'), 0, 'tok']];
    const presentes = dados.filter(([, valor]) => valor !== null);
    el('resumo-requisicao').innerHTML = presentes.length
      ? presentes.map(([nome, valor, casas, unidade]) => `<div><span>${nome}</span><strong class="num">${formatar(valor, casas)}<small>${unidade}</small></strong></div>`).join('')
      : '<div class="vazio">No completed request yet.</div>';

    const est = painel.estadoMotor;
    const motor = est?.real_engine;
    let textoResidente;
    if (!motor) {
      textoResidente = est ? 'No resident (simulated engine)' : '—';
    } else if (motor.resident_pid === null || motor.resident_pid === undefined) {
      textoResidente = motor.contaminated === true
        ? 'Worker unavailable · held after failure'
        : 'Worker unavailable · PID pending';
    } else {
      const situacao = motor.contaminated === true
        ? 'held after failure'
        : motor.contaminated === false
          ? 'verified via channel'
          : 'channel not read yet';
      textoResidente = `PID ${motor.resident_pid} · ${situacao}`;
    }
    el('pesos-residentes').textContent = textoResidente;
    renderizarCache(est?.prefix_cache, r);
  }

  /**
   * Fill the prefix cache (KV) card.
   * @param {Object|undefined} cache `state.prefix_cache`.
   * @param {Object|undefined} r Last finished request.
   * @returns {void}
   * @llmdoc On: mode, reuse of the last request, nodes of the Radix tree, slots holding a prefix and totals since the load.
   *         Off: "Off" with the reason of the server in the tooltip. Without the block: "—" (the engine does not report it).
   */
  function renderizarCache(cache, r) {
    const etiqueta = el('cache-etiqueta');
    const principal = el('cache-prefixo');
    const detalhe = el('cache-detalhe');
    el('cartao-cache').title = cache?.origin ? `Enabled by ${cache.origin}` : cache?.reason || '';
    if (!cache || typeof cache.available !== 'boolean') {
      etiqueta.textContent = '—';
      etiqueta.dataset.nivel = '';
      principal.textContent = 'Not reported by the engine';
      detalhe.textContent = '';
      return;
    }
    etiqueta.textContent = cache.available ? 'On' : 'Off';
    etiqueta.dataset.nivel = cache.available ? 'ok' : '';
    if (!cache.available) {
      principal.textContent = 'Off in the current profile';
      detalhe.textContent = 'Every request recomputes the full prompt.';
      return;
    }
    const prompt = numero(r?.prompt);
    const reusado = numero(r?.reused);
    principal.innerHTML = r && prompt !== null && reusado !== null
      ? `Last request: <span class="num">${formatar(reusado, 0)}</span> of <span class="num">${formatar(prompt, 0)}</span> prompt tokens reused` +
        (prompt > 0 ? ` <small>(${formatar((reusado / prompt) * 100, 0)}%)</small>` : '')
      : 'Last request: —';
    const partes = [cache.mode === 'slot' ? 'Radix tree, per slot' : cache.mode === 'session' ? 'Session prefix' : 'Prefix reuse'];
    const posicoes = Array.isArray(cache.positions_per_slot) ? cache.positions_per_slot.map(numero) : null;
    if (numero(cache.radix_nodes) !== null) partes.push(`${formatar(numero(cache.radix_nodes), 0)} Radix nodes`);
    if (posicoes) partes.push(`${posicoes.filter((p) => p > 0).length}/${posicoes.length} slots holding a prefix`);
    else if (numero(cache.saved_position) !== null) partes.push(`${formatarTokens(numero(cache.saved_position))} tokens stored`);
    if (numero(cache.reuses) !== null) {
      partes.push(`${formatar(numero(cache.reuses), 0)} hits · ${formatarTokens(numero(cache.reused_tokens))} tokens since load`);
    }
    detalhe.textContent = partes.join(' · ');
  }

  /**
   * Extract the ID and the display name of the live model from the engine state or from the catalog.
   * @param {Object|null} est State of the event stream.
   * @param {Object|null} catalogo Catalog of `GET /api/modelos`.
   * @returns {{id: string, nome: string}} ID and name, empty when missing.
   * @llmdoc The state is the truth in real time; the catalog only fills what it lacks.
   */
  function obterModeloVivoPainel(est, catalogo) {
    const ativo = est && est.active_model && typeof est.active_model === 'object' ? est.active_model : null;
    const idBruto = (ativo && ativo.id) || (est && (est.model || est.model_name)) ||
      (catalogo && catalogo.active_model) || '';
    let id = String(idBruto);
    let nome = String((est && est.model_name) || (ativo && ativo.name) || id);
    if (!id && catalogo && Array.isArray(catalogo.models)) {
      const mCat = catalogo.models.find((m) => m.active) || null;
      if (mCat && mCat.id) {
        id = String(mCat.id);
        nome = String(mCat.name || mCat.id);
      }
    }
    return { id, nome };
  }

  /**
   * Tell whether the engine or the connection prevents a switch right now.
   * @param {Object|null} est Live engine state.
   * @returns {boolean} `true` when the dropdowns must stay locked.
   * @llmdoc Unlocked in `idle` and also in `error` without active requests (a switch is the way to recover the engine);
   *         locked without the event stream, with requests running or waiting, and during a start or another switch.
   */
  function motorOcupadoParaTroca(est) {
    if (!est || conexao.estado !== 'vivo') return true;
    if (est.state !== 'idle' && est.state !== 'error') return true;
    if (Number(est.in_flight) > 0 || Number(est.queue) > 0) return true;
    if (est.model_switch && est.model_switch.in_progress) return true;
    if (est.engine_start && est.engine_start.phase === 'starting') return true;
    return false;
  }

  /**
   * Update the model (`#topo-modelo`) and profile (`#topo-perfil`) dropdowns of the top bar.
   * @returns {void}
   * @llmdoc Without the event stream both show "Offline" and are locked. The model dropdown lists every model, and the
   *         profile one only the profiles of the loaded model (`<model>|<profile>`).
   */
  function renderizarSeletoresTopo() {
    const selModelo = painel.seletorModelo;
    const selPerfil = painel.seletorPerfil;
    if (!selModelo || !selPerfil) return;

    const est = painel.estadoMotor;
    const catalogo = painel.catalogoModelos;
    const online = conexao.estado === 'vivo' || Boolean(window.EXEMPLO_APP);
    const modelos = catalogo && Array.isArray(catalogo.models) ? catalogo.models : [];
    const { id: idVivo, nome: nomeVivo } = obterModeloVivoPainel(est, catalogo);
    const temTrocaSSE = Boolean(est && est.model_switch && typeof est.model_switch === 'object');
    const troca = temTrocaSSE
      ? (est.model_switch.in_progress ? est.model_switch : null)
      : (catalogo && catalogo.switch && catalogo.switch.in_progress ? catalogo.switch : null);
    const trocando = Boolean(troca);
    const ocupado = motorOcupadoParaTroca(est);
    const podeTrocarBase = !window.EXEMPLO_APP && online && !trocando && Boolean(catalogo && catalogo.switch_enabled) && !ocupado;

    let destinosModelo = 0;
    const opcoesModelo = modelos.map((item) => {
      const dims = [];
      if (item.layers) dims.push(`${item.layers}L`);
      if (item.experts) dims.push(`${item.experts}E${item.top_k ? ` top-${item.top_k}` : ''}`);
      if (item.precision) dims.push(item.precision);
      const desligada = item.available === false && item.id !== idVivo;
      if (!desligada && item.id !== idVivo) destinosModelo += 1;
      return {
        valor: item.id,
        texto: item.name + (item.available === false ? ' (unavailable)' : ''),
        detalhe: dims.join(' · '),
        dica: item.description || '',
        desligada,
      };
    });
    if (idVivo && !opcoesModelo.some((o) => o.valor === idVivo)) {
      opcoesModelo.unshift({ valor: idVivo, texto: nomeVivo || idVivo, detalhe: '', dica: '', desligada: false });
    }
    if (!opcoesModelo.length) {
      opcoesModelo.push({ valor: '', texto: online ? (nomeVivo || '—') : 'Offline', detalhe: '', dica: '', desligada: false });
    }
    selModelo.definirOpcoes(opcoesModelo);
    const modeloExibido = trocando && troca.model ? troca.model : idVivo;
    selModelo.definirValor(
      online ? modeloExibido : '',
      online ? (modeloExibido || nomeVivo || '—') : 'Offline'
    );
    const modeloCatAtivo = modelos.find((m) => m.id === idVivo) || modelos.find((m) => m.active) || null;
    const dicaModelo = !online
      ? 'Disconnected from the engine stream'
      : modeloCatAtivo && modeloCatAtivo.description
        ? `Active model: ${nomeVivo || idVivo}\n${modeloCatAtivo.description}`
        : idVivo
          ? `Active model: ${nomeVivo || idVivo}`
          : 'Active model not reported by the engine';
    selModelo.definirEstadoVisual({
      trocando,
      ponto: !online || (est && est.state === 'error') ? 'erro' : 'padrao',
      titulo: dicaModelo,
    });
    selModelo.definirDesabilitado(!podeTrocarBase || destinosModelo < 1);

    const vivo = (est && est.active_profile) || (catalogo && catalogo.active_profile) || null;
    const rotuloVivo = (vivo && (vivo.label || vivo.id)) || '';
    const catalogado = !vivo || !vivo.id || vivo.cataloged !== false;
    const idModeloBase = idVivo || (modeloCatAtivo ? modeloCatAtivo.id : '');
    const valorVivo = idModeloBase && vivo && vivo.id ? `${idModeloBase}${SEPARADOR_MODELO_PERFIL}${vivo.id}` : '';
    let destinosPerfil = 0;

    const gruposPerfil = modelos.filter((m) => m.id === idModeloBase || (!idModeloBase && m.active)).map((m) => {
      const perfis = Array.isArray(m.profiles) ? m.profiles : [];
      const opcoes = perfis.map((p) => {
        const valor = `${m.id}${SEPARADOR_MODELO_PERFIL}${p.id}`;
        const desligada = !p.switchable && valor !== valorVivo;
        if (!desligada && valor !== valorVivo) destinosPerfil += 1;
        return {
          valor,
          texto: (p.label || p.id) + (p.switchable ? '' : p.on_trial ? ' (in validation)' : ' (not switchable)'),
          detalhe: '',
          dica: `${p.slots} concurrent requests, ${formatar(p.context, 0)} tokens each`,
          desligada,
        };
      });
      if (valorVivo && !opcoes.some((o) => o.valor === valorVivo)) {
        opcoes.push({
          valor: valorVivo,
          texto: rotuloVivo + (catalogado ? '' : ' (not in catalog)'),
          detalhe: '',
          dica: '',
          desligada: false,
        });
      }
      return { rotulo: '', opcoes };
    }).filter((g) => g.opcoes.length > 0);

    if (!gruposPerfil.length) {
      gruposPerfil.push({
        rotulo: '',
        opcoes: [{
          valor: valorVivo,
          texto: online ? (rotuloVivo || '—') : 'Offline',
          detalhe: '',
          dica: '',
          desligada: false,
        }],
      });
    }
    selPerfil.definirOpcoes(gruposPerfil);
    const perfilExibido = trocando && troca.model && troca.profile
      ? `${troca.model}${SEPARADOR_MODELO_PERFIL}${troca.profile}`
      : valorVivo;
    selPerfil.definirValor(
      online ? perfilExibido : '',
      online ? (rotuloVivo || '—') : 'Offline'
    );
    const dicaPerfil = !online
      ? 'Disconnected from the engine stream'
      : rotuloVivo
        ? `Active profile: ${rotuloVivo} per slot${catalogado ? '' : ' (not declared by any production of this model)'}` +
          (destinosPerfil ? '\nSelect another profile of this model to switch; the model selector switches models.'
            : '\nNo other switchable profile is registered.')
        : 'Active profile not reported by the engine. Source: active_profile of the state';
    selPerfil.definirEstadoVisual({
      catalogado: !online || catalogado,
      trocando,
      titulo: dicaPerfil,
    });
    selPerfil.definirDesabilitado(!podeTrocarBase || destinosPerfil < 1);
  }

  /**
   * Read `GET /api/modelos` to fill the dropdowns and the time limit of a switch.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the last catalog (the server may be restarting in a switch). Does nothing with sample data.
   */
  async function carregarCatalogoModelos() {
    if (window.EXEMPLO_APP) return;
    try {
      painel.catalogoModelos = await buscarJSON('/api/modelos');
      window.ModalApp.definirPrazo(painel.catalogoModelos.switch_timeout_s);
    } catch (erro) {
      console.error('Failed to read /api/modelos', erro);
    }
    renderizarSeletoresTopo();
    if (painel.catalogoModelos && painel.catalogoModelos.switch && painel.catalogoModelos.switch.in_progress) {
      const promessa = window.ModalApp.acompanharTroca(painel.catalogoModelos.switch);
      if (promessa) promessa.then(carregarCatalogoModelos);
    }
  }

  /**
   * Ask for a model or profile switch through the shared dialog, which confirms, sends the request and follows it.
   * @param {string} modeloDestino ID of the chosen model.
   * @param {string|null} [perfilDestino=null] ID of the chosen profile (for example `4x65536`), or `null` for the default
   *        one of the model.
   * @returns {Promise<void>}
   * @llmdoc Same route and same dialog as the chat. After the dialog closes, the catalog is read again, so the dropdowns
   *         show what the server really runs.
   */
  async function solicitarTrocaPainel(modeloDestino, perfilDestino = null) {
    const est = painel.estadoMotor;
    const catalogo = painel.catalogoModelos;
    const { id: modeloOrigem } = obterModeloVivoPainel(est, catalogo);
    const vivo = (est && est.active_profile) || (catalogo && catalogo.active_profile) || null;
    const perfil = perfilDestino || null;
    const mesmoModelo = Boolean(modeloOrigem && modeloDestino === modeloOrigem);
    const mesmoPerfil = !perfil || Boolean(vivo && vivo.id === perfil);
    if (!modeloDestino || (mesmoModelo && mesmoPerfil) || window.EXEMPLO_APP ||
        motorOcupadoParaTroca(est) || window.ModalApp.aberto()) {
      renderizarSeletoresTopo();
      return;
    }
    const modelos = catalogo && Array.isArray(catalogo.models) ? catalogo.models : [];
    const modeloCat = modelos.find((m) => m.id === modeloDestino) || null;
    const perfisDestino = modeloCat && Array.isArray(modeloCat.profiles) ? modeloCat.profiles : [];
    const perfilObj = perfil
      ? perfisDestino.find((p) => p.id === perfil) || null
      : perfisDestino.find((p) => p.default) || null;
    await window.ModalApp.trocarModelo({
      titulo: mesmoModelo ? 'Switch profile' : 'Switch model',
      origem: {
        modelo: modeloOrigem || null,
        perfilRotulo: vivo ? (vivo.label || vivo.id || null) : null,
        producao: vivo ? vivo.production : null,
      },
      destino: {
        modelo: modeloDestino,
        perfil,
        perfilRotulo: perfilObj ? perfilObj.label : perfil,
        producao: perfilObj ? perfilObj.production : null,
      },
    });
    await carregarCatalogoModelos();
    renderizarSeletoresTopo();
  }

  /**
   * Open the progress of a switch in progress that this page did not ask for, and reload the catalog when it ends.
   * @returns {void}
   * @llmdoc Runs on every event. `ModalApp.acompanharTroca` opens neither over another dialog nor twice for one switch.
   */
  function acompanharTrocaEmCurso() {
    const est = painel.estadoMotor;
    if (window.EXEMPLO_APP || !est || !est.model_switch) return;
    const emCursoAgora = Boolean(est.model_switch.in_progress);
    const acabou = Boolean(painel.trocaSSERecente) && !emCursoAgora;
    painel.trocaSSERecente = emCursoAgora;
    if (acabou) {
      carregarCatalogoModelos();
      return;
    }
    const promessa = window.ModalApp.acompanharTroca(est.model_switch);
    if (promessa) promessa.then(carregarCatalogoModelos);
  }

  /**
   * Update the top bar: model, profile, weights mode, state, tok/s and uptime.
   * @returns {void}
   * @llmdoc The decode rate is the one of the live chart. The weights mode comes from `gdn_mxfp4_mode`; without it, "—".
   */
  function renderizarTopo() {
    const est = painel.estadoMotor;
    renderizarSeletoresTopo();
    const modoPesos = el('topo-modo-pesos');
    const codigo = est ? est.gdn_mxfp4_mode : undefined;
    const modo = Number.isInteger(codigo) ? (MODOS_PESOS[codigo] || ['Unknown', `Unknown weights mode ${codigo}`]) : null;
    modoPesos.textContent = modo ? modo[0] : '—';
    modoPesos.title = modo ? modo[1] : 'No data. Source: gdn_mxfp4_mode of the state';
    modoPesos.style.color = Number.isInteger(codigo) && codigo !== 0 ? 'var(--destaque)' : '';
    const nomeEstado = est && est.state;
    const topoEstado = el('topo-estado');
    const troca = est && est.model_switch && est.model_switch.in_progress ? est.model_switch : null;
    const partida = est && est.engine_start ? est.engine_start : null;
    topoEstado.textContent = troca ? `Switching to ${troca.model || troca.production}${troca.profile_label ? ` · ${troca.profile_label}` : ''}`
      : partida && partida.phase === 'starting' ? 'Engine starting'
        : nomeEstado ? (ROTULOS_ESTADO[nomeEstado] || nomeEstado) : '—';
    topoEstado.style.color = nomeEstado === 'error' ? 'var(--perigo)' : nomeEstado === 'generating' ? 'var(--destaque)' : nomeEstado === 'reading' ? 'var(--serie-2)' : '';
    definirNumero(el('topo-tok'), decodeAgora(), 1, FONTES.live_throughput);
    const noAr = painel.noAr ? painel.noAr.segundos + (Date.now() / 1000 - painel.noAr.recebidoEm) : null;
    el('topo-no-ar').textContent = formatarDuracao(noAr);
    el('topo-no-ar').classList.toggle('ausente', noAr === null);
    el('topo-no-ar').title = noAr === null ? 'No data. Source: server, uptime_s in the /api/metricas SSE' : '';
  }

  /**
   * Update the state pills, the progress bar and the caption.
   * @returns {void}
   * @llmdoc Prefill uses the progress of the prompt; decode uses the token progress when the engine reports it, otherwise the
   *         bar is indeterminate. In a batch with more than one busy slot, the caption counts the slots by phase.
   */
  function renderizarEstadoModelo() {
    const est = painel.estadoMotor || {};
    const nome = est.state;
    const fila = profundidadeFila();
    document.querySelectorAll('#pilulas .pilula').forEach((p) => {
      const alvo = p.dataset.estado;
      p.classList.toggle('ativa', alvo === nome || (alvo === 'queued' && fila > 0));
    });
    el('pilula-fila').textContent = fila > 0 ? `· ${fila}` : '';
    const req = est.current_request || null;
    const sequencias = Array.isArray(est.sequences) ? est.sequences : [];
    const progresso = req ? numero(req.progress) : null;
    const tokens = req ? numero(nome === 'generating' ? req.output_tokens : req.tokens) : null;
    const barra = el('progresso-barra');
    const caixa = el('progresso');
    const ativoProgresso = ['reading', 'generating', 'queued'].includes(nome);
    let legenda;
    // The track always keeps its place, so the page does not jump between idle and busy.
    caixa.hidden = false;
    caixa.dataset.ativo = ativoProgresso ? 'sim' : 'nao';
    caixa.dataset.indeterminado = 'nao';
    if ((nome === 'reading' || nome === 'generating') && sequencias.length > 1) {
      const lendo = sequencias.filter((s) => s.state === 'admitting' || s.state === 'reading').length;
      caixa.dataset.indeterminado = 'sim';
      barra.style.width = '0';
      legenda = `${sequencias.length} of ${numero(est.slots) ?? '—'} slots busy · ${lendo} prefill · ${sequencias.length - lendo} decode`;
    } else if (nome === 'reading' || nome === 'generating') {
      const taxa = nome === 'generating' ? decodeAgora() : null;
      if (progresso === null) caixa.dataset.indeterminado = 'sim';
      barra.style.width = `${Math.round(Math.max(0, Math.min(1, progresso ?? 0)) * 100)}%`;
      legenda = (nome === 'reading' ? 'Prefill' : 'Decode') +
        (tokens !== null ? ` · ${formatar(tokens, 0)} ${nome === 'reading' ? 'prompt tokens' : 'tokens generated'}` : '') +
        (taxa !== null ? ` · ${formatar(taxa, 1)} tok/s` : '') +
        (progresso !== null ? ` · <span class="num">${formatar(progresso * 100, 0)}%</span>` : '');
    } else if (nome === 'queued') {
      barra.style.width = '0';
      legenda = est.real_engine?.session === 'preparing' ? 'Preparing the engine swap · weights already resident'
        : `Queued · ${htmlNumero(fila, 0, FONTES.queue)} waiting`;
    } else if (nome === 'error') {
      barra.style.width = '0';
      legenda = `<span style="color: var(--perigo)">${escapar(est.real_engine?.last_error?.split('\n')[0].slice(0, 180) || est.message || est.error || 'Engine error')}</span>`;
    } else if (nome === 'idle') {
      barra.style.width = '0';
      legenda = `Ready${numero(est.slots) > 1 ? ` · ${est.slots} slots` : ''}`;
    } else {
      barra.style.width = '0';
      legenda = '<span class="ausente" title="No data. Source: state in the /api/metricas SSE">no engine state</span>';
    }
    const legendaEl = el('progresso-legenda');
    legendaEl.innerHTML = legenda;
    legendaEl.title = legendaEl.textContent || '';
    renderizarGradeVagas(est, sequencias);
  }

  /**
   * Render the strip with every slot of the engine.
   * @param {Object} est Current engine state.
   * @param {Array<Object>} sequencias Active requests by slot (`est.sequences`).
   * @returns {void}
   * @llmdoc Each slot shows its fixed color, its state (`Prefill`, `Decode`, `Busy` or `Idle`) and its current rate, or the KV
   *         tokens it still holds. Without the event stream it says "Offline" and shows nothing of the last event as
   *         current. Hidden with a single slot.
   */
  function renderizarGradeVagas(est, sequencias) {
    const grade = document.getElementById('grade-vagas');
    if (!grade) return;
    const nVagas = Math.max(0, Math.floor(numero(est.slots) ?? 0));
    if (nVagas <= 1) {
      grade.hidden = true;
      grade.innerHTML = '';
      return;
    }
    grade.hidden = false;
    const conectado = conexao.estado === 'vivo';
    const porVaga = new Map();
    const vivoPorVaga = new Map();
    if (conectado) {
      for (const s of sequencias) {
        const idx = numero(s && s.slot);
        if (Number.isInteger(idx) && idx >= 0 && idx < nVagas) porVaga.set(idx, s);
      }
      const pedidosVivos = Array.isArray(painel.vazao?.requests) ? painel.vazao.requests.map(normalizarPedidoVivo) : [];
      for (const p of pedidosVivos) {
        if (p.ativo && Number.isInteger(p.vaga) && p.vaga >= 0 && p.vaga < nVagas) vivoPorVaga.set(p.vaga, p);
      }
    }
    const posCache = conectado
      ? (Array.isArray(est.prefix_cache?.positions_per_slot)
        ? est.prefix_cache.positions_per_slot
        : (Array.isArray(est.active_model?.radix_cache?.positions_per_slot) ? est.active_model.radix_cache.positions_per_slot : []))
      : [];
    const itens = [];
    for (let i = 0; i < nVagas; i += 1) {
      const seq = porVaga.get(i) || null;
      const pv = vivoPorVaga.get(i) || null;
      const corCss = corVaga(i);
      const kvPos = numero(posCache[i]);
      let fase = 'ocioso';
      let rotuloFase = conectado ? 'Idle' : 'Offline';
      let detalhe = conectado
        ? (kvPos !== null && kvPos > 0 ? `${formatarTokens(kvPos)} KV cached` : 'empty')
        : 'disconnected';
      if (conectado && (seq || pv)) {
        const estSeq = seq?.state || pv?.fase || '';
        const ehPrefill = estSeq === 'admitting' || estSeq === 'reading' || estSeq === 'prefill';
        const ehDecode = estSeq === 'generating' || estSeq === 'finishing' || estSeq === 'decode';
        if (ehPrefill) {
          fase = 'lendo';
          rotuloFase = 'Prefill';
        } else if (ehDecode) {
          fase = 'gerando';
          rotuloFase = 'Decode';
        } else {
          fase = 'preparando';
          rotuloFase = 'Busy';
        }
        const taxaDec = pv ? valorRecente(pv.decode, painel.agora, 3) : null;
        const taxaPre = pv ? valorRecente(pv.prefill, painel.agora, 3) : null;
        const tokSaida = numero(seq?.output_tokens) ?? pv?.decodeTokens;
        const tokPrompt = numero(seq?.tokens) ?? pv?.prefillTokens;
        const partes = [];
        if (ehPrefill) {
          if (taxaPre !== null) partes.push(`${formatar(taxaPre, 0)} tok/s`);
          if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        } else if (ehDecode) {
          if (taxaDec !== null) partes.push(`${formatar(taxaDec, 1)} tok/s`);
          if (tokSaida !== null && tokSaida > 0) partes.push(`${formatar(tokSaida, 0)} out`);
          else if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        } else {
          if (tokPrompt !== null && tokPrompt > 0) partes.push(`${formatarTokens(tokPrompt)} prompt`);
        }
        detalhe = partes.length
          ? partes.join(' · ')
          : (kvPos !== null && kvPos > 0 ? `${formatarTokens(kvPos)} KV cached` : 'active');
      }
      itens.push(
        `<div class="vaga-item" data-vaga="${i}" data-fase="${fase}" style="--vaga-cor: ${escapar(corCss)}">` +
          `<span class="vaga-ponto" aria-hidden="true"></span>` +
          `<span class="vaga-nome">Slot ${i + 1}</span>` +
          `<span class="vaga-fase">${rotuloFase}</span>` +
          `<span class="vaga-detalhe num" title="${escapar(detalhe)}">${escapar(detalhe)}</span>` +
        '</div>'
      );
    }
    grade.innerHTML = itens.join('');
  }

  /**
   * Update value, secondary text and sparkline of each hardware card, hiding the ones without a sample.
   * @returns {void}
   * @llmdoc The section title lists the hidden cards, with the reason of the collector (`system_sources[].reason`) in the
   *         tooltip. GPU memory adds the dedicated and the shared counters and needs both; a collector that does not cover
   *         the shared one shows the dedicated memory, with the total when there is one.
   */
  function renderizarCartoes() {
    const escondidos = [];
    for (const c of CARTOES) {
      const cartao = el(`cartao-${c.id}`);
      const valorEl = cartao.querySelector('[data-papel="valor"]');
      const secundaria = cartao.querySelector('[data-papel="secundaria"]');
      const principal = c.tipo === 'memoria' ? 'gpu_mem_dedicated_gb' : c.principal;
      const semCompartilhada = c.tipo === 'memoria' && !Number.isFinite(ultimo('gpu_mem_shared_gb')) &&
        !('gpu_mem_shared_gb' in painel.fontesSistema);
      const disponivel = c.tipo === 'memoria' && !semCompartilhada
        ? Number.isFinite(ultimo(principal)) && Number.isFinite(ultimo('gpu_mem_shared_gb'))
        : Number.isFinite(ultimo(principal));
      cartao.hidden = !disponivel;
      if (!disponivel) {
        const faltante = c.tipo === 'memoria' && Number.isFinite(ultimo(principal)) ? 'gpu_mem_shared_gb' : principal;
        escondidos.push({ titulo: c.titulo, motivo: painel.fontesSistema[faltante]?.reason || 'no recent sample' });
        continue;
      }
      if (semCompartilhada) {
        definirNumero(valorEl, ultimo(principal), 1, FONTES.gpu_mem_dedicated_gb);
        const total = ultimo('gpu_mem_total_gb');
        secundaria.innerHTML = Number.isFinite(total) ? `of ${htmlNumero(total, 0, FONTES.gpu_mem_total_gb)}` : '';
      } else if (c.tipo === 'memoria') {
        const dedicada = ultimo('gpu_mem_dedicated_gb');
        const compartilhada = ultimo('gpu_mem_shared_gb');
        definirNumero(valorEl, dedicada + compartilhada, 1, `${FONTES.gpu_mem_dedicated_gb}; ${FONTES.gpu_mem_shared_gb}`);
        secundaria.innerHTML = `ded ${htmlNumero(dedicada, 1, FONTES.gpu_mem_dedicated_gb)} · sh ${htmlNumero(compartilhada, 1, FONTES.gpu_mem_shared_gb)}`;
      } else {
        const v = ultimo(c.principal);
        definirNumero(valorEl, v, c.casas, FONTES[c.principal]);
        secundaria.innerHTML = (c.secundarias || []).map((s) =>
          `${escapar(s.rotulo)} ${htmlNumero(ultimo(s.nome), s.casas, FONTES[s.nome])}${s.rotulo === 'of' ? '' : ` ${escapar(s.unidade)}`}`).join(' · ');
      }
      Graficos.desenharSparkline(cartao.querySelector('[data-papel="spark"]'), c.series.map((s) => ({
        pontos: serie(s.nome), cor: Graficos.cor(s.cor), preencher: s.preencher,
      })), {
        agora: painel.agora, janelaS: JANELA_SPARK_S, min: c.min, max: c.max, maxFixo: c.maxFixo,
      });
    }
    const nota = el('hardware-ocultos');
    if (conexao.estado !== 'vivo') {
      nota.textContent = 'telemetry disconnected';
      nota.title = '';
    } else {
      nota.textContent = escondidos.length ? `hidden, no data: ${escondidos.map((e) => e.titulo).join(', ')}` : '';
      nota.title = escondidos.map((e) => `${e.titulo}: ${e.motivo}`).join('\n');
    }
  }

  /**
   * Update the values of the advanced groups.
   * @returns {void}
   * @llmdoc Runs only in the advanced mode; the groups are hidden in the basic one.
   */
  function renderizarGrupos() {
    GRUPOS.forEach((g, gi) => g.linhas.forEach((l, li) => {
      definirNumero(el(`grupo-${gi}-${li}`), l.obter(), l.casas, l.fonte);
      el(`grupo-${gi}-${li}-u`).textContent = typeof l.unidade === 'function' ? l.unidade() : l.unidade;
    }));
  }

  /**
   * Draw the context arc and the "used of maximum" text.
   * @returns {void}
   * @llmdoc Uses `state.context_used` and `max_context`; without them, "—" and an empty track.
   */
  function renderizarContexto() {
    const est = painel.estadoMotor || {};
    const usado = numero(est.context_used) ?? ultimo('context_used');
    const maximo = numero(est.max_context);
    const fracao = usado !== null && maximo ? usado / maximo : null;
    Graficos.desenharArco(el('arco-contexto'), fracao);
    definirNumero(el('contexto-pct'), fracao === null ? null : fracao * 100, 1, 'engine: state.context_used and max_context');
    el('contexto-detalhe').innerHTML = `${htmlNumero(usado, 0, FONTES.context_used)} of ${htmlNumero(maximo, 0, 'engine: state.max_context')}`;
  }

  /**
   * Draw the throughput of finished requests over the chosen window.
   * @returns {void}
   * @llmdoc Two panels over one time axis, prefill above decode, each with its own scale; a hole above 2.5 buckets becomes a
   *         gap. Keeps the geometry for the tooltip.
   */
  function renderizarVazao() {
    const vazio = el('vazio-vazao');
    const h = painel.historico;
    const canvas = el('grafico-vazao');
    const paineis = (prefill, decode) => [
      { titulo: 'Prefill tok/s', series: [{ pontos: prefill, cor: Graficos.cor('--serie-2'), preencher: true }] },
      { titulo: 'Decode tok/s', series: [{ pontos: decode, cor: Graficos.cor('--serie-1'), preencher: true }] },
    ];
    if (!h) {
      vazio.style.display = 'grid';
      vazio.textContent = painel.falhaHistorico ? `Failed to read /api/historico: ${painel.falhaHistorico}` : 'Loading history…';
      Graficos.desenharPaineis(canvas, {
        inicio: painel.agora - DURACAO_JANELA_S[painel.janela], fim: painel.agora,
        buracoS: BALDE_HISTORICO_S[painel.janela] * 2.5, paineis: paineis([], []),
      });
      painel.geometriaVazao = null;
      return;
    }
    const decode = h.series.decode_tok_s || [];
    const prefill = h.series.prefill_tok_s || [];
    const temDado = decode.some((p) => Number.isFinite(p.v)) || prefill.some((p) => Number.isFinite(p.v));
    vazio.style.display = temDado ? 'none' : 'grid';
    vazio.textContent = painel.falhaHistorico ? `Failed to read /api/historico: ${painel.falhaHistorico}` : 'No decode or prefill history in this window.';
    painel.geometriaVazao = Graficos.desenharPaineis(canvas, {
      inicio: h.inicio, fim: h.fim, buracoS: h.baldeS * 2.5, destaqueT: painel.destaqueVazao,
      paineis: paineis(prefill, decode),
    });
  }

  /**
   * Fill the table of the history with the same buckets as the chart.
   * @returns {void}
   * @llmdoc A series missing in a bucket stays empty; the time is the start of the bucket.
   */
  function renderizarDadosVazao() {
    const series = painel.historico?.series || {};
    const decode = new Map((series.decode_tok_s || []).map(({ t, v }) => [t, v]));
    const prefill = new Map((series.prefill_tok_s || []).map(({ t, v }) => [t, v]));
    const tempos = [...new Set([...decode.keys(), ...prefill.keys()])].sort((a, b) => b - a);
    el('dados-vazao').innerHTML = tempos.map((t) => `<tr><td>${new Date(t * 1000).toLocaleString(IDIOMA, { hour12: false })}</td>` +
      `<td>${formatar(decode.get(t), 1)}</td><td>${formatar(prefill.get(t), 1)}</td></tr>`).join('') ||
      '<tr><td colspan="3">No data in this window.</td></tr>';
  }

  /**
   * Fill the table of recent requests.
   * @returns {void}
   * @llmdoc The prefill rate is the `prefill_tok_s` the engine measured (computed tokens only). Without it the cell shows "—"
   *         with the source; it is never derived from the TTFT.
   */
  function renderizarRequisicoes() {
    const corpo = el('tabela-requisicoes');
    const lista = painel.requisicoes;
    el('requisicoes-contagem').textContent = lista ? String(lista.length) : '—';
    if (!lista) {
      corpo.innerHTML = `<tr><td colspan="10" class="tabela-vazia">${painel.falhaRequisicoes ? `Failed to read /api/requisicoes: ${escapar(painel.falhaRequisicoes)}` : 'Waiting for /api/requisicoes…'}</td></tr>`;
      return;
    }
    if (!lista.length) {
      corpo.innerHTML = '<tr><td colspan="10" class="tabela-vazia">No requests recorded yet.</td></tr>';
    } else {
      const fonte = 'registry: /api/requisicoes';
      corpo.innerHTML = lista.map((r) => {
        const t = instante(r.time);
        const status = r.status;
        const classeStatus = Number(status) === 200 ? 'ok' : (Number(status) >= 400 ? 'erro' : 'outro');
        const mtp = emPercentual(numero(r.mtp_acceptance));
        const duracao = numero(r.duration_ms);
        const ttft = numero(r.ttft_ms);
        return `<tr>
          <td class="num">${t === null ? '—' : formatarHora(t)}</td>
          <td><span class="status ${classeStatus}">${escapar(status ?? '—')}</span></td>
          <td>${htmlNumero(numero(r.prompt), 0, fonte)}</td>
          <td>${htmlNumero(numero(r.reused), 0, fonte)}</td>
          <td>${htmlNumero(numero(r.output), 0, fonte)}</td>
          <td>${htmlNumero(numero(r.prefill_tok_s), 0, FONTES.prefill_tok_s_requisicao)}</td>
          <td>${htmlNumero(numero(r.tok_s), 1, fonte)}</td>
          <td>${htmlNumero(ttft, 0, fonte)}${ttft === null ? '' : ' ms'}</td>
          <td>${htmlNumero(mtp, 0, fonte)}${Number.isFinite(mtp) ? '%' : ''}</td>
          <td>${htmlNumero(duracao === null ? null : duracao / 1000, 2, fonte)}${duracao === null ? '' : ' s'}</td>
        </tr>`;
      }).join('');
    }
  }

  /**
   * Pick the token mix of a window.
   * @param {Object|null} razao `token_ratio` of the event stream.
   * @param {string} janela `hora`, `dia` or `carga`.
   * @returns {Object|null} Block `{generated, new_prefill, cached}`, or null.
   * @llmdoc The internal window names match the `data-razao` of the buttons.
   */
  function blocoRazao(razao, janela) {
    if (!razao) return null;
    const chaves = { hora: 'last_hour', dia: 'last_24h', carga: 'since_load' };
    return razao[chaves[janela]] || null;
  }

  /**
   * Draw the split bar and the legend of the token mix.
   * @returns {void}
   * @llmdoc Generated, computed prefill and prefill from the cache, with the count and the share of each.
   */
  function renderizarRazao() {
    const bloco = blocoRazao(painel.razao, painel.janelaRazao);
    const partes = [
      { nome: 'Generated', valor: numero(bloco && bloco.generated), cor: '--serie-1' },
      { nome: 'Prefill computed', valor: numero(bloco && bloco.new_prefill), cor: '--serie-2' },
      { nome: 'Prefill from cache', valor: numero(bloco && bloco.cached), cor: '--serie-3' },
    ];
    const total = partes.every((p) => p.valor !== null) ? partes.reduce((s, p) => s + p.valor, 0) : null;
    const fonte = 'registry: token_ratio in the /api/metricas SSE';
    el('razao-barra').innerHTML = total ? partes.map((p) => `<span style="width:${(p.valor / total) * 100}%; background: var(${p.cor})" title="${p.nome}: ${formatar(p.valor, 0)}"></span>`).join('') : '';
    el('razao-barra').title = bloco ? '' : `No data. Source: ${fonte}`;
    el('razao-legenda').innerHTML = partes.map((p) => `<div><span><i style="background: var(${p.cor})"></i>${p.nome}</span>
      <span>${Number.isFinite(p.valor) ? `<span class="num">${formatarTokens(p.valor)}</span>` : htmlNumero(null, 0, fonte)}
      <span class="unidade">${total ? formatar((p.valor / total) * 100, 1) + '%' : ''}</span></span></div>`).join('');
  }

  /**
   * Fill size, request retention and measured growth of the history storage.
   * @returns {void}
   * @llmdoc Uses only what the registry measured, without estimating a future size from the retention.
   */
  function renderizarArmazenamento() {
    const a = painel.armazenamento || {};
    const fonte = 'registry: snapshot.storage in the /api/metricas SSE';
    const tamanho = numero(a.bytes);
    const segundosRetencao = numero(a.retention_s?.requests);
    const retencao = segundosRetencao === null ? null : segundosRetencao / 86400;
    const crescimento = numero(a.growth_bytes_per_day);
    const linha = (rotulo, texto, ausente) => `<li><span class="rotulo">${rotulo}</span><span class="valor num ${ausente ? 'ausente' : ''}" ${ausente ? `title="No data. Source: ${fonte}"` : ''}>${texto}</span></li>`;
    el('armazenamento').innerHTML =
      linha('Size', formatarBytes(tamanho), tamanho === null) +
      linha('Request retention', retencao === null ? '—' : `${formatar(retencao, 0)} days`, retencao === null) +
      linha('Observed growth', crescimento === null ? '—' : `${formatarBytes(crescimento)}/day`, crescimento === null);
  }

  /**
   * List the recent alerts, newest first.
   * @returns {void}
   * @llmdoc The alerts live only in the browser (last 30).
   */
  function renderizarAlertas() {
    el('alertas-contagem').textContent = String(painel.alertas.length);
    el('alertas').innerHTML = painel.alertas.length
      ? painel.alertas.map((a) => `<li data-nivel="${a.nivel}"><span>${a.nivel === 'perigo' ? '⛔' : '⚠'}</span><span>${escapar(a.texto)}</span>
          <span class="quando num">${formatarHora(a.quando)}</span></li>`).join('')
      : '<li class="vazio">No alerts.</li>';
  }

  /**
   * Redraw everything that depends on the event stream.
   * @returns {void}
   * @llmdoc Runs on every event and on theme, mode and size changes. The live chart comes before the top bar and the state
   *         strip, which read its decode rate.
   */
  function renderizarAoVivo() {
    renderizarVivo();
    renderizarTopo();
    renderizarEstadoModelo();
    renderizarResumo();
    renderizarCartoes();
    if (document.documentElement.dataset.modo === 'avancado') renderizarGrupos();
    renderizarContexto();
    renderizarRazao();
    renderizarArmazenamento();
  }

  /**
   * Redraw every block, including the ones that depend on history and requests.
   * @returns {void}
   * @llmdoc A theme or mode change needs a full redraw of the canvases.
   */
  function renderizarTudo() {
    renderizarAoVivo();
    renderizarVazao();
    renderizarRequisicoes();
    renderizarAlertas();
  }

  /* ---------------- Alerts ---------------- */

  /**
   * Record an alert, or renew the one with the same key from the last 2 minutes.
   * @param {string} chave Identity of the alert (for example `erro-req-<id>`).
   * @param {'aviso'|'perigo'} nivel Severity.
   * @param {string} texto Message.
   * @returns {void}
   * @llmdoc Keeps the same alert from filling the list every second.
   */
  function alertar(chave, nivel, texto) {
    const agora = Date.now() / 1000;
    const existente = painel.alertas.find((a) => a.chave === chave && agora - a.quando < 120);
    if (existente) {
      existente.texto = texto;
      existente.quando = agora;
      if (nivel === 'perigo') existente.nivel = 'perigo';
    } else {
      painel.alertas.unshift({ chave, nivel, texto, quando: agora });
      painel.alertas.length = Math.min(painel.alertas.length, 30);
    }
    renderizarAlertas();
  }

  /**
   * Raise the alert that depends on the live event: engine in error.
   * @param {string|undefined} estadoAnterior Engine state in the previous event.
   * @returns {void}
   * @llmdoc Alerts once, on the change to `error`.
   */
  function avaliarAlertas(estadoAnterior) {
    const est = painel.estadoMotor;
    if (est && est.state === 'error' && estadoAnterior !== 'error') {
      alertar(`erro-motor-${Date.now()}`, 'perigo', `Engine error: ${est.message || est.error || 'state "error" without a message'}.`);
    }
  }

  /**
   * Evaluate the new requests: decode rate far below the median of the previous ones, and failed requests.
   * @param {Array<Object>} lista New list of `/api/requisicoes`, newest first.
   * @returns {void}
   * @llmdoc The first load only remembers what is there. A drop means less than 75% of the median of at least 5 previous
   *         requests.
   */
  function avaliarRequisicoesNovas(lista) {
    const chave = (r) => String(r.id ?? `${r.time}|${r.prompt}|${r.output}`);
    if (!painel.vistas) {
      painel.vistas = new Set(lista.map(chave));
      return;
    }
    const novas = lista.filter((r) => !painel.vistas.has(chave(r)));
    for (const r of novas.reverse()) {
      painel.vistas.add(chave(r));
      if (Number(r.status) >= 400) {
        alertar(`erro-req-${chave(r)}`, 'perigo', `Request ended with status ${r.status}.`);
        continue;
      }
      const tok = numero(r.tok_s);
      const anteriores = lista.filter((x) => x !== r && painel.vistas.has(chave(x)))
        .map((x) => numero(x.tok_s)).filter(Number.isFinite).sort((a, b) => a - b);
      if (tok === null || anteriores.length < 5) continue;
      const mediana = anteriores[Math.floor(anteriores.length / 2)];
      if (tok < mediana * 0.75) {
        alertar(`queda-${chave(r)}`, 'aviso', `Decode dropped to ${formatar(tok, 1)} tok/s, ${formatar((1 - tok / mediana) * 100, 0)}% below the ${formatar(mediana, 1)} tok/s median.`);
      }
    }
  }

  /* ---------------- Data ---------------- */

  /**
   * Process one event: normalize, extend the local series and redraw.
   * @param {Object} dados `{snapshot, state, token_ratio, uptime_s, system_sources, live_throughput}`.
   * @returns {void}
   * @llmdoc Also reloads the catalog when the live model changes, and the requests when a generation ends.
   */
  function processarPacote(dados) {
    const retrato = dados.snapshot ?? {};
    const agora = instante(retrato.now) ?? Date.now() / 1000;
    painel.agora = agora;
    painel.fontesSistema = dados.system_sources || {};
    painel.vazao = dados.live_throughput && typeof dados.live_throughput === 'object' ? dados.live_throughput : null;
    const metricas = normalizarInstantaneo(retrato);
    const estadoAnterior = painel.estadoMotor && painel.estadoMotor.state;
    const modeloAnterior = painel.estadoMotor ? obterModeloVivoPainel(painel.estadoMotor, null).id : '';
    painel.estadoMotor = dados.state && typeof dados.state === 'object' ? dados.state : null;
    painel.ultimos = {};
    painel.seriesServidor = {};
    for (const [nome, m] of Object.entries(metricas)) {
      const fonte = painel.fontesSistema[nome];
      painel.ultimos[nome] = fonte?.available === false || (m.medidoEm != null && agora - m.medidoEm > 4)
        ? null : m.valor;
      painel.seriesServidor[nome] = m.serie;
    }
    for (const nome of Object.keys(FONTES)) {
      const lista = painel.seriesLocais[nome] || (painel.seriesLocais[nome] = []);
      if (nome in painel.ultimos && !(nome in painel.fontesSistema) && metricas[nome].medidoEm == null) {
        lista.push({ t: agora, v: painel.ultimos[nome] });
      }
      while (lista.length && lista[0].t < agora - JANELA_SPARK_S - 2) lista.shift();
    }

    const est = painel.estadoMotor || {};
    const noAr = numero(dados.uptime_s);
    painel.noAr = noAr !== null ? { segundos: noAr, recebidoEm: Date.now() / 1000 } : null;
    if (dados.token_ratio) painel.razao = dados.token_ratio;
    if (retrato.storage) painel.armazenamento = retrato.storage;

    renderizarAoVivo();
    acompanharTrocaEmCurso();
    const modeloVivo = obterModeloVivoPainel(est, null).id;
    if (modeloAnterior && modeloVivo && modeloVivo !== modeloAnterior) carregarCatalogoModelos();
    avaliarAlertas(estadoAnterior);
    if ((estadoAnterior === 'generating' || estadoAnterior === 'reading') && est.state !== estadoAnterior && est.state !== 'generating') {
      carregarRequisicoes();
    }
  }

  /**
   * Convert the answer of `/api/historico` into series by name, with the window and the bucket size.
   * @param {Object} bruto `{name: [[bucket start, mean, maximum]]}`.
   * @param {string} janela Window that was asked.
   * @returns {{series: Object<string, Array>, inicio: number, fim: number, baldeS: number}} Normalized history.
   * @llmdoc The bucket size is fixed per window, on the server and in `BALDE_HISTORICO_S`.
   */
  function normalizarHistorico(bruto, janela) {
    const series = {};
    for (const [nome, lista] of Object.entries(bruto || {})) series[nome] = normalizarSerie(lista);
    const fim = Date.now() / 1000;
    return { series, inicio: fim - DURACAO_JANELA_S[janela], fim, baldeS: BALDE_HISTORICO_S[janela] };
  }

  /**
   * Read JSON from a server route.
   * @param {string} url Absolute path.
   * @returns {Promise<*>} Decoded body.
   * @throws {Error} Status outside 2xx, or a body that is not JSON.
   * @llmdoc The caller shows the failure in its own block.
   */
  async function buscarJSON(url) {
    const resposta = await window.SessaoApp.buscar(url, { cache: 'no-store' });
    if (!resposta.ok) throw new Error(`HTTP ${resposta.status}`);
    return resposta.json();
  }

  /**
   * Load the history of the current window and redraw its chart.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the last valid history and shows the reason over the chart.
   */
  async function carregarHistorico() {
    const janela = painel.janela;
    painel.historicoCarregadoEm = Date.now() / 1000;
    try {
      const bruto = await buscarJSON(`/api/historico?janela=${encodeURIComponent(janela)}`);
      if (janela !== painel.janela) return;
      painel.historico = normalizarHistorico(bruto, janela);
      painel.falhaHistorico = null;
    } catch (erro) {
      painel.falhaHistorico = erro.message;
      console.error('Failed to read /api/historico', erro);
    }
    renderizarVazao();
    renderizarDadosVazao();
  }

  /**
   * Load the recent requests, evaluate the alerts and redraw the table.
   * @returns {Promise<void>}
   * @llmdoc Sorted from the newest to the oldest.
   */
  async function carregarRequisicoes() {
    try {
      const lista = await buscarJSON('/api/requisicoes');
      if (!Array.isArray(lista)) throw new Error('response without a request list');
      lista.sort((a, b) => (instante(b.time) ?? 0) - (instante(a.time) ?? 0));
      avaliarRequisicoesNovas(lista);
      painel.requisicoes = lista;
      painel.falhaRequisicoes = null;
    } catch (erro) {
      painel.falhaRequisicoes = erro.message;
      console.error('Failed to read /api/requisicoes', erro);
    }
    renderizarRequisicoes();
    renderizarResumo();
    if (document.documentElement.dataset.modo === 'avancado') renderizarGrupos();
  }

  /* ---------------- Event stream ---------------- */

  /**
   * Update the connection indicator of the top bar.
   * @param {'vivo'|'reconectando'|'desconectado'} estado Connection state.
   * @param {string} texto Displayed text.
   * @returns {void}
   * @llmdoc "Live" only shows when an event arrived less than 4 s ago.
   */
  function indicarConexao(estado, texto) {
    const perdeuFluxo = conexao.estado === 'vivo' && estado !== 'vivo';
    conexao.estado = estado;
    el('ao-vivo').dataset.conexao = estado;
    el('ao-vivo-texto').textContent = texto;
    if (perdeuFluxo) renderizarAoVivo();
  }

  /**
   * Handle the text of one event.
   * @param {string} texto `data` field.
   * @returns {void}
   * @llmdoc Invalid JSON goes to the console and does not close the connection.
   */
  function receberEvento(texto) {
    let dados;
    try {
      dados = JSON.parse(texto);
    } catch (erro) {
      console.error('Invalid SSE packet on /api/metricas', erro, texto);
      return;
    }
    conexao.ultimaMensagem = Date.now();
    conexao.tentativas = 0;
    if (conexao.estado !== 'vivo') indicarConexao('vivo', 'Live');
    processarPacote(dados);
  }

  /**
   * Open, or reopen, the `EventSource` of `/api/metricas`.
   * @returns {void}
   * @llmdoc Closes the previous connection; an error schedules a new attempt. An `EventSource` does not reveal the HTTP status,
   *         so an expired session is found by the periodic requests, which go through `SessaoApp.buscar`.
   */
  function conectar() {
    if (conexao.fonte) conexao.fonte.close();
    clearTimeout(conexao.reconexao);
    const fonte = new EventSource('/api/metricas');
    conexao.fonte = fonte;
    conexao.ultimaMensagem = Date.now();
    fonte.onmessage = (e) => receberEvento(e.data);
    fonte.addEventListener('metricas', (e) => receberEvento(e.data));
    fonte.onerror = () => {
      if (conexao.fonte !== fonte) return;
      fonte.close();
      conexao.fonte = null;
      agendarReconexao();
    };
  }

  /**
   * Schedule a new connection attempt, after 1, 2, 4, 8 and then 10 s.
   * @returns {void}
   * @llmdoc Shows "Reconnecting in N s" in the indicator.
   */
  function agendarReconexao() {
    clearTimeout(conexao.reconexao);
    const espera = Math.min(10000, 1000 * 2 ** conexao.tentativas);
    conexao.tentativas += 1;
    indicarConexao(conexao.tentativas > 4 ? 'desconectado' : 'reconectando', `Reconnecting in ${Math.round(espera / 1000)} s`);
    conexao.reconexao = setTimeout(conectar, espera);
  }

  /**
   * Watch for silence: 4 s without an event marks a delay, 8 s forces a new connection.
   * @returns {void}
   * @llmdoc Runs every second and also moves the uptime clock between events.
   */
  function vigiar() {
    const silencio = (Date.now() - conexao.ultimaMensagem) / 1000;
    if (conexao.fonte && silencio > 8) {
      conexao.fonte.close();
      conexao.fonte = null;
      agendarReconexao();
    } else if (conexao.fonte && silencio > 4 && conexao.estado === 'vivo') {
      indicarConexao('reconectando', `No data for ${Math.round(silencio)} s`);
    }
    renderizarTopo();
  }

  /* ---------------- Interaction ---------------- */

  /**
   * Apply the basic or advanced mode, save the choice and redraw.
   * @param {'basico'|'avancado'} modo Chosen mode.
   * @returns {void}
   * @llmdoc The CSS hides `.so-avancado` in the basic mode; canvases that come back need a redraw.
   */
  function aplicarModo(modo) {
    document.documentElement.dataset.modo = modo;
    try { localStorage.setItem(window.SessaoApp.chave('modo'), modo); } catch (e) { /* no local storage: valid only in this tab */ }
    document.querySelectorAll('[data-modo-botao]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.modoBotao === modo)));
    renderizarTudo();
  }

  /**
   * Toggle between the dark and the light theme, save the choice and redraw the charts.
   * @returns {void}
   * @llmdoc The canvas colors come from the CSS variables, read again in the redraw.
   */
  function alternarTema() {
    const novo = document.documentElement.dataset.tema === 'claro' ? 'escuro' : 'claro';
    document.documentElement.dataset.tema = novo;
    try { localStorage.setItem(window.SessaoApp.chave('tema'), novo); } catch (e) { /* no local storage: valid only in this tab */ }
    renderizarTudo();
  }

  /**
   * Mark the active button of a toggle group.
   * @param {string} seletorGrupo Selector of the group.
   * @param {string} atributo Name of the `data-*` attribute (in the camelCase of dataset).
   * @param {string} valor Active value.
   * @returns {void}
   * @llmdoc Windows of the history and of the token mix.
   */
  function marcarAtivo(seletorGrupo, atributo, valor) {
    document.querySelectorAll(`${seletorGrupo} button`).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset[atributo] === valor)));
  }

  /**
   * Show the tooltip of the history chart at the point closest to the mouse.
   * @param {MouseEvent} evento Mouse movement over the canvas.
   * @returns {void}
   * @llmdoc Reads the geometry kept by `renderizarVazao` and shows time, decode and prefill of the bucket.
   */
  function mostrarDicaVazao(evento) {
    const g = painel.geometriaVazao;
    const h = painel.historico;
    const dica = el('dica-vazao');
    if (!g || !h) { dica.style.display = 'none'; return; }
    const caixa = evento.currentTarget.getBoundingClientRect();
    const xMouse = evento.clientX - caixa.left;
    if (xMouse < g.area.esq || xMouse > g.area.dir) { esconderDicaVazao(); return; }
    const t = g.inicio + ((xMouse - g.area.esq) / (g.area.dir - g.area.esq)) * (g.fim - g.inicio);
    // Same cut as the drawing: a bucket outside the window is not in the chart, so it is not in the tooltip.
    const proximo = (lista) => Graficos.pontosNaJanela(lista || [], g.inicio, g.fim)
      .reduce((m, p) => (!m || Math.abs(p.t - t) < Math.abs(m.t - t) ? p : m), null);
    const pd = proximo(h.series.decode_tok_s);
    const pp = proximo(h.series.prefill_tok_s);
    const ref = pp && (!pd || Math.abs(pp.t - t) < Math.abs(pd.t - t)) ? pp : pd;
    if (!ref || Math.abs(ref.t - t) > h.baldeS * 1.5) { esconderDicaVazao(); return; }
    if (painel.destaqueVazao !== ref.t) {
      painel.destaqueVazao = ref.t;
      quadroVazao.agendar();
    }
    const quando = new Date(ref.t * 1000);
    mostrarHtmlDica(dica, `<div class="num" style="color: var(--texto-3)">${quando.toLocaleDateString(IDIOMA)} ${quando.toLocaleTimeString(IDIOMA, { hour: '2-digit', minute: '2-digit', hour12: false })}</div>
      <div><span style="color: var(--serie-1)">●</span> decode ${htmlNumero(pd && Math.abs(pd.t - ref.t) < 1 ? pd.v : null, 1, FONTES.decode_tok_s)} tok/s</div>
      <div><span style="color: var(--serie-2)">●</span> prefill ${htmlNumero(pp && Math.abs(pp.t - ref.t) < 1 ? pp.v : null, 0, FONTES.prefill_tok_s)} tok/s</div>`);
    const x = g.x(ref.t);
    dica.style.left = `${Math.min(x + 12, caixa.width - dica.offsetWidth - 4)}px`;
    dica.style.top = '12px';
  }

  /**
   * Hide the tooltip of the history chart and its guide line.
   * @returns {void}
   * @llmdoc Mouse leaving the canvas.
   */
  function esconderDicaVazao() {
    el('dica-vazao').style.display = 'none';
    quadroVazao.cancelar();
    if (painel.destaqueVazao !== null) {
      painel.destaqueVazao = null;
      renderizarVazao();
    }
  }

  /**
   * Bind the controls, build the blocks, open the event stream and schedule the periodic reads.
   * @returns {void}
   * @llmdoc Entry point. The history reloads every 15 s in the short windows and every 60 s in the long ones, the requests
   *         every 5 s and after each generation, and the catalog every 15 s.
   */
  function iniciar() {
    montarCartoes();
    montarGrupos();
    painel.janela = (() => { try { return localStorage.getItem(window.SessaoApp.chave('janela')) || '1h'; } catch (e) { return '1h'; } })();
    if (!DURACAO_JANELA_S[painel.janela]) painel.janela = '1h';
    marcarAtivo('#janelas-vazao', 'janela', painel.janela);
    marcarAtivo('#janelas-razao', 'razao', painel.janelaRazao);
    document.querySelectorAll('[data-modo-botao]').forEach((b) => b.addEventListener('click', () => aplicarModo(b.dataset.modoBotao)));
    el('botao-tema').addEventListener('click', alternarTema);
    painel.seletorModelo = window.SeletorApp.criar(el('topo-modelo'), {
      ariaLabel: 'Active model (select to switch)',
      comPonto: true,
      textoVazio: '—',
      larguraMinMenu: 240,
      aoEscolher: (escolhido) => { solicitarTrocaPainel(escolhido, null); },
    });
    painel.seletorPerfil = window.SeletorApp.criar(el('topo-perfil'), {
      ariaLabel: 'Slots and context profile (select to switch)',
      comPonto: false,
      textoVazio: '—',
      larguraMinMenu: 260,
      aoEscolher: (escolhido) => {
        const pos = escolhido.indexOf(SEPARADOR_MODELO_PERFIL);
        if (pos > 0) solicitarTrocaPainel(escolhido.slice(0, pos), escolhido.slice(pos + 1));
      },
    });
    renderizarSeletoresTopo();
    document.querySelectorAll('#janelas-vazao button').forEach((b) => b.addEventListener('click', () => {
      painel.janela = b.dataset.janela;
      try { localStorage.setItem(window.SessaoApp.chave('janela'), painel.janela); } catch (e) { /* valid only in this tab */ }
      marcarAtivo('#janelas-vazao', 'janela', painel.janela);
      painel.historico = null;
      renderizarVazao();
      carregarHistorico();
    }));
    document.querySelectorAll('#janelas-razao button').forEach((b) => b.addEventListener('click', () => {
      painel.janelaRazao = b.dataset.razao;
      marcarAtivo('#janelas-razao', 'razao', painel.janelaRazao);
      renderizarRazao();
    }));
    const canvasVazao = el('grafico-vazao');
    canvasVazao.addEventListener('mousemove', mostrarDicaVazao);
    canvasVazao.addEventListener('mouseleave', esconderDicaVazao);
    const canvasPrefill = el('grafico-vivo-prefill');
    canvasPrefill.addEventListener('mousemove', (e) => moverMouseVivo('prefill', e));
    canvasPrefill.addEventListener('mouseleave', sairMouseVivo);
    const canvasDecode = el('grafico-vivo-decode');
    canvasDecode.addEventListener('mousemove', (e) => moverMouseVivo('decode', e));
    canvasDecode.addEventListener('mouseleave', sairMouseVivo);
    el('dados-vivo').closest('details').addEventListener('toggle', renderizarDadosVivo);
    let espera = null;
    window.addEventListener('resize', () => { clearTimeout(espera); espera = setTimeout(renderizarTudo, 120); });
    if (window.EXEMPLO_APP) el('rodape-fonte').textContent = 'sample data (simulated in the browser)';

    aplicarModo(document.documentElement.dataset.modo === 'avancado' ? 'avancado' : 'basico');
    conectar();
    setInterval(vigiar, 1000);
    carregarHistorico();
    carregarRequisicoes();
    setInterval(carregarRequisicoes, 5000);
    carregarCatalogoModelos();
    setInterval(carregarCatalogoModelos, 15000);
    setInterval(() => {
      const periodo = DURACAO_JANELA_S[painel.janela] <= 3600 ? 15 : 60;
      if (Date.now() / 1000 - painel.historicoCarregadoEm >= periodo - 1) carregarHistorico();
    }, 15000);
  }

  iniciar();
})();
