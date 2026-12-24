/**
 * @file Preview of the dashboard for development, only in a local file opened with `?example=1`.
 *
 * Responsibilities:
 * - Replace `window.EventSource` with an emitter that sends one `{snapshot, state, ...}` event per second, in the same
 *   format as `GET /api/metrics`.
 * - Answer `GET /api/history?window=` and `GET /api/requests` through an intercepted `fetch`.
 * - Simulate the cycle of the engine (`idle`, queue, `reading`, `generating` and a rare `error`), the GPU temperature under
 *   load, an NPU without readings (its card stays hidden), the session prefix cache and the `live_throughput` of the
 *   request in flight and of the last finished one.
 *
 * @package llm_http_server.ui.dashboard
 * @llmdoc Does nothing outside `file:` with `?example=1`. The data is random and only serves to check the interface.
 */
'use strict';

(() => {
  if (location.protocol !== 'file:' || !/[?&]example=1\b/.test(location.search)) return;
  window.EXAMPLE_APP = true;

  const RANGES_S = { '15m': 900, '1h': 3600, '6h': 21600, '24h': 86400, '7d': 604800, '30d': 2592000 };
  const BUCKETS_S = { '15m': 5, '1h': 15, '6h': 60, '24h': 300, '7d': 1800, '30d': 7200 };
  const MODEL = 'sample-model';
  const serverStart = Date.now() / 1000 - 3 * 3600 - 17 * 60;

  /**
   * Uniform random number in a range.
   * @param {number} a Minimum.
   * @param {number} b Maximum.
   * @returns {number} Value between a and b.
   * @llmdoc Source of all the noise of the simulator.
   */
  function between(a, b) {
    return a + Math.random() * (b - a);
  }

  const sim = {
    phase: 'idle',
    remaining: 3,
    queue: 0,
    req: null,
    temperature: 47,
    context: 0,
    last: null,
    series: {},
    requests: [],
    counter: 0,
    totals: { generated: 0, new_prefill: 0, cached: 0 },
    cache: { reuses: 0, reused_tokens: 0, saved_position: 0 },
    live: null,
    previousLive: null,
  };

  /**
   * Create a simulated request with random prompt size, reuse and output.
   * @returns {Object} Request in flight.
   * @llmdoc One in seven has a slow decode, to raise the alert of a drop against the median.
   */
  function newRequest() {
    sim.counter += 1;
    const prompt = Math.round(between(1500, 14000));
    const reused = Math.random() < 0.6 ? Math.round(prompt * between(0.5, 0.95)) : 0;
    return {
      id: `req_${String(sim.counter).padStart(4, '0')}`,
      prompt, reused,
      targetOutput: Math.round(between(60, 420)),
      prefill: between(1380, 1620),
      decode: sim.counter % 7 === 0 ? between(26, 31) : between(42, 48),
      mtp: between(0.6, 0.78),
      readTokens: 0, output: 0, start: 0, ttft: null,
    };
  }

  /**
   * Close the current request: record its row, its final metrics and the totals of the token mix.
   * @param {number} t End instant.
   * @param {string} status `ok` or `error`.
   * @returns {void}
   * @llmdoc The row has the format of `/api/requests`: numeric `status` (200 or 500) and public `reason`.
   */
  function finish(t, status) {
    const r = sim.req;
    const duration = (t - r.start) * 1000;
    sim.last = {
      decode_tok_s: status === 'ok' ? r.decode : null,
      prefill_tok_s: r.prefill,
      ttft_ms: r.ttft,
      time_per_token_ms: status === 'ok' ? 1000 / r.decode : null,
      mtp_acceptance: status === 'ok' ? r.mtp : null,
    };
    if (r.reused) {
      sim.cache.reuses += 1;
      sim.cache.reused_tokens += r.reused;
    }
    sim.cache.saved_position = Math.floor(r.prompt / 2048) * 2048;
    if (sim.live && sim.live.id === r.id) {
      sim.live.active = false;
      sim.live.end = t;
      sim.previousLive = sim.live;
      sim.live = null;
    }
    sim.requests.unshift({
      id: r.id, time: t, status: status === 'ok' ? 200 : 500, reason: status === 'ok' ? 'end_turn' : 'error',
      prompt: r.prompt, reused: r.reused, output: r.output,
      tok_s: sim.last.decode_tok_s, prefill_tok_s: sim.last.prefill_tok_s, duration_ms: duration, ttft_ms: r.ttft,
      mtp_acceptance: sim.last.mtp_acceptance, time_per_token_ms: sim.last.time_per_token_ms,
    });
    sim.requests.length = Math.min(sim.requests.length, 50);
    sim.totals.generated += r.output;
    sim.totals.new_prefill += r.prompt - r.reused;
    sim.totals.cached += r.reused;
    sim.context = r.prompt + r.output;
    sim.req = null;
  }

  /**
   * Move the state machine of the simulated engine by one second.
   * @param {number} t Simulated instant.
   * @returns {void}
   * @llmdoc `idle` → (queue) → `reading` → `generating` → `idle`; a rare `error` lasts 3 s.
   */
  function advanceEngine(t) {
    sim.remaining -= 1;
    if (sim.phase === 'idle' && sim.remaining <= 0) {
      sim.req = newRequest();
      sim.req.start = t;
      sim.phase = 'reading';
      sim.queue = Math.random() < 0.25 ? Math.ceil(between(0, 3)) : 0;
      sim.live = { id: sim.req.id, slot: 0, active: true, phase: 'prefill', start: t, end: null, prefill_tokens: 0, decode_tokens: 0, series: [] };
    } else if (sim.phase === 'reading') {
      const r = sim.req;
      const before = r.readTokens;
      r.readTokens = Math.min(r.prompt - r.reused, r.readTokens + r.prefill);
      sim.live.series.push([t, Math.round((r.readTokens - before) * 10) / 10, null]);
      sim.live.prefill_tokens = Math.round(r.readTokens);
      if (r.readTokens >= r.prompt - r.reused) {
        r.ttft = (t - r.start) * 1000 + between(30, 90);
        sim.phase = Math.random() < 0.03 ? 'error' : 'generating';
        if (sim.phase === 'error') { finish(t, 'error'); sim.remaining = 3; }
      }
    } else if (sim.phase === 'generating') {
      const r = sim.req;
      const before = r.output;
      r.output = Math.min(r.targetOutput, r.output + Math.round(r.decode + between(-2, 2)));
      sim.live.phase = 'decode';
      sim.live.series.push([t, null, r.output - before]);
      sim.live.decode_tokens = r.output;
      if (r.output >= r.targetOutput) {
        finish(t, 'ok');
        if (sim.queue > 0) { sim.queue -= 1; sim.phase = 'idle'; sim.remaining = 1; } else { sim.phase = 'idle'; sim.remaining = Math.round(between(3, 14)); }
      }
    } else if (sim.phase === 'error' && sim.remaining <= 0) {
      sim.phase = 'idle';
      sim.remaining = 4;
    }
  }

  /**
   * Compute the system and engine metrics of the current instant.
   * @returns {Object<string, (number|null)>} Values by metric name.
   * @llmdoc The NPU is always null, so the page shows how it handles a missing source.
   */
  function measure() {
    const busy = sim.phase === 'reading' || sim.phase === 'generating';
    sim.temperature += ((busy ? 70 : 45) - sim.temperature) * (busy ? 0.035 : 0.05) + between(-0.15, 0.15);
    const r = sim.req;
    const u = sim.last || {};
    return {
      decode_tok_s: sim.phase === 'generating' ? r.decode + between(-1.5, 1.5) : (u.decode_tok_s ?? null),
      prefill_tok_s: sim.phase === 'reading' ? r.prefill + between(-20, 20) : (u.prefill_tok_s ?? null),
      ttft_ms: u.ttft_ms ?? null,
      time_per_token_ms: u.time_per_token_ms ?? null,
      mtp_acceptance: u.mtp_acceptance ?? null,
      gpu_usage_pct: busy ? between(92, 99) : between(1, 5),
      gpu_mem_dedicated_gb: 0.5 + between(0, 0.02),
      gpu_mem_shared_gb: 41.8 + (busy ? between(1.5, 2.2) : 0.3),
      gpu_temp_c: sim.temperature,
      power_w: busy ? between(82, 90) : between(12, 18),
      cpu_pct: busy ? between(9, 18) : between(2, 6),
      ram_used_gb: 58 + (busy ? 2 : 0) + between(0, 0.3),
      ram_total_gb: 128,
      disk_read_mb_s: Math.random() < 0.15 ? between(40, 900) : between(0, 3),
      disk_write_mb_s: between(0, 2) + (Math.random() < 0.1 ? between(5, 30) : 0),
      npu_usage_pct: null,
      queue: sim.queue,
      context_used: r ? r.prompt + r.output : sim.context,
    };
  }

  /**
   * Build the simulated engine `state`, with the public keys of `/api/state`.
   * @param {number} t Instant.
   * @returns {Object} State, with the session `prefix_cache`.
   * @llmdoc The generation progress is generated tokens over the target of the request.
   */
  function currentState(t) {
    const r = sim.req;
    let current = null;
    if (r && sim.phase === 'reading') {
      current = { id: r.id, tokens: r.prompt, progress: (r.reused + r.readTokens) / r.prompt,
        consumed: Math.round(r.reused + r.readTokens), base: r.reused };
    }
    if (r && sim.phase === 'generating') current = { id: r.id, tokens: r.prompt, output_tokens: r.output, progress: r.output / r.targetOutput };
    return {
      state: sim.phase, queue: sim.queue, context_used: r ? r.prompt + r.output : sim.context, max_context: 131072,
      model: MODEL, model_name: 'Sample model', current_request: current, engine_version: 'Sample engine 1.0.0', server_version: '0.0.0',
      in_flight: r && (sim.phase === 'reading' || sim.phase === 'generating') ? 1 : 0, slots: 1, gdn_mxfp4: false, gdn_mxfp4_mode: 0,
      active_profile: { id: '1x131072', slots: 1, context: 131072, label: '1 slot × 131,072 tokens', production: null, cataloged: false },
      engine_start: { phase: 'ready' }, model_switch: { in_progress: false, phase: 'idle' }, active_model: { id: MODEL },
      message: sim.phase === 'error' ? 'simulated engine failure' : undefined,
      prefix_cache: { available: true, reason: null, mode: 'session', origin: 'the sample profile', ...sim.cache },
    };
  }

  /**
   * Build the simulated `live_throughput`: the request in flight and the last finished one.
   * @returns {Object} `{interval_s, total, requests}`.
   * @llmdoc With a single slot the total is the series of the only request, with 1 active request in the measured seconds.
   */
  function currentThroughput() {
    const requests = [sim.previousLive, sim.live].filter(Boolean).map((p) => ({ ...p, series: p.series.slice(-180) }));
    const total = requests.flatMap((p) => p.series.map(([t, pf, dc]) => [t, pf, dc, 1])).sort((a, b) => a[0] - b[0]);
    return { interval_s: 1, total, requests: requests };
  }

  /**
   * Move one second and store the samples in the 120 s series of each metric.
   * @param {number} t Instant.
   * @returns {void}
   * @llmdoc Called 120 times at the start (warm-up) and then once per second.
   */
  function step(t) {
    advanceEngine(t);
    for (const [name, v] of Object.entries(measure())) {
      const list = sim.series[name] || (sim.series[name] = []);
      list.push([t, v === null ? null : Math.round(v * 100) / 100]);
      while (list.length && list[0][0] < t - 120) list.shift();
    }
  }

  /**
   * Compute the aggregates of the snapshot over the simulated requests.
   * @param {number} t Instant.
   * @returns {Object} `{sample_count, p95_total_ms, p95_ttft_ms, requests_per_minute, cache_reuse_rate, reingestion_rate,
   *          mtp_acceptance_mean}`.
   * @llmdoc The reingestion rate is the share of requests without a reused prefix; P95 uses the nearest rank.
   */
  function aggregates(t) {
    const list = sim.requests;
    const p95 = (values) => {
      const v = values.filter(Number.isFinite).sort((a, b) => a - b);
      return v.length ? v[Math.min(v.length - 1, Math.ceil(0.95 * v.length) - 1)] : null;
    };
    const promptSum = list.reduce((s, r) => s + r.prompt, 0);
    const mtp = list.map((r) => r.mtp_acceptance).filter(Number.isFinite);
    return {
      sample_count: list.length,
      p95_total_ms: p95(list.map((r) => r.duration_ms)),
      p95_ttft_ms: p95(list.map((r) => r.ttft_ms)),
      requests_per_minute: list.filter((r) => r.time >= t - 60).length,
      cache_reuse_rate: promptSum > 0 ? list.reduce((s, r) => s + r.reused, 0) / promptSum : null,
      reingestion_rate: list.length ? list.filter((r) => r.reused === 0).length / list.length : null,
      mtp_acceptance_mean: mtp.length ? mtp.reduce((s, v) => s + v, 0) / mtp.length : null,
    };
  }

  /**
   * Build the simulated `storage` block of the metrics database.
   * @param {number} t Instant of the measurement.
   * @returns {Object} `{bytes, rows, rows_last_24h, growth_bytes_per_day, retention_s, measured_at}`.
   * @llmdoc Fixed plausible values; the requests are kept for 30 days.
   */
  function storage(t) {
    const lines = { samples_second: 86400, samples_minute: 10080, samples_hour: 720, requests: sim.counter };
    return {
      bytes: 18.4 * 1048576, rows: lines, rows_last_24h: lines, growth_bytes_per_day: 1.9 * 1048576,
      retention_s: { samples_second: 86400, samples_minute: 604800, samples_hour: 2592000, requests: 2592000 },
      measured_at: t,
    };
  }

  /**
   * Build the event of the current instant.
   * @param {number} t Instant.
   * @returns {Object} `{snapshot, state, token_ratio, uptime_s, live_throughput}`.
   * @llmdoc `snapshot.metrics` is `{name: {last, timestamp, series}}`.
   */
  function packet(t) {
    const metrics = {};
    for (const [name, list] of Object.entries(sim.series)) {
      const seriesEnd = list[list.length - 1];
      metrics[name] = { last: seriesEnd[1], timestamp: seriesEnd[0], series: list };
    }
    const factor = (f) => ({
      generated: Math.round(sim.totals.generated * f), new_prefill: Math.round(sim.totals.new_prefill * f),
      cached: Math.round(sim.totals.cached * f), requests: Math.round(sim.counter * f),
    });
    return {
      snapshot: { now: t, metrics, aggregates: aggregates(t), storage: storage(t), write_error: null },
      state: currentState(t),
      token_ratio: { loaded_at: serverStart, last_hour: factor(1), last_24h: factor(9.4), since_load: factor(11.2) },
      uptime_s: t - serverStart,
      live_throughput: currentThroughput(),
    };
  }

  /**
   * Generate the history of a window, with a daily pattern and idle gaps.
   * @param {string} range Window that was asked.
   * @returns {Object} `{metric name: [[t, mean, maximum]]}`, the format of `GET /api/history`.
   * @llmdoc Idle buckets are left out, as on the server, and the chart shows a gap. The bucket size is the one the dashboard
   *         assumes for the window, so the gap does not appear at every point.
   */
  function history(range) {
    const duration = RANGES_S[range] || 3600;
    const end = Date.now() / 1000;
    const bucket = BUCKETS_S[range] || 15;
    const decode = [];
    const prefill = [];
    for (let t = end - duration + bucket; t <= end + 1e-6; t += bucket) {
      const time = new Date(t * 1000).getHours();
      const active = (time >= 8 && time <= 23 ? 0.85 : 0.15) > Math.random();
      const d = active ? 44 + Math.sin(t / 5000) * 2 + between(-2.5, 2) - (Math.random() < 0.05 ? 12 : 0) : null;
      const p = active ? 1500 + between(-90, 70) : null;
      if (d !== null) decode.push([t, d, d + between(0, 1.5)]);
      if (p !== null) prefill.push([t, p, p + between(0, 60)]);
    }
    return { decode_tok_s: decode, prefill_tok_s: prefill };
  }

  for (let i = 0; i < 18; i++) {
    const t = Date.now() / 1000 - 140 - i * between(40, 160);
    const r = newRequest();
    r.output = r.targetOutput;
    r.ttft = (r.prompt - r.reused) / r.prefill * 1000;
    r.start = t - r.ttft / 1000 - r.output / r.decode;
    sim.req = r;
    finish(t, 'ok');
  }
  sim.requests.sort((a, b) => b.time - a.time);
  for (let t = Date.now() / 1000 - 120; t < Date.now() / 1000; t += 1) step(t);

  /**
   * Replacement of `EventSource` that emits one simulated event per second.
   * @llmdoc Implements only what the dashboard uses: `onmessage`, `onerror`, `addEventListener` and `close`.
   */
  class SimulatedEventSource {
    /**
     * Start emitting one event per second.
     * @param {string} url Requested route (ignored: `/api/metrics` is the only one).
     * @llmdoc The first event leaves after 200 ms, so the page does not wait a whole second.
     */
    constructor(url) {
      this.url = url;
      this.onmessage = null;
      this.onerror = null;
      this.listeners = {};
      const emit = () => {
        const t = Date.now() / 1000;
        step(t);
        const event = { data: JSON.stringify(packet(t)) };
        if (this.onmessage) this.onmessage(event);
      };
      this.first = setTimeout(emit, 200);
      this.clock = setInterval(emit, 1000);
    }

    /**
     * Register a listener of a named event (the simulator only emits unnamed ones).
     * @param {string} type Event name.
     * @param {Function} fn Listener.
     * @returns {void}
     * @llmdoc Exists to keep the interface of `EventSource`.
     */
    addEventListener(type, fn) {
      (this.listeners[type] || (this.listeners[type] = [])).push(fn);
    }

    /**
     * Stop emitting.
     * @returns {void}
     * @llmdoc Called by the dashboard before it reconnects.
     */
    close() {
      clearTimeout(this.first);
      clearInterval(this.clock);
    }
  }

  window.EventSource = SimulatedEventSource;
  const fetchOriginal = window.fetch ? window.fetch.bind(window) : null;

  /**
   * Intercepted `fetch`: answers `/api/history` and `/api/requests` with simulated data.
   * @param {string} url Requested path.
   * @param {Object} [options] Options of `fetch`.
   * @returns {Promise<Response>} Simulated JSON answer, or the one of the original `fetch` for other routes.
   * @throws {Error} Route outside the simulator when there is no original `fetch`.
   * @llmdoc The path is resolved against a fixed address, because a `file:` URL puts the drive letter in the path on Windows.
   *         An artificial delay of 80 ms imitates the network.
   */
  window.fetch = (url, options) => {
    const address = new URL(String(url), 'http://sample.invalid');
    const answer = (body) => new Promise((ok) => setTimeout(() => ok(new Response(JSON.stringify(body), {
      status: 200, headers: { 'Content-Type': 'application/json' },
    })), 80));
    if (address.pathname === '/api/history') return answer(history(address.searchParams.get('window') || '1h'));
    if (address.pathname === '/api/requests') return answer(sim.requests.slice(0, 50));
    if (!fetchOriginal) return Promise.reject(new Error(`Route outside the simulator: ${address.pathname}`));
    return fetchOriginal(url, options);
  };
})();
