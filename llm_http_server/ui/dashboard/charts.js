/**
 * @file Hand-drawn primitives of the engine dashboard: sparkline, stacked panels on one time axis (one per measure, each
 *       with its own scale) and arc.
 *
 * Responsibilities:
 * - Fit the canvas to the pixel density of the screen before each drawing.
 * - Read the colors of the current theme from the CSS variables, so a theme change also reaches the charts.
 * - Draw series with gaps (a null value or a hole in time breaks the line) and never invent a point.
 *
 * @package llm_http_server.ui.dashboard
 * @llmdoc Exports the global object `Graficos`. It knows no metric and no route: it only takes `{t, v}` points (t in Unix
 *         seconds, v number or null) plus color and scale options.
 */
'use strict';

const Graficos = (() => {
  const coresDoTema = new Map();
  let temaDasCores = null;

  /**
   * Read a CSS variable of the current theme.
   * @param {string} nome Variable name with both dashes (for example `--serie-1`).
   * @returns {string} Trimmed value.
   * @llmdoc Used by every drawing, several times per frame. The values are kept until `data-tema` of `<html>` changes,
   *         because `getComputedStyle` is expensive; an empty value is not kept.
   */
  function cor(nome) {
    const tema = document.documentElement.dataset.tema || '';
    if (tema !== temaDasCores) {
      coresDoTema.clear();
      temaDasCores = tema;
    }
    let valor = coresDoTema.get(nome);
    if (!valor) {
      valor = getComputedStyle(document.documentElement).getPropertyValue(nome).trim();
      coresDoTema.set(nome, valor);
    }
    return valor;
  }

  /**
   * Apply transparency to a hexadecimal color.
   * @param {string} hex Color as `#rrggbb`.
   * @param {number} alfa Opacity from 0 to 1.
   * @returns {string} `rgba(...)` color; a color in any other format is returned unchanged.
   * @llmdoc Fills the areas and the alert bands.
   */
  function comAlfa(hex, alfa) {
    const m = /^#([0-9a-f]{6})$/i.exec(hex);
    if (!m) return hex;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alfa})`;
  }

  /**
   * Resize the canvas to its displayed size times the pixel density and return a clean 2D context.
   * @param {HTMLCanvasElement} canvas Target canvas.
   * @returns {{ctx: CanvasRenderingContext2D, largura: number, altura: number}} Context in CSS pixels.
   * @llmdoc First step of every drawing. A hidden canvas returns width 0 and the caller gives up.
   */
  function prepararCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const largura = canvas.clientWidth;
    const altura = canvas.clientHeight;
    if (canvas.width !== Math.round(largura * dpr) || canvas.height !== Math.round(altura * dpr)) {
      canvas.width = Math.round(largura * dpr);
      canvas.height = Math.round(altura * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, largura, altura);
    return { ctx, largura, altura };
  }

  /**
   * Split a series into continuous stretches, breaking at null values and at time holes above the limit.
   * @param {Array<{t:number, v:(number|null)}>} pontos Points in time order.
   * @param {number} buracoMax Largest distance in seconds between two points of one stretch.
   * @returns {Array<Array<{t:number, v:number}>>} Stretches with at least one valid point.
   * @llmdoc Makes missing data show as a gap, never as a line that connects or drops to zero.
   */
  function trechos(pontos, buracoMax) {
    const saida = [];
    let atual = [];
    let anterior = null;
    for (const p of pontos) {
      const valido = p && Number.isFinite(p.v);
      if (!valido || (anterior && p.t - anterior.t > buracoMax)) {
        if (atual.length) saida.push(atual);
        atual = [];
      }
      if (valido) { atual.push(p); anterior = p; } else { anterior = null; }
    }
    if (atual.length) saida.push(atual);
    return saida;
  }

  /**
   * Compute the minimum and maximum of several series, with a margin and forced limits.
   * @param {Array<Array<{t:number, v:(number|null)}>>} listas Series.
   * @param {{min?: number, max?: number, maxFixo?: boolean}} opcoes Fixed minimum, and maximum (a hard ceiling with
   *        `maxFixo`, otherwise the lowest value the maximum may take).
   * @returns {{min: number, max: number}} Scale with an amplitude above zero.
   * @llmdoc Used by the sparkline and by each panel of `desenharPaineis`.
   */
  function escala(listas, opcoes) {
    let min = Infinity;
    let max = -Infinity;
    for (const lista of listas) {
      for (const p of lista) {
        if (p && Number.isFinite(p.v)) { min = Math.min(min, p.v); max = Math.max(max, p.v); }
      }
    }
    if (!Number.isFinite(min)) { min = 0; max = 1; }
    if (opcoes.min !== undefined) min = opcoes.min;
    if (opcoes.max !== undefined) max = opcoes.maxFixo ? opcoes.max : Math.max(opcoes.max, max);
    if (max - min < 1e-9) { max = min + (Math.abs(min) || 1); }
    if (opcoes.max === undefined) max += (max - min) * 0.08;
    return { min, max };
  }

  /**
   * Draw a sparkline of one or more series over the given time window.
   * @param {HTMLCanvasElement} canvas Canvas of the card.
   * @param {Array<{pontos: Array<{t:number, v:(number|null)}>, cor: string, preencher?: boolean}>} series Series.
   * @param {{agora: number, janelaS?: number, min?: number, max?: number, maxFixo?: boolean}} opcoes Window and scale.
   * @returns {void}
   * @llmdoc For the 120 s cards. The first series gets a gradient fill and a dot at its last value.
   */
  function desenharSparkline(canvas, series, opcoes) {
    const { ctx, largura, altura } = prepararCanvas(canvas);
    if (!largura) return;
    const janela = opcoes.janelaS || 120;
    const inicio = opcoes.agora - janela;
    const { min, max } = escala(series.map((s) => s.pontos), { min: opcoes.min, max: opcoes.max, maxFixo: opcoes.maxFixo });
    const margem = 3;
    const x = (t) => ((t - inicio) / janela) * largura;
    const y = (v) => altura - margem - ((v - min) / (max - min)) * (altura - 2 * margem);

    series.forEach((serie, indice) => {
      const visiveis = serie.pontos.filter((p) => p && p.t >= inicio - 2);
      for (const trecho of trechos(visiveis, 4)) {
        if ((serie.preencher ?? indice === 0) && trecho.length > 1) {
          const gradiente = ctx.createLinearGradient(0, 0, 0, altura);
          gradiente.addColorStop(0, comAlfa(serie.cor, 0.28));
          gradiente.addColorStop(1, comAlfa(serie.cor, 0));
          ctx.fillStyle = gradiente;
          ctx.beginPath();
          ctx.moveTo(x(trecho[0].t), altura);
          for (const p of trecho) ctx.lineTo(x(p.t), y(p.v));
          ctx.lineTo(x(trecho[trecho.length - 1].t), altura);
          ctx.closePath();
          ctx.fill();
        }
        ctx.strokeStyle = serie.cor;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        trecho.forEach((p, i) => (i ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
        if (trecho.length === 1) ctx.arc(x(trecho[0].t), y(trecho[0].v), 1.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (indice === 0) {
        const ultimo = [...visiveis].reverse().find((p) => Number.isFinite(p.v));
        if (ultimo) {
          ctx.fillStyle = serie.cor;
          ctx.beginPath();
          ctx.arc(Math.min(x(ultimo.t), largura - 3), y(ultimo.v), 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    });
  }

  /**
   * Format a label of the time axis according to the width of the window.
   * @param {number} t Time in Unix seconds.
   * @param {number} amplitude Window width in seconds.
   * @returns {string} `HH:MM:SS` up to 15 min, `HH:MM` up to 2 days, `Mon DD` above that.
   * @llmdoc X axis of the history chart and of the live chart.
   */
  function rotuloTempo(t, amplitude) {
    const d = new Date(t * 1000);
    const doisDigitos = (n) => String(n).padStart(2, '0');
    if (amplitude > 2 * 86400) return d.toLocaleDateString('en-US', { month: 'short', day: '2-digit' });
    if (amplitude <= 900) return `${doisDigitos(d.getHours())}:${doisDigitos(d.getMinutes())}:${doisDigitos(d.getSeconds())}`;
    return `${doisDigitos(d.getHours())}:${doisDigitos(d.getMinutes())}`;
  }

  /**
   * Format a Y axis label in compact form (k above one thousand).
   * @param {number} v Axis value.
   * @returns {string} For example `2k`, `1.5k`, `40`.
   * @llmdoc Axes of the history chart and of the live chart.
   */
  function rotuloEixo(v) {
    return v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: 1 })}k` : v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  }

  /**
   * Divisions asked of `passoRedondo` on the Y axis of each panel.
   * @llmdoc The rounded step stays below 2.5 times the raw one (maximum ÷ divisions). With 4 it never exceeds the maximum,
   *         so there is always a labeled line above zero; with 2, a maximum between 4 and 5·10^k would only show the 0.
   */
  const DIVISOES_EIXO_Y = 4;

  /**
   * Cut the points that fall in the drawn window, with 1 s of slack at each end.
   * @param {Array<{t:number, v:(number|null)}>} pontos Whole series.
   * @param {number} inicio Start of the window (Unix seconds).
   * @param {number} fim End of the window (Unix seconds).
   * @returns {Array<{t:number, v:(number|null)}>} Only the points that are drawn.
   * @llmdoc Single source of the cut: `desenharPaineis` draws only these points and the history tooltip searches only them.
   */
  function pontosNaJanela(pontos, inicio, fim) {
    return pontos.filter((p) => p.t >= inicio - 1 && p.t <= fim + 1);
  }

  /**
   * Draw stacked panels (one per measure, each with its own scale) over the same time axis.
   * @param {HTMLCanvasElement} canvas Canvas of the chart.
   * @param {{inicio: number, fim: number, buracoS: number, destaqueT?: number,
   *          paineis: Array<{titulo: string, series: Array<{pontos: Array<{t:number, v:(number|null)}>, cor: string,
   *          largura?: number, tracejado?: boolean, preencher?: boolean}>}>}} dados Window, panels and series (dashed =
   *          total of the batch, without a marker at the last point; `preencher` paints the area under the line).
   * @returns {{x: Function, inicio: number, fim: number, area: {esq: number, dir: number, topo: number, base: number}}|null}
   *          Geometry for the mouse tooltip; null when the canvas is hidden.
   * @llmdoc Live chart and history of finished requests. Prefill and decode have different magnitudes (thousands against
   *         tens of tok/s), so each measure gets a panel with its own axis: two side by side canvases with `n = 1` in the
   *         live chart, which doubles the useful height and allows 5 divisions on the Y axis, and one canvas with stacked
   *         panels in the history. A null point or a hole above `buracoS` becomes a gap, and the last point of each series
   *         gets a marker. The drawing order puts idle series (`ativo === false`) at the bottom, active ones in the middle
   *         and the dashed line (`tracejado`) on top, without changing the order of `painel.series`. The step of the time
   *         marks goes from 5 s to 7 days, depending on window and width, with marks on local time. Only the points of
   *         `pontosNaJanela` enter, the same cut the mouse tooltip uses.
   */
  function desenharPaineis(canvas, dados) {
    const { ctx, largura, altura } = prepararCanvas(canvas);
    if (!largura) return null;
    const area = { esq: 46, dir: largura - 10, topo: 4, base: altura - 18 };
    const separacao = 12;
    const n = dados.paineis.length;
    const alturaPainel = (area.base - area.topo - separacao * (n - 1)) / n;
    const amplitude = Math.max(1, dados.fim - dados.inicio);
    const x = (t) => area.esq + ((t - dados.inicio) / amplitude) * (area.dir - area.esq);
    ctx.font = '10.5px ' + cor('--fonte-num');
    dados.paineis.forEach((painel, i) => {
      const topo = area.topo + i * (alturaPainel + separacao);
      const base = topo + alturaPainel;
      const visiveis = painel.series.map((s) => pontosNaJanela(s.pontos, dados.inicio, dados.fim));
      const esc = escala(visiveis, { min: 0 });
      const divisoes = alturaPainel >= 140 ? 5 : DIVISOES_EIXO_Y;
      const passo = passoRedondo(esc.max, divisoes);
      const topoUtil = topo + (n === 1 ? 16 : 13);
      const y = (v) => base - (v / esc.max) * (base - topoUtil);
      ctx.lineWidth = 1;
      ctx.strokeStyle = cor('--grade');
      ctx.fillStyle = cor('--texto-3');
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let v = 0; v <= esc.max + 1e-9; v += passo) {
        const yy = Math.round(y(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(area.esq, yy); ctx.lineTo(area.dir, yy); ctx.stroke();
        ctx.fillText(rotuloEixo(v), area.esq - 6, yy);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = cor('--texto-2');
      ctx.fillText(painel.titulo, area.esq + 4, topo);
      const ordemDesenho = painel.series
        .map((serie, indice) => ({
          serie,
          pontos: visiveis[indice],
          prioridade: serie.tracejado ? 2 : (serie.ativo === false ? 0 : 1),
          indice,
        }))
        .sort((a, b) => (a.prioridade - b.prioridade) || (a.indice - b.indice));
      ordemDesenho.forEach(({ serie, pontos }) => {
        ctx.strokeStyle = serie.cor;
        ctx.fillStyle = serie.cor;
        ctx.lineWidth = serie.largura || 2;
        ctx.lineJoin = 'round';
        ctx.setLineDash(serie.tracejado ? [5, 3] : []);
        for (const trecho of trechos(pontos, dados.buracoS)) {
          if (serie.preencher && trecho.length > 1) {
            const gradiente = ctx.createLinearGradient(0, topoUtil, 0, base);
            gradiente.addColorStop(0, comAlfa(serie.cor, 0.3));
            gradiente.addColorStop(1, comAlfa(serie.cor, 0.02));
            ctx.fillStyle = gradiente;
            ctx.beginPath();
            ctx.moveTo(x(trecho[0].t), base);
            for (const p of trecho) ctx.lineTo(x(p.t), y(p.v));
            ctx.lineTo(x(trecho[trecho.length - 1].t), base);
            ctx.closePath();
            ctx.fill();
            ctx.fillStyle = serie.cor;
          }
          ctx.beginPath();
          trecho.forEach((p, k) => (k ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
          ctx.stroke();
          if (trecho.length === 1) { ctx.beginPath(); ctx.arc(x(trecho[0].t), y(trecho[0].v), 3.0, 0, Math.PI * 2); ctx.fill(); }
        }
        ctx.setLineDash([]);
        const ultimo = [...pontos].reverse().find((p) => Number.isFinite(p.v));
        if (ultimo && !serie.tracejado) {
          ctx.beginPath();
          ctx.arc(Math.min(x(ultimo.t), area.dir - 3), y(ultimo.v), 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = cor('--cartao');
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      });
    });
    ctx.lineWidth = 1;
    ctx.fillStyle = cor('--texto-3');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const passos = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 345600, 604800];
    const passoT = passos.find((p) => (amplitude / p) <= Math.max(2, (area.dir - area.esq) / 80)) || passos[passos.length - 1];
    // Marks aligned to local time (midnight and full hours of the browser), not to the UTC epoch.
    const fusoS = new Date(dados.inicio * 1000).getTimezoneOffset() * 60;
    for (let t = Math.ceil((dados.inicio - fusoS) / passoT) * passoT + fusoS; t <= dados.fim; t += passoT) {
      ctx.fillText(rotuloTempo(t, amplitude), Math.min(Math.max(x(t), area.esq + 24), area.dir - 24), area.base + 5);
    }
    if (Number.isFinite(dados.destaqueT)) {
      const xx = Math.round(x(dados.destaqueT)) + 0.5;
      ctx.strokeStyle = cor('--texto-3');
      ctx.beginPath(); ctx.moveTo(xx, area.topo); ctx.lineTo(xx, area.base); ctx.stroke();
    }
    return { x, inicio: dados.inicio, fim: dados.fim, area };
  }

  /**
   * Round the grid step to 1, 2 or 5 times a power of ten.
   * @param {number} amplitude Axis amplitude.
   * @param {number} divisoes Approximate number of divisions.
   * @returns {number} "Round" step.
   * @llmdoc Horizontal lines of each panel of `desenharPaineis`.
   */
  function passoRedondo(amplitude, divisoes) {
    const bruto = amplitude / divisoes;
    const potencia = Math.pow(10, Math.floor(Math.log10(bruto)));
    const fracao = bruto / potencia;
    return (fracao <= 1 ? 1 : fracao <= 2 ? 2 : fracao <= 5 ? 5 : 10) * potencia;
  }

  /**
   * Build the SVG path of a half circle arc between two fractions.
   * @param {number} de Start fraction (0 to 1).
   * @param {number} ate End fraction (0 to 1).
   * @returns {string} `d` attribute of the path.
   * @llmdoc Helper of `desenharArco`; the arc goes from left (0) to right (1) over the top.
   */
  function caminhoArco(de, ate) {
    const cx = 100, cy = 105, r = 82;
    const ponto = (f) => [cx - r * Math.cos(Math.PI * f), cy - r * Math.sin(Math.PI * f)];
    const [x1, y1] = ponto(de);
    const [x2, y2] = ponto(ate);
    return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
  }

  /**
   * Draw the occupancy arc in an SVG with a 200×120 `viewBox`.
   * @param {SVGElement} svg Target SVG element.
   * @param {number|null} fracao Occupancy from 0 to 1; null draws only the track.
   * @returns {void}
   * @llmdoc Context occupancy. The color turns to warning above 75% and to danger above 90%.
   */
  function desenharArco(svg, fracao) {
    const f = Number.isFinite(fracao) ? Math.max(0, Math.min(1, fracao)) : null;
    const corArco = f === null ? cor('--texto-3') : f > 0.9 ? cor('--perigo') : f > 0.75 ? cor('--aviso') : cor('--destaque');
    let marcas = '';
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * (i / 10);
      const x1 = 100 - 94 * Math.cos(a), y1 = 105 - 94 * Math.sin(a);
      const x2 = 100 - (i % 5 ? 98 : 101) * Math.cos(a), y2 = 105 - (i % 5 ? 98 : 101) * Math.sin(a);
      marcas += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${cor('--texto-3')}" stroke-width="1"/>`;
    }
    svg.innerHTML =
      `<path d="${caminhoArco(0, 1)}" fill="none" stroke="${cor('--grade')}" stroke-width="14" stroke-linecap="round"/>` +
      (f !== null && f > 0.001 ? `<path d="${caminhoArco(0, f)}" fill="none" stroke="${corArco}" stroke-width="14" stroke-linecap="round"/>` : '') +
      marcas;
  }

  return { cor, comAlfa, desenharSparkline, desenharPaineis, pontosNaJanela, desenharArco };
})();
