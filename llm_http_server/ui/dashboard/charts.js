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
 * @llmdoc Exports the global object `Charts`. It knows no metric and no route: it only takes `{t, v}` points (t in Unix
 *         seconds, v number or null) plus color and scale options.
 */
'use strict';

const Charts = (() => {
  const themeColors = new Map();
  let colorsTheme = null;

  /**
   * Read a CSS variable of the current theme.
   * @param {string} name Variable name with both dashes (for example `--series-1`).
   * @returns {string} Trimmed value.
   * @llmdoc Used by every drawing, several times per frame. The values are kept until `data-theme` of `<html>` changes,
   *         because `getComputedStyle` is expensive; an empty value is not kept.
   */
  function color(name) {
    const theme = document.documentElement.dataset.theme || '';
    if (theme !== colorsTheme) {
      themeColors.clear();
      colorsTheme = theme;
    }
    let value = themeColors.get(name);
    if (!value) {
      value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      themeColors.set(name, value);
    }
    return value;
  }

  /**
   * Apply transparency to a hexadecimal color.
   * @param {string} hex Color as `#rrggbb`.
   * @param {number} alpha Opacity from 0 to 1.
   * @returns {string} `rgba(...)` color; a color in any other format is returned unchanged.
   * @llmdoc Fills the areas and the alert bands.
   */
  function withAlpha(hex, alpha) {
    const m = /^#([0-9a-f]{6})$/i.exec(hex);
    if (!m) return hex;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  }

  /**
   * Resize the canvas to its displayed size times the pixel density and return a clean 2D context.
   * @param {HTMLCanvasElement} canvas Target canvas.
   * @returns {{ctx: CanvasRenderingContext2D, width: number, height: number}} Context in CSS pixels.
   * @llmdoc First step of every drawing. A hidden canvas returns width 0 and the caller gives up.
   */
  function prepareCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  /**
   * Split a series into continuous stretches, breaking at null values and at time holes above the limit.
   * @param {Array<{t:number, v:(number|null)}>} points Points in time order.
   * @param {number} maxGap Largest distance in seconds between two points of one stretch.
   * @returns {Array<Array<{t:number, v:number}>>} Stretches with at least one valid point.
   * @llmdoc Makes missing data show as a gap, never as a line that connects or drops to zero.
   */
  function chunks(points, maxGap) {
    const output = [];
    let current = [];
    let previous = null;
    for (const p of points) {
      const valid = p && Number.isFinite(p.v);
      if (!valid || (previous && p.t - previous.t > maxGap)) {
        if (current.length) output.push(current);
        current = [];
      }
      if (valid) { current.push(p); previous = p; } else { previous = null; }
    }
    if (current.length) output.push(current);
    return output;
  }

  /**
   * Compute the minimum and maximum of several series, with a margin and forced limits.
   * @param {Array<Array<{t:number, v:(number|null)}>>} lists Series.
   * @param {{min?: number, max?: number, fixedMax?: boolean}} options Fixed minimum, and maximum (a hard ceiling with
   *        `fixedMax`, otherwise the lowest value the maximum may take).
   * @returns {{min: number, max: number}} Scale with an amplitude above zero.
   * @llmdoc Used by the sparkline and by each panel of `drawPanels`.
   */
  function scale(lists, options) {
    let min = Infinity;
    let max = -Infinity;
    for (const list of lists) {
      for (const p of list) {
        if (p && Number.isFinite(p.v)) { min = Math.min(min, p.v); max = Math.max(max, p.v); }
      }
    }
    if (!Number.isFinite(min)) { min = 0; max = 1; }
    if (options.min !== undefined) min = options.min;
    if (options.max !== undefined) max = options.fixedMax ? options.max : Math.max(options.max, max);
    if (max - min < 1e-9) { max = min + (Math.abs(min) || 1); }
    if (options.max === undefined) max += (max - min) * 0.08;
    return { min, max };
  }

  /**
   * Draw a sparkline of one or more series over the given time window.
   * @param {HTMLCanvasElement} canvas Canvas of the card.
   * @param {Array<{points: Array<{t:number, v:(number|null)}>, color: string, fill?: boolean}>} series Series.
   * @param {{now: number, windowS?: number, min?: number, max?: number, fixedMax?: boolean}} options Window and scale.
   * @returns {void}
   * @llmdoc For the 120 s cards. The first series gets a gradient fill and a dot at its last value.
   */
  function drawSparkline(canvas, series, options) {
    const { ctx, width, height } = prepareCanvas(canvas);
    if (!width) return;
    const range = options.windowS || 120;
    const start = options.now - range;
    const { min, max } = scale(series.map((s) => s.points), { min: options.min, max: options.max, fixedMax: options.fixedMax });
    const margin = 3;
    const x = (t) => ((t - start) / range) * width;
    const y = (v) => height - margin - ((v - min) / (max - min)) * (height - 2 * margin);

    series.forEach((series, index) => {
      const visible = series.points.filter((p) => p && p.t >= start - 2);
      for (const chunk of chunks(visible, 4)) {
        if ((series.fill ?? index === 0) && chunk.length > 1) {
          const gradient = ctx.createLinearGradient(0, 0, 0, height);
          gradient.addColorStop(0, withAlpha(series.color, 0.28));
          gradient.addColorStop(1, withAlpha(series.color, 0));
          ctx.fillStyle = gradient;
          ctx.beginPath();
          ctx.moveTo(x(chunk[0].t), height);
          for (const p of chunk) ctx.lineTo(x(p.t), y(p.v));
          ctx.lineTo(x(chunk[chunk.length - 1].t), height);
          ctx.closePath();
          ctx.fill();
        }
        ctx.strokeStyle = series.color;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        chunk.forEach((p, i) => (i ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
        if (chunk.length === 1) ctx.arc(x(chunk[0].t), y(chunk[0].v), 1.5, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (index === 0) {
        const last = [...visible].reverse().find((p) => Number.isFinite(p.v));
        if (last) {
          ctx.fillStyle = series.color;
          ctx.beginPath();
          ctx.arc(Math.min(x(last.t), width - 3), y(last.v), 2.6, 0, Math.PI * 2);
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
  function timeLabel(t, amplitude) {
    const d = new Date(t * 1000);
    const twoDigits = (n) => String(n).padStart(2, '0');
    if (amplitude > 2 * 86400) return d.toLocaleDateString('en-US', { month: 'short', day: '2-digit' });
    if (amplitude <= 900) return `${twoDigits(d.getHours())}:${twoDigits(d.getMinutes())}:${twoDigits(d.getSeconds())}`;
    return `${twoDigits(d.getHours())}:${twoDigits(d.getMinutes())}`;
  }

  /**
   * Format a Y axis label in compact form (k above one thousand).
   * @param {number} v Axis value.
   * @returns {string} For example `2k`, `1.5k`, `40`.
   * @llmdoc Axes of the history chart and of the live chart.
   */
  function axisLabel(v) {
    return v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: 1 })}k` : v.toLocaleString('en-US', { maximumFractionDigits: 1 });
  }

  /**
   * Divisions asked of `roundStep` on the Y axis of each panel.
   * @llmdoc The rounded step stays below 2.5 times the raw one (maximum ÷ divisions). With 4 it never exceeds the maximum,
   *         so there is always a labeled line above zero; with 2, a maximum between 4 and 5·10^k would only show the 0.
   */
  const Y_AXIS_DIVISIONS = 4;

  /**
   * Cut the points that fall in the drawn window, with 1 s of slack at each end.
   * @param {Array<{t:number, v:(number|null)}>} points Whole series.
   * @param {number} start Start of the window (Unix seconds).
   * @param {number} end End of the window (Unix seconds).
   * @returns {Array<{t:number, v:(number|null)}>} Only the points that are drawn.
   * @llmdoc Single source of the cut: `drawPanels` draws only these points and the history tooltip searches only them.
   */
  function pointsInWindow(points, start, end) {
    return points.filter((p) => p.t >= start - 1 && p.t <= end + 1);
  }

  /**
   * Draw stacked panels (one per measure, each with its own scale) over the same time axis.
   * @param {HTMLCanvasElement} canvas Canvas of the chart.
   * @param {{start: number, end: number, gapS: number, highlightT?: number,
   *          panels: Array<{title: string, series: Array<{points: Array<{t:number, v:(number|null)}>, color: string,
   *          width?: number, dashed?: boolean, fill?: boolean}>}>}} data Window, panels and series (dashed =
   *          total of the batch, without a marker at the last point; `fill` paints the area under the line).
   * @returns {{x: Function, start: number, end: number, area: {left: number, dir: number, top: number, base: number}}|null}
   *          Geometry for the mouse tooltip; null when the canvas is hidden.
   * @llmdoc Live chart and history of finished requests. Prefill and decode have different magnitudes (thousands against
   *         tens of tok/s), so each measure gets a panel with its own axis: two side by side canvases with `n = 1` in the
   *         live chart, which doubles the useful height and allows 5 divisions on the Y axis, and one canvas with stacked
   *         panels in the history. A null point or a hole above `gapS` becomes a gap, and the last point of each series
   *         gets a marker. The drawing order puts idle series (`active === false`) at the bottom, active ones in the middle
   *         and the dashed line (`dashed`) on top, without changing the order of `panel.series`. The step of the time
   *         marks goes from 5 s to 7 days, depending on window and width, with marks on local time. Only the points of
   *         `pointsInWindow` enter, the same cut the mouse tooltip uses.
   */
  function drawPanels(canvas, data) {
    const { ctx, width, height } = prepareCanvas(canvas);
    if (!width) return null;
    const area = { left: 46, dir: width - 10, top: 4, base: height - 18 };
    const gapPx = 12;
    const n = data.panels.length;
    const panelHeight = (area.base - area.top - gapPx * (n - 1)) / n;
    const amplitude = Math.max(1, data.end - data.start);
    const x = (t) => area.left + ((t - data.start) / amplitude) * (area.dir - area.left);
    ctx.font = '10.5px ' + color('--font-num');
    data.panels.forEach((panel, i) => {
      const top = area.top + i * (panelHeight + gapPx);
      const base = top + panelHeight;
      const visible = panel.series.map((s) => pointsInWindow(s.points, data.start, data.end));
      const esc = scale(visible, { min: 0 });
      const divisions = panelHeight >= 140 ? 5 : Y_AXIS_DIVISIONS;
      const step = roundStep(esc.max, divisions);
      const usableTop = top + (n === 1 ? 16 : 13);
      const y = (v) => base - (v / esc.max) * (base - usableTop);
      ctx.lineWidth = 1;
      ctx.strokeStyle = color('--grid');
      ctx.fillStyle = color('--text-3');
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let v = 0; v <= esc.max + 1e-9; v += step) {
        const yy = Math.round(y(v)) + 0.5;
        ctx.beginPath(); ctx.moveTo(area.left, yy); ctx.lineTo(area.dir, yy); ctx.stroke();
        ctx.fillText(axisLabel(v), area.left - 6, yy);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = color('--text-2');
      ctx.fillText(panel.title, area.left + 4, top);
      const drawOrder = panel.series
        .map((series, index) => ({
          series,
          points: visible[index],
          priority: series.dashed ? 2 : (series.active === false ? 0 : 1),
          index,
        }))
        .sort((a, b) => (a.priority - b.priority) || (a.index - b.index));
      drawOrder.forEach(({ series, points }) => {
        ctx.strokeStyle = series.color;
        ctx.fillStyle = series.color;
        ctx.lineWidth = series.width || 2;
        ctx.lineJoin = 'round';
        ctx.setLineDash(series.dashed ? [5, 3] : []);
        for (const chunk of chunks(points, data.gapS)) {
          if (series.fill && chunk.length > 1) {
            const gradient = ctx.createLinearGradient(0, usableTop, 0, base);
            gradient.addColorStop(0, withAlpha(series.color, 0.3));
            gradient.addColorStop(1, withAlpha(series.color, 0.02));
            ctx.fillStyle = gradient;
            ctx.beginPath();
            ctx.moveTo(x(chunk[0].t), base);
            for (const p of chunk) ctx.lineTo(x(p.t), y(p.v));
            ctx.lineTo(x(chunk[chunk.length - 1].t), base);
            ctx.closePath();
            ctx.fill();
            ctx.fillStyle = series.color;
          }
          ctx.beginPath();
          chunk.forEach((p, k) => (k ? ctx.lineTo(x(p.t), y(p.v)) : ctx.moveTo(x(p.t), y(p.v))));
          ctx.stroke();
          if (chunk.length === 1) { ctx.beginPath(); ctx.arc(x(chunk[0].t), y(chunk[0].v), 3.0, 0, Math.PI * 2); ctx.fill(); }
        }
        ctx.setLineDash([]);
        const last = [...points].reverse().find((p) => Number.isFinite(p.v));
        if (last && !series.dashed) {
          ctx.beginPath();
          ctx.arc(Math.min(x(last.t), area.dir - 3), y(last.v), 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = color('--card');
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      });
    });
    ctx.lineWidth = 1;
    ctx.fillStyle = color('--text-3');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 345600, 604800];
    const stepT = steps.find((p) => (amplitude / p) <= Math.max(2, (area.dir - area.left) / 80)) || steps[steps.length - 1];
    // Marks aligned to local time (midnight and full hours of the browser), not to the UTC epoch.
    const tzOffsetS = new Date(data.start * 1000).getTimezoneOffset() * 60;
    for (let t = Math.ceil((data.start - tzOffsetS) / stepT) * stepT + tzOffsetS; t <= data.end; t += stepT) {
      ctx.fillText(timeLabel(t, amplitude), Math.min(Math.max(x(t), area.left + 24), area.dir - 24), area.base + 5);
    }
    if (Number.isFinite(data.highlightT)) {
      const xx = Math.round(x(data.highlightT)) + 0.5;
      ctx.strokeStyle = color('--text-3');
      ctx.beginPath(); ctx.moveTo(xx, area.top); ctx.lineTo(xx, area.base); ctx.stroke();
    }
    return { x, start: data.start, end: data.end, area };
  }

  /**
   * Round the grid step to 1, 2 or 5 times a power of ten.
   * @param {number} amplitude Axis amplitude.
   * @param {number} divisions Approximate number of divisions.
   * @returns {number} "Round" step.
   * @llmdoc Horizontal lines of each panel of `drawPanels`.
   */
  function roundStep(amplitude, divisions) {
    const raw = amplitude / divisions;
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const fraction = raw / power;
    return (fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10) * power;
  }

  /**
   * Build the SVG path of a half circle arc between two fractions.
   * @param {number} de Start fraction (0 to 1).
   * @param {number} until End fraction (0 to 1).
   * @returns {string} `d` attribute of the path.
   * @llmdoc Helper of `drawArc`; the arc goes from left (0) to right (1) over the top.
   */
  function arcPath(de, until) {
    const cx = 100, cy = 105, r = 82;
    const pointAt = (f) => [cx - r * Math.cos(Math.PI * f), cy - r * Math.sin(Math.PI * f)];
    const [x1, y1] = pointAt(de);
    const [x2, y2] = pointAt(until);
    return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
  }

  /**
   * Draw the occupancy arc in an SVG with a 200×120 `viewBox`.
   * @param {SVGElement} svg Target SVG element.
   * @param {number|null} fraction Occupancy from 0 to 1; null draws only the track.
   * @returns {void}
   * @llmdoc Context occupancy. The color turns to warning above 75% and to danger above 90%.
   */
  function drawArc(svg, fraction) {
    const f = Number.isFinite(fraction) ? Math.max(0, Math.min(1, fraction)) : null;
    const arcColor = f === null ? color('--text-3') : f > 0.9 ? color('--danger') : f > 0.75 ? color('--warning') : color('--highlight');
    let marks = '';
    for (let i = 0; i <= 10; i++) {
      const a = Math.PI * (i / 10);
      const x1 = 100 - 94 * Math.cos(a), y1 = 105 - 94 * Math.sin(a);
      const x2 = 100 - (i % 5 ? 98 : 101) * Math.cos(a), y2 = 105 - (i % 5 ? 98 : 101) * Math.sin(a);
      marks += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color('--text-3')}" stroke-width="1"/>`;
    }
    svg.innerHTML =
      `<path d="${arcPath(0, 1)}" fill="none" stroke="${color('--grid')}" stroke-width="14" stroke-linecap="round"/>` +
      (f !== null && f > 0.001 ? `<path d="${arcPath(0, f)}" fill="none" stroke="${arcColor}" stroke-width="14" stroke-linecap="round"/>` : '') +
      marks;
  }

  return { color, withAlpha, drawSparkline, drawPanels, pointsInWindow, drawArc };
})();
