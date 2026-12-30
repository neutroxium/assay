/* Result views for every `assay --json` output, as pure DOM and SVG.
 * Result data is untrusted (it may come from any file): it reaches the page only through textContent and numbers;
 * element names, attribute names and class names are always literals from this file. */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const MAX_ROWS = 200;
  const MAX_DOTS = 2000;

  // ------------------------------------------------------------------ builders
  function build(node, attrs, children) {
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.setAttribute("class", value);
      else if (key === "text") node.textContent = String(value);
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      if (Array.isArray(child)) build(node, null, child);
      else node.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }
  const h = (tag, attrs, ...children) => build(document.createElement(tag), attrs, children);
  const s = (tag, attrs, ...children) => build(document.createElementNS(SVG_NS, tag), attrs, children);
  const titled = (node, text) => { node.appendChild(s("title", { text })); return node; };

  // ------------------------------------------------------------------ numbers
  const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const obj = (v) => (isObj(v) ? v : {});
  const arr = (v) => (Array.isArray(v) ? v : []);
  function num(v) {
    if (typeof v === "number") return v;
    if (v === "inf") return Infinity;
    if (v === "-inf") return -Infinity;
    return NaN;
  }
  const nums = (v) => arr(v).map(num);
  function fmtN(v, digits) {
    const x = num(v);
    if (Number.isNaN(x)) return "n/a";
    if (!Number.isFinite(x)) return x > 0 ? "∞" : "−∞";
    if (x === 0) return "0";
    const a = Math.abs(x);
    if (Number.isInteger(x) && a < 1e9) return x.toLocaleString("en-US");
    if (a >= 1000) return x.toLocaleString("en-US", { maximumFractionDigits: 0 });
    if (a < 1e-3) return x.toExponential(digits - 1);
    return String(Number(x.toPrecision(digits)));
  }
  const fmt = (v) => fmtN(v, 3); // one argument, so it is safe as a .map callback
  const pct = (v, d = 1) => (Number.isFinite(num(v)) ? (100 * num(v)).toFixed(d) + "%" : "n/a");
  const text = (v) => (v === null || v === undefined ? "n/a" : typeof v === "object" ? JSON.stringify(v) : String(v));
  const shown = (t) => JSON.stringify(text(t)).slice(1, -1); // control characters visible in token strings
  const clip = (t, n) => (t.length > n ? t.slice(0, n - 1) + "…" : t);
  const yes = (v) => (v === true ? "yes" : v === false ? "no" : "n/a");

  function extent(values, include = []) {
    const all = values.concat(include).filter(Number.isFinite);
    if (!all.length) return [0, 1];
    let lo = Math.min(...all);
    let hi = Math.max(...all);
    if (lo === hi) { lo -= Math.abs(lo) || 1; hi += Math.abs(hi) || 1; }
    return [lo, hi];
  }
  function ticks(lo, hi, count = 5) {
    const raw = (hi - lo) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw || 1)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= raw) || raw;
    const out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-6 && out.length < 20; t += step) {
      out.push(Math.abs(t) < step * 1e-6 ? 0 : t);
    }
    return out;
  }
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  /** viewBox width near the drawn width, so chart text stays readable on phones and in two-column grids. */
  const chartWidth = (compact) =>
    Math.max(340, Math.min(compact ? 500 : 720, document.documentElement.clientWidth - 90));

  // ------------------------------------------------------------------ layout pieces
  function badge(label, kind) {
    return h("span", { class: "badge" + (kind ? " badge-" + kind : ""), text: label });
  }
  function check(ok, good, bad) {
    return badge((ok ? "✓ " + good : "✗ " + bad), ok ? "good" : "bad");
  }
  function tile(label, value, note) {
    return h("div", { class: "tile" }, h("div", { class: "tile-label", text: label }),
      h("div", { class: "tile-value", text: value }), note ? h("div", { class: "tile-note", text: note }) : null);
  }
  const tiles = (...items) => h("div", { class: "tiles" }, items);

  function table(headers, rows, numeric = []) {
    const isNum = new Set(numeric);
    const cell = (tag, value, i) => h(tag, { class: isNum.has(i) ? "num" : null },
      value instanceof Node ? value : text(value));
    const body = rows.slice(0, MAX_ROWS).map((r) => h("tr", null, r.map((v, i) => cell("td", v, i))));
    return h("div", { class: "table-scroll" },
      h("table", null, h("thead", null, h("tr", null, headers.map((v, i) => cell("th", v, i)))),
        h("tbody", null, body)),
      rows.length > MAX_ROWS ? h("p", { class: "hint", text: `First ${MAX_ROWS} of ${rows.length} rows.` }) : null);
  }
  const tableView = (headers, rows, numeric) =>
    h("details", null, h("summary", { text: "Table view" }), table(headers, rows, numeric));

  function legend(series) {
    return h("div", { class: "legend" }, series.map((it) => {
      const swatch = it.shape === "band"
        ? s("rect", { x: 0, y: 1, width: 14, height: 8, class: it.cls })
        : it.shape === "line"
          ? s("line", { x1: 0, y1: 5, x2: 14, y2: 5, class: it.cls })
          : s("rect", { x: 2, y: 0, width: 10, height: 10, rx: 2, class: it.cls });
      return h("span", { class: "legend-item" }, s("svg", { viewBox: "0 0 14 10", "aria-hidden": "true" }, swatch),
        it.label);
    }));
  }

  function figure(title, subtitle) {
    const readout = h("p", { class: "readout", "aria-live": "polite", text: "Hover or focus a mark for values." });
    const body = h("div", { class: "chart-scroll" });
    const root = h("figure", { class: "chart" },
      h("figcaption", null, h("h3", { text: title }), subtitle ? h("p", { class: "subtitle", text: subtitle }) : null));
    return {
      root, body, readout,
      add(...nodes) { build(root, null, nodes); return this; },
      done(...after) { build(root, null, [body, readout, ...after]); return root; },
      hit(rect, message) {
        const node = s("rect", { ...rect, class: "hit", tabindex: "0", "aria-label": message });
        const show = () => { readout.textContent = message; };
        node.addEventListener("pointerenter", show);
        node.addEventListener("focus", show);
        return titled(node, message);
      },
    };
  }
  const svgRoot = (w, hgt, label) => s("svg", { viewBox: `0 0 ${w} ${hgt}`, role: "img", "aria-label": label });

  // ------------------------------------------------------------------ chart primitives
  /** Bar from x0 to x1 with a 4px rounded data end, square at the baseline. */
  function hbarPath(x0, x1, y, t) {
    const w = Math.abs(x1 - x0);
    const r = Math.min(4, w, t / 2);
    const d = x1 >= x0 ? 1 : -1;
    return `M${x0},${y}H${x1 - d * r}Q${x1},${y} ${x1},${y + r}V${y + t - r}Q${x1},${y + t} ${x1 - d * r},${y + t}H${x0}Z`;
  }

  /** Grouped horizontal bars. rows: [{label, values: [], note}], series: [{cls, label}]. */
  function hbars({ title, subtitle, rows, series, refs = [], format = fmt, include = [0], compact = false }) {
    const fig = figure(title, subtitle);
    if (series.length > 1) fig.add(legend(series));
    const W = chartWidth(compact), left = 130, right = 52, bar = series.length > 2 ? 8 : 11, gap = 2;
    const group = series.length * (bar + gap) + 10;
    const top = refs.length ? 18 : 4; // reference labels sit above the marks
    const H = top + rows.length * group + 24;
    const [lo, hi] = extent(rows.flatMap((r) => r.values), include.concat(refs.map((r) => r.v)));
    const x = scale(lo, hi, left, W - right);
    const svg = svgRoot(W, H, title);
    for (const t of ticks(lo, hi)) {
      build(svg, null, [s("line", { x1: x(t), x2: x(t), y1: top, y2: H - 22, class: "grid-line" }),
        s("text", { x: x(t), y: H - 8, "text-anchor": "middle", text: fmt(t) })]);
    }
    const biggest = Math.max(...rows.map((r) => r.values[0]).filter(Number.isFinite).map(Math.abs), 0);
    rows.forEach((row, i) => {
      const y0 = top + 4 + i * group;
      svg.appendChild(s("text", { x: left - 10, y: y0 + group / 2 - 3, "text-anchor": "end", class: "label",
        text: clip(row.label, 20) }));
      row.values.forEach((v, j) => {
        if (!Number.isFinite(v)) return;
        const y = y0 + j * (bar + gap);
        const end = Math.max(left, Math.min(W - right, x(v)));
        svg.appendChild(s("path", { d: hbarPath(x(0), end, y, bar), class: series[j].cls }));
        if (j === 0 && Math.abs(v) === biggest) {
          svg.appendChild(s("text", { x: Math.max(end, x(0)) + 5, y: y + bar - 1, class: "value", text: format(v) }));
        }
      });
      const message = `${row.label}: ` + series.map((sr, j) => `${sr.label} ${format(row.values[j])}`).join(" · ")
        + (row.note ? ` · ${row.note}` : "");
      svg.appendChild(fig.hit({ x: 0, y: y0 - 4, width: W, height: group - 2 }, message));
    });
    svg.appendChild(s("line", { x1: x(0), x2: x(0), y1: top, y2: H - 22, class: "axis-line" }));
    for (const r of refs) {
      if (!Number.isFinite(r.v)) continue;
      build(svg, null, [s("line", { x1: x(r.v), x2: x(r.v), y1: top - 4, y2: H - 22, class: "ref-line" }),
        s("text", { x: x(r.v), y: 11, "text-anchor": "middle", text: r.label })]);
    }
    fig.body.appendChild(svg);
    return fig.done(tableView(["", ...series.map((sr) => sr.label)],
      rows.map((r) => [r.label, ...r.values.map(format)]), series.map((_, j) => j + 1)));
  }

  /** Null distributions: one row per statistic, control dots and the target as a marker. */
  function stripPlot({ title, subtitle, groups, targetLabel = "target", controlLabel = "controls" }) {
    const fig = figure(title, subtitle);
    fig.add(legend([{ cls: "fill-s1", label: targetLabel }, { cls: "dot-null", label: controlLabel }]));
    const W = chartWidth(false), left = 112, right = 84, row = 54;
    const H = groups.length * row + 8;
    const svg = svgRoot(W, H, title);
    groups.forEach((g, i) => {
      const controls = g.controls.slice(0, MAX_DOTS);
      const [lo, hi] = extent(controls.concat([g.target]), g.include || [0]);
      const x = scale(lo, hi, left, W - right);
      const y = i * row + 22;
      build(svg, null, [
        s("text", { x: left - 10, y: y + 4, "text-anchor": "end", class: "label", text: clip(g.label, 20) }),
        s("line", { x1: left, x2: W - right, y1: y, y2: y, class: "axis-line" }),
        s("text", { x: left, y: y + 24, "text-anchor": "middle", text: fmt(lo) }),
        s("text", { x: W - right, y: y + 24, "text-anchor": "middle", text: fmt(hi) }),
        s("text", { x: W - right + 12, y: y + 4, class: "value", text: g.note || "" }),
      ]);
      const stack = new Map();
      controls.forEach((v) => {
        if (!Number.isFinite(v)) return;
        const bin = Math.round(x(v) / 7);
        const level = stack.get(bin) || 0;
        stack.set(bin, level + 1);
        const offset = (level % 2 ? -1 : 1) * Math.ceil(level / 2) * 6;
        svg.appendChild(titled(s("circle", { cx: x(v), cy: y + Math.max(-15, Math.min(15, offset)), r: 4,
          class: "dot-null" }), `control ${fmtN(v, 5)}`));
      });
      if (Number.isFinite(g.target)) {
        const tx = x(g.target);
        svg.appendChild(s("path", { d: `M${tx},${y - 8}L${tx + 6},${y}L${tx},${y + 8}L${tx - 6},${y}Z`,
          class: "fill-s1 ring" }));
      }
      const finite = controls.filter(Number.isFinite);
      const message = `${g.label}: ${targetLabel} ${fmtN(g.target, 4)}; ${finite.length} ${controlLabel}, `
        + `${fmtN(finite.length ? Math.min(...finite) : NaN, 4)} to ${fmtN(finite.length ? Math.max(...finite) : NaN, 4)}`
        + (g.note ? `; ${g.note}` : "");
      svg.appendChild(fig.hit({ x: 0, y: y - 20, width: W, height: 40 }, message));
    });
    fig.body.appendChild(svg);
    return fig.done(tableView(["statistic", targetLabel, "controls"],
      groups.map((g) => [g.label, fmtN(g.target, 5), g.controls.slice(0, 64).map((v) => fmt(v)).join(", ")]), [1]));
  }

  /** Lines over a shared x. xs: numbers; categorical spaces them evenly. series: [{label, cls, dot, values, filled}],
   *  bands: [{label, cls, lo, hi}], vlines / hlines: [{v, label, cls}]. */
  function lineChart({ title, subtitle, xs, series, bands = [], vlines = [], hlines = [], categorical = false,
    xLabel = "", xFormat = fmt, include = [0], height = 280, compact = false, readout }) {
    const fig = figure(title, subtitle);
    const items = series.map((sr) => ({ cls: sr.cls, label: sr.label, shape: "line" }))
      .concat(bands.map((b) => ({ cls: b.cls, label: b.label, shape: "band" })));
    if (items.length > 1) fig.add(legend(items));
    const W = chartWidth(compact), H = height, left = 52, right = 16, top = 14, bottom = 40;
    const ys = series.flatMap((sr) => sr.values).concat(bands.flatMap((b) => b.lo.concat(b.hi)),
      hlines.map((l) => l.v));
    let [lo, hi] = extent(ys, include);
    hi += (hi - lo) * 0.05;
    const [x0, x1] = categorical ? [0, Math.max(1, xs.length - 1)] : extent(xs);
    const pad = categorical ? 24 : 4;
    const px = scale(x0, x1, left + pad, W - right - pad);
    const X = (i) => px(categorical ? i : xs[i]);
    const y = scale(lo, hi, H - bottom, top);
    const svg = svgRoot(W, H, title);
    for (const t of ticks(lo, hi)) {
      build(svg, null, [s("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), class: "grid-line" }),
        s("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", text: fmt(t) })]);
    }
    const xTicks = categorical || xs.length <= 12 ? xs.map((v, i) => [X(i), xFormat(v)])
      : ticks(x0, x1, 8).map((v) => [px(v), xFormat(v)]);
    for (const [at, label] of xTicks) svg.appendChild(s("text", { x: at, y: H - bottom + 16, "text-anchor": "middle",
      text: label }));
    svg.appendChild(s("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle", text: xLabel }));
    svg.appendChild(s("line", { x1: left, x2: W - right, y1: H - bottom, y2: H - bottom, class: "axis-line" }));
    const finitePoints = (values) => values.map((v, i) => [X(i), y(v)]).filter((p) => p.every(Number.isFinite));
    for (const b of bands) {
      const upper = finitePoints(b.hi);
      const lower = finitePoints(b.lo).reverse();
      if (upper.length && lower.length) {
        svg.appendChild(s("path", { d: "M" + upper.concat(lower).join("L") + "Z", class: b.cls }));
      }
    }
    for (const l of hlines) {
      build(svg, null, [s("line", { x1: left, x2: W - right, y1: y(l.v), y2: y(l.v), class: l.cls || "ref-line" }),
        s("text", { x: W - right, y: y(l.v) - 4, "text-anchor": "end", text: l.label })]);
    }
    for (const l of vlines) {
      if (!Number.isFinite(l.v) || l.v < x0 || l.v > x1) continue;
      build(svg, null, [s("line", { x1: px(l.v), x2: px(l.v), y1: top, y2: H - bottom, class: l.cls || "wall-line" }),
        s("text", { x: px(l.v) + 4, y: top + 8, text: l.label })]);
    }
    for (const sr of series) {
      const pts = finitePoints(sr.values);
      if (pts.length > 1) svg.appendChild(s("path", { d: "M" + pts.join("L"), class: sr.cls }));
      if (!sr.dot) continue;
      sr.values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const hollow = sr.filled && !sr.filled[i];
        svg.appendChild(s("circle", { cx: X(i), cy: y(v), r: 4.5, class: (hollow ? "hollow " : "ring ") + sr.dot }));
      });
    }
    xs.forEach((v, i) => {
      const message = readout ? readout(i) : `${xLabel} ${xFormat(v)}: `
        + series.map((sr) => `${sr.label} ${fmt(sr.values[i])}`).join(" · ");
      const width = (W - left - right) / Math.max(1, xs.length);
      svg.appendChild(fig.hit({ x: X(i) - width / 2, y: top, width, height: H - top - bottom }, message));
    });
    fig.body.appendChild(svg);
    const headers = [xLabel || "x", ...series.map((sr) => sr.label),
      ...bands.flatMap((b) => [b.label + " low", b.label + " high"])];
    const rows = xs.map((v, i) => [xFormat(v), ...series.map((sr) => fmt(sr.values[i])),
      ...bands.flatMap((b) => [fmt(b.lo[i]), fmt(b.hi[i])])]);
    return fig.done(tableView(headers, rows, headers.map((_, j) => j).slice(1)));
  }

  /** Signed per-token values as thin columns from zero; small multiples sharing one token axis. */
  function trace({ title, tokens, rows }) {
    const fig = figure(title, "One y-axis per panel; tokens on the shared x-axis.");
    const n = tokens.length;
    const step = Math.max(8, Math.min(18, 600 / Math.max(1, n)));
    const left = 44, panel = 78, W = left + n * step + 10;
    const H = rows.length * (panel + 22) + 58;
    const svg = svgRoot(W, H, title);
    if (W > 640) build(svg, { class: "wide", width: W, height: H }, []); // long traces scroll at full size
    rows.forEach((row, k) => {
      const top = k * (panel + 22) + 18;
      const [lo, hi] = extent(row.values, [0]);
      const y = scale(lo, hi, top + panel, top);
      build(svg, null, [s("text", { x: left, y: top - 6, class: "label", text: row.label }),
        s("text", { x: left - 6, y: top + 8, "text-anchor": "end", text: fmtN(hi, 2) }),
        s("text", { x: left - 6, y: top + panel, "text-anchor": "end", text: fmtN(lo, 2) })]);
      row.values.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        svg.appendChild(s("rect", { x: left + i * step + 1, y: Math.min(y(v), y(0)), width: Math.max(2, step - 2),
          height: Math.max(0.5, Math.abs(y(v) - y(0))), class: row.cls }));
      });
      svg.appendChild(s("line", { x1: left, x2: left + n * step, y1: y(0), y2: y(0), class: "axis-line" }));
    });
    const labelY = H - 44;
    tokens.forEach((token, i) => {
      const cx = left + i * step + step / 2;
      if (n <= 64) svg.appendChild(s("text", { x: cx, y: labelY, transform: `rotate(60 ${cx} ${labelY})`,
        text: clip(shown(token), 8) }));
      const message = `token ${i} "${shown(token)}": ` + rows.map((r) => `${r.label} ${fmt(r.values[i])}`).join(" · ");
      svg.appendChild(fig.hit({ x: left + i * step, y: 8, width: step, height: H - 60 }, message));
    });
    fig.body.appendChild(svg);
    return fig.done(tableView(["#", "token", ...rows.map((r) => r.label)],
      tokens.map((t, i) => [i, shown(t), ...rows.map((r) => fmt(r.values[i]))]), rows.map((_, j) => j + 2)));
  }

  /** A segmented 100% bar (prefix vs generation share). */
  function splitBar(title, parts) {
    const fig = figure(title);
    fig.add(legend(parts.map((p) => ({ cls: p.cls, label: `${p.label} ${pct(p.share)}` }))));
    const svg = svgRoot(640, 28, title);
    let at = 0;
    for (const p of parts) {
      const w = 640 * Math.max(0, Math.min(1, num(p.share) || 0));
      if (w > 2) svg.appendChild(s("rect", { x: at + 1, y: 2, width: w - 2, height: 24, rx: 4, class: p.cls }));
      svg.appendChild(fig.hit({ x: at, y: 0, width: Math.max(w, 1), height: 28 }, `${p.label}: ${pct(p.share)}`));
      at += w;
    }
    fig.body.appendChild(svg);
    return fig.done();
  }

  /** Matrix heatmap (layer x head patching, L x L CKA, or pairwise basis cosines). */
  function matrixHeatmap({ title, subtitle, matrix, rowLabels, colLabels, xLabel = "", yLabel = "",
    signed = false, diagHighlight = false, peakCols = null, format = fmt, cellNote = null, compact = false }) {
    const fig = figure(title, subtitle);
    const rows = arr(matrix).map((r) => arr(r).map(num));
    const nR = rows.length;
    const nC = nR ? Math.max(...rows.map((r) => r.length), 0) : 0;
    if (!nR || !nC) {
      fig.body.appendChild(h("p", { class: "hint", text: "Empty matrix." }));
      return fig.done();
    }
    const leg = signed
      ? [{ cls: "cell-pos", label: "positive" }, { cls: "cell-neg", label: "negative" }]
      : [{ cls: "cell-base", label: "higher similarity" }];
    if (diagHighlight) leg.push({ cls: "cell-diag", label: "same-layer diagonal" });
    if (Array.isArray(peakCols)) leg.push({ cls: "cell-peak", label: "row peak target layer" });
    fig.add(legend(leg));

    const vals = rows.flat().filter(Number.isFinite);
    const maxAbs = Math.max(...vals.map(Math.abs), 1e-12);
    const W = chartWidth(compact);
    const left = Math.min(110, Math.max(46, Math.max(...rowLabels.map((l) => String(l).length), 2) * 7 + 14));
    const right = 14, top = 8;
    const cw = Math.max(16, Math.min(48, (W - left - right) / nC));
    const ch = Math.max(16, Math.min(36, cw));
    const svgW = Math.max(W, left + nC * cw + right);
    const H = top + nR * ch + 40;
    const svg = svgRoot(svgW, H, title);
    if (svgW > 640) build(svg, { class: "wide", width: svgW, height: H }, []);

    for (let r = 0; r < nR; r += 1) {
      const y = top + r * ch;
      const rLab = rowLabels[r] !== undefined ? String(rowLabels[r]) : String(r);
      svg.appendChild(s("text", { x: left - 8, y: y + ch / 2 + 4, "text-anchor": "end", class: "label",
        text: clip(rLab, 14) }));
      for (let c = 0; c < nC; c += 1) {
        const v = rows[r][c];
        const x = left + c * cw;
        const cLab = colLabels[c] !== undefined ? String(colLabels[c]) : String(c);
        if (!Number.isFinite(v)) {
          svg.appendChild(s("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, class: "grid-line",
            fill: "none" }));
        } else {
          const mag = signed ? Math.min(1, Math.abs(v) / maxAbs) : Math.max(0, Math.min(1, Math.abs(v)));
          const cls = signed ? (v >= 0 ? "cell cell-pos" : "cell cell-neg") : (v < 0 ? "cell cell-pos" : "cell cell-base");
          svg.appendChild(s("rect", { x, y, width: cw, height: ch, class: cls,
            "fill-opacity": (0.06 + 0.80 * mag).toFixed(3) }));
          if (cw >= 32 && ch >= 22 && nR * nC <= 144) {
            svg.appendChild(s("text", { x: x + cw / 2, y: y + ch / 2 + 4, "text-anchor": "middle",
              class: "value", text: fmtN(v, 2) }));
          }
        }
        if (diagHighlight && r === c) {
          svg.appendChild(s("rect", { x: x + 2, y: y + 2, width: cw - 4, height: ch - 4, rx: 2, class: "cell-diag" }));
        }
        if (Array.isArray(peakCols) && num(peakCols[r]) === c) {
          svg.appendChild(s("circle", { cx: x + cw - 5, cy: y + 5, r: 2.8, class: "cell-peak" }));
        }
        const extra = cellNote ? cellNote(r, c, v) : "";
        const msg = `${rLab}, ${cLab}: ${format(v)}` + (extra ? ` · ${extra}` : "");
        svg.appendChild(fig.hit({ x, y, width: cw, height: ch }, msg));
      }
    }
    const cStep = nC > 24 ? Math.ceil(nC / 16) : 1;
    for (let c = 0; c < nC; c += cStep) {
      const cLab = colLabels[c] !== undefined ? String(colLabels[c]) : String(c);
      svg.appendChild(s("text", { x: left + c * cw + cw / 2, y: top + nR * ch + 15, "text-anchor": "middle",
        text: clip(cLab, 8) }));
    }
    const axisLabel = [xLabel, yLabel ? `(rows: ${yLabel})` : ""].filter(Boolean).join("  ");
    if (axisLabel) {
      svg.appendChild(s("text", { x: left + (nC * cw) / 2, y: H - 6, "text-anchor": "middle", text: axisLabel }));
    }
    fig.body.appendChild(svg);
    const headers = [yLabel || "row", ...colLabels.map((c) => String(c))];
    const tRows = rows.map((row, r) => [rowLabels[r] !== undefined ? String(rowLabels[r]) : String(r),
      ...row.map((v) => format(v))]);
    return fig.done(tableView(headers, tRows, colLabels.map((_, j) => j + 1)));
  }

  /** Scatter plot (e.g. AtP linearized estimate vs exact causal patching delta) with optional y = x diagonal. */
  function scatterPlot({ title, subtitle, points, xLabel = "x", yLabel = "y", identity = true,
    topLabel = "top verified", otherLabel = "control verified", height = 270, compact = false }) {
    const fig = figure(title, subtitle);
    const pts = arr(points).filter((p) => Number.isFinite(num(p.x)) && Number.isFinite(num(p.y)));
    if (!pts.length) {
      fig.body.appendChild(h("p", { class: "hint", text: "No finite points to plot." }));
      return fig.done();
    }
    const leg = [{ cls: "fill-s1", label: topLabel }];
    if (pts.some((p) => !p.top)) leg.push({ cls: "dot-null", label: otherLabel });
    if (identity) leg.push({ cls: "ref-line", label: "y = x (exact)", shape: "line" });
    fig.add(legend(leg));

    const W = chartWidth(compact), H = height, left = 56, right = 18, top = 14, bottom = 40;
    const xs = pts.map((p) => num(p.x));
    const ys = pts.map((p) => num(p.y));
    const [lo, hi] = identity ? extent(xs.concat(ys), [0]) : [0, 1];
    const [x0, x1] = identity ? [lo, hi] : extent(xs, [0]);
    const [y0, y1] = identity ? [lo, hi] : extent(ys, [0]);
    const px = scale(x0, x1, left + 8, W - right - 8);
    const py = scale(y0, y1, H - bottom - 6, top + 6);
    const svg = svgRoot(W, H, title);

    for (const t of ticks(y0, y1, 5)) {
      build(svg, null, [
        s("line", { x1: left, x2: W - right, y1: py(t), y2: py(t), class: "grid-line" }),
        s("text", { x: left - 8, y: py(t) + 4, "text-anchor": "end", text: fmt(t) }),
      ]);
    }
    for (const t of ticks(x0, x1, 5)) {
      build(svg, null, [
        s("line", { x1: px(t), x2: px(t), y1: top, y2: H - bottom, class: "grid-line" }),
        s("text", { x: px(t), y: H - bottom + 15, "text-anchor": "middle", text: fmt(t) }),
      ]);
    }
    svg.appendChild(s("line", { x1: left, x2: W - right, y1: H - bottom, y2: H - bottom, class: "axis-line" }));
    svg.appendChild(s("line", { x1: left, x2: left, y1: top, y2: H - bottom, class: "axis-line" }));
    svg.appendChild(s("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle", text: xLabel }));
    svg.appendChild(s("text", { x: 14, y: (top + H - bottom) / 2, "text-anchor": "middle",
      transform: `rotate(-90 14 ${(top + H - bottom) / 2})`, text: yLabel }));

    if (identity) {
      svg.appendChild(s("line", { x1: px(x0), y1: py(x0), x2: px(x1), y2: py(x1), class: "ref-line" }));
    }
    for (const p of pts) {
      const cx = px(num(p.x)), cy = py(num(p.y));
      svg.appendChild(s("circle", { cx, cy, r: p.top ? 5 : 4, class: p.top ? "fill-s1 ring" : "dot-null" }));
      const msg = `${text(p.label)}: ${xLabel} ${fmtN(p.x, 4)} · ${yLabel} ${fmtN(p.y, 4)}`
        + (p.note ? ` · ${p.note}` : "");
      svg.appendChild(fig.hit({ x: cx - 10, y: cy - 10, width: 20, height: 20 }, msg));
    }
    fig.body.appendChild(svg);
    return fig.done(tableView(["unit", xLabel, yLabel, "note"],
      pts.map((p) => [text(p.label), fmtN(p.x, 5), fmtN(p.y, 5), text(p.note || "")]), [1, 2]));
  }

  /** A small group of buttons swapping one of several views in place. */
  function switcher(options) {
    const holder = h("div");
    const bar = h("div", { class: "toggle", role: "group" });
    const pick = (i) => {
      [...bar.children].forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      holder.replaceChildren(options[i].render());
    };
    options.forEach((o, i) => {
      const button = h("button", { type: "button", text: o.label });
      button.addEventListener("click", () => pick(i));
      bar.appendChild(button);
    });
    pick(0);
    return h("div", null, bar, holder);
  }

  const warnings = (list) => (arr(list).length
    ? h("ul", { class: "warnings" }, arr(list).slice(0, 30).map((w) => h("li", { text: "Warning: " + text(w) })))
    : null);
  const caveat = (c) => (c ? h("p", { class: "caveat", text: text(c) }) : null);
  const section = (title, ...children) => h("div", { class: "panel" }, title ? h("h2", { text: title }) : null,
    children);

  // ------------------------------------------------------------------ transplant
  const SUFF_NEC = [{ cls: "fill-s1", label: "sufficiency (Base + ΔW)" }, { cls: "fill-s2",
    label: "necessity knockout (Target − ΔW)" }];

  function integrityBadges(integrity) {
    const g = obj(integrity);
    const one = (who) => {
      const ok = g[`${who}_restored_bit_for_bit`] === true;
      const sha = text(g[`${who}_sha256_after`]);
      const node = check(ok, `${who} restored bit for bit · sha256 ${sha.slice(0, 12)}`,
        `${who} NOT restored bit for bit`);
      node.setAttribute("title", `before ${text(g[`${who}_sha256_before`])}\nafter ${sha}`);
      return node;
    };
    return h("div", { class: "badges" }, one("base"), one("target"));
  }

  function ciNote(ci) {
    return Array.isArray(ci) && ci.length === 2 && Number.isFinite(num(ci[0])) && Number.isFinite(num(ci[1]))
      ? `95% CI [${fmt(ci[0])}, ${fmt(ci[1])}]` : "";
  }

  function suffNecRows(components) {
    return Object.entries(obj(components)).map(([name, c]) => {
      const ci = ciNote(obj(c.sufficiency).kl_recovery_ci95);
      return {
        label: name,
        values: [num(obj(c.sufficiency).kl_recovery), num(obj(c.necessity).kl_knockout)],
        note: [`‖ΔW‖ ${fmt(c.diff_frob)}`, `rel ${fmt(c.rel_frob)}`, ci].filter(Boolean).join(" · "),
      };
    });
  }

  function componentCharts(d) {
    const comps = obj(d.components);
    const names = Object.keys(comps);
    const nm = obj(d.norm_matched_channels);
    return switcher([
      { label: "Sufficiency & necessity", render: () => hbars({ title: "Components",
        subtitle: "1 = all the way to Target (sufficiency) or back to Base (knockout).", series: SUFF_NEC,
        rows: suffNecRows(comps), refs: [{ v: 1, label: "1" }] }) },
      { label: "Norm-matched SwiGLU", render: () => (isObj(nm.channels)
        ? hbars({ title: "Norm-matched SwiGLU channels",
          subtitle: `Each channel's ΔW scaled to the same Frobenius norm (${fmt(nm.f_min)}).`, series: SUFF_NEC,
          rows: suffNecRows(nm.channels) })
        : h("p", { class: "hint", text: "Not computed: " + text(nm.skipped || "not in this file") })) },
      { label: "Weight diff vs leverage", render: () => h("div", { class: "chart-grid" },
        hbars({ compact: true, title: "How much moved", subtitle: "‖ΔW‖ / ‖W_base‖ per component.",
          series: [{ cls: "fill-neutral", label: "relative weight change" }],
          rows: names.map((n) => ({ label: n, values: [num(comps[n].rel_frob)] })) }),
        hbars({ compact: true, title: "What it buys", subtitle: "Sufficiency KL recovery of the same component.",
          series: [{ cls: "fill-s1", label: "kl_recovery" }],
          rows: names.map((n) => ({ label: n, values: [num(obj(comps[n].sufficiency).kl_recovery)],
            note: `efficiency ${fmt(comps[n].efficiency)}` })) })) },
      { label: "Agreement & collateral", render: () => h("div", { class: "chart-grid" },
        hbars({ compact: true, title: "Top-1 match with Target", series: [{ cls: "fill-s1", label: "top-1 match" }],
          rows: names.map((n) => ({ label: n, values: [num(obj(comps[n].sufficiency).top1_match_target)] })),
          refs: [{ v: num(obj(d.reference).top1_match_base), label: "Base" }], format: (v) => pct(v) }),
        hbars({ compact: true, title: "Collateral drift", subtitle: "KL(P_Base || P_patched) on pretraining-style text.",
          series: [{ cls: "fill-s2", label: "collateral KL" }],
          rows: names.map((n) => ({ label: n, values: [num(obj(comps[n].sufficiency).collateral_kl_base)] })) })) },
    ]);
  }

  function neuronChart(list) {
    const pick = (f) => list.map(f);
    const band = (key, fn) => pick((t) => { const v = nums(t[key]).filter(Number.isFinite); return v.length ? fn(v) : NaN; });
    const median = (v) => { const z = [...v].sort((a, b) => a - b); const m = z.length >> 1;
      return z.length % 2 ? z[m] : (z[m - 1] + z[m]) / 2; };
    return lineChart({
      title: "Top-k% neurons against their nulls",
      subtitle: "Transplanting the most-moved neurons: localisation would lift the top-k line above both bands.",
      xs: list.map((t) => num(t.frac)), categorical: true, xLabel: "share of neurons", xFormat: (v) => pct(v, 0),
      series: [
        { label: "top-k diff (real)", cls: "stroke-s1", dot: "fill-s1", values: pick((t) => num(t.kl_recovery)) },
        { label: "random subset, median", cls: "stroke-neutral", dot: "fill-neutral",
          values: band("random_subset_kl_recovery", median) },
        { label: "permuted index, median", cls: "stroke-s2", dot: "fill-s2",
          values: band("permuted_index_kl_recovery", median) },
      ],
      bands: [
        { label: "random-subset range", cls: "band-neutral",
          lo: band("random_subset_kl_recovery", (v) => Math.min(...v)),
          hi: band("random_subset_kl_recovery", (v) => Math.max(...v)) },
        { label: "permuted-index range", cls: "band-s2",
          lo: band("permuted_index_kl_recovery", (v) => Math.min(...v)),
          hi: band("permuted_index_kl_recovery", (v) => Math.max(...v)) },
      ],
      readout: (i) => { const t = list[i]; return `top ${pct(t.frac, 0)} (k=${fmt(t.k)}): kl_recovery `
        + `${fmt(t.kl_recovery)} · p_random ${fmt(t.p_random_subset)}`
        + (t.p_random_subset_holm !== undefined && t.p_random_subset_holm !== null
          ? ` (Holm ${fmt(t.p_random_subset_holm)})` : "")
        + ` · p_permuted ${fmt(t.p_permuted_index)}`
        + (t.p_permuted_index_holm !== undefined && t.p_permuted_index_holm !== null
          ? ` (Holm ${fmt(t.p_permuted_index_holm)})` : "")
        + ` · ${pct(t.frob_fraction_of_mlp)} of MLP ‖ΔW‖`; },
    });
  }

  function trajectory(loop) {
    const passes = arr(obj(loop).pass_trajectory);
    if (!passes.length) return null;
    const chosen = [["mlp_all", "s1"], ["attn_all", "s2"], ["norms", "s3"]]
      .filter(([name]) => passes.some((p) => isObj(obj(p.components)[name])));
    const chart = (title, key, field) => lineChart({ title, xs: passes.map((p) => num(p.ut_step)), categorical: true,
      xLabel: "recurrent pass",
      series: chosen.map(([name, c]) => ({ label: name, cls: "stroke-" + c, dot: "fill-" + c,
        values: passes.map((p) => num(obj(obj(obj(p.components)[name])[key])[field])) })) });
    return section("Looped model: Pass 1 to Pass " + passes.length,
      switcher([
        { label: "Sufficiency", render: () => chart("Sufficiency by pass", "sufficiency", "kl_recovery") },
        { label: "Necessity", render: () => chart("Necessity knockout by pass", "necessity", "kl_knockout") },
      ]),
      table(["pass", "KL(P_T || P_B)", "Base top-1 match", "Target drift on base text"], passes.map((p) => {
        const r = obj(p.reference);
        return [fmt(p.ut_step), fmt(r.kl_base_to_target), pct(r.top1_match_base), fmt(r.collateral_reference_kl)];
      }), [1, 2, 3]),
      obj(loop).early_exit_gate_audit ? h("details", null, h("summary", { text: "Early-exit gate audit" }),
        tree(loop.early_exit_gate_audit)) : null);
  }

  function transplantView(d) {
    const ref = obj(d.reference);
    const wd = obj(d.weight_diff);
    const total = obj(wd.total);
    const sanity = obj(d.sanity);
    const rec = obj(d.recruitment);
    const out = [section(null,
      h("h2", { text: `${text(d.model_base)} → ${text(d.model_target)}` }),
      h("p", { class: "subtitle", text: `${text(d.family)} · ${fmt(d.n_layers)} layers · d_mlp ${fmt(d.d_mlp)} · `
        + `${d.gated ? "gated" : "non-gated"} MLP · ${fmt(d.n_forward_passes)} forward passes · seed `
        + text(obj(d.settings).seed) }),
      integrityBadges(d.integrity),
      tiles(
        tile("KL(P_T || P_B) on target prompts", fmt(ref.kl_base_to_target),
          `${fmt(ref.n_target_positions)} positions`),
        tile("Base top-1 agreement", pct(ref.top1_match_base)),
        tile("‖ΔW‖ (Frobenius)", fmt(total.diff_frob), `relative ${fmt(total.rel_frob)}`),
        tile("Sanity: full transplant / revert", `${fmt(sanity.full_transplant_kl_recovery)} / `
          + fmt(sanity.full_revert_kl_knockout), "both should be 1")),
      warnings(d.warnings))];
    out.push(section("Where the change lives", componentCharts(d)));
    const syn = isObj(d.component_synergy) ? d.component_synergy : null;
    if (syn) {
      const jsuff = obj(syn.joint_sufficiency);
      const jnec = isObj(syn.joint_necessity) ? syn.joint_necessity : null;
      out.push(section("Component synergy (attn_all + mlp_all)",
        tiles(
          tile("Joint sufficiency KL recovery", fmt(jsuff.kl_recovery), ciNote(jsuff.kl_recovery_ci95) || null),
          tile("Additive sum (attn + mlp)", fmt(syn.additive_sum_kl_recovery),
            `attn ${fmt(syn.attn_kl_recovery)} + mlp ${fmt(syn.mlp_kl_recovery)}`),
          tile("Synergy gap (joint − sum)", fmt(syn.synergy_gap),
            jnec ? `joint knockout ${fmt(jnec.kl_knockout)}` : null),
          tile("Synergy ratio (joint / sum)", fmt(syn.synergy_ratio))),
        hbars({ title: "Attention, MLP, additive sum, and joint transplant",
          series: [{ cls: "fill-s1", label: "sufficiency KL recovery" }], refs: [{ v: 1, label: "1" }],
          rows: [
            { label: "attn_all alone", values: [num(syn.attn_kl_recovery)] },
            { label: "mlp_all alone", values: [num(syn.mlp_kl_recovery)] },
            { label: "additive sum", values: [num(syn.additive_sum_kl_recovery)] },
            { label: "joint (attn + mlp)", values: [num(jsuff.kl_recovery)],
              note: ciNote(jsuff.kl_recovery_ci95) },
          ] })));
    }
    const quartiles = arr(d.depth_quartiles);
    const layers = arr(wd.layers);
    if (quartiles.length || layers.length) {
      out.push(section("Depth", h("div", { class: "chart-grid" },
        quartiles.length ? hbars({ compact: true, title: "Depth quartiles", series: SUFF_NEC, rows: quartiles.map((q) => {
          const ls = arr(q.layers);
          const ci = ciNote(obj(q.sufficiency).kl_recovery_ci95);
          return { label: `${text(q.quartile)} (L${text(ls[0])}–${text(ls[ls.length - 1])})`,
            values: [num(obj(q.sufficiency).kl_recovery), num(obj(q.necessity).kl_knockout)],
            note: [`rel ‖ΔW‖ ${fmt(q.rel_frob)}`, ci].filter(Boolean).join(" · ") };
        }) }) : null,
        layers.length ? lineChart({ compact: true, title: "Relative weight change by layer", xs: layers.map((l) => num(l.layer)),
          xLabel: "layer", series: [{ label: "‖ΔW‖ / ‖W‖", cls: "stroke-neutral", dot: "fill-neutral",
            values: layers.map((l) => num(l.rel_frob)) }] }) : null)));
    }
    const lp = arr(d.layer_profile);
    if (lp.length) {
      const lxs = lp.map((x) => num(x.layer));
      const hasNec = lp.some((x) => isObj(x.necessity));
      const lSeries = [{ label: "sufficiency KL recovery", cls: "stroke-s1", dot: "fill-s1",
        values: lp.map((x) => num(obj(x.sufficiency).kl_recovery)) }];
      if (hasNec) {
        lSeries.push({ label: "necessity knockout", cls: "stroke-s2", dot: "fill-s2",
          values: lp.map((x) => num(obj(x.necessity).kl_knockout)) });
      }
      out.push(section("Per-layer transplant profile",
        switcher([
          { label: "Layer curves", render: () => h("div", { class: "chart-grid" },
            lineChart({ compact: true, title: "Per-layer sufficiency & necessity", xs: lxs, xLabel: "layer",
              series: lSeries,
              readout: (i) => { const r = lp[i]; const su = obj(r.sufficiency);
                const ci = ciNote(su.kl_recovery_ci95);
                return `L${text(r.layer)}: suff ${fmt(su.kl_recovery)}`
                  + (ci ? ` (${ci})` : "")
                  + (isObj(r.necessity) ? ` · nec ${fmt(r.necessity.kl_knockout)}` : "")
                  + ` · rel ‖ΔW‖ ${fmt(r.rel_frob)} · top-1 ${pct(su.top1_match_target)}`; } }),
            lineChart({ compact: true, title: "Per-layer collateral drift",
              subtitle: "KL(P_Base ‖ P_patched) on base texts.", xs: lxs, xLabel: "layer",
              series: [{ label: "collateral KL", cls: "stroke-s3", dot: "fill-s3",
                values: lp.map((x) => num(obj(x.sufficiency).collateral_kl_base)) }] })) },
          { label: "Per-layer bars", render: () => hbars({ title: "Per-layer transplant bars", series: SUFF_NEC,
            rows: lp.map((r) => ({ label: `L${text(r.layer)}`,
              values: [num(obj(r.sufficiency).kl_recovery), num(obj(r.necessity).kl_knockout)],
              note: [`rel ${fmt(r.rel_frob)}`, ciNote(obj(r.sufficiency).kl_recovery_ci95)].filter(Boolean).join(" · ") })) }) },
        ])));
    }
    const proc = isObj(d.procrustes) ? d.procrustes : null;
    if (proc && arr(proc.layers).length) {
      const pls = arr(proc.layers);
      const pxs = pls.map((x) => num(x.layer));
      out.push(section("Procrustes residual geometry",
        h("p", { class: "subtitle", text: `${fmt(proc.n_train_tokens)} train / ${fmt(proc.n_test_tokens)} test tokens · `
          + `${fmt(proc.n_permutations)} drift-permutation nulls (Holm-Bonferroni across layers)` }),
        h("div", { class: "chart-grid" },
          lineChart({ compact: true, title: "Held-out orthogonal Procrustes R_rot",
            subtitle: "Minimum-norm polar nullspace completion; 1 = exact orthogonal rotation explains drift.",
            xs: pxs, xLabel: "layer", hlines: [{ v: 0, label: "0", cls: "ref-line" }],
            series: [
              { label: "held-out R_rot (uncentered)", cls: "stroke-s1", dot: "fill-s1",
                values: pls.map((x) => num(obj(x.eval).heldout_r_rot)) },
              { label: "held-out R_rot (centered)", cls: "stroke-s2", dot: "fill-s2",
                values: pls.map((x) => num(obj(x.eval).heldout_centered_r_rot)) },
              { label: "mean-shift R²", cls: "stroke-s3", dot: "fill-s3",
                values: pls.map((x) => num(obj(x.eval).heldout_mean_shift_r2)) }],
            readout: (i) => { const r = pls[i]; const ev = obj(r.eval);
              return `L${text(r.layer)}: R_rot ${fmt(ev.heldout_r_rot)} (p ${fmt(ev.p_heldout_r_rot)}, Holm `
                + `${fmt(r.p_heldout_r_rot_holm)}) · centered ${fmt(ev.heldout_centered_r_rot)} `
                + `(Holm ${fmt(r.p_heldout_centered_r_rot_holm)})`; } }),
          lineChart({ compact: true, title: "Rotation distance ‖Q − I‖_F by layer",
            subtitle: "Exact distance from identity on the joint train subspace.", xs: pxs, xLabel: "layer",
            series: [
              { label: "uncentered ‖Q − I‖_F", cls: "stroke-s1", dot: "fill-s1",
                values: pls.map((x) => num(obj(x.eval).distance_to_identity)) },
              { label: "centered ‖Q − I‖_F", cls: "stroke-s2", dot: "fill-s2",
                values: pls.map((x) => num(obj(x.eval).centered_distance_to_identity)) }] })),
        tableView(
          ["layer", "heldout R_rot", "p", "Holm p", "centered R_rot", "p (cent.)", "Holm p (cent.)", "mean-shift R²", "‖Q−I‖_F"],
          pls.map((r) => { const ev = obj(r.eval);
            return [`L${text(r.layer)}`, fmt(ev.heldout_r_rot), fmt(ev.p_heldout_r_rot), fmt(r.p_heldout_r_rot_holm),
              fmt(ev.heldout_centered_r_rot), fmt(ev.p_heldout_centered_r_rot), fmt(r.p_heldout_centered_r_rot_holm),
              fmt(ev.heldout_mean_shift_r2), fmt(ev.distance_to_identity)]; }),
          [1, 2, 3, 4, 5, 6, 7, 8])));
    }
    const neurons = arr(d.neuron_transplants);
    if (neurons.length) {
      out.push(section("Neuron localisation", neuronChart(neurons),
        h("p", { class: "hint", text: `${fmt(neurons[0].n_controls)} draws per null; smallest possible p `
          + fmt(1 / (1 + num(neurons[0].n_controls))) + "." })));
    }
    if (d.recruitment) {
      const q = obj(rec.spearman_rho_quartiles);
      out.push(section("Recruitment: did the most-moved neurons fire in Base?", tiles(
        tile("Spearman ρ (Base peak, neuron diff)", fmt(rec.spearman_rho)),
        tile("ρ, deepest quartile", fmtN(q.Q4, 2),
          Object.keys(q).map((k) => `${k} ${fmtN(q[k], 2)}`).join(" · ")),
        tile("Median Base-peak percentile, top 1% moved", fmt(rec.median_base_peak_percentile_top1pct)),
        tile("Median Base-peak percentile, top 5% moved", fmt(rec.median_base_peak_percentile_top5pct)))));
    }
    out.push(trajectory(d.loop_analysis), caveat(d.caveat));
    return out;
  }

  function studyView(d) {
    const models = obj(d.models);
    const order = arr(d.order).filter((k) => isObj(models[k]));
    const slugs = order.length ? order : Object.keys(models);
    const label = (k) => text(obj(models[k].meta).label || k);
    const overview = section("Cross-model overview",
      h("p", { class: "subtitle", text: `${text(d.study)} · ${text(d.generated_date)}` }),
      switcher(["sufficiency", "necessity"].map((key) => ({
        label: key === "sufficiency" ? "Sufficiency" : "Necessity",
        render: () => hbars({ title: key === "sufficiency" ? "Sufficiency by model" : "Necessity knockout by model",
          series: [{ cls: "fill-s1", label: "mlp_all" }, { cls: "fill-s2", label: "attn_all" },
            { cls: "fill-s3", label: "norms" }],
          rows: slugs.map((k) => {
            const comps = obj(obj(models[k].audit).components);
            const field = key === "sufficiency" ? "kl_recovery" : "kl_knockout";
            return { label: label(k), values: ["mlp_all", "attn_all", "norms"]
              .map((c) => num(obj(obj(comps[c])[key])[field])) };
          }) }),
      }))));
    const detail = switcher(slugs.map((k) => ({ label: label(k), render: () => {
      const entry = obj(models[k]);
      const meta = obj(entry.meta);
      const merged = { ...obj(entry.audit), loop_analysis: entry.loop_analysis || obj(entry.audit).loop_analysis };
      return h("div", null, h("p", { class: "subtitle", text: `${text(meta.arch_tag)} · ${text(meta.post_training)}` }),
        transplantView(merged));
    } })));
    return [overview, detail];
  }

  // ------------------------------------------------------------------ audit, phase, ablate
  const P_NOTE = (p) => `p = ${fmt(p)}`;

  function auditView(d) {
    const dose = obj(d.dose_audit);
    const rn = obj(d.random_neuron_controls);
    const rm = obj(d.rotated_mixture_controls);
    const ps = isObj(d.position_split) ? d.position_split : null;
    const flags = obj(d.verdict_flags);
    const settings = obj(d.settings);
    const hj = obj(d.holm_p_values);
    const minPHolm = d.min_attainable_p_holm !== undefined ? d.min_attainable_p_holm : flags.min_attainable_p_holm;
    const powerSufficient = d.power_sufficient !== undefined ? d.power_sufficient : flags.power_sufficient;
    const isUnderpowered = powerSufficient === false || d.exploratory === true;
    const jpRp = hj.random_prompt_kl !== undefined ? hj.random_prompt_kl : rn.p_prompt_kl_holm;
    const jpRe = hj.random_eval_kl !== undefined ? hj.random_eval_kl : rn.p_eval_kl_holm;
    const jpRl = hj.random_abs_delta_loss !== undefined ? hj.random_abs_delta_loss : rn.p_abs_delta_loss_holm;
    const jpMp = hj.mixture_prompt_kl !== undefined ? hj.mixture_prompt_kl : rm.p_prompt_kl_holm;
    const jpMe = hj.mixture_eval_kl !== undefined ? hj.mixture_eval_kl : rm.p_eval_kl_holm;
    const ratio = num(dose.max_abs_ratio);
    const strip = tiles(
      tile("(a) Natural range", text(dose.overall_ood_regime).replace(/_/g, " "),
        `max |Δa| / natural peak ${fmt(ratio)} (warn > ${fmt(settings.ood_warn_ratio)}, severe > `
        + `${fmt(settings.ood_severe_ratio)})`),
      tile("(b) Random neurons: prompt KL p_Holm (5-test joint)", fmt(jpRp),
        `raw p ${fmt(rn.p_prompt_kl)} · rank ${fmt(rn.rank_prompt_kl)} of ${fmt(num(rn.n_controls) + 1)}`),
      tile("(c) Rotated mixtures: prompt KL p_Holm (5-test joint)", fmt(jpMp),
        `raw p ${fmt(rm.p_prompt_kl)} · rank ${fmt(rm.rank_prompt_kl)} of ${fmt(num(rm.n_mixtures) + 1)}`),
      tile("(d) Prefix persistence share", ps ? pct(ps.prefix_persistence_share) : "skipped"));
    const flagBadges = [];
    if (isUnderpowered) {
      const floorTxt = Number.isFinite(num(minPHolm)) ? ` (min p_Holm ${fmt(minPHolm)})` : "";
      flagBadges.push(badge("EXPLORATORY / UNDERPOWERED" + floorTxt, "warn"));
    }
    for (const [k, label] of [["ood_free", "in natural range"],
      ["beats_random_neurons_prompt", "beats random neurons"],
      ["beats_rotated_mixtures_prompt", "beats rotated mixtures"],
      ["prefix_sufficient", "prefix sufficient"]]) {
      if (typeof flags[k] === "boolean") {
        flagBadges.push(badge((flags[k] ? "✓ " : "✗ ") + label, flags[k] ? "good" : "bad"));
      }
    }
    const flagRow = h("div", { class: "badges" }, flagBadges);
    const meter = hbars({ title: "Natural range per term",
      subtitle: "|dose in activation units| / largest natural |a|; past 1 the push leaves the observed range.",
      series: [{ cls: "fill-s1", label: "dose / natural peak" }],
      rows: arr(dose.terms).map((t) => ({ label: text(t.term), values: [num(t.abs_dose_to_abs_peak_ratio)],
        note: text(t.ood_regime) })),
      refs: [{ v: 1, label: "peak" }, { v: num(settings.ood_severe_ratio) || 3, label: "severe" }] });
    const nulls = (title, ctl, controlKeys, pKeys, jointPs, controlLabel) => stripPlot({ title, controlLabel,
      targetLabel: "recipe",
      groups: [
        { label: "prompt KL", target: num(ctl.prompt_kl_recipe), controls: nums(ctl[controlKeys[0]]),
          note: `p_H ${fmt(jointPs[0])}` },
        { label: "eval KL", target: num(ctl.kl_recipe), controls: nums(ctl[controlKeys[1]]),
          note: `p_H ${fmt(jointPs[1])}` },
      ] });
    const nullTable = table(
      ["axis", "metric", "recipe", "rank", "p_Holm (5-test joint)", "raw p"],
      [
        ["random neurons", "eval KL", fmt(rn.kl_recipe), fmt(rn.rank_eval_kl), fmt(jpRe), fmt(rn.p_eval_kl)],
        ["random neurons", "prompt KL", fmt(rn.prompt_kl_recipe), fmt(rn.rank_prompt_kl), fmt(jpRp),
          fmt(rn.p_prompt_kl)],
        ["random neurons", "|Δ loss|", fmt(rn.delta_loss_recipe), fmt(rn.rank_abs_delta_loss), fmt(jpRl),
          fmt(rn.p_abs_delta_loss)],
        ["rotated mixtures", "eval KL", fmt(rm.kl_recipe), fmt(rm.rank_eval_kl), fmt(jpMe), fmt(rm.p_eval_kl)],
        ["rotated mixtures", "prompt KL", fmt(rm.prompt_kl_recipe), fmt(rm.rank_prompt_kl), fmt(jpMp),
          fmt(rm.p_prompt_kl)],
      ],
      [2, 3, 4, 5]);
    const out = [section(null, h("h2", { text: `Audit of ${text(obj(d.recipe).canonical)}` }),
      h("p", { class: "subtitle", text: text(d.model) }), strip, flagRow, warnings(d.warnings), meter),
      section("Against matched nulls",
        nullTable,
        nulls("(b) Random same-layer neurons", rn, ["control_prompt_kls", "control_kls"], ["p_prompt_kl", "p_eval_kl"],
          [jpRp, jpRe], "random neurons"),
        nulls("(c) Haar-rotated, write-norm-matched mixtures", rm, ["mixture_prompt_kls", "mixture_kls"],
          ["p_prompt_kl", "p_eval_kl"], [jpMp, jpMe], "rotated mixtures"))];
    if (ps) {
      const gens = (k) => arr(ps[k]).map((g) => shown(g));
      out.push(section("(d) Position split", splitBar("Share of the effect carried from the prompt", [
        { label: "prompt (prefix only)", cls: "fill-s1", share: ps.prefix_persistence_share },
        { label: "generated tokens only", cls: "fill-s2", share: 1 - num(ps.prefix_persistence_share) }]),
        table(["prompt", "clean", "all tokens", "prefix only", "generation only"], arr(ps.prompts).map((p, i) =>
          [shown(p), gens("clean_generations")[i], gens("all_tokens_generations")[i],
            gens("prefix_only_generations")[i], gens("generation_only_generations")[i]]))));
    }
    out.push(caveat(d.caveat));
    return out;
  }

  function phaseCurveView(d) {
    const pts = arr(d.points);
    const xs = pts.map((p) => num(p.scale));
    const col = (k) => pts.map((p) => num(p[k]));
    const walls = [num(d.alpha_fluency_wall_pos), num(d.alpha_fluency_wall_neg)].filter(Number.isFinite)
      .map((v) => ({ v, label: "fluency wall" }));
    return [section(null, h("h2", { text: `Dose response of ${text(obj(d.recipe).canonical)}` }),
      h("p", { class: "subtitle", text: `${text(d.model)} · ${fmt(d.n_mixtures)} rotated mixtures` }),
      tiles(tile("Regime at α = " + fmt(d.regime_scale), text(d.phase_regime).replace(/_/g, " ")),
        tile("Sweep p (max statistic)", fmt(d.p_sweep), `rank ${fmt(d.rank_sweep)} of ${fmt(num(d.n_mixtures) + 1)}`),
        tile("Best working dose", d.best_scale === null ? "none" : fmt(d.best_scale),
          text(d.best_scale_regime).replace(/_/g, " "))),
      warnings(d.warnings),
      lineChart({ title: "Prompt KL against the rotated-mixture envelope",
        subtitle: "Filled points break out of the null at that dose; hollow points do not.", xs, xLabel: "dose α",
        vlines: walls, height: 320,
        series: [
          { label: "recipe", cls: "stroke-s1", dot: "fill-s1", values: col("prompt_kl"),
            filled: pts.map((p) => p.breaks_out === true) },
          { label: "null median", cls: "stroke-neutral", values: col("null_median") }],
        bands: [{ label: "null min–max", cls: "band-neutral", lo: col("null_min"), hi: col("null_max") },
          { label: "null middle half", cls: "band-neutral", lo: col("null_q25"), hi: col("null_q75") }],
        readout: (i) => { const p = pts[i]; return `α ${fmt(p.scale)}: prompt KL ${fmt(p.prompt_kl)} · null median `
          + `${fmt(p.null_median)} · p ${fmt(p.p_rotated_prompt)} · ppl ×${fmt(p.ppl_ratio)} · `
          + `ΔH ${fmt(p.prompt_delta_entropy)} · ${text(p.ood_regime)}`; } }),
      lineChart({ title: "Fluency", subtitle: "Held-out perplexity ratio.", xs, xLabel: "dose α", height: 200,
        hlines: [{ v: num(d.fluency_wall_ratio), label: "wall", cls: "wall-line" }], include: [1],
        series: [{ label: "perplexity ratio", cls: "stroke-s2", dot: "fill-s2", values: col("ppl_ratio") }] })),
      caveat(d.caveat)];
  }

  function heatmap(d) {
    const cells = arr(d.cells).flat(); // rows of cells, or a flat list
    const as = nums(d.doses_a);
    const bs = nums(d.doses_b);
    const at = new Map(cells.map((c) => [`${num(c.dose_a)}|${num(c.dose_b)}`, c]));
    const passes = num(d.p_grid) <= num(d.alpha);
    const fig = figure("Interaction KL over the dose grid",
      "Stronger colour: further from the additive prediction. Framed: per-cell double-gated synergy (S) or "
      + "antagonism (A).");
    fig.add(legend([{ cls: "cell-base", label: "interaction KL" },
      { cls: "cell-frame-syn", label: "synergistic" }, { cls: "cell-frame-ant", label: "antagonistic" },
      { cls: "cell-cross", label: "slash: fluency collapsed", shape: "line" }]));
    const W = chartWidth(false), left = 70, top = 8, cw = (W - left - 8) / Math.max(1, as.length);
    const ch = Math.max(30, Math.min(56, cw));
    const H = top + bs.length * ch + 40;
    const max = Math.max(...cells.map((c) => num(c.kl_interaction)).filter(Number.isFinite), 1e-12);
    const svg = svgRoot(W, H, "Pair dose landscape");
    [...bs].reverse().forEach((b, row) => {
      const y = top + row * ch;
      svg.appendChild(s("text", { x: left - 8, y: y + ch / 2 + 4, "text-anchor": "end", text: fmt(b) }));
      as.forEach((a, col) => {
        const c = at.get(`${a}|${b}`);
        const x = left + col * cw;
        if (!c) {
          svg.appendChild(s("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, class: "grid-line",
            fill: "none" }));
          return;
        }
        const share = Math.max(0, num(c.kl_interaction) / max) || 0;
        svg.appendChild(s("rect", { x, y, width: cw, height: ch, class: "cell cell-base",
          "fill-opacity": (0.06 + 0.74 * share).toFixed(3) }));
        const syn = c.interaction_class === "synergistic";
        if (syn || c.interaction_class === "antagonistic") {
          build(svg, null, [s("rect", { x: x + 4, y: y + 4, width: cw - 8, height: ch - 8, rx: 3,
            class: (syn ? "cell-frame-syn" : "cell-frame-ant") + (passes ? "" : " cell-frame-weak") }),
            s("text", { x: x + cw / 2, y: y + ch / 2 + 4, "text-anchor": "middle", class: "cell-mark",
              text: syn ? "S" : "A" })]);
        }
        if (c.fluency_collapsed === true) {
          svg.appendChild(s("line", { x1: x + 4, y1: y + ch - 4, x2: x + cw - 4, y2: y + 4, class: "cell-cross" }));
        }
        svg.appendChild(fig.hit({ x, y, width: cw, height: ch },
          `A ${fmt(a)}, B ${fmt(b)}: ${text(c.interaction_class).replace(/_/g, " ")} · KL_int ${fmt(c.kl_interaction)}`
          + ` · p ${fmt(c.p_interaction)} / ${fmt(c.p_normalized_interaction)} · ppl ×${fmt(c.ppl_ratio)}`
          + (c.fluency_collapsed ? " · fluency collapsed" : "")));
      });
    });
    as.forEach((a, col) => svg.appendChild(s("text", { x: left + col * cw + cw / 2, y: top + bs.length * ch + 16,
      "text-anchor": "middle", text: fmt(a) })));
    svg.appendChild(s("text", { x: left + (W - left) / 2, y: H - 6, "text-anchor": "middle",
      text: `dose A →  (rows: dose B)` }));
    fig.body.appendChild(svg);
    return fig.done(tableView(["dose A", "dose B", "class", "KL_int", "p", "p norm.", "ppl ratio"], cells.map((c) =>
      [fmt(c.dose_a), fmt(c.dose_b), text(c.interaction_class), fmt(c.kl_interaction), fmt(c.p_interaction),
        fmt(c.p_normalized_interaction), fmt(c.ppl_ratio)]), [0, 1, 3, 4, 5, 6]));
  }

  function landscapeView(d) {
    const counts = obj(d.regime_counts);
    const passes = num(d.p_grid) <= num(d.alpha);
    return [section(null, h("h2", { text: `Pair landscape: L${text(d.layer_a)} N${text(d.neuron_a)} × `
      + `L${text(d.layer_b)} N${text(d.neuron_b)}` }),
      h("p", { class: "subtitle", text: `${text(d.model)} · ${fmt(d.n_controls)} random control pairs` }),
      tiles(tile("Grid p (max statistic)", fmt(d.p_grid), `rank ${fmt(d.rank_grid)}; alpha ${fmt(d.alpha)}`),
        tile("Coherent synergy", yes(d.has_coherent_synergy)),
        tile("Coherent antagonism", yes(d.has_coherent_antagonism)),
        tile("Synergistic / antagonistic cells", `${fmt(counts.synergistic)} / ${fmt(counts.antagonistic)}`,
          Object.keys(counts).map((k) => `${k.replace(/_/g, " ")} ${fmt(counts[k])}`).join(" · "))),
      passes ? null : h("p", { class: "hint", text: "The grid-wide test does not pass, so framed cells (dashed) are "
        + "per-cell leads only." }),
      warnings(d.warnings), heatmap(d)), caveat(d.caveat)];
  }

  function ablateView(d) {
    return [section(null, h("h2", { text: `Ablate ${text(d.ref)} (${text(d.mode)})` }),
      tiles(tile("Target effect", fmt(d.delta), d.focus_mode === "own_top_k"
        ? "KL at its own top-K firing positions" : "effect over the scored positions"),
        tile("p", fmt(d.p), `rank ${fmt(d.rank)} of ${fmt(num(d.n_controls) + 1)}`),
        tile("Passages", fmt(d.n_passages), d.k_fire ? `K_fire ${fmt(d.k_fire)}` : null)),
      stripPlot({ title: "Target against random same-layer neurons", targetLabel: "target neuron",
        controlLabel: "random neurons", groups: [{ label: d.focus_mode === "own_top_k" ? "KL" : "effect",
          target: num(d.delta), controls: nums(d.control_deltas), note: P_NOTE(d.p) }] }))];
  }

  // ------------------------------------------------------------------ oscilloscope, steer, verify
  function oscilloscopeView(d) {
    const meter = obj(d.unembed_meter);
    const tokens = arr(d.tokens);
    const rows = [];
    if (d.gated) rows.push({ label: `gate: ${text(d.act_fn_name)}(g)`, cls: "fill-s2", values: nums(d.gate_post) });
    rows.push({ label: d.gated ? "up: u" : "pre-activation z", cls: "fill-s3", values: nums(d.up_pre) });
    rows.push({ label: d.gated ? "activation a = act(g) · u" : "activation a", cls: "fill-s1",
      values: nums(d.activation) });
    const neighbours = [["upstream gate writer", d.upstream_gate], ["upstream up writer", d.upstream_up],
      ["downstream reader", d.downstream]].flatMap(([label, list]) => arr(list).map((n) =>
      [label, `L${text(n.layer)} N${text(n.neuron)} ${text(n.pole)}`, text(n.effect).replace(/_/g, " "),
        fmt(n.cos_score), fmt(n.z_score)]));
    const tokenList = (list) => arr(list).map((p) => `${shown(arr(p)[0])} ${fmtN(arr(p)[1], 2)}`).join("  ·  ");
    return [section(null, h("h2", { text: `Oscilloscope: L${text(d.layer)} N${text(d.neuron)} ${text(d.pole)}` }),
      h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · reconstruction max |err| `
        + fmt(d.reconstruction_max_abs_err) }),
      h("div", { class: "badges" }, badge("channel: " + text(d.channel_selectivity).replace(/_/g, " ")),
        badge("S_gu = log2 selectivity " + fmt(d.selectivity_log2)),
        badge("output role: " + text(meter.output_role).replace(/_/g, " "))),
      tiles(tile("η_U (radial-projected)", fmt(meter.eta_u),
        `layer percentile ${pct(meter.eta_u_layer_pct, 0)} · 1 = average direction`),
        tile("Radial share", pct(meter.radial_share)),
        tile("Body peak", fmt(d.body_peak_val), `token ${fmt(d.body_peak_pos)}`),
        tile("Position-0 massive activation", yes(d.is_pos0_sink), `${fmt(d.pos0_to_body_peak_ratio)}× body peak`)),
      hbars({ title: "Unembedding meter", subtitle: "η_U against the layer's average direction (1).",
        series: [{ cls: "fill-s1", label: "value" }], refs: [{ v: 1, label: "average" }],
        rows: [{ label: "η_U projected", values: [num(meter.eta_u)] },
          { label: "η_U unprojected", values: [num(meter.eta_u_unprojected)] }] }),
      trace({ title: "Token-by-token trace", tokens, rows })),
      section("Coupled neighbours (weight space: leads, not circuits)",
        table(["direction", "neuron", "effect", "cos", "z"], neighbours, [3, 4]),
        h("p", { class: "hint", text: "Promotes: " + tokenList(meter.top_pos_tokens) }),
        h("p", { class: "hint", text: "Suppresses: " + tokenList(meter.top_neg_tokens) })),
      caveat(d.caveat)];
  }

  function steerView(d) {
    const rows = arr(d.rows);
    const zeroRow = rows.find((r) => num(r.dose) === 0) || rows[0] || {};
    const probs = rows.map((r) => new Map(arr(r.top).map((p) => [text(arr(p)[0]), num(arr(p)[1])])));
    const names = [];
    for (const r of [zeroRow, ...rows]) {
      for (const p of arr(r.top).slice(0, 5)) {
        const t = text(arr(p)[0]);
        if (!names.includes(t) && names.length < 12) names.push(t);
      }
    }
    const classes = ["fill-s2", "fill-neutral", "fill-s1"];
    const series = rows.slice(0, 3).map((r, i) => ({ cls: classes[i], label: "dose " + (num(r.dose) > 0 ? "+" : "")
      + fmt(r.dose) }));
    return [section(null, h("h2", { text: `Steer ${text(d.ref)} at ±${fmt(d.dose)}` }),
      h("p", { class: "subtitle", text: "Prompt: " + shown(d.prompt) }),
      h("div", { class: "columns" }, rows.map((r) => h("div", { class: "column" },
        h("h3", { text: "dose " + (num(r.dose) > 0 ? "+" : "") + fmt(r.dose) }),
        h("pre", { class: "generation", text: text(r.text) })))),
      hbars({ title: "Next-token probability shift",
        subtitle: "Tokens in the top 5 at any dose. A missing bar means outside that dose's top-k, not zero.",
        series, format: (v) => (Number.isFinite(v) ? pct(v) : "below top-k"),
        rows: names.map((t) => ({ label: shown(t), values: probs.slice(0, 3).map((m) => (m.has(t) ? m.get(t) : NaN)) })) }),
      h("p", { class: "hint", text: "Exploratory: one prompt, greedy decoding. Audit the recipe before reading meaning "
        + "into a shift." }))];
  }

  function verifyView(d) {
    const eq = obj(d.equality);
    const c = isObj(d.controls) ? d.controls : null;
    const sha = text(eq.fingerprint_after);
    const out = [section(null, h("h2", { text: `Verify ${text(d.procedure)}` }),
      h("div", { class: "badges" },
        check(eq.equal === true, "hook equals compiled weights", "hook DIFFERS from compiled weights"),
        check(eq.restored === true, `weights restored bit for bit · sha256 ${sha.slice(0, 16)}`,
          "weights NOT restored")),
      tiles(tile("Max |logit difference|", fmt(eq.max_abs_diff), `tolerance ${fmt(eq.tolerance)} (${text(eq.dtype)})`),
        tile("The edit itself moves logits by", fmt(eq.edit_effect)),
        c ? tile("p against random edits", fmt(c.p), `rank ${fmt(c.rank)} of ${fmt(arr(c.control_kl).length + 1)}`)
          : tile("Random-edit null", "skipped")),
      table(["SHA-256 of the edited output projection", "value"], [["before", text(eq.fingerprint_before)],
        ["after", sha]]),
      table(["changed while compiled"], arr(eq.changed).map((x) => [x])))];
    if (c) {
      out.push(section("Random same-size, same-layer edits", stripPlot({ title: "Edit KL against random edits",
        targetLabel: "this edit", controlLabel: "random edits",
        groups: [{ label: "KL", target: num(c.kl), controls: nums(c.control_kl), note: P_NOTE(c.p) },
          { label: "Δ loss", target: num(c.delta_loss), controls: nums(c.control_delta_loss) }] })));
    }
    return out;
  }

  // ------------------------------------------------------------------ interactions, decompose, benchmark
  function coupledView(d) {
    const pairs = arr(d.pairs);
    return [section(null, h("h2", { text: `Weight coupling L${text(d.src_layer)} → L${text(d.dst_layer)}` }),
      h("p", { class: "subtitle", text: `Ranked by robust-z |${text(d.metric)}|; weight-only leads, not circuits.` }),
      hbars({ title: "Coupling score", series: [{ cls: "fill-s2", label: "cos score" }],
        rows: pairs.slice(0, 30).map((p) => ({ label: `${text(p.source)}→${text(p.target)}`,
          values: [num(p.cos_score)], note: `z ${fmt(p.z_score)} · ${text(p.effect_type).replace(/_/g, " ")}` })) }),
      table(["source", "target", "cos", "z", "effect"], pairs.map((p) => [p.source, p.target, fmt(p.cos_score),
        fmt(p.z_score), text(p.effect_type).replace(/_/g, " ")]), [2, 3]))];
  }

  function synergyView(d) {
    return [section(null, h("h2", { text: `${text(d.neuron_a)} with ${text(d.neuron_b)}` }),
      tiles(tile("Classification", text(d.classification).replace(/_/g, " "), "needs both p ≤ 0.05"),
        tile("p (interaction KL)", fmt(d.p_interaction)), tile("p (potency-normalised)",
          fmt(d.p_normalized_interaction))),
      warnings(d.warnings),
      stripPlot({ title: "Against random pairs at the same doses", targetLabel: "this pair", controlLabel: "random pairs",
        groups: [{ label: "KL(joint ‖ additive)", target: num(d.kl_interaction),
          controls: nums(d.control_kl_interactions), note: P_NOTE(d.p_interaction) },
          { label: "normalised", target: num(d.normalized_kl_interaction),
            controls: nums(d.control_normalized_kl_interactions), note: P_NOTE(d.p_normalized_interaction) }] }),
      hbars({ title: "KL from clean", series: [{ cls: "fill-s2", label: "mean KL" }],
        rows: [["A alone", d.kl_a], ["B alone", d.kl_b], ["additive prediction", d.kl_lin], ["joint", d.kl_ab]]
          .map(([label, v]) => ({ label, values: [num(v)] })) })), caveat(d.caveat)];
  }

  function decomposeView(d) {
    const conds = obj(d.conditions);
    const names = ["full_vector", "top_k_neurons", "rotated_top_k", "random_neurons"].filter((k) => isObj(conds[k]));
    const metric = (title, key, refs) => hbars({ compact: true, title, series: [{ cls: "fill-s1", label: key }], refs,
      rows: names.map((k) => ({ label: k.replace(/_/g, " "), values: [num(conds[k][key])],
        note: `unrelated Δloss ${fmt(conds[k].unrelated_loss_delta)}` })) });
    return [section(null, h("h2", { text: `Contrastive vector at layer ${text(d.target_layer)}` }),
      h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.scope)} · ${text(d.position)}` }),
      h("div", { class: "badges" }, check(d.passes_privilege_gate === true, "privilege gate passes",
        "privilege gate fails")),
      tiles(tile("Held-out AUROC", fmt(d.heldout_auroc)), tile("MLP share", pct(d.mlp_proj_fraction)),
        tile(`Top ${fmt(d.k_used)} neurons carry`, pct(d.top_k_proj_fraction)),
        tile("Privileged-basis gap", fmt(d.privileged_basis_gap)),
        tile("Necessity drop", pct(d.necessity_drop_fraction))),
      h("div", { class: "chart-grid" }, metric("KL recovery", "kl_recovery", [{ v: 1, label: "full" }]),
        metric("Logit cosine", "logit_cosine", [{ v: 1, label: "full" }])),
      stripPlot({ title: "Top-k neurons against the nulls", targetLabel: "top-k neurons",
        controlLabel: "rotated / random", groups: [
          { label: "cosine vs rotated", target: num(obj(conds.top_k_neurons).logit_cosine),
            controls: nums(d.rotated_logit_cosines) },
          { label: "cosine vs random", target: num(obj(conds.top_k_neurons).logit_cosine),
            controls: nums(d.random_logit_cosines) }] }),
      table(["neuron", "contribution", "Δ mean activation", "share of |v|"], arr(d.top_neurons).slice(0, 30).map((n) =>
        [`L${text(n.layer)} N${text(n.neuron)} ${text(n.pole)}`, fmt(n.contribution), fmt(n.delta_mean_act),
          pct(n.fraction_of_vector_norm)]), [1, 2, 3])), caveat(d.caveat)];
  }

  function rolesView(d) {
    const split = obj(d.split);
    return [section("Shared across roles", table(["neuron", "detail"], arr(split.shared_poles).map((p) =>
      [p.ref, JSON.stringify(p)]))),
      ...Object.entries(obj(d.roles)).flatMap(([name, r]) => [h("h2", { text: "Role: " + name }),
        ...decomposeView(obj(r))])];
  }

  function benchmarkView(d) {
    const rows = arr(d.instruments);
    const parity = obj(d.hook_vs_weight_parity);
    return [section(null, h("h2", { text: "Benchmark: " + text(d.model) }),
      h("p", { class: "subtitle", text: `${text(d.dtype)} · ${text(d.device)} · assay ${text(d.assay_version)} · torch `
        + text(d.torch) }),
      h("div", { class: "badges" }, check(d.ok === true, "all instruments ran", "a run failed"),
        check(parity.equal === true && parity.restored === true, "hook = weights, restored", "parity failed")),
      hbars({ title: "Seconds per instrument", series: [{ cls: "fill-s2", label: "seconds" }],
        rows: rows.map((r) => ({ label: text(r.name), values: [num(r.seconds)] })) }),
      h("details", null, h("summary", { text: "Full file" }), tree(d)))];
  }

  // ------------------------------------------------------------------ scan
  function recipeSnippet(rec) {
    if (!isObj(rec) || !rec.canonical) return null;
    const copy = h("button", { type: "button", class: "button-quiet", text: "Copy recipe" });
    copy.addEventListener("click", () => {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(String(rec.canonical)).then(() => {
          copy.textContent = "Copied";
          setTimeout(() => { copy.textContent = "Copy recipe"; }, 1200);
        }).catch(() => {});
      }
    });
    return h("div", { class: "recipe-box" },
      h("span", { class: "hint", text: "Emitted recipe:" }),
      h("code", { class: "mono", text: String(rec.canonical) }),
      copy);
  }

  function scanView(d) {
    const mode = text(d.scan_mode || "weight");
    const layers = arr(d.layers);
    const head = [
      h("h2", { text: `Neuron scan (${mode})` }),
      h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ${layers.length} layer(s)`
        + (mode === "contrastive" ? ` · preset ${text(d.preset)} · position ${text(d.position)}` : "") }),
      recipeSnippet(d.emitted_recipe),
      warnings(d.warnings),
    ];

    if (mode === "weight") {
      const en = arr(d.entropy_null_candidates);
      const hk = arr(d.high_kurtosis_writers);
      const wn = arr(d.top_write_norm);
      const summaries = arr(d.layer_summaries);
      return [
        section(null, ...head,
          tiles(
            tile("Layers scanned", fmt(layers.length)),
            tile("Lowest η_U", en.length ? fmt(en[0].eta_u) : "n/a",
              en.length ? `L${text(en[0].layer)} N${text(en[0].neuron)}` : null),
            tile("Peak vocab kurtosis", hk.length ? fmt(hk[0].vocab_kurtosis) : "n/a",
              hk.length ? `L${text(hk[0].layer)} N${text(hk[0].neuron)}` : null),
            tile("Peak write norm", wn.length ? fmt(wn[0].write_norm) : "n/a",
              wn.length ? `L${text(wn[0].layer)} N${text(wn[0].neuron)}` : null)),
          switcher([
            { label: "Entropy-null (η_U)", render: () => (en.length ? hbars({
              title: "Entropy-null candidates (lowest η_U)",
              subtitle: "η_U relative to the layer average (1); lower values sit closer to the unembedding nullspace.",
              series: [{ cls: "fill-s1", label: "η_U" }], refs: [{ v: 1, label: "avg" }],
              rows: en.slice(0, 20).map((c) => ({
                label: `L${text(c.layer)} N${text(c.neuron)}`,
                values: [num(c.eta_u)],
                note: `pct ${pct(c.eta_u_layer_pct)} · ‖w‖ ${fmt(c.write_norm)} (z ${fmt(c.write_norm_z)}) · kurt ${fmt(c.vocab_kurtosis)}`,
              })),
            }) : h("p", { class: "hint", text: "No entropy-null candidates." })) },
            { label: "High kurtosis", render: () => (hk.length ? hbars({
              title: "High-kurtosis vocabulary writers",
              subtitle: "Excess kurtosis across vocabulary logits (z-scored within each layer).",
              series: [{ cls: "fill-s2", label: "vocab kurtosis" }],
              rows: hk.slice(0, 20).map((c) => ({
                label: `L${text(c.layer)} N${text(c.neuron)}`,
                values: [num(c.vocab_kurtosis)],
                note: `z ${fmt(c.vocab_kurtosis_z)} · η_U ${fmt(c.eta_u)} · ‖w‖ ${fmt(c.write_norm)}`,
              })),
            }) : h("p", { class: "hint", text: "No high-kurtosis candidates." })) },
            { label: "Top write norm", render: () => (wn.length ? hbars({
              title: "Largest norm-folded write norms",
              series: [{ cls: "fill-s3", label: "‖w‖" }],
              rows: wn.slice(0, 20).map((c) => ({
                label: `L${text(c.layer)} N${text(c.neuron)}`,
                values: [num(c.write_norm)],
                note: `z ${fmt(c.write_norm_z)} · pct ${pct(c.write_norm_layer_pct)} · η_U ${fmt(c.eta_u)}`,
              })),
            }) : h("p", { class: "hint", text: "No write-norm candidates." })) },
          ])),
        summaries.length ? section("Per-layer weight summary", table(
          ["layer", "live / total", "median η_U", "min η_U", "median ‖w‖", "max kurtosis"],
          summaries.map((ls) => [`L${text(ls.layer)}`, `${fmt(ls.n_live)} / ${fmt(ls.n_neurons)}`,
            fmt(ls.median_eta_u), fmt(ls.min_eta_u), fmt(ls.median_write_norm), fmt(ls.max_vocab_kurtosis)]),
          [2, 3, 4, 5])) : null,
        caveat(d.caveat),
      ];
    }

    if (mode === "contrastive") {
      const cands = arr(d.candidates);
      const top = cands.slice(0, 20);
      return [
        section(null, ...head,
          tiles(
            tile("Train / Eval split", `${fmt(d.n_pos_train)}+${fmt(d.n_neg_train)} / ${fmt(d.n_pos_eval)}+${fmt(d.n_neg_eval)}`,
              `seed ${text(d.seed)}`),
            tile("Permutations", fmt(d.n_perm), `min p ${fmt(1 / (1 + num(d.n_perm)))}`),
            tile("Significant (raw)", fmt(d.n_significant_raw), `α = ${fmt(d.alpha)}`),
            tile("Significant (Holm)", fmt(d.n_significant_holm), `across ${fmt(cands.length)} candidates`)),
          h("p", { class: "hint", text: `Split SHA-256: train ${text(d.train_split_sha256).slice(0, 16)} · eval `
            + text(d.eval_split_sha256).slice(0, 16) }),
          top.length ? h("div", { class: "chart-grid" },
            hbars({ compact: true, title: "Held-out eval AUROC",
              subtitle: "Oriented by train pole on disjoint eval texts (0.5 = chance).",
              series: [{ cls: "fill-s1", label: "eval AUROC" }], refs: [{ v: 0.5, label: "0.5" }], include: [0, 1],
              rows: top.map((c) => ({ label: `L${text(c.layer)} N${text(c.neuron)} ${text(c.pole)}`,
                values: [num(c.eval_auroc)],
                note: `p ${fmt(c.p_perm)} · Holm ${fmt(c.p_perm_holm)}` })) }),
            hbars({ compact: true, title: "Train vs held-out Cohen's d",
              subtitle: "Shrinkage from train to eval reveals selection optimism.",
              series: [{ cls: "fill-neutral", label: "train d" }, { cls: "fill-s2", label: "eval d" }],
              rows: top.map((c) => ({ label: `L${text(c.layer)} N${text(c.neuron)} ${text(c.pole)}`,
                values: [num(c.train_cohens_d), num(c.eval_cohens_d)] })) })) : null),
        section("Contrastive candidates", table(
          ["neuron", "train d", "eval d", "eval AUROC", "p_perm", "p_holm"],
          cands.map((c) => [`L${text(c.layer)} N${text(c.neuron)} ${text(c.pole)}`, fmt(c.train_cohens_d),
            fmt(c.eval_cohens_d), fmt(c.eval_auroc), fmt(c.p_perm), fmt(c.p_perm_holm)]),
          [1, 2, 3, 4, 5])),
        caveat(d.caveat),
      ];
    }

    // outliers
    const sinks = arr(d.pos0_sinks);
    const tails = arr(d.heavy_tail);
    const dead = arr(d.dead_neurons);
    const summaries = arr(d.layer_summaries);
    return [
      section(null, ...head,
        tiles(
          tile("Passages", fmt(d.n_texts), `${fmt(d.n_body_tokens)} body tokens`),
          tile("Pos-0 sinks", fmt(sinks.length)),
          tile("Dead neurons", fmt(dead.length)),
          tile("Top body kurtosis", tails.length ? fmt(tails[0].body_kurtosis) : "n/a",
            tails.length ? `L${text(tails[0].layer)} N${text(tails[0].neuron)}` : null)),
        h("div", { class: "chart-grid" },
          tails.length ? hbars({ compact: true, title: "Heavy-tail body kurtosis",
            subtitle: "Position 0 excluded from body statistics.",
            series: [{ cls: "fill-s1", label: "body kurtosis" }],
            rows: tails.slice(0, 15).map((c) => ({
              label: `L${text(c.layer)} N${text(c.neuron)} ${text(c.pole)}`,
              values: [num(c.body_kurtosis)], note: `crest ${fmt(c.body_crest)}` })) }) : null,
          sinks.length ? hbars({ compact: true, title: "Position-0 massive activations",
            subtitle: "pos0 |a| / body peak |a|.",
            series: [{ cls: "fill-s2", label: "pos0 / body ratio" }],
            rows: sinks.slice(0, 15).map((c) => ({
              label: `L${text(c.layer)} N${text(c.neuron)} ${text(c.pole)}`,
              values: [num(c.pos0_to_body_peak_ratio)], note: `pos0 max ${fmt(c.pos0_abs_max)}` })) }) : null)),
      summaries.length ? section("Per-layer outlier summary", table(
        ["layer", "pos-0 sinks", "dead", "dead %", "median kurtosis", "max kurtosis", "max pos0 ratio"],
        summaries.map((ls) => [`L${text(ls.layer)}`, fmt(ls.n_pos0_sinks), fmt(ls.n_dead), pct(ls.dead_fraction),
          fmt(ls.median_body_kurtosis), fmt(ls.max_body_kurtosis), fmt(ls.max_pos0_ratio)]),
        [1, 2, 3, 4, 5, 6])) : null,
      caveat(d.caveat),
    ];
  }

  // ------------------------------------------------------------------ erasure
  function erasureView(d) {
    const er = isObj(d.erasure) ? d.erasure : d;
    const dir = isObj(d.direction) ? d.direction : {};
    const cc = isObj(d.compile_check) ? d.compile_check : null;
    const aucBefore = er.heldout_auroc_before !== undefined && er.heldout_auroc_before !== null
      ? er.heldout_auroc_before : d.heldout_auroc;
    const aucAfter = er.heldout_auroc_after;
    const rmsBefore = er.proj_rms_before;
    const rmsAfter = er.proj_rms_after;
    const ctrlSel = nums(er.control_selectivity_ratios || d.control_selectivity_ratios);
    const stripGroups = [
      { label: "target KL", target: num(d.target_kl), controls: nums(d.control_target_kls),
        note: P_NOTE(d.p_target_kl) },
      { label: "collateral KL", target: num(d.collateral_kl), controls: nums(d.control_collateral_kls),
        note: P_NOTE(d.p_collateral_kl) },
    ];
    if (ctrlSel.length) {
      stripGroups.push({ label: "selectivity ratio", target: num(d.selectivity_ratio), controls: ctrlSel,
        note: P_NOTE(d.p_selectivity) });
    }
    const out = [
      section(null,
        h("h2", { text: `Directional concept erasure at L${text(d.layer)}` }),
        h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · preset ${text(d.preset || "custom")} `
          + `· ${text(d.position || "last")} · strength ${fmt(d.strength)} · ${fmt(d.n_controls)} orthogonal controls` }),
        tiles(
          tile("Held-out AUROC", aucAfter !== undefined && aucAfter !== null
            ? `${fmt(aucBefore)} → ${fmt(aucAfter)}` : fmt(aucBefore),
            dir.heldout_cohens_d !== undefined ? `Cohen's d ${fmt(dir.heldout_cohens_d)}` : null),
          tile("Projection RMS drop", pct(d.projection_drop_fraction),
            rmsBefore !== undefined ? `${fmt(rmsBefore)} → ${fmt(rmsAfter)}` : null),
          tile("Target KL (p)", `${fmt(d.target_kl)} (${fmt(d.p_target_kl)})`, `JS ${fmt(d.target_js)}`),
          tile("Selectivity (p)", `${fmt(d.selectivity_ratio)} (${fmt(d.p_selectivity)})`,
            `collateral KL ${fmt(d.collateral_kl)}`)),
        warnings(d.warnings),
        h("div", { class: "chart-grid" },
          rmsBefore !== undefined ? hbars({ compact: true, title: "Projection RMS along concept direction",
            subtitle: "Residual stream projection before vs after ResidProjectOut.",
            series: [{ cls: "fill-s1", label: "RMS" }],
            rows: [{ label: "before erasure", values: [num(rmsBefore)] },
              { label: "after erasure", values: [num(rmsAfter)],
                note: `drop ${pct(d.projection_drop_fraction)}` }] }) : null,
          hbars({ compact: true, title: "Target vs collateral divergence",
            subtitle: "KL and Jensen-Shannon divergence from clean model.",
            series: [{ cls: "fill-s1", label: "KL" }, { cls: "fill-s2", label: "JS" }],
            rows: [{ label: "target texts", values: [num(d.target_kl), num(d.target_js)] },
              { label: "collateral texts", values: [num(d.collateral_kl), num(d.collateral_js)] }] })),
        stripPlot({ title: "Target direction vs Haar-random orthogonal nulls",
          subtitle: `${fmt(d.n_controls)} random unit directions orthogonal to u (min p ${fmt(1 / (1 + num(d.n_controls)))}).`,
          targetLabel: "concept direction", controlLabel: "orthogonal nulls", groups: stripGroups })),
    ];
    if (cc) {
      const shaAfter = text(cc.fingerprint_after);
      out.push(section("Compiled down_proj erasure check",
        h("div", { class: "badges" },
          check(cc.equal === true, "down_proj hook == compiled weights", "hook DIFFERS from compiled weights"),
          check(cc.restored === true, `weights restored bit for bit · sha256 ${shaAfter.slice(0, 16)}`,
            "weights NOT restored")),
        tiles(
          tile("Max |logit diff|", fmt(cc.mlp_hook_max_abs_diff), `tolerance ${fmt(cc.tolerance)} (${text(cc.dtype)})`),
          tile("Write leakage before", fmt(cc.write_leakage_before)),
          tile("Write leakage after", fmt(cc.write_leakage_after))),
        table(["SHA-256 fingerprint", "value"], [["before", text(cc.fingerprint_before)], ["after", shaAfter]]),
        caveat(cc.caveat)));
    }
    out.push(caveat(d.caveat));
    return out;
  }

  // ------------------------------------------------------------------ logit-lens trajectory
  function trajectoryView(d) {
    const mode = text(d.trajectory_mode || "clean");
    const rec = isObj(d.recipe) ? d.recipe : null;

    if (mode === "steered") {
      const pts = arr(d.layer_stats);
      const xs = pts.map((p) => num(p.layer));
      const minL = num(d.min_edited_layer);
      const barrier = Number.isFinite(minL) ? [{ v: minL, label: `edit L${minL}`, cls: "wall-line" }] : [];
      const last = pts.length ? obj(pts[pts.length - 1]) : {};
      return [
        section(null,
          h("h2", { text: `Steered logit-lens trajectory: ${text(rec ? rec.canonical : "")}` }),
          h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ${fmt(d.n_layers)} layers · `
            + `${fmt(d.n_passages)} passage(s) (${fmt(d.n_positions)} positions)` }),
          h("div", { class: "badges" },
            check(d.causality_barrier_ok === true,
              `causality barrier (< L${text(d.min_edited_layer)}) holds`,
              `causality barrier (< L${text(d.min_edited_layer)}) FAILED`)),
          tiles(
            tile("First edited layer", "L" + text(d.min_edited_layer)),
            tile("Max pre-edit KL", fmt(d.max_pre_edit_kl), `max ‖Δr‖ ${fmt(d.max_pre_edit_resid_diff)}`),
            tile("Final-layer KL", fmt(last.kl_clean_to_steered), `JS ${fmt(last.js_clean_to_steered)}`),
            tile("Final top-1 flip rate", pct(last.top1_flip_rate), `ΔNLL ${fmt(last.delta_nll)}`)),
          h("div", { class: "chart-grid" },
            lineChart({ compact: true, title: "Clean → steered divergence by layer",
              subtitle: "Dashed vertical line marks min(recipe.layers); pre-edit layers must stay at 0.",
              xs, xLabel: "layer", vlines: barrier,
              series: [
                { label: "KL(clean ‖ steered)", cls: "stroke-s1", dot: "fill-s1",
                  values: pts.map((p) => num(p.kl_clean_to_steered)) },
                { label: "JS(clean, steered)", cls: "stroke-s2", dot: "fill-s2",
                  values: pts.map((p) => num(p.js_clean_to_steered)) }],
              readout: (i) => { const p = pts[i]; return `L${text(p.layer)}: KL ${fmt(p.kl_clean_to_steered)} · `
                + `JS ${fmt(p.js_clean_to_steered)} · flip ${pct(p.top1_flip_rate)} · ‖Δr‖ ${fmt(p.resid_l2_diff)}`; } }),
            lineChart({ compact: true, title: "Residual shift ‖r_steered − r_clean‖₂",
              subtitle: "L2 shift across decoder layers.", xs, xLabel: "layer", vlines: barrier,
              series: [{ label: "‖Δr‖₂", cls: "stroke-s3", dot: "fill-s3",
                values: pts.map((p) => num(p.resid_l2_diff)) }] })),
          h("div", { class: "chart-grid" },
            lineChart({ compact: true, title: "Logit-lens ΔNLL & ΔEntropy", xs, xLabel: "layer", vlines: barrier,
              series: [
                { label: "ΔNLL", cls: "stroke-s1", dot: "fill-s1", values: pts.map((p) => num(p.delta_nll)) },
                { label: "ΔH", cls: "stroke-s2", dot: "fill-s2", values: pts.map((p) => num(p.delta_entropy)) }] }),
            lineChart({ compact: true, title: "Top-1 flip rate by layer", xs, xLabel: "layer", vlines: barrier,
              include: [0, 1],
              series: [{ label: "top-1 flip", cls: "stroke-neutral", dot: "fill-neutral",
                values: pts.map((p) => num(p.top1_flip_rate)) }] }))),
        caveat(d.caveat),
      ];
    }

    if (mode === "token_grid") {
      const tokens = arr(d.tokens);
      const grid = arr(d.grid);
      const shownTokens = tokens.slice(0, 24);
      const xs = grid.map((row, idx) => (arr(row).length ? num(row[0].layer) : idx));
      const meanProb = grid.map((row) => {
        const vals = arr(row).map((c) => num(c.top1_prob)).filter(Number.isFinite);
        return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN;
      });
      const meanEnt = grid.map((row) => {
        const vals = arr(row).map((c) => num(c.entropy)).filter(Number.isFinite);
        return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN;
      });
      const headers = ["layer", ...shownTokens.map((t, i) => `${i}: ${clip(shown(t), 10)}`)];
      const rows = grid.map((row, idx) => {
        const r = arr(row);
        const layerLabel = r.length ? `L${text(r[0].layer)}` : `L${idx}`;
        return [layerLabel, ...r.slice(0, shownTokens.length).map((c) =>
          `${clip(shown(c.top1_token), 10)} (${pct(c.top1_prob, 0)})`)];
      });
      return [
        section(null,
          h("h2", { text: "Per-token logit-lens grid" + (rec && rec.canonical ? ` (${rec.canonical})` : "") }),
          h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ${fmt(d.n_layers)} layers × `
            + `${fmt(d.n_tokens)} tokens` }),
          h("div", { class: "chart-grid" },
            lineChart({ compact: true, title: "Mean top-1 probability by layer", xs, xLabel: "layer", include: [0, 1],
              series: [{ label: "mean top-1 p", cls: "stroke-s1", dot: "fill-s1", values: meanProb }] }),
            lineChart({ compact: true, title: "Mean entropy by layer", xs, xLabel: "layer",
              series: [{ label: "mean H (nats)", cls: "stroke-s2", dot: "fill-s2", values: meanEnt }] }))),
        section("Top-1 predictions per (layer, token)",
          tokens.length > shownTokens.length
            ? h("p", { class: "hint", text: `Showing first ${shownTokens.length} of ${tokens.length} tokens.` }) : null,
          table(headers, rows)),
        caveat(d.caveat),
      ];
    }

    // clean trajectory
    const pts = arr(d.layer_stats);
    const xs = pts.map((p) => num(p.layer));
    const last = pts.length ? obj(pts[pts.length - 1]) : {};
    return [
      section(null,
        h("h2", { text: "Logit-lens trajectory (clean)" }),
        h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ${fmt(d.n_layers)} layers · `
          + `${fmt(d.n_passages)} passage(s) (${fmt(d.n_positions)} positions)` }),
        tiles(
          tile("Final NLL", fmt(last.nll), `entropy ${fmt(last.entropy)} nats`),
          tile("Initial KL → final", pts.length ? fmt(pts[0].kl_to_final) : "n/a",
            pts.length ? `JS ${fmt(pts[0].js_to_final)}` : null),
          tile("Final median ‖r‖₂", fmt(last.median_resid_norm)),
          tile("Positions scored", fmt(d.n_positions), `${fmt(d.n_passages)} passage(s)`)),
        h("div", { class: "chart-grid" },
          lineChart({ compact: true, title: "Layerwise NLL & entropy", xs, xLabel: "layer",
            series: [
              { label: "NLL", cls: "stroke-s1", dot: "fill-s1", values: pts.map((p) => num(p.nll)) },
              { label: "Entropy H", cls: "stroke-s2", dot: "fill-s2", values: pts.map((p) => num(p.entropy)) }] }),
          lineChart({ compact: true, title: "Divergence to final layer", xs, xLabel: "layer",
            series: [
              { label: "KL(P_final ‖ P_L)", cls: "stroke-s1", dot: "fill-s1",
                values: pts.map((p) => num(p.kl_to_final)) },
              { label: "JS(P_final, P_L)", cls: "stroke-s2", dot: "fill-s2",
                values: pts.map((p) => num(p.js_to_final)) }] })),
        h("div", { class: "chart-grid" },
          lineChart({ compact: true, title: "Residual norm growth", subtitle: "Median ‖r^(L)‖₂ across scored positions.",
            xs, xLabel: "layer",
            series: [{ label: "median ‖r‖₂", cls: "stroke-s3", dot: "fill-s3",
              values: pts.map((p) => num(p.median_resid_norm)) }] }),
          lineChart({ compact: true, title: "Top-1 agreement with final layer", xs, xLabel: "layer", include: [0, 1],
            series: [{ label: "top-1 agreement", cls: "stroke-neutral", dot: "fill-neutral",
              values: pts.map((p) => num(p.top1_agreement_with_final)) }] }))),
      caveat(d.caveat),
    ];
  }

  // ------------------------------------------------------------------ compare, info, prereg
  function compareView(d) {
    const la = text(d.label_a || "A");
    const lb = text(d.label_b || "B");
    const sdiffs = arr(d.setting_diffs);
    const vdiffs = arr(d.verdict_changes);
    const mdiffs = arr(d.metric_diffs);
    const nonzero = mdiffs.filter((m) => Math.abs(num(m.delta)) > 0).slice(0, 20);
    const signBadge = (m) => {
      if (m.sign_changed) return badge("sign flip", "bad");
      if (m.within_tol) return badge("within tol", "good");
      return badge(num(m.delta) > 0 ? "+drift" : "−drift", "warn");
    };
    const out = [
      section(null,
        h("h2", { text: `Run comparison (${text(d.compared_kind).replace(/_/g, " ")})` }),
        h("p", { class: "subtitle", text: `${la}  vs  ${lb} · rtol ${fmt(d.rtol)} · atol ${fmt(d.atol)}` }),
        h("div", { class: "badges" },
          check(d.exact_match === true, "exact match", "differences detected"),
          check(d.numeric_match === true, "numeric match within tolerance", "numeric drift beyond tolerance"),
          num(d.n_sign_changes) > 0 ? badge(`${fmt(d.n_sign_changes)} sign flip(s)`, "bad") : null,
          num(d.n_verdict_changes) > 0 ? badge(`${fmt(d.n_verdict_changes)} verdict change(s)`, "bad") : null),
        tiles(
          tile("Metrics compared", fmt(d.n_metrics_compared)),
          tile("Max |Δ|", fmt(d.max_abs_delta), `max rel Δ ${fmt(d.max_rel_delta)}`),
          tile("Sign changes", fmt(d.n_sign_changes)),
          tile("Verdict changes", fmt(d.n_verdict_changes))),
        nonzero.length ? hbars({ title: "Largest numeric deltas (B − A)",
          subtitle: "Top changed scalar metrics sorted by tolerance breach and |Δ|.",
          series: [{ cls: "fill-s1", label: "Δ (B − A)" }],
          rows: nonzero.map((m) => ({ label: clip(text(m.name), 24), values: [num(m.delta)],
            note: `A ${fmt(m.a)} → B ${fmt(m.b)} · rel ${fmt(m.rel_delta)}` })) }) : null),
    ];
    if (sdiffs.length) {
      out.push(section("Setting & provenance differences",
        table(["field", la, lb], sdiffs.map((s) => [s.field, text(s.a), text(s.b)]))));
    }
    if (vdiffs.length) {
      out.push(section("Verdict changes",
        table(["field", la, lb], vdiffs.map((v) => [v.field, text(v.a), text(v.b)]))));
    }
    if (mdiffs.length) {
      out.push(section("Metric deltas",
        table(["metric", la, lb, "Δ (B − A)", "rel Δ", "status"],
          mdiffs.map((m) => [m.name, fmtN(m.a, 5), fmtN(m.b, 5), fmtN(m.delta, 4), fmt(m.rel_delta), signBadge(m)]),
          [1, 2, 3, 4])));
    }
    out.push(caveat(d.caveat));
    return out;
  }

  function infoView(d) {
    if (Array.isArray(d.families)) {
      const fams = arr(d.families);
      const tinyCount = fams.filter((f) => f.tiny_supported === true).length;
      const aliases = obj(d.aliases);
      return [
        section(null,
          h("h2", { text: "Registered Assay model families" }),
          tiles(
            tile("Registered families", fmt(fams.length)),
            tile("Offline tiny fixtures", fmt(tinyCount)),
            tile("Aliases", fmt(Object.keys(aliases).length))),
          table(["family", "MLP", "weights", "down_attr", "post-MLP norm", "parallel", "tiny fixture"],
            fams.map((f) => [f.name, f.gated ? "gated" : "non-gated", f.conv1d ? "Conv1D" : "Linear",
              text(f.down_attr), text(f.post_mlp_norm_attr || "none"), yes(f.parallel_residual),
              f.tiny_supported ? badge("tiny", "good") : badge("no", "quiet")]))),
      ];
    }
    return [
      section(null,
        h("h2", { text: `Model architecture: ${text(d.name)}` }),
        h("p", { class: "subtitle", text: `${text(d.family)} · ${text(d.dtype)} on ${text(d.device)}` }),
        h("div", { class: "badges" },
          badge(d.gated ? "gated MLP" : "non-gated MLP"),
          badge(d.conv1d ? "Conv1D weights" : "Linear weights"),
          d.has_post_mlp_norm ? badge("post-MLP norm", "warn") : badge("plain MLP residual", "quiet"),
          d.parallel_residual ? badge("parallel residual") : null,
          d.tied_embeddings ? badge("tied embeddings", "quiet") : badge("untied head", "quiet"),
          num(d.loop_steps) > 1 ? badge(`looped (${fmt(d.loop_steps)} passes)`, "warn") : null),
        tiles(
          tile("Decoder layers", fmt(d.n_layers), `loop_steps ${fmt(d.loop_steps)}`),
          tile("Hidden / MLP width", `${fmt(d.d_model)} / ${fmt(d.d_mlp)}`),
          tile("Vocabulary", fmt(d.vocab_size), d.logit_softcap ? `softcap ${fmt(d.logit_softcap)}` : null),
          tile("Parameters", fmt(d.n_params), `${fmt(d.ram_mb)} MiB`)),
        table(["adapter attribute", "value"], [
          ["layers_path", text(d.layers_path)],
          ["mlp_attr", text(d.mlp_attr)],
          ["down_attr", text(d.down_attr)],
          ["up_attr", text(d.up_attr)],
          ["gate_attr", text(d.gate_attr)],
          ["post_mlp_norm_attr", text(d.post_mlp_norm_attr || "none")],
          ["down_proj_has_bias", yes(d.down_proj_has_bias)],
        ])),
    ];
  }

  function preregView(d) {
    if (isObj(d.checks)) {
      const checksObj = obj(d.checks);
      const entries = Object.entries(checksObj);
      const nPass = entries.filter(([, ok]) => ok === true).length;
      const devs = arr(d.deviations);
      return [
        section(null,
          h("h2", { text: "Pre-registration compliance receipt" }),
          h("p", { class: "subtitle", text: `verb ${text(d.verb)} · model ${text(d.model)}` }),
          h("div", { class: "badges" },
            check(d.passed === true, "COMPLIANT", "DEVIATION DETECTED"),
            d.spec_sha256 ? badge(`spec ${text(d.spec_sha256).slice(0, 12)}`, "quiet") : null,
            d.receipt_sha256 ? badge(`receipt ${text(d.receipt_sha256).slice(0, 12)}`, "quiet") : null),
          tiles(
            tile("Checks passed", `${fmt(nPass)} / ${fmt(entries.length)}`),
            tile("Deviations", fmt(devs.length)),
            tile("Verb (inferred)", `${text(d.verb)} (${text(d.inferred_verb)})`),
            tile("Model", text(d.model))),
          devs.length ? h("ul", { class: "warnings" }, devs.map((msg) => h("li", { text: "Deviation: " + text(msg) })))
            : null,
          table(["check", "status"], entries.map(([k, ok]) => [k, check(ok === true, "pass", "fail")]))),
        section("Provenance digests (SHA-256)", table(["artifact", "sha256"], [
          ["spec_sha256", text(d.spec_sha256)],
          ["receipt_sha256", text(d.receipt_sha256)],
          ["prereg_file_sha256", text(d.prereg_file_sha256)],
          ["result_file_sha256", text(d.result_file_sha256)],
          ["result_canonical_sha256", text(d.result_canonical_sha256)],
        ].filter(([, v]) => v !== "n/a"))),
      ];
    }
    const prompts = arr(d.prompts);
    const thresh = Object.entries(obj(d.thresholds));
    return [
      section(null,
        h("h2", { text: `Frozen pre-registration: ${text(d.verb)}` }),
        h("p", { class: "subtitle", text: `${text(d.model)} · created ${text(d.created_utc)}` }),
        h("div", { class: "badges" },
          badge(`spec sha256 ${text(d.spec_sha256).slice(0, 16)}`, "good"),
          d.model_revision ? badge(`revision ${text(d.model_revision)}`, "quiet") : null),
        tiles(
          tile("Verb", text(d.verb)),
          tile("Control budget", fmt(d.n_controls)),
          tile("Seed", fmt(d.seed)),
          tile("Frozen prompts", fmt(prompts.length))),
        d.recipe_canonical ? recipeSnippet({ canonical: d.recipe_canonical }) : null,
        d.notes ? h("p", { class: "caveat", text: text(d.notes) }) : null,
        thresh.length ? table(["frozen threshold", "value"], thresh.map(([k, v]) => [k, text(v)])) : null,
        prompts.length ? table(["#", "frozen prompt"], prompts.map((p, i) => [i + 1, p]), [0]) : null),
    ];
  }

  // ------------------------------------------------------------------ patch, features, geometry (v0.6)
  function patchView(d) {
    const mode = text(d.patch_mode || "circuit");
    const sub = `${text(d.model)} · ${text(d.family)} · preset ${text(d.preset || "custom")} · ${fmt(d.n_prompts)} prompt(s)`;

    if (mode === "dla") {
      const mat = arr(d.head_attributions);
      const attnLayers = arr(d.attn_layers).length ? arr(d.attn_layers) : mat.map((_, i) => i);
      const nHeads = mat.length ? arr(mat[0]).length : num(d.n_heads) || 0;
      const posH = arr(d.top_positive_heads);
      const negH = arr(d.top_negative_heads);
      const mlps = arr(d.mlp_attributions);
      return [
        section(null,
          h("h2", { text: "Direct Logit Attribution (DLA)" }),
          h("p", { class: "subtitle", text: sub }),
          tiles(
            tile("Exact logit diff", fmt(d.exact_logit_diff), `reconstructed ${fmt(d.reconstructed_logit_diff)}`),
            tile("Max |logit recon err|", fmt(d.reconstruction_max_abs_err),
              `resid err ${fmt(d.residual_reconstruction_max_abs_err)}`),
            tile("Embed attribution", fmt(d.embed_attribution), `bias ${fmt(d.bias_attribution)}`),
            tile("Top positive head", posH.length ? text(posH[0].ref) : "n/a",
              posH.length ? fmt(posH[0].attribution) : null)),
          warnings(d.warnings),
          mat.length ? matrixHeatmap({
            title: "Layer × head Direct Logit Attribution",
            subtitle: "Signed additive contribution of each attention head to logit[target] − logit[foil].",
            matrix: mat, signed: true,
            rowLabels: attnLayers.map((L) => `L${L}`),
            colLabels: Array.from({ length: nHeads }, (_, j) => `H${j}`),
            xLabel: "head", yLabel: "layer",
          }) : null,
          h("div", { class: "chart-grid" },
            posH.length ? hbars({ compact: true, title: "Top positive heads",
              series: [{ cls: "fill-s1", label: "attribution" }],
              rows: posH.slice(0, 12).map((e) => ({ label: text(e.ref), values: [num(e.attribution)],
                note: `layer z ${fmt(e.layer_z)} · global z ${fmt(e.global_z)}` })) }) : null,
            negH.length ? hbars({ compact: true, title: "Top negative heads",
              series: [{ cls: "fill-s2", label: "attribution" }],
              rows: negH.slice(0, 12).map((e) => ({ label: text(e.ref), values: [num(e.attribution)],
                note: `layer z ${fmt(e.layer_z)} · global z ${fmt(e.global_z)}` })) }) : null),
          mlps.length ? hbars({ title: "Per-layer MLP direct attribution",
            series: [{ cls: "fill-s3", label: "MLP attribution" }],
            rows: mlps.map((v, i) => ({ label: `L${i}`, values: [num(v)] })) }) : null),
        caveat(d.caveat),
      ];
    }

    if (mode === "denoise" || mode === "noise") {
      const scores = arr(d.scores);
      const layers = arr(d.layers).length ? arr(d.layers) : scores.map((_, i) => i);
      const topC = arr(d.top_components);
      const is2d = scores.length > 0 && Array.isArray(scores[0]);
      const nHeads = is2d ? scores[0].length : 0;
      return [
        section(null,
          h("h2", { text: `Activation patching (${mode}, ${text(d.granularity)})` }),
          h("p", { class: "subtitle", text: `${sub} · positions ${text(d.effective_positions)} · null ${text(d.null_scope)}` }),
          tiles(
            tile("Baseline gap", fmt(d.baseline_gap),
              `clean ${fmt(d.clean_logit_diff)} · corrupt ${fmt(d.corrupt_logit_diff)}`),
            tile("Baseline KL", fmt(d.baseline_kl)),
            tile("Top unit", text(d.max_stat_ref), `score ${fmt(d.max_stat_score)}`),
            tile("Max-stat p (Holm)", `${fmt(d.max_stat_p)} (${fmt(d.max_stat_p_holm)})`,
              `rank ${fmt(d.max_stat_rank)} / ${fmt(num(d.n_controls) + 1)}`)),
          warnings(d.warnings),
          is2d ? matrixHeatmap({
            title: `Layer × head causal patching (${mode})`,
            subtitle: "Causal logit-diff effect per (layer, head) under counterfactual patching.",
            matrix: scores, signed: true,
            rowLabels: layers.map((L) => `L${L}`),
            colLabels: Array.from({ length: nHeads }, (_, j) => `H${j}`),
            xLabel: "head", yLabel: "layer",
          }) : hbars({
            title: `Per-layer ${text(d.granularity)} causal patching (${mode})`,
            series: [{ cls: "fill-s1", label: "effect score" }],
            rows: scores.map((v, i) => ({ label: `L${text(layers[i])}`, values: [num(v)] })),
          }),
          topC.length ? hbars({
            title: "Top patched components",
            series: [{ cls: "fill-s1", label: "effect score" }],
            rows: topC.slice(0, 15).map((c) => ({
              label: text(c.ref), values: [num(c.effect_score)],
              note: [`rec ${fmt(c.logit_diff_recovery)}`, `KL rec ${fmt(c.kl_recovery)}`,
                ciNote(c.ci_95), `p ${fmt(c.p_raw)}`, `Holm ${fmt(c.p_holm)}`].filter(Boolean).join(" · "),
            })),
          }) : null),
        topC.length ? section("Top patched components table", table(
          ["unit", "effect", "LD recovery", "KL recovery", "95% CI", "p_raw", "p_holm"],
          topC.map((c) => [text(c.ref), fmt(c.effect_score), fmt(c.logit_diff_recovery), fmt(c.kl_recovery),
            ciNote(c.ci_95) || "n/a", fmt(c.p_raw), fmt(c.p_holm)]),
          [1, 2, 3, 5, 6])) : null,
        caveat(d.caveat),
      ];
    }

    if (mode === "atp") {
      const mat = arr(d.head_scores);
      const attnLayers = arr(d.attn_layers).length ? arr(d.attn_layers) : mat.map((_, i) => i);
      const nHeads = mat.length ? arr(mat[0]).length : num(d.n_heads) || 0;
      const topH = arr(d.top_heads);
      const ctrlH = arr(d.control_heads);
      const verified = topH.concat(ctrlH);
      return [
        section(null,
          h("h2", { text: "Attribution Patching (AtP) & Empirical Faithfulness" }),
          h("p", { class: "subtitle", text: `${sub} · direction ${text(d.direction)} · positions ${text(d.effective_positions)}` }),
          h("div", { class: "badges" },
            check(d.faithfulness_passed === true,
              `AtP faithfulness passes (Spearman ρ = ${fmt(d.faithfulness_spearman_rho)})`,
              `AtP faithfulness low (Spearman ρ = ${fmt(d.faithfulness_spearman_rho)} < 0.7)`)),
          tiles(
            tile("Faithfulness Spearman ρ", fmt(d.faithfulness_spearman_rho), `Pearson r ${fmt(d.faithfulness_pearson_r)}`),
            tile("Max |AtP − causal|", fmt(d.faithfulness_max_abs_err)),
            tile("Baseline gap", fmt(d.baseline_gap), `KL ${fmt(d.baseline_kl)}`),
            tile("Verified heads", `${fmt(topH.length)} top + ${fmt(ctrlH.length)} ctrl`)),
          warnings(d.warnings),
          h("div", { class: "chart-grid" },
            mat.length ? matrixHeatmap({
              compact: true, title: "Layer × head AtP scores",
              subtitle: "O(2)-forward / O(1)-backward linearized first-order attribution.",
              matrix: mat, signed: true,
              rowLabels: attnLayers.map((L) => `L${L}`),
              colLabels: Array.from({ length: nHeads }, (_, j) => `H${j}`),
              xLabel: "head", yLabel: "layer",
            }) : null,
            scatterPlot({
              compact: true,
              title: `AtP vs exact causal patching (ρ = ${fmt(d.faithfulness_spearman_rho)})`,
              subtitle: `Pearson r = ${fmt(d.faithfulness_pearson_r)} · max |err| = ${fmt(d.faithfulness_max_abs_err)}`,
              xLabel: "AtP delta", yLabel: "exact causal delta", identity: true,
              points: verified.map((e) => ({
                x: num(e.atp_delta), y: num(e.causal_delta), label: text(e.ref),
                top: e.is_top === true, note: `|err| ${fmt(e.abs_error)} · KL ${fmt(e.kl_to_clean)}`,
              })),
            }))),
        verified.length ? section("Verified heads: AtP vs exact causal patching", table(
          ["head", "group", "AtP delta", "causal delta", "|error|", "KL to clean"],
          verified.map((e) => [text(e.ref), e.is_top ? badge("top", "good") : badge("ctrl", "quiet"),
            fmt(e.atp_delta), fmt(e.causal_delta), fmt(e.abs_error), fmt(e.kl_to_clean)]),
          [2, 3, 4, 5])) : null,
        caveat(d.caveat),
      ];
    }

    if (mode === "mediators") {
      const marginals = obj(d.marginal_effects);
      const pairs = arr(d.pair_matrix);
      const rows = [
        { label: "joint effect", values: [num(d.joint_effect)], note: ciNote(d.joint_effect_ci_95) },
        { label: "sum of marginals", values: [num(d.sum_of_marginals)] },
        ...Object.entries(marginals).map(([ref, val]) => ({ label: `marginal ${ref}`, values: [num(val)] })),
      ];
      return [
        section(null,
          h("h2", { text: "Multiple-Mediator Interaction & Backup-Head Audit" }),
          h("p", { class: "subtitle", text: `${sub} · ${text(d.direction)} · ${fmt(d.n_train)} TRAIN / ${fmt(d.n_eval)} EVAL` }),
          h("div", { class: "badges" },
            badge("regime: " + text(d.interaction_regime).replace(/_/g, " "),
              d.interaction_regime === "additive" ? "quiet" : "warn"),
            badge(`backup pairs: ${fmt(d.n_backup_pairs)} / ${fmt(pairs.length)}`,
              num(d.n_backup_pairs) > 0 ? "warn" : "quiet"),
            badge(`|surplus| p = ${fmt(d.p_interaction)}`, num(d.p_interaction) <= 0.05 ? "good" : "quiet")),
          tiles(
            tile("Joint effect", fmt(d.joint_effect), ciNote(d.joint_effect_ci_95) || null),
            tile("Sum of marginals", fmt(d.sum_of_marginals)),
            tile("Interaction surplus", fmt(d.interaction_surplus), ciNote(d.surplus_ci_95) || null),
            tile("Additivity ratio", fmt(d.additivity_ratio),
              `rank ${fmt(d.rank_interaction)} / ${fmt(num(d.n_controls) + 1)}`)),
          warnings(d.warnings),
          hbars({
            title: "Joint effect vs sum of marginals & individual heads",
            subtitle: "Non-additivity (surplus = joint − sum of marginals) flags backup/compensatory or synergistic circuits.",
            series: [{ cls: "fill-s1", label: "causal delta" }], rows,
          }),
          arr(d.control_surpluses).length ? stripPlot({
            title: "|Interaction surplus| vs matched random-circuit null",
            targetLabel: "candidate circuit", controlLabel: "random circuits",
            groups: [{ label: "|surplus|", target: Math.abs(num(d.interaction_surplus)),
              controls: nums(d.control_surpluses).map(Math.abs), note: P_NOTE(d.p_interaction) }],
          }) : null),
        pairs.length ? section("Conditional backup-head amplification matrix", table(
          ["A → B", "Δ(B)", "Δ(B | !A)", "backup amp", "backup?", "pair surplus", "sign cons.", "joint 95% CI"],
          pairs.map((p) => [`${text(p.ref_a)} → ${text(p.ref_b)}`, fmt(p.delta_b_marginal),
            fmt(p.delta_b_given_not_a), fmt(p.backup_amplification),
            p.backup_detected ? badge("BACKUP", "warn") : badge("no", "quiet"),
            fmt(p.pair_surplus), pct(p.sign_consistency, 0), ciNote(p.joint_ci_95) || "n/a"]),
          [1, 2, 3, 5, 6])) : null,
        caveat(d.caveat),
      ];
    }

    // circuit (default)
    const cheads = arr(d.circuit_heads);
    const cc = isObj(d.compile_check) ? d.compile_check : null;
    const out = [
      section(null,
        h("h2", { text: `Disjoint Train/Eval Circuit Discovery (${text(d.discovery)}, k=${fmt(d.k_heads)})` }),
        h("p", { class: "subtitle", text: `${sub} · ${fmt(d.n_train)} TRAIN / ${fmt(d.n_eval)} EVAL` }),
        cc ? h("div", { class: "badges" },
          check(cc.equal === true, "o_proj hook == compiled weights", "o_proj hook DIFFERS from compiled weights"),
          check(cc.restored === true, `weights restored bit for bit · sha256 ${text(cc.fingerprint_after).slice(0, 12)}`,
            "weights NOT restored")) : null,
        tiles(
          tile("EVAL sufficiency recovery", fmt(d.eval_sufficiency_recovery),
            `${ciNote(d.eval_sufficiency_ci_95)} · p ${fmt(d.p_sufficiency)}`),
          tile("EVAL necessity drop", fmt(d.eval_necessity_drop),
            `${ciNote(d.eval_necessity_ci_95)} · p ${fmt(d.p_necessity)}`),
          tile("EVAL baseline gap", fmt(d.eval_baseline_gap), `KL ${fmt(d.eval_baseline_kl)}`),
          tile("Circuit heads", cheads.map((e) => text(e.ref)).join(", ") || "none")),
        h("p", { class: "hint", text: `Split SHA-256: train ${text(d.train_split_sha256).slice(0, 16)} · eval `
          + text(d.eval_split_sha256).slice(0, 16) }),
        warnings(d.warnings),
        stripPlot({
          title: "Circuit sufficiency & necessity vs matched per-layer-cardinality random circuits",
          subtitle: `${fmt(d.n_controls)} matched random circuits (min p ${fmt(1 / (1 + num(d.n_controls)))}).`,
          targetLabel: "discovered circuit", controlLabel: "random circuits",
          groups: [
            { label: "sufficiency recovery", target: num(d.eval_sufficiency_recovery),
              controls: nums(d.control_sufficiency_scores), note: P_NOTE(d.p_sufficiency) },
            { label: "necessity drop", target: num(d.eval_necessity_drop),
              controls: nums(d.control_necessity_scores), note: P_NOTE(d.p_necessity) },
          ],
        }),
        cheads.length ? hbars({
          title: "Discovered circuit heads (frozen on TRAIN)",
          series: [{ cls: "fill-s1", label: "TRAIN score" }],
          rows: cheads.map((e) => ({ label: text(e.ref), values: [num(e.train_score)] })),
        }) : null),
    ];
    if (cc) {
      out.push(section("Compiled o_proj weight parity check",
        tiles(
          tile("Max |logit diff|", fmt(cc.max_abs_diff), `tolerance ${fmt(cc.tolerance)} (${text(cc.dtype)})`),
          tile("Edit effect", fmt(cc.edit_effect)),
          tile("Restored bit-for-bit", yes(cc.restored))),
        table(["SHA-256 fingerprint", "value"], [
          ["before", text(cc.fingerprint_before)], ["after", text(cc.fingerprint_after)],
        ])));
    }
    out.push(caveat(d.caveat));
    return out;
  }

  function featuresView(d) {
    const mode = text(d.features_mode || "lrh");
    const sub = `${text(d.model)} · ${text(d.family)} · L${text(d.layer)} · seed ${text(d.seed)}`;

    if (mode === "lrh") {
      const vm = obj(d.verdict_matrix);
      const axisBadge = (label, ok) => (ok === null || ok === undefined
        ? badge(label + ": n/a", "quiet")
        : check(ok === true, label + " PASS", label + " FAIL"));
      const aurocRows = [{ label: "READ (eval)", values: [num(d.read_auroc)],
        note: `d ${fmt(d.read_cohens_d)} · p ${fmt(d.p_read)} · Holm ${fmt(d.p_read_holm)}` }];
      if (d.has_template_b) {
        aurocRows.push(
          { label: "Transfer A → B", values: [num(d.transfer_auroc_a_to_b)],
            note: `p ${fmt(d.p_transfer_a_to_b)} · Holm ${fmt(d.p_transfer_a_to_b_holm)}` },
          { label: "Transfer B → A", values: [num(d.transfer_auroc_b_to_a)],
            note: `p ${fmt(d.p_transfer_b_to_a)} · Holm ${fmt(d.p_transfer_b_to_a_holm)}` },
        );
      }
      return [
        section(null,
          h("h2", { text: `4-Axis LRH Decomposition Audit (L${text(d.layer)})` }),
          h("p", { class: "subtitle", text: `${sub} · preset ${text(d.preset || "custom")} · ${text(d.position)} · dose ${fmt(d.dose)}` }),
          h("div", { class: "badges" },
            axisBadge("READ", vm.read_passes),
            axisBadge("ERASE", vm.erase_passes),
            axisBadge("STEER", vm.steer_passes),
            axisBadge("CROSS-TEMPLATE", vm.cross_template_passes),
            d.lrh_dissociation === true
              ? badge("LRH DISSOCIATION (READ ≠ ERASE/STEER)", "warn")
              : badge("no LRH dissociation flagged", "quiet")),
          tiles(
            tile("READ eval AUROC", fmt(d.read_auroc), `p ${fmt(d.p_read)} · Holm ${fmt(d.p_read_holm)}`),
            tile("ERASE proj drop / sel", `${pct(d.erase_proj_drop)} / ${fmt(d.erase_selectivity)}`,
              `p_sel ${fmt(d.p_erase_selectivity_holm)} (Holm)`),
            tile("STEER mean KL / JS", `${fmt(d.steer_mean_kl)} / ${fmt(d.steer_bidirectional_js)}`,
              `monotonic: ${yes(d.steer_monotonic)} · p_kl ${fmt(d.p_steer_kl_holm)}`),
            tile("CROSS-TEMPLATE cos", fmt(d.cross_template_cosine),
              d.has_template_b ? `A→B ${fmt(d.transfer_auroc_a_to_b)} · B→A ${fmt(d.transfer_auroc_b_to_a)}` : "single template")),
          warnings(d.warnings),
          h("div", { class: "chart-grid" },
            hbars({ compact: true, title: "Linear separability & cross-template transfer",
              subtitle: "Disjoint TRAIN→EVAL AUROC (0.5 = chance).",
              series: [{ cls: "fill-s1", label: "AUROC" }], refs: [{ v: 0.5, label: "0.5" }], include: [0, 1],
              rows: aurocRows }),
            hbars({ compact: true, title: "Causal erasure & bidirectional steering KL",
              series: [{ cls: "fill-s2", label: "KL / JS" }],
              rows: [
                { label: "erase target KL", values: [num(d.erase_target_kl)], note: `p ${fmt(d.p_erase_target)}` },
                { label: "erase collateral KL", values: [num(d.erase_collateral_kl)] },
                { label: "steer mean KL", values: [num(d.steer_mean_kl)], note: `p ${fmt(d.p_steer_kl)}` },
                { label: "steer bidir JS", values: [num(d.steer_bidirectional_js)] },
              ] })),
          table(["axis", "key metric", "raw p", "Holm p", "verdict"], [
            ["READ", `AUROC ${fmt(d.read_auroc)}, d ${fmt(d.read_cohens_d)}`, fmt(d.p_read), fmt(d.p_read_holm),
              axisBadge("READ", vm.read_passes)],
            ["ERASE (target)", `drop ${pct(d.erase_proj_drop)}, KL ${fmt(d.erase_target_kl)}`,
              fmt(d.p_erase_target), fmt(d.p_erase_target_holm), axisBadge("ERASE", vm.erase_passes)],
            ["ERASE (selectivity)", `sel ${fmt(d.erase_selectivity)}`, fmt(d.p_erase_selectivity),
              fmt(d.p_erase_selectivity_holm), axisBadge("ERASE", vm.erase_passes)],
            ["STEER (KL)", `mean KL ${fmt(d.steer_mean_kl)}, mono ${yes(d.steer_monotonic)}`,
              fmt(d.p_steer_kl), fmt(d.p_steer_kl_holm), axisBadge("STEER", vm.steer_passes)],
            ["STEER (shift)", `JS ${fmt(d.steer_bidirectional_js)}`, fmt(d.p_steer_shift),
              fmt(d.p_steer_shift_holm), axisBadge("STEER", vm.steer_passes)],
            ["CROSS-TEMPLATE A→B", `cos ${fmt(d.cross_template_cosine)}, AUROC ${fmt(d.transfer_auroc_a_to_b)}`,
              fmt(d.p_transfer_a_to_b), fmt(d.p_transfer_a_to_b_holm), axisBadge("X-TPL", vm.cross_template_passes)],
            ["CROSS-TEMPLATE B→A", `AUROC ${fmt(d.transfer_auroc_b_to_a)}`,
              fmt(d.p_transfer_b_to_a), fmt(d.p_transfer_b_to_a_holm), axisBadge("X-TPL", vm.cross_template_passes)],
          ], [2, 3])),
        caveat(d.caveat),
      ];
    }

    if (mode === "compare") {
      const BASIS_NAMES = {
        linear_probe: "Linear Probe",
        native_mlp_neuron: "Native MLP Neuron",
        fastica: "FastICA",
        sae_feature: "SAE Feature",
      };
      const labelOf = (b) => BASIS_NAMES[b] || text(b).replace(/_/g, " ");
      const bases = arr(d.bases);
      const pcos = obj(d.pairwise_cosines);
      const bnames = Object.keys(pcos);
      const cosMat = bnames.map((r) => bnames.map((c) => num(obj(pcos[r])[c])));
      return [
        section(null,
          h("h2", { text: `Concept-Basis Showdown at L${text(d.layer)} (${fmt(bases.length)}-Way)` }),
          h("p", { class: "subtitle", text: `${sub} · preset ${text(d.preset || "custom")} · `
            + `${fmt(d.n_pos_train)}+${fmt(d.n_neg_train)} TRAIN / ${fmt(d.n_pos_eval)}+${fmt(d.n_neg_eval)} EVAL` }),
          tiles(
            tile("Best held-out AUROC", labelOf(d.best_by_heldout_auroc)),
            tile("Best erasure selectivity", labelOf(d.best_by_erasure_selectivity)),
            tile("Best steering KL", labelOf(d.best_by_steering_kl)),
            tile("FastICA components", fmt(d.n_ica_components), `converged: ${yes(d.ica_converged)}`)),
          warnings(d.warnings),
          hbars({
            title: "Basis showdown: held-out AUROC, erasure selectivity, and steering KL",
            subtitle: "All bases fit strictly on TRAIN and evaluated on the identical disjoint EVAL split.",
            series: [
              { cls: "fill-s1", label: "held-out AUROC" },
              { cls: "fill-s2", label: "erasure selectivity" },
              { cls: "fill-s3", label: "steering KL" },
            ],
            rows: bases.map((b) => ({
              label: labelOf(b.basis),
              values: [num(b.heldout_auroc), num(b.erasure_selectivity), num(b.steering_kl)],
              note: `${text(b.selection_info)} · p_sel ${fmt(b.p_erasure_selectivity_holm)} · p_steer ${fmt(b.p_steering_kl_holm)}`,
            })),
          }),
          h("div", { class: "chart-grid" },
            hbars({ compact: true, title: "Held-out eval AUROC by basis",
              series: [{ cls: "fill-s1", label: "eval AUROC" }], refs: [{ v: 0.5, label: "0.5" }], include: [0, 1],
              rows: bases.map((b) => ({ label: labelOf(b.basis), values: [num(b.heldout_auroc)],
                note: `eval d ${fmt(b.heldout_cohens_d)}` })) }),
            bnames.length ? matrixHeatmap({
              compact: true, title: "Pairwise basis direction cosines",
              matrix: cosMat, signed: true,
              rowLabels: bnames.map(labelOf), colLabels: bnames.map(labelOf),
            }) : null)),
        section("Basis showdown metrics table", table(
          ["basis", "selection", "eval AUROC", "eval d", "erase drop", "erase sel", "p_sel (Holm)", "steer KL", "p_steer (Holm)"],
          bases.map((b) => [labelOf(b.basis), text(b.selection_info), fmt(b.heldout_auroc), fmt(b.heldout_cohens_d),
            pct(b.erasure_proj_drop), fmt(b.erasure_selectivity), fmt(b.p_erasure_selectivity_holm),
            fmt(b.steering_kl), fmt(b.p_steering_kl_holm)]),
          [2, 3, 4, 5, 6, 7, 8])),
        caveat(d.caveat),
      ];
    }

    // sae
    const sibs = arr(d.top_siblings);
    const aligned = arr(d.top_aligned_neurons);
    return [
      section(null,
        h("h2", { text: `5-Axis SAE Feature Audit: L${text(d.layer)} F${text(d.feature_idx)}` }),
        h("p", { class: "subtitle", text: `${sub} · ${text(d.sae_activation)} · d_sae ${fmt(d.sae_d_sae)} · source ${text(d.sae_source)}` }),
        h("div", { class: "badges" },
          d.absorption_warning === true
            ? badge(`sibling absorption warning (max |cos| ${fmt(d.max_sibling_cosine)})`, "warn")
            : badge(`no sibling absorption (max |cos| ${fmt(d.max_sibling_cosine)})`, "good"),
          badge(`error-term max diff ${fmt(d.error_term_identity_max_diff)}`, "quiet"),
          badge(`firing rate ${pct(d.feature_firing_rate)}`, "quiet")),
        tiles(
          tile("Mean L0 / Recon R²", `${fmt(d.mean_l0)} / ${fmt(d.explained_variance_r2)}`, `recon KL ${fmt(d.recon_kl)}`),
          tile("Ablation target KL (Holm)", `${fmt(d.ablation_target_kl)} (${fmt(d.p_ablation_kl_holm)})`,
            `selectivity ${fmt(d.ablation_selectivity)} · p ${fmt(d.p_ablation_selectivity_holm)}`),
          tile("Steering target KL", fmt(d.steering_target_kl),
            `p_sae ${fmt(d.p_steer_random_features)} · p_haar ${fmt(d.p_steer_haar_directions)}`),
          tile("Native MLP align / η_U", `${fmt(d.max_mlp_cosine)} / ${fmt(d.eta_u)}`,
            `max sibling |cos| ${fmt(d.max_sibling_cosine)}`)),
        warnings(d.warnings),
        stripPlot({
          title: "SAE feature ablation & steering against matched nulls",
          subtitle: `Error-term-preserving ablation vs ${fmt(d.n_controls)} active SAE features; steering vs SAE features & ${fmt(d.n_mixtures)} Haar directions.`,
          targetLabel: `F${text(d.feature_idx)}`, controlLabel: "null controls",
          groups: [
            { label: "ablation target KL", target: num(d.ablation_target_kl),
              controls: nums(d.control_ablation_target_kls), note: P_NOTE(d.p_ablation_kl_holm) },
            { label: "ablation selectivity", target: num(d.ablation_selectivity),
              controls: nums(d.control_ablation_selectivities), note: P_NOTE(d.p_ablation_selectivity_holm) },
            { label: "steer vs SAE features", target: num(d.steering_target_kl),
              controls: nums(d.control_steer_feature_kls), note: P_NOTE(d.p_steer_random_features_holm) },
            { label: "steer vs Haar dirs", target: num(d.steering_target_kl),
              controls: nums(d.control_steer_haar_kls), note: P_NOTE(d.p_steer_haar_directions_holm) },
          ],
        }),
        h("div", { class: "chart-grid" },
          sibs.length ? hbars({ compact: true, title: "Top decoder siblings (absorption check)",
            series: [{ cls: "fill-s2", label: "decoder cosine" }],
            rows: sibs.slice(0, 8).map((sRow) => ({ label: `F${text(sRow.feature_idx)}`, values: [num(sRow.cosine)] })) }) : null,
          aligned.length ? hbars({ compact: true, title: "Top aligned native MLP neurons",
            series: [{ cls: "fill-s3", label: "cosine" }],
            rows: aligned.slice(0, 8).map((aRow) => ({
              label: aRow.ref ? text(aRow.ref) : `L${text(d.layer)} N${text(aRow.neuron)}`,
              values: [num(aRow.cosine)],
            })) }) : null)),
      caveat(d.caveat),
    ];
  }

  function geometryView(d) {
    const mode = text(d.geometry_mode || "spectrum");

    if (mode === "align") {
      const deb = arr(d.debiased_cka_matrix);
      const bia = arr(d.biased_cka_matrix);
      const diagD = nums(d.diag_debiased_cka);
      const diagB = nums(d.diag_biased_cka);
      const peaks = arr(d.peak_target_layer);
      const shifts = arr(d.depth_shifts);
      const pRaw = arr(d.p_diag_cka);
      const pHolm = arr(d.p_diag_cka_holm);
      const proc = Array.isArray(d.diag_procrustes_r_rot) ? nums(d.diag_procrustes_r_rot) : null;
      const nB = deb.length;
      const nT = nB ? arr(deb[0]).length : 0;
      const rowLabels = Array.from({ length: nB }, (_, i) => `B·L${i}`);
      const colLabels = Array.from({ length: nT }, (_, j) => `T·L${j}`);
      const finDiag = diagD.filter(Number.isFinite);
      const meanDiag = finDiag.length ? finDiag.reduce((a, b) => a + b, 0) / finDiag.length : NaN;
      const nShifted = shifts.filter((v) => Number.isFinite(num(v)) && num(v) !== 0).length;
      const xs = diagD.map((_, i) => i);
      const diagSeries = [
        { label: "debiased CKA (diag)", cls: "stroke-s1", dot: "fill-s1", values: diagD },
        { label: "biased CKA (diag)", cls: "stroke-neutral", dot: "fill-neutral", values: diagB },
      ];
      if (proc && proc.length === diagD.length) {
        diagSeries.push({ label: "Procrustes R_rot", cls: "stroke-s3", dot: "fill-s3", values: proc });
      }
      return [
        section(null,
          h("h2", { text: `Representation Alignment: ${text(d.model_base)} × ${text(d.model_target)}` }),
          h("p", { class: "subtitle", text: `${fmt(d.n_layers_base)}L × ${fmt(d.n_layers_target)}L · `
            + `${fmt(d.n_tokens)} tokens · ${fmt(d.n_perm)} row permutations` }),
          tiles(
            tile("Mean diagonal debiased CKA", fmt(meanDiag)),
            tile("Depth-shifted layers", `${fmt(nShifted)} / ${fmt(shifts.length)}`, "peak target layer ≠ base layer"),
            tile("Tokens / passages", fmt(d.n_tokens), `${fmt(d.n_passages)} passage(s)`),
            tile("Row permutations", fmt(d.n_perm), `min p ${fmt(1 / (1 + num(d.n_perm)))}`)),
          warnings(d.warnings),
          switcher([
            { label: "Debiased CKA matrix", render: () => matrixHeatmap({
              title: "L × L Debiased Linear CKA (Song et al. unbiased HSIC)",
              subtitle: "Framed cells mark the same-layer diagonal; dots mark each base layer's peak target layer (depth shifts).",
              matrix: deb, signed: false, diagHighlight: true, peakCols: peaks,
              rowLabels, colLabels, xLabel: "target layer", yLabel: "base layer",
              cellNote: (r, c) => (num(peaks[r]) === c ? `row peak (shift ${fmt(shifts[r])})` : ""),
            }) },
            { label: "Biased CKA matrix", render: () => matrixHeatmap({
              title: "L × L Biased Linear CKA (for finite-sample comparison)",
              subtitle: "Compare against debiased CKA to spot finite-sample upward bias when N < d.",
              matrix: bia, signed: false, diagHighlight: true,
              rowLabels, colLabels, xLabel: "target layer", yLabel: "base layer",
            }) },
          ]),
          lineChart({
            title: "Diagonal alignment by layer (debiased vs biased CKA)",
            xs, xLabel: "layer", include: [0, 1], series: diagSeries,
            readout: (i) => `L${i}: debiased CKA ${fmt(diagD[i])} (p ${fmt(pRaw[i])}, Holm ${fmt(pHolm[i])}) · `
              + `peak T·L${text(peaks[i])} (shift ${fmt(shifts[i])})`
              + (proc ? ` · Procrustes R_rot ${fmt(proc[i])}` : ""),
          })),
        section("Diagonal alignment & depth-shift table", table(
          ["layer", "debiased CKA", "biased CKA", "peak target", "shift", "p_perm", "p_holm", "Procrustes R_rot"],
          diagD.map((v, i) => [`L${i}`, fmt(v), fmt(diagB[i]), `L${text(peaks[i])}`, fmt(shifts[i]),
            fmt(pRaw[i]), fmt(pHolm[i]), proc ? fmt(proc[i]) : "n/a"]),
          [1, 2, 4, 5, 6, 7])),
        caveat(d.caveat),
      ];
    }

    if (mode === "tuned_lens") {
      const ls = arr(d.layers);
      const xs = ls.map((r) => num(r.layer));
      const nSig = ls.filter((r) => Number.isFinite(num(r.p_kl_reduction_holm)) && num(r.p_kl_reduction_holm) <= 0.05).length;
      const ciLo = ls.map((r) => (Array.isArray(r.kl_reduction_ci_95) ? num(r.kl_reduction_ci_95[0]) : NaN));
      const ciHi = ls.map((r) => (Array.isArray(r.kl_reduction_ci_95) ? num(r.kl_reduction_ci_95[1]) : NaN));
      return [
        section(null,
          h("h2", { text: "Closed-Form Tuned Lens vs Raw Logit Lens" }),
          h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ridge α = ${fmt(d.ridge_alpha)} · `
            + `${fmt(d.n_train_tokens)} train / ${fmt(d.n_eval_tokens)} eval tokens · ${fmt(d.n_perm)} perms` }),
          tiles(
            tile("Mean KL reduction", fmt(d.mean_kl_reduction), "raw KL − tuned KL (nats)"),
            tile("Layers Holm p ≤ 0.05", `${fmt(nSig)} / ${fmt(ls.length)}`),
            tile("Ridge α", fmt(d.ridge_alpha)),
            tile("Train / Eval tokens", `${fmt(d.n_train_tokens)} / ${fmt(d.n_eval_tokens)}`)),
          h("p", { class: "hint", text: `Split SHA-256: train ${text(d.train_split_sha256).slice(0, 16)} · eval `
            + text(d.eval_split_sha256).slice(0, 16) }),
          warnings(d.warnings),
          h("div", { class: "chart-grid" },
            lineChart({
              compact: true, title: "KL to final layer: Raw Logit Lens vs Tuned Lens",
              subtitle: "Lower KL indicates closer alignment to the model's final next-token distribution.",
              xs, xLabel: "layer",
              series: [
                { label: "raw logit lens KL", cls: "stroke-neutral", dot: "fill-neutral",
                  values: ls.map((r) => num(r.raw_kl_to_final)) },
                { label: "tuned lens KL", cls: "stroke-s1", dot: "fill-s1",
                  values: ls.map((r) => num(r.tuned_kl_to_final)) },
              ],
            }),
            lineChart({
              compact: true, title: "Held-out KL reduction (Raw − Tuned)",
              subtitle: "Positive values = Tuned Lens improves over Raw Logit Lens (shaded: 95% bootstrap CI).",
              xs, xLabel: "layer", hlines: [{ v: 0, label: "0", cls: "ref-line" }],
              series: [{ label: "KL reduction", cls: "stroke-s2", dot: "fill-s2",
                values: ls.map((r) => num(r.kl_reduction)) }],
              bands: [{ label: "95% CI", cls: "band-s2", lo: ciLo, hi: ciHi }],
              readout: (i) => { const r = ls[i]; return `L${text(r.layer)}: reduction ${fmt(r.kl_reduction)} `
                + `(${ciNote(r.kl_reduction_ci_95)}) · p ${fmt(r.p_kl_reduction)} · Holm ${fmt(r.p_kl_reduction_holm)}`; },
            })),
          lineChart({
            title: "Top-1 agreement with final layer (Raw vs Tuned)",
            xs, xLabel: "layer", include: [0, 1],
            series: [
              { label: "raw top-1 agree", cls: "stroke-neutral", dot: "fill-neutral",
                values: ls.map((r) => num(r.raw_top1_agree)) },
              { label: "tuned top-1 agree", cls: "stroke-s3", dot: "fill-s3",
                values: ls.map((r) => num(r.tuned_top1_agree)) },
            ],
          })),
        section("Per-layer Tuned Lens metrics", table(
          ["layer", "raw KL", "tuned KL", "KL reduction", "95% CI", "raw top-1", "tuned top-1", "p_perm", "p_holm"],
          ls.map((r) => [`L${text(r.layer)}`, fmt(r.raw_kl_to_final), fmt(r.tuned_kl_to_final), fmt(r.kl_reduction),
            ciNote(r.kl_reduction_ci_95) || "n/a", pct(r.raw_top1_agree), pct(r.tuned_top1_agree),
            fmt(r.p_kl_reduction), fmt(r.p_kl_reduction_holm)]),
          [1, 2, 3, 5, 6, 7, 8])),
        caveat(d.caveat),
      ];
    }

    // spectrum
    const ls = arr(d.layers);
    const xs = ls.map((r) => num(r.layer));
    const avg = (fn) => {
      const vals = ls.map(fn).filter(Number.isFinite);
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN;
    };
    return [
      section(null,
        h("h2", { text: "Layerwise Spectral Rank & Residual Anisotropy" }),
        h("p", { class: "subtitle", text: `${text(d.model)} · ${text(d.family)} · ${fmt(d.n_layers)} layers · `
          + `d_model ${fmt(d.d_model)} · ${fmt(d.n_tokens)} tokens (skip_bos=${yes(d.skip_bos)})` }),
        tiles(
          tile("Mean effective rank", fmt(avg((r) => num(r.effective_rank)))),
          tile("Mean participation ratio", fmt(avg((r) => num(r.participation_ratio)))),
          tile("Mean anisotropy (pair cos)", fmt(avg((r) => num(r.mean_pairwise_cosine)))),
          tile("Peak top-1 var share", pct(Math.max(...ls.map((r) => num(r.top1_variance_share)).filter(Number.isFinite), 0)))),
        warnings(d.warnings),
        h("div", { class: "chart-grid" },
          lineChart({
            compact: true, title: "Spectral effective rank, participation ratio & stable rank",
            xs, xLabel: "layer",
            series: [
              { label: "effective rank", cls: "stroke-s1", dot: "fill-s1", values: ls.map((r) => num(r.effective_rank)) },
              { label: "participation ratio", cls: "stroke-s2", dot: "fill-s2", values: ls.map((r) => num(r.participation_ratio)) },
              { label: "stable rank", cls: "stroke-s3", dot: "fill-s3", values: ls.map((r) => num(r.stable_rank)) },
            ],
          }),
          lineChart({
            compact: true, title: "Anisotropy & top-1 variance concentration",
            subtitle: "Exact O(Nd) mean off-diagonal pairwise cosine and leading singular value share.",
            xs, xLabel: "layer", include: [0, 1],
            series: [
              { label: "mean pairwise cos", cls: "stroke-s1", dot: "fill-s1", values: ls.map((r) => num(r.mean_pairwise_cosine)) },
              { label: "top-1 variance share", cls: "stroke-s2", dot: "fill-s2", values: ls.map((r) => num(r.top1_variance_share)) },
            ],
          })),
        lineChart({
          title: "Median residual norm ‖r^(L)‖₂ by layer",
          xs, xLabel: "layer",
          series: [{ label: "median ‖r‖₂", cls: "stroke-s3", dot: "fill-s3", values: ls.map((r) => num(r.median_resid_norm)) }],
        })),
      section("Per-layer spectral statistics", table(
        ["layer", "eff rank", "stable rank", "part. ratio", "top-1 var share", "mean pair cos", "median ‖r‖₂"],
        ls.map((r) => [`L${text(r.layer)}`, fmt(r.effective_rank), fmt(r.stable_rank), fmt(r.participation_ratio),
          pct(r.top1_variance_share), fmt(r.mean_pairwise_cosine), fmt(r.median_resid_norm)]),
        [1, 2, 3, 4, 5, 6])),
      caveat(d.caveat),
    ];
  }

  // ------------------------------------------------------------------ v0.7 hybrid, looped, moe
  function hybridView(d) {
    const mode = text(d.hybrid_mode);
    if (mode === "state_transfer") {
      const placebos = arr(d.placebo_results);
      return [
        section(null,
          h("h2", { text: "Hybrid Recurrent-State Transfer Audit" }),
          h("p", { class: "subtitle", text: `${text(d.model)} · layers ${arr(d.layers).join(",")} · `
            + `${fmt(d.n_prompts)} prompts · ${fmt(d.n_controls)} Haar controls` }),
          h("div", { class: "badges" },
            check(d.restored === true, "caches & weights restored", "restoration FAILED"),
            d.exploratory === true ? badge("EXPLORATORY / UNDERPOWERED", "warn") : badge("powered", "good")),
          tiles(
            tile("Donor gap recovery", fmt(d.donor_logit_gap_recovery),
              `p_Holm ${fmt(d.p_gap_recovery_holm)} · ${ciNote(d.donor_logit_gap_recovery_ci_95)}`),
            tile("Donor KL from clean", fmt(d.donor_kl_from_clean), `p_Holm ${fmt(d.p_kl_holm)}`),
            tile("Donor greedy flip", pct(d.donor_greedy_flip_rate), `p_Holm ${fmt(d.p_flip_rate_holm)}`),
            tile("Placebo scales", fmt(placebos.length))),
          warnings(d.warnings),
          hbars({
            title: "Donor splice vs norm-matched scaled neutral placebos (gap recovery)",
            series: [{ cls: "fill-s1", label: "logit gap recovery" }],
            rows: [{ label: "donor splice", values: [num(d.donor_logit_gap_recovery)], note: `KL ${fmt(d.donor_kl_from_clean)}` }]
              .concat(placebos.map((p) => ({ label: `placebo ×${fmt(p.scale)}`, values: [num(p.logit_gap_recovery)],
                note: `KL ${fmt(p.kl_from_clean)} · norm ×${fmt(p.norm_ratio_mean)}` }))),
          }),
          stripPlot({
            title: "Donor splice against Haar-random state directions",
            targetLabel: "donor splice", controlLabel: "Haar controls",
            groups: [
              { label: "gap recovery", target: num(d.donor_logit_gap_recovery), controls: nums(d.haar_gap_recoveries),
                note: `p_H ${fmt(d.p_gap_recovery_holm)}` },
              { label: "KL from clean", target: num(d.donor_kl_from_clean), controls: nums(d.haar_kls),
                note: `p_H ${fmt(d.p_kl_holm)}` },
            ],
          })),
        caveat(d.caveat),
      ];
    }
    const lanes = arr(d.lane_entries);
    return [
      section(null,
        h("h2", { text: "Hybrid Multi-Lane Residual Stream Audit" }),
        h("p", { class: "subtitle", text: `${text(d.model)} · hc_count=${fmt(d.hc_count)} · `
          + `target lanes ${arr(d.target_lanes).join(",")} · ${fmt(d.n_controls)} orthogonal nulls` }),
        h("div", { class: "badges" }, check(d.restored === true, "weights & hooks restored", "restoration FAILED")),
        tiles(
          tile("Necessity KL", fmt(d.target_necessity_kl), `p_Holm ${fmt(d.p_necessity_holm)}`),
          tile("Sufficiency retention", fmt(d.target_sufficiency_retention), `p_Holm ${fmt(d.p_sufficiency_holm)}`),
          tile("Discrete p (nec / suf)", `${fmt(d.p_discrete_necessity)} / ${fmt(d.p_discrete_sufficiency)}`)),
        warnings(d.warnings),
        hbars({
          title: "Per-lane knockout necessity KL & sufficiency retention",
          series: [{ cls: "fill-s1", label: "necessity KL" }, { cls: "fill-s2", label: "sufficiency retention" }],
          rows: lanes.map((le) => ({ label: `lane ${text(le.lane)}`, values: [num(le.necessity_kl), num(le.sufficiency_retention)],
            note: `flip ${pct(le.necessity_flip_rate)} · top-1 ${pct(le.sufficiency_top1_agree)}` })),
        })),
      caveat(d.caveat),
    ];
  }

  function loopView(d) {
    const mode = text(d.loop_mode);
    if (mode === "persistence") {
      const pms = arr(d.pass_metrics);
      const xs = pms.map((p) => num(p.pass_idx));
      return [
        section(null,
          h("h2", { text: "Looped / Recurrent-Depth Persistence Audit" }),
          h("p", { class: "subtitle", text: `${text(d.model)} · inject (pass=${fmt(d.inject_pass)}, L${fmt(d.inject_layer)}, `
            + `rem_vis=${fmt(d.inject_rem_vis)}) · ${fmt(d.loop_steps)} passes · ${fmt(d.n_controls)} Haar controls` }),
          h("div", { class: "badges" },
            check(d.causality_barrier_ok === true, "pre-visit hook-isolation check exact (0.0)", "hook-isolation check FAILED"),
            check(d.restored === true, "weights & hooks restored", "restoration FAILED")),
          tiles(
            tile("Final KL", fmt(d.final_kl), `p_Holm ${fmt(d.p_final_kl_holm)}`),
            tile("Final logit shift", fmt(d.final_logit_shift), `p_Holm ${fmt(d.p_final_logit_shift_holm)}`),
            tile("Final residual L2", fmt(d.final_resid_l2), `p_Holm ${fmt(d.p_final_resid_l2_holm)}`),
            tile("Cosine retention", fmt(d.final_cosine_retention), `p_Holm ${fmt(d.p_final_cosine_holm)}`)),
          warnings(d.warnings),
          lineChart({
            title: "Intervention persistence across recurrent passes",
            xs, xLabel: "pass index",
            series: [
              { label: "KL", cls: "stroke-s1", dot: "fill-s1", values: pms.map((p) => num(p.kl)) },
              { label: "norm retention", cls: "stroke-s2", dot: "fill-s2", values: pms.map((p) => num(p.norm_retention)) },
              { label: "cosine retention", cls: "stroke-s3", dot: "fill-s3", values: pms.map((p) => num(p.cosine_retention)) },
            ],
          }),
          stripPlot({
            title: "Final-pass effect against Haar-orthogonal directions",
            targetLabel: "direction", controlLabel: "Haar controls",
            groups: [
              { label: "final KL", target: num(d.final_kl), controls: nums(d.control_final_kls), note: `p_H ${fmt(d.p_final_kl_holm)}` },
              { label: "cosine ret.", target: num(d.final_cosine_retention), controls: nums(d.control_final_cosines),
                note: `p_H ${fmt(d.p_final_cosine_holm)}` },
            ],
          })),
        caveat(d.caveat),
      ];
    }
    const entries = arr(d.dose_entries);
    const xs = entries.map((e) => num(e.dose));
    return [
      section(null,
        h("h2", { text: "Looped Steering Geometry: Euclidean vs Lorentz Boost" }),
        h("p", { class: "subtitle", text: `${text(d.model)} · visit (pass=${fmt(d.visit_pass)}, L${fmt(d.visit_layer)}) · `
          + `${fmt(d.n_controls)} Haar controls` }),
        h("div", { class: "badges" }, check(d.restored === true, "weights & hooks restored", "restoration FAILED")),
        tiles(
          tile("Lorentz Pareto wins", `${fmt(d.lorentz_dominates_count)} / ${fmt(entries.length)}`),
          tile("Mean Lorentz eff.", fmt(d.mean_lorentz_efficiency), "gain / KL"),
          tile("Mean Euclidean eff.", fmt(d.mean_euclidean_efficiency), "gain / KL")),
        warnings(d.warnings),
        lineChart({
          title: "Target logit gain across doses (matched L2 perturbation norm)",
          xs, xLabel: "rapidity dose",
          series: [
            { label: "Lorentz boost gain", cls: "stroke-s1", dot: "fill-s1", values: entries.map((e) => num(e.lorentz_target_gain)) },
            { label: "Euclidean additive gain", cls: "stroke-s2", dot: "fill-s2", values: entries.map((e) => num(e.euclidean_target_gain)) },
          ],
        }),
        table(["dose", "matched ‖δ‖", "Lorentz gain", "Lorentz KL", "p_Lor (Holm)", "Euclidean gain", "Euclidean KL", "p_Euc (Holm)"],
          entries.map((e) => [fmt(e.dose), fmt(e.matched_delta_norm), fmt(e.lorentz_target_gain), fmt(e.lorentz_collateral_kl),
            fmt(e.p_lorentz_gain_holm), fmt(e.euclidean_target_gain), fmt(e.euclidean_collateral_kl), fmt(e.p_euclidean_gain_holm)]),
          [0, 1, 2, 3, 4, 5, 6, 7])),
      caveat(d.caveat),
    ];
  }

  function moeView(d) {
    const mode = text(d.moe_mode);
    if (mode === "routing") {
      const les = arr(d.layer_entries);
      return [
        section(null,
          h("h2", { text: "Routed MoE Diagnostics & Router Logit Lens" }),
          h("p", { class: "subtitle", text: `${text(d.model)} · MoE layers ${arr(d.moe_layers).join(",")} · ${fmt(d.n_prompts)} prompts` }),
          tiles(
            tile("Mean norm. entropy", fmt(d.mean_normalized_entropy)),
            tile("Mean load Gini", fmt(d.mean_load_balance_gini)),
            tile("Router lens top-1", pct(d.mean_token_lens_top1_agreement)),
            tile("Router lens cosine", fmt(d.mean_token_lens_logit_cosine))),
          warnings(d.warnings),
          hbars({
            title: "Per-layer normalized entropy, Gini, and router logit-lens agreement",
            series: [{ cls: "fill-s1", label: "norm entropy" }, { cls: "fill-s2", label: "Gini" },
              { cls: "fill-s3", label: "lens top-1" }],
            rows: les.map((e) => ({ label: `L${text(e.layer)} (${text(e.num_experts)}E)`,
              values: [num(e.normalized_routing_entropy), num(e.load_balance_gini), num(e.token_lens_top1_agreement)],
              note: `eff E ${fmt(e.mean_effective_experts)} · norm ρ ${fmt(e.resid_norm_router_norm_spearman)}` })),
          }),
          table(["layer", "experts", "entropy", "eff E", "active", "Gini", "CV", "lens top-1", "lens cos", "norm ρ"],
            les.map((e) => [`L${text(e.layer)}`, `${text(e.num_experts)} (top-${text(e.top_k)})`, fmt(e.mean_routing_entropy),
              fmt(e.mean_effective_experts), fmt(e.active_experts), fmt(e.load_balance_gini), fmt(e.load_balance_cv),
              pct(e.token_lens_top1_agreement), fmt(e.token_lens_logit_cosine), fmt(e.resid_norm_router_norm_spearman)]),
            [2, 3, 4, 5, 6, 7, 8, 9])),
        caveat(d.caveat),
      ];
    }
    const cc = isObj(d.compile_check) ? d.compile_check : null;
    return [
      section(null,
        h("h2", { text: `Routed MoE Expert Knockout: L${text(d.layer)} experts [${arr(d.target_experts).join(", ")}]` }),
        h("p", { class: "subtitle", text: `${text(d.model)} · ${fmt(d.num_experts)} experts (top-${fmt(d.top_k)}) · `
          + `${fmt(d.n_controls)} controls` }),
        h("div", { class: "badges" },
          check(d.restored === true, "weights & hooks restored", "restoration FAILED"),
          cc ? check(cc.equal === true && cc.weights_restored === true,
            `compiled W_down == hook (max diff ${fmt(cc.max_abs_diff)})`, "compiled parity FAILED") : null),
        tiles(
          tile("Knockout KL", fmt(d.target_kl), `p_rand_H ${fmt(d.p_kl_random_holm)} · p_freq_H ${fmt(d.p_kl_freq_matched_holm)}`),
          tile("Logit L2 shift", fmt(d.target_logit_shift), `p_rand_H ${fmt(d.p_shift_random_holm)}`),
          tile("Greedy flip rate", pct(d.target_greedy_flip_rate)),
          tile("Token coverage", pct(d.target_token_coverage))),
        warnings(d.warnings),
        stripPlot({
          title: "Target expert knockout against random & frequency-matched same-layer experts",
          targetLabel: "target experts", controlLabel: "matched controls",
          groups: [
            { label: "KL vs random", target: num(d.target_kl), controls: nums(d.control_random_kls),
              note: `p_H ${fmt(d.p_kl_random_holm)}` },
            { label: "KL vs freq-matched", target: num(d.target_kl), controls: nums(d.control_freq_kls),
              note: `p_H ${fmt(d.p_kl_freq_matched_holm)}` },
          ],
        })),
      caveat(d.caveat),
    ];
  }

  // ------------------------------------------------------------------ dispatch
  function tree(value, depth = 0, budget = { n: 4000 }) {
    if (budget.n-- <= 0) return h("span", { text: "…" });
    if (value === null || typeof value !== "object") return h("code", { text: JSON.stringify(value) });
    const entries = Array.isArray(value) ? value.map((v, i) => [String(i), v]) : Object.entries(value);
    if (depth > 6) return h("code", { text: clip(JSON.stringify(value), 120) });
    const list = h("ul", null, entries.slice(0, 200).map(([k, v]) => h("li", null,
      v !== null && typeof v === "object"
        ? h("details", null, h("summary", { text: `${k} (${Object.keys(v).length})` }), tree(v, depth + 1, budget))
        : [h("span", { text: k + ": " }), tree(v, depth + 1, budget)])),
      entries.length > 200 ? h("li", { text: `… ${entries.length - 200} more` }) : null);
    return depth === 0 ? h("div", { class: "tree scroll-x" }, list) : list;
  }

  const VIEWS = {
    transplant_study: studyView, transplant: transplantView, audit: auditView, phase_curve: phaseCurveView,
    phase_landscape: landscapeView, ablate: ablateView, steer: steerView, verify: verifyView,
    oscilloscope: oscilloscopeView, interactions_coupled: coupledView, interactions_synergy: synergyView,
    decompose: decomposeView, decompose_roles: rolesView, benchmark: benchmarkView, scan: scanView,
    erasure: erasureView, trajectory: trajectoryView, patch: patchView, features: featuresView,
    geometry: geometryView, hybrid: hybridView, loop: loopView, moe: moeView,
    compare: compareView, info: infoView, prereg: preregView,
  };

  function detectKind(d) {
    if (!isObj(d)) return "unknown";
    const has = (...keys) => keys.every((k) => d[k] !== undefined && d[k] !== null);
    if (d.kind === "compare" || has("metric_diffs", "verdict_changes", "exact_match")) return "compare";
    if (d.kind === "info" || (has("layers_path", "down_attr") && has("n_layers", "d_mlp"))) return "info";
    if (has("spec_sha256", "checks") || has("spec_sha256", "verb", "created_utc")) return "prereg";
    if (d.kind === "patch" || has("patch_mode")) return "patch";
    if (d.kind === "features" || has("features_mode")) return "features";
    if (d.kind === "geometry" || has("geometry_mode")) return "geometry";
    if (d.kind === "hybrid" || has("hybrid_mode")) return "hybrid";
    if (d.kind === "loop" || has("loop_mode")) return "loop";
    if (d.kind === "moe" || has("moe_mode")) return "moe";
    if (d.kind === "scan" || has("scan_mode", "layers")) return "scan";
    if (d.kind === "erasure" || has("projection_drop_fraction", "control_target_kls")) return "erasure";
    if (d.kind === "trajectory" || has("trajectory_mode")) return "trajectory";
    if (isObj(d.models) && Object.values(d.models).some((m) => isObj(m) && isObj(m.audit))) return "transplant_study";
    if (has("components", "weight_diff", "integrity")) return "transplant";
    if (has("dose_audit", "random_neuron_controls")) return "audit";
    if (has("points", "p_sweep")) return "phase_curve";
    if (has("cells", "p_grid")) return "phase_landscape";
    if (has("control_deltas", "ref")) return "ablate";
    if (has("rows", "dose", "ref")) return "steer";
    if (has("equality", "procedure")) return "verify";
    if (has("tokens", "activation")) return "oscilloscope";
    if (has("pairs", "src_layer")) return "interactions_coupled";
    if (has("kl_interaction", "control_kl_interactions")) return "interactions_synergy";
    if (has("conditions", "top_neurons")) return "decompose";
    if (has("roles", "split")) return "decompose_roles";
    if (has("instruments", "hook_vs_weight_parity")) return "benchmark";
    return "unknown";
  }

  /** A DOM node showing ``data``; never throws (a file of an unexpected shape falls back to the JSON tree). */
  function renderResult(data) {
    const kind = detectKind(data);
    const holder = h("div", { "data-kind": kind });
    try {
      if (VIEWS[kind]) build(holder, null, [VIEWS[kind](data)]);
      else holder.appendChild(section("JSON", h("p", { class: "hint", text: "No chart view for this file." }),
        tree(data)));
    } catch (error) {
      holder.replaceChildren(h("p", { class: "notice", text: "Could not draw this file: " + error.message }),
        section("JSON", tree(data)));
    }
    return holder;
  }

  window.AssayViews = Object.freeze({ h, badge, detectKind, renderResult, fmt });
})();
