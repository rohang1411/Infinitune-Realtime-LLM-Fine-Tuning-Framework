"use strict";
// Small SVG chart library for the Results page. Plain JS, no dependencies, no build step, CSP-safe (no inline styles in markup,
// no eval). Every text from data is written with textContent. Charts are drawn from a declarative spec (registry.yaml) and rows.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ DOM helpers
  function s(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function h(tag, cls, text, parent) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function stext(parent, x, y, text, cls, anchor) {
    const t = s("text", { x, y, class: cls || "", "text-anchor": anchor || "start" }, parent);
    t.textContent = text;
    return t;
  }

  // ------------------------------------------------------------------ formats
  const isNum = (v) => typeof v === "number" && isFinite(v);
  function fmt(v, f) {
    if (v === null || v === undefined || v === "") return "–";
    if (Array.isArray(v)) return v.map((x) => fmt(x, f)).join(", ");
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (!isNum(v)) return String(v);
    const sign = (x) => (x > 0 ? "+" : x < 0 ? "−" : "±");
    const abs = Math.abs(v);
    switch (f) {
      case "pct": return (v * 100).toFixed(1) + "%";
      case "pct0": return (v * 100).toFixed(0) + "%";
      case "pct1": return (v * 100).toFixed(1) + "%";
      case "pct2": return (v * 100).toFixed(2) + "%";
      case "pts": return sign(v) + (abs * 100).toFixed(1) + " pts";
      case "pp2": return (abs * 100).toFixed(2) + " pts";
      case "pts_plain": return (v * 100).toFixed(abs * 100 % 1 ? 1 : 0) + (abs === 0.01 ? " point" : " points");
      case "snum3": return sign(v) + abs.toFixed(3);
      case "snum4": return sign(v) + abs.toFixed(4);
      case "num2": return v.toFixed(2);
      case "num3": return v.toFixed(3);
      case "num4": return v.toFixed(4);
      case "int": return Math.round(v).toLocaleString("en-US");
      case "x1": return v.toFixed(1) + "×";
      case "x2": return v.toFixed(2) + "×";
      case "gb": return v.toFixed(abs < 10 ? 2 : 1) + " GB";
      case "s": return v.toFixed(2) + " s";
      case "s3": return v.toFixed(3) + " s";
      case "min": return v.toFixed(1) + " min";
      case "steps": return Math.round(v).toLocaleString("en-US") + " steps";
      case "year": return String(Math.round(v));
      case "sci": return abs === 0 ? "0" : abs < 1e-3 ? v.toExponential(1) : v.toPrecision(3);
      case "date": return new Date(v).toISOString().slice(0, 10);
      default:
        if (Number.isInteger(v)) return v.toLocaleString("en-US");
        return abs >= 100 ? v.toFixed(0) : abs >= 10 ? v.toFixed(1) : abs >= 1 ? v.toFixed(2) : v.toPrecision(3);
    }
  }
  function axisFmt(f) {                          // axis ticks: shorter than tooltip formats
    return (v) => {
      if (f === "pct" || f === "pct1" || f === "pct2" || f === "pct0") return Math.round(v * 100) + "%";
      if (f === "pts") return (v > 0 ? "+" : v < 0 ? "−" : "") + +(Math.abs(v) * 100).toFixed(1);
      if (f === "pts_plain") return +(v * 100).toFixed(1) + "";
      if (f === "gb") return +v.toFixed(1) + "";
      if (f === "x1" || f === "x2") return v.toFixed(1) + "×";
      if (f === "date") return new Date(v).toISOString().slice(0, 4);
      if (f === "year") return String(Math.round(v));
      if (f === "s" || f === "s3") return +v.toFixed(2) + "";
      if (f === "snum3" || f === "snum4") return (v > 0 ? "+" : "") + +v.toFixed(3);
      if (Math.abs(v) >= 1000) return (v / 1000).toFixed(Math.abs(v) >= 10000 ? 0 : 1) + "k";
      return +v.toFixed(4) + "";
    };
  }
  function axisUnit(f) {
    return { pts: "points", pts_plain: "points", gb: "GB", s: "s", s3: "s" }[f] || "";
  }
  // Replace {field} with row values (or facts through the resolver)
  function tpl(str, row, resolve) {
    if (!str) return "";
    return String(str).replace(/\{([\w.]+)(?::(\w+))?\}/g, (_, k, f) => {
      if (row && k in row) return row[k] === null || row[k] === undefined ? "–" : isNum(row[k]) ? fmt(row[k], f) : String(row[k]);
      return resolve ? resolve(k) : "{" + k + "}";
    });
  }

  // ------------------------------------------------------------------ scales and ticks
  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / mag;
    return (n >= 7.5 ? 10 : n >= 3.5 ? 5 : n >= 1.5 ? 2 : 1) * mag;
  }
  function ticks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const step = niceStep(hi - lo, count);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(12));
    return out;
  }
  function domainOf(values, spec, opt) {
    opt = opt || {};
    const vals = values.filter(isNum);
    if (Array.isArray(spec) && spec.length === 2 && isNum(spec[0]) && isNum(spec[1])) return [spec[0], spec[1]];
    let lo = vals.length ? Math.min(...vals) : 0, hi = vals.length ? Math.max(...vals) : 1;
    if (Array.isArray(spec) && spec.length === 2) {                       // [0, auto] style
      if (isNum(spec[0])) lo = spec[0];
      if (isNum(spec[1])) hi = spec[1];
    }
    if (spec === "zero") { lo = Math.min(0, lo); hi = Math.max(0, hi); }
    if (lo === hi) { lo -= Math.abs(lo) * 0.1 || 1; hi += Math.abs(hi) * 0.1 || 1; }
    const pad = (hi - lo) * (opt.pad === undefined ? 0.06 : opt.pad);
    const lo2 = spec === "zero" && lo === 0 ? 0 : lo - pad;
    const hi2 = spec === "zero" && hi === 0 ? 0 : hi + pad;
    if (opt.time) return [lo2, hi2];
    const step = niceStep(hi2 - lo2, 5);
    let nlo = Math.floor(lo2 / step) * step, nhi = Math.ceil(hi2 / step) * step;
    if (lo >= 0 && nlo < 0) nlo = 0;
    if (opt.unit && hi <= 1 && nhi > 1) nhi = 1;                          // shares never exceed 100%
    if (opt.unit && lo >= 0 && nlo < 0) nlo = 0;
    return [nlo, nhi];
  }
  const lin = (d, r) => (v) => r[0] + ((v - d[0]) / (d[1] - d[0] || 1)) * (r[1] - r[0]);
  const parseX = (v, f) => (f === "date" && typeof v === "string" ? Date.parse(v) : v);

  // ------------------------------------------------------------------ colours (fixed slot per entity)
  const slotOrder = [];
  function colorSlot(label, map) {
    if (map && label in map) return map[label];
    let i = slotOrder.indexOf(label);
    if (i < 0) { slotOrder.push(label); i = slotOrder.length - 1; }
    return (i % 8) + 1;
  }
  const colorVar = (slot) => (slot === 0 ? "var(--series-0)" : `var(--series-${slot})`);

  // ------------------------------------------------------------------ tooltip (one for the page)
  let tipEl = null;
  function tip() {
    if (!tipEl) {
      tipEl = h("div", "it-tip", null, document.body);
      tipEl.setAttribute("role", "tooltip");
    }
    return tipEl;
  }
  function showTip(evt, content) {
    const t = tip();
    while (t.firstChild) t.removeChild(t.firstChild);
    if (content.title) h("div", "it-tip-title", content.title, t);
    (content.lines || []).forEach((ln) => {
      const row = h("div", "it-tip-row", null, t);
      if (ln.color) { const k = h("span", "it-tip-key", null, row); k.style.background = ln.color; }
      h("span", "it-tip-val", ln.value, row);
      if (ln.label) h("span", "it-tip-lab", ln.label, row);
    });
    (content.extra || []).forEach(([k, v]) => {
      const row = h("div", "it-tip-kv", null, t);
      h("span", "it-tip-k", k, row);
      h("span", "it-tip-v", v, row);
    });
    if (content.source) h("div", "it-tip-src", "from " + content.source, t);
    t.classList.add("on");
    let x, y;
    if (evt && evt.clientX !== undefined && evt.type !== "focus") { x = evt.clientX; y = evt.clientY; }
    else if (evt && evt.target && evt.target.getBoundingClientRect) { const r = evt.target.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top; }
    else { x = 100; y = 100; }
    const tw = t.offsetWidth, th = t.offsetHeight, vw = window.innerWidth, vh = window.innerHeight;
    let left = x + 14, top = y + 14;
    if (left + tw > vw - 8) left = x - tw - 14;
    if (top + th > vh - 8) top = y - th - 14;
    t.style.left = Math.max(8, left) + "px";
    t.style.top = Math.max(8, top) + "px";
  }
  function hideTip() { if (tipEl) tipEl.classList.remove("on"); }

  // attach hover + keyboard focus to a mark
  function hover(node, build) {
    node.setAttribute("tabindex", "0");
    node.classList.add("it-hit");
    const on = (e) => { node.classList.add("hot"); showTip(e, build()); };
    const off = () => { node.classList.remove("hot"); hideTip(); };
    node.addEventListener("pointermove", on);
    node.addEventListener("pointerleave", off);
    node.addEventListener("focus", on);
    node.addEventListener("blur", off);
    const c = build();
    node.setAttribute("aria-label", [c.title].concat((c.lines || []).map((l) => (l.label ? l.label + " " : "") + l.value)).join(", "));
  }

  // ------------------------------------------------------------------ animation
  let animOn = !REDUCED;
  function tween(ms, delay, fn) {
    if (!animOn) { fn(1); return; }
    const t0 = performance.now() + delay;
    fn(0);
    const step = (now) => {
      const p = Math.min(1, Math.max(0, (now - t0) / ms));
      fn(1 - Math.pow(1 - p, 3));
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function pop(node, i) {
    if (!animOn) return;
    node.classList.add("it-pop");
    node.style.animationDelay = Math.min(900, i * 35) + "ms";
  }
  function drawLine(path, delay) {
    if (!animOn || !path.getTotalLength) return;
    const len = path.getTotalLength();
    if (!len) return;
    path.style.strokeDasharray = len + " " + len;
    path.style.strokeDashoffset = String(len);
    path.getBoundingClientRect();
    path.style.transition = `stroke-dashoffset 1000ms cubic-bezier(.2,.7,.2,1) ${delay || 0}ms`;
    requestAnimationFrame(() => { path.style.strokeDashoffset = "0"; });
    path.addEventListener("transitionend", () => { if (path.dataset.dash) path.style.strokeDasharray = path.dataset.dash; else path.style.strokeDasharray = ""; }, { once: true });
  }

  // ------------------------------------------------------------------ shared axis drawing
  function xAxis(g, sx, dom, y0, y1, f, label, width, opt) {
    opt = opt || {};
    const tks = opt.ticks || ticks(dom[0], dom[1], Math.max(2, Math.min(7, Math.floor(width / 70))));
    const af = axisFmt(f);
    tks.forEach((v) => {
      const x = sx(v);
      s("line", { x1: x, x2: x, y1: y0, y2: y1, class: v === 0 && !opt.nozero ? "it-zero" : "it-grid" }, g);
      stext(g, x, y1 + 14, af(v), "it-tick", "middle");
    });
    if (label) stext(g, (sx(dom[0]) + sx(dom[1])) / 2, y1 + 30, label, "it-axis-label", "middle");
  }
  function yAxisNum(g, sy, dom, x0, x1, f, label, height) {
    const tks = ticks(dom[0], dom[1], Math.max(2, Math.min(6, Math.floor(height / 45))));
    const af = axisFmt(f);
    tks.forEach((v) => {
      const y = sy(v);
      s("line", { x1: x0, x2: x1, y1: y, y2: y, class: v === 0 ? "it-zero" : "it-grid" }, g);
      stext(g, x0 - 6, y + 4, af(v), "it-tick", "end");
    });
    if (label) {
      const t = stext(g, 0, 0, label, "it-axis-label", "middle");
      t.setAttribute("transform", `translate(${x0 - 44},${(sy(dom[0]) + sy(dom[1])) / 2}) rotate(-90)`);
    }
  }
  function refLines(g, spec, sx, sy, box, rows, xDom, yDom) {
    const placed = [];                                   // x-label boxes already drawn, to stagger overlapping ones
    (spec.ref || []).forEach((r) => {
      if (r.diagonal && sy) {
        const lo = Math.max(xDom[0], yDom[0]), hi = Math.min(xDom[1], yDom[1]);
        s("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), class: "it-ref dashed" }, g);
        if (r.label) stext(g, sx(hi) - 4, sy(hi) + 14, r.label, "it-ref-label", "end");
        return;
      }
      let vals = [];
      if (isNum(r.value)) vals = [r.value];
      else if (r.value_field) vals = [...new Set(rows.map((x) => x[r.value_field]).filter(isNum))];
      else if (r.value_neg_field) vals = [...new Set(rows.map((x) => x[r.value_neg_field]).filter(isNum).filter((v) => v > 0).map((v) => -v))];
      vals.forEach((v) => {
        if (r.axis === "y" && sy) {
          if (v < yDom[0] || v > yDom[1]) return;
          s("line", { x1: box.x0, x2: box.x1, y1: sy(v), y2: sy(v), class: "it-ref" + (r.dashed ? " dashed" : "") }, g);
          if (r.label) stext(g, box.x1 - 2, sy(v) - 5, r.label, "it-ref-label", "end");
        } else {
          if (v < xDom[0] || v > xDom[1]) return;
          s("line", { x1: sx(v), x2: sx(v), y1: box.y0, y2: box.y1, class: "it-ref" + (r.dashed ? " dashed" : "") }, g);
          if (r.label) {
            const txt = r.label + (r.value_neg_field ? " (" + fmt(v, "pts") + ")" : "");
            const w = textW(txt, 10.5);
            const right = sx(v) + 4 + w > box.x1;
            const x0 = right ? sx(v) - 4 - w : sx(v) + 4;
            let y = box.y0 - 5;                          // labels sit above the plot (callers leave refRoom), stacked upward
            while (placed.some((p) => p.y === y && x0 < p.x1 + 6 && x0 + w > p.x0 - 6)) y -= 12;
            placed.push({ x0, x1: x0 + w, y });
            stext(g, right ? sx(v) - 4 : sx(v) + 4, y, txt, "it-ref-label", right ? "end" : "start");
          }
        }
      });
    });
  }
  const textW = (str, px) => String(str).length * (px || 12) * 0.56;
  const refRoom = (spec) => 13 * (spec.ref || []).filter((r) => r.label && r.axis === "x").length;

  function tooltipExtra(spec, row, ctx) {
    return (spec.tooltip || []).filter((t) => row[t[0]] !== undefined && row[t[0]] !== null && row[t[0]] !== "")
      .map((t) => [t[1] || t[0], t[2] === "metric" ? fmt(row[t[0]], ctx.metricFmt(row)) : fmt(row[t[0]], t[2])]);
  }

  // ------------------------------------------------------------------ dot + interval (forest) plot
  function dotCI(panel, spec, rows, ctx, width) {
    const metricFmt = spec.x_format_by_metric ? ctx.deltaFmt(rows[0]) : spec.x_domain === "metric" ? ctx.metricFmt(rows[0]) : spec.x_format;
    const f = metricFmt || "num";
    // categories: either a list of series (wide rows) or the values of a y column
    let cats, points = [];
    if (spec.series) {
      cats = spec.series.filter((se) => rows.some((r) => isNum(r[se.x]))).map((se) => se.label);
      spec.series.forEach((se) => rows.forEach((r, i) => {
        if (isNum(r[se.x])) points.push({ cat: se.label, x: r[se.x], lo: r[se.lo], hi: r[se.hi], row: r, color: colorSlot(se.label, ctx.colors), idx: i });
      }));
    } else {
      const order = {};
      rows.forEach((r) => { const k = spec.y_label ? tpl(spec.y_label, r) : String(r[spec.y]); if (!(k in order)) order[k] = isNum(r[spec.y_order_field]) ? r[spec.y_order_field] : Object.keys(order).length; });
      cats = Object.keys(order).sort((a, b) => order[a] - order[b]);
      rows.forEach((r, i) => {
        if (!isNum(r[spec.x])) return;
        const lab = spec.color ? String(r[spec.color]) : spec.color_value;
        points.push({ cat: spec.y_label ? tpl(spec.y_label, r) : String(r[spec.y]), x: r[spec.x], lo: r[spec.lo], hi: r[spec.hi], row: r, color: colorSlot(lab, ctx.colors), series: lab, idx: i });
      });
    }
    const xs = points.flatMap((p) => [p.x, p.lo, p.hi]).filter(isNum);
    (spec.ref || []).forEach((r) => { if (isNum(r.value)) xs.push(r.value); if (r.value_neg_field) rows.forEach((x) => isNum(x[r.value_neg_field]) && xs.push(-x[r.value_neg_field])); });
    let domSpec = spec.x_domain;
    if (domSpec === "metric") domSpec = ctx.metricDomain(rows[0]);
    const dom = domainOf(xs, domSpec, { unit: /^pct/.test(f) && domSpec !== "zero" });
    const left = Math.min(220, Math.max(70, Math.max(...cats.map((c) => textW(c, 12))) + 16));
    const right = 18, top = 8 + refRoom(spec), rowH = Math.max(28, 14 + 7 * Math.max(...cats.map((c) => points.filter((p) => p.cat === c).length))), axisH = 40;
    const H = top + cats.length * rowH + axisH;
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg", role: "group" }, panel);
    const sx = lin(dom, [left, width - right]);
    const g = s("g", {}, svg);
    xAxis(g, sx, dom, top, top + cats.length * rowH, f, spec.x_label, width - left - right);
    refLines(g, spec, sx, null, { x0: left, x1: width - right, y0: top, y1: top + cats.length * rowH }, rows, dom, null);
    cats.forEach((c, ci) => {
      const yc = top + ci * rowH + rowH / 2;
      if (ci % 2 === 1) s("rect", { x: left, y: top + ci * rowH, width: width - left - right, height: rowH, class: "it-band-row" }, g);
      stext(g, left - 10, yc + 4, c, "it-cat", "end");
      const ps = points.filter((p) => p.cat === c);
      const n = ps.length;
      ps.forEach((p, k) => {
        const y = yc + (n > 1 ? (k - (n - 1) / 2) * 7 : 0);
        const col = colorVar(p.color);
        const grp = s("g", { class: "it-mark" }, g);
        if (isNum(p.lo) && isNum(p.hi)) {
          s("line", { x1: sx(p.lo), x2: sx(p.hi), y1: y, y2: y, class: "it-ci", stroke: col }, grp);
        }
        const dot = s("circle", { cx: sx(p.x), cy: y, r: 5, fill: col, class: "it-dot" }, grp);
        s("circle", { cx: sx(p.x), cy: y, r: 12, class: "it-hitarea" }, grp);
        pop(grp, ci * 3 + k);
        hover(grp, () => ({
          title: (spec.point_label ? tpl(spec.point_label, p.row) + " · " : "") + p.cat,
          lines: [{ color: col, value: fmt(p.x, f) + (isNum(p.lo) ? `  [${fmt(p.lo, f)}, ${fmt(p.hi, f)}]` : ""), label: p.series || "" }],
          extra: tooltipExtra(spec, p.row, ctx), source: ctx.source(p.row),
        }));
        void dot;
      });
      if (spec.mean_tick && n > 1) {
        const m = ps.reduce((a, p) => a + p.x, 0) / n;
        s("line", { x1: sx(m), x2: sx(m), y1: yc - rowH / 2 + 5, y2: yc + rowH / 2 - 5, class: "it-mean" }, g);
        stext(g, sx(m), yc - rowH / 2 + 3, "mean " + fmt(m, f), "it-mean-label", sx(m) > width - 90 ? "end" : "middle");
      }
    });
    return svg;
  }

  // ------------------------------------------------------------------ horizontal bars (grouped, error whiskers, noise band, hatch)
  function bars(panel, spec, rows, ctx, width) {
    const f = spec.x_format_by_metric ? ctx.deltaFmt(rows[0]) : (spec.x_format || "num");
    const yKey = (r) => String(r[spec.y]);
    let cats = [...new Set(rows.map(yKey))];
    if (spec.sort === "x") cats.sort((a, b) => (rows.find((r) => yKey(r) === b)[spec.x] || 0) - (rows.find((r) => yKey(r) === a)[spec.x] || 0));
    const groups = spec.group ? [...new Set(rows.map((r) => String(r[spec.group])))] : [null];
    const xs = rows.flatMap((r) => [r[spec.x], r[spec.lo], r[spec.hi]]).filter(isNum);
    let band = null;
    if (spec.noise_band) {
      const sd = rows.map((r) => r[spec.noise_band]).find(isNum);
      if (isNum(sd)) { band = 2 * sd; xs.push(band, -band); }
    }
    const dom = domainOf(xs, spec.x_domain || "zero", { unit: /^pct/.test(f) && spec.x_domain !== "zero" });
    const left = Math.min(260, Math.max(80, Math.max(...cats.map((c) => textW(c, 12))) + 16));
    const right = 70, top = (band ? 18 : 6) + refRoom(spec), barH = groups.length > 1 ? 14 : 18, gap = 6;
    const negRoom = xs.some((v) => v < 0) ? 52 : 0;
    const rowH = groups.length * barH + (groups.length - 1) * 2 + gap * 2;
    const H = top + cats.length * rowH + 40;
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg" }, panel);
    const sx = lin(dom, [left + negRoom, width - right]);
    const g = s("g", {}, svg);
    if (band) {
      s("rect", { x: sx(-band), y: top, width: sx(band) - sx(-band), height: cats.length * rowH, class: "it-noise" }, g);
      stext(g, sx(0), top - 6, "±2 seed-sd (noise)", "it-ref-label", "middle");
    }
    xAxis(g, sx, dom, top, top + cats.length * rowH, f, spec.x_label, width - left - right);
    refLines(g, spec, sx, null, { x0: left, x1: width - right, y0: top, y1: top + cats.length * rowH }, rows, dom, null);
    const x0 = sx(Math.max(dom[0], Math.min(0, dom[1])));
    let k = 0;
    cats.forEach((c, ci) => {
      const yTop = top + ci * rowH + gap;
      stext(g, left - 10, top + ci * rowH + rowH / 2 + 4, c, "it-cat", "end");
      groups.forEach((gr, gi) => {
        const r = rows.find((x) => yKey(x) === c && (gr === null || String(x[spec.group]) === gr));
        if (!r || !isNum(r[spec.x])) return;
        const label = gr !== null ? gr : spec.color ? String(r[spec.color]) : (spec.color_value || c);
        const col = colorVar(colorSlot(label, ctx.colors));
        const y = yTop + gi * (barH + 2);
        const v = r[spec.x];
        const grp = s("g", { class: "it-mark" }, g);
        const hatch = spec.hatch_when && r[spec.hatch_when.field] === spec.hatch_when.equals;
        const rect = s("path", { fill: hatch ? "url(#it-hatch)" : col, class: "it-bar" + (hatch ? " hatched" : ""), stroke: hatch ? col : null }, grp);
        const end = sx(v);
        const drawBar = (p) => {
          const xe = x0 + (end - x0) * p, w = Math.abs(xe - x0), rr = Math.min(4, w / 2, barH / 2);
          const xs0 = Math.min(x0, xe);
          if (xe >= x0) rect.setAttribute("d", `M${xs0},${y}h${Math.max(0, w - rr)}a${rr},${rr} 0 0 1 ${rr},${rr}v${barH - 2 * rr}a${rr},${rr} 0 0 1 ${-rr},${rr}h${-Math.max(0, w - rr)}z`);
          else rect.setAttribute("d", `M${x0},${y}h${-Math.max(0, w - rr)}a${rr},${rr} 0 0 0 ${-rr},${rr}v${barH - 2 * rr}a${rr},${rr} 0 0 0 ${rr},${rr}h${Math.max(0, w - rr)}z`);
        };
        tween(700, Math.min(600, k * 40), drawBar);
        if (isNum(r[spec.lo]) && isNum(r[spec.hi])) {
          s("line", { x1: sx(r[spec.lo]), x2: sx(r[spec.hi]), y1: y + barH / 2, y2: y + barH / 2, class: "it-whisker" }, grp);
        }
        const vt = stext(grp, v >= 0 ? Math.max(end, isNum(r[spec.hi]) ? sx(r[spec.hi]) : end) + 5 : Math.min(end, isNum(r[spec.lo]) ? sx(r[spec.lo]) : end) - 5,
          y + barH / 2 + 4, fmt(v, f), "it-val", v >= 0 ? "start" : "end");
        void vt;
        s("rect", { x: Math.min(x0, end) - 4, y: y - 2, width: Math.abs(end - x0) + 8, height: barH + 4, class: "it-hitarea" }, grp);
        k++;
        hover(grp, () => ({ title: c + (gr !== null ? " · " + gr : ""), lines: [{ color: col, value: fmt(v, f), label: spec.x_label || "" }], extra: tooltipExtra(spec, r, ctx), source: ctx.source(r) }));
      });
    });
    const defs = s("defs", {}, svg);
    const pat = s("pattern", { id: "it-hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
    s("line", { x1: 0, y1: 0, x2: 0, y2: 6, class: "it-hatch-line" }, pat);
    return svg;
  }

  // ------------------------------------------------------------------ lines (multi-series, shaded bands, crosshair)
  function lines(panel, spec, rows, ctx, width, legendState) {
    const xf = spec.x_format || "num", yf = spec.y_format || "num";
    const key = (r) => (spec.series_label ? tpl(spec.series_label, r) : spec.series_field ? String(r[spec.series_field]) : "value");
    const seriesNames = [...new Set(rows.map(key))].sort((a, b) => (spec.dash && spec.dash[a] ? 1 : 0) - (spec.dash && spec.dash[b] ? 1 : 0));
    const visible = seriesNames.filter((n) => !(legendState && legendState.hidden.has(n)));
    const pts = rows.map((r) => ({ x: parseX(r[spec.x], xf), y: r[spec.y], r, k: key(r) })).filter((p) => isNum(p.x) && isNum(p.y));
    const xDom = domainOf(pts.map((p) => p.x), spec.x_domain || "auto", { pad: 0.02, time: xf === "date" });
    const yDom = domainOf(pts.filter((p) => visible.includes(p.k)).map((p) => p.y).concat((spec.ref || []).filter((r) => r.axis === "y" && isNum(r.value)).map((r) => r.value)), spec.y_domain || "auto", { unit: /^pct/.test(yf) });
    const H = Math.max(220, Math.min(340, width * 0.42));
    const m = { l: 58, r: seriesNames.length <= 4 ? 120 : 16, t: 12, b: 44 };
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg" }, panel);
    const sx = lin(xDom, [m.l, width - m.r]), sy = lin(yDom, [H - m.b, m.t]);
    const g = s("g", {}, svg);
    // shaded bands where band_when is true
    if (spec.band_when) {
      const xsAll = [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b);
      const flagged = new Set(rows.filter((r) => r[spec.band_when]).map((r) => parseX(r[spec.x], xf)));
      const half = (i) => (i > 0 ? (xsAll[i] - xsAll[i - 1]) / 2 : xsAll.length > 1 ? (xsAll[1] - xsAll[0]) / 2 : 0);
      let start = null;
      xsAll.forEach((x, i) => {
        const on = flagged.has(x);
        if (on && start === null) start = x - half(i);
        const last = i === xsAll.length - 1;
        if (start !== null && (!on || last)) {
          const end = on && last ? x + half(i) : x - half(i);
          s("rect", { x: sx(Math.max(xDom[0], start)), y: m.t, width: Math.max(0, sx(Math.min(xDom[1], end)) - sx(Math.max(xDom[0], start))), height: H - m.b - m.t, class: "it-shade" }, g);
          start = null;
        }
      });
      if (spec.band_label && flagged.size) stext(g, width - m.r - 4, m.t + 12, spec.band_label, "it-shade-label", "end");
    }
    // shaded bands at given x ranges
    const ranges = spec.band_ranges || [];
    ranges.forEach(([a, b]) => {
      const x0 = sx(Math.max(xDom[0], a)), x1 = sx(Math.min(xDom[1], b));
      if (x1 > x0) s("rect", { x: x0, y: m.t, width: x1 - x0, height: H - m.b - m.t, class: "it-shade" }, g);
    });
    if (spec.band_label && ranges.length) stext(g, width - m.r - 4, m.t - 3, "shaded: " + spec.band_label, "it-shade-label", "end");
    yAxisNum(g, sy, yDom, m.l, width - m.r, yf, spec.y_label, H - m.t - m.b);
    const xt = xf === "year" ? [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b) : xf === "date" ? yearTicks(xDom) : null;
    xAxis(g, sx, xDom, H - m.b, H - m.b, xf, spec.x_label, width - m.l - m.r, { ticks: xt, nozero: true });
    refLines(g, spec, sx, sy, { x0: m.l, x1: width - m.r, y0: m.t, y1: H - m.b }, rows, xDom, yDom);
    const endLabels = [];
    seriesNames.forEach((name, si) => {
      if (!visible.includes(name)) return;
      const ps = pts.filter((p) => p.k === name).sort((a, b) => a.x - b.x);
      if (!ps.length) return;
      const col = colorVar(colorSlot(name, ctx.colors));
      const d = ps.map((p, i) => (i ? "L" : "M") + sx(p.x).toFixed(1) + "," + sy(p.y).toFixed(1)).join("");
      const path = s("path", { d, class: "it-line", stroke: col }, g);
      if (spec.dash && spec.dash[name]) { path.setAttribute("stroke-dasharray", "6 4"); path.dataset.dash = "6 4"; }
      drawLine(path, si * 120);
      if (ps.length <= 40) ps.forEach((p, i) => { const c = s("circle", { cx: sx(p.x), cy: sy(p.y), r: 3, fill: col, class: "it-pt" }, g); pop(c, i + si * 3); });
      const last = ps[ps.length - 1];
      endLabels.push({ name, y: sy(last.y), x: sx(last.x), col });
    });
    if (seriesNames.length <= 4) {                       // direct labels at line ends, nudged apart
      endLabels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < endLabels.length; i++) if (endLabels[i].y - endLabels[i - 1].y < 13) endLabels[i].y = endLabels[i - 1].y + 13;
      endLabels.forEach((l) => { const t = stext(g, l.x + 8, l.y + 4, l.name, "it-endlabel"); t.setAttribute("fill", l.col); });
    }
    // crosshair: nearest x, every visible series
    const xsAll = [...new Set(pts.map((p) => p.x))].sort((a, b) => a - b);
    const cross = s("line", { y1: m.t, y2: H - m.b, class: "it-cross" }, g);
    const overlay = s("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: H - m.t - m.b, class: "it-overlay", tabindex: 0 }, svg);
    const hl = s("g", {}, svg);
    const showAt = (x, evt) => {
      cross.setAttribute("x1", sx(x)); cross.setAttribute("x2", sx(x)); cross.classList.add("on");
      while (hl.firstChild) hl.removeChild(hl.firstChild);
      const at = pts.filter((p) => p.x === x && visible.includes(p.k)).sort((a, b) => b.y - a.y);
      at.forEach((p) => s("circle", { cx: sx(p.x), cy: sy(p.y), r: 5, fill: colorVar(colorSlot(p.k, ctx.colors)), class: "it-dot" }, hl));
      if (!at.length) return;
      showTip(evt, {
        title: (spec.x_label ? spec.x_label + ": " : "") + fmt(x, xf),
        lines: at.map((p) => ({ color: colorVar(colorSlot(p.k, ctx.colors)), value: fmt(p.y, yf), label: p.k })),
        extra: at.length === 1 ? tooltipExtra(spec, at[0].r, ctx) : (spec.tooltip || []).slice(0, 2).flatMap((t) => at.filter((p) => p.r[t[0]] !== undefined && p.r[t[0]] !== null).slice(0, 4).map((p) => [`${t[1]} (${p.k.split(" · ")[0]})`, fmt(p.r[t[0]], t[2])])),
        source: ctx.source(at[0].r),
      });
    };
    let ki = Math.floor(xsAll.length / 2);
    overlay.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * width;
      let best = xsAll[0];
      xsAll.forEach((x) => { if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x; });
      ki = xsAll.indexOf(best);
      showAt(best, e);
    });
    overlay.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { ki = Math.max(0, Math.min(xsAll.length - 1, ki + (e.key === "ArrowRight" ? 1 : -1))); showAt(xsAll[ki], { target: overlay }); e.preventDefault(); }
    });
    overlay.addEventListener("focus", () => showAt(xsAll[ki], { target: overlay }));
    const off = () => { cross.classList.remove("on"); hideTip(); while (hl.firstChild) hl.removeChild(hl.firstChild); };
    overlay.addEventListener("pointerleave", off);
    overlay.addEventListener("blur", off);
    overlay.setAttribute("aria-label", (spec.title || "line chart") + ": use the arrow keys to move between points");
    return svg;
  }
  function yearTicks(dom) {
    const out = [];
    const y0 = new Date(dom[0]).getUTCFullYear(), y1 = new Date(dom[1]).getUTCFullYear();
    for (let y = y0; y <= y1 + 1; y++) { const t = Date.UTC(y, 0, 1); if (t >= dom[0] && t <= dom[1]) out.push(t); }
    return out;
  }

  // ------------------------------------------------------------------ scatter (nearest-point hover, diagonal, quadrant)
  function scatter(panel, spec, rows, ctx, width, legendState) {
    const xf = spec.x_format || "num", yf = spec.y_format || "num";
    const key = (r) => (spec.color ? String(r[spec.color]) : spec.color_value || "value");
    const pts = rows.map((r) => ({ x: r[spec.x], y: r[spec.y], r, k: key(r) })).filter((p) => isNum(p.x) && isNum(p.y) && !(legendState && legendState.hidden.has(p.k)));
    let xDom = domainOf(pts.map((p) => p.x), spec.x_domain || "auto", { unit: /^pct/.test(xf) && spec.x_domain !== "zero" });
    let yDom = domainOf(pts.map((p) => p.y), spec.y_domain || "auto", { unit: /^pct/.test(yf) && spec.y_domain !== "zero" });
    if ((spec.ref || []).some((r) => r.diagonal)) { const lo = Math.min(xDom[0], yDom[0]), hi = Math.max(xDom[1], yDom[1]); xDom = [lo, hi]; yDom = [lo, hi]; }
    const H = Math.max(260, Math.min(380, width * 0.62));
    const m = { l: 62, r: 20, t: 14, b: 46 };
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg" }, panel);
    const sx = lin(xDom, [m.l, width - m.r]), sy = lin(yDom, [H - m.b, m.t]);
    const g = s("g", {}, svg);
    if (spec.quadrant) {
      const qx = spec.quadrant.x === "<0" ? [xDom[0], Math.min(0, xDom[1])] : [Math.max(0, xDom[0]), xDom[1]];
      const qy = spec.quadrant.y === ">0" ? [Math.max(0, yDom[0]), yDom[1]] : [yDom[0], Math.min(0, yDom[1])];
      s("rect", { x: sx(qx[0]), y: sy(qy[1]), width: sx(qx[1]) - sx(qx[0]), height: sy(qy[0]) - sy(qy[1]), class: "it-quadrant" }, g);
      if (spec.quadrant.label) stext(g, sx(qx[0]) + 6, sy(qy[1]) + 14, spec.quadrant.label, "it-shade-label");
    }
    yAxisNum(g, sy, yDom, m.l, width - m.r, yf, spec.y_label, H - m.t - m.b);
    xAxis(g, sx, xDom, H - m.b, H - m.b, xf, spec.x_label, width - m.l - m.r, { nozero: true });
    refLines(g, spec, sx, sy, { x0: m.l, x1: width - m.r, y0: m.t, y1: H - m.b }, rows, xDom, yDom);
    const boxes = [];
    const marks = pts.map((p, i) => {
      const col = colorVar(colorSlot(p.k, ctx.colors));
      const grp = s("g", { class: "it-mark" }, g);
      s("circle", { cx: sx(p.x), cy: sy(p.y), r: 5.5, fill: col, class: "it-dot" }, grp);
      if (spec.label && p.r[spec.label] !== undefined && p.r[spec.label] !== null) {
        const txt = String(p.r[spec.label]), w = textW(txt, 10.5);
        const left = sx(p.x) + 8 + w > width - m.r;
        const bx = { x0: left ? sx(p.x) - 8 - w : sx(p.x) + 8, y0: sy(p.y) - 16, x1: 0, y1: sy(p.y) - 4 };
        bx.x1 = bx.x0 + w;
        if (!boxes.some((b) => bx.x0 < b.x1 && bx.x1 > b.x0 && bx.y0 < b.y1 && bx.y1 > b.y0)) {
          boxes.push(bx);
          stext(grp, left ? sx(p.x) - 8 : sx(p.x) + 8, sy(p.y) - 6, txt, "it-pointlabel", left ? "end" : "start");
        }
      }
      pop(grp, i);
      const build = () => ({ title: spec.label ? String(p.r[spec.label]) + " · " + p.k : p.k, lines: [{ color: col, value: `${fmt(p.x, xf)}, ${fmt(p.y, yf)}`, label: `${spec.x_label || spec.x} / ${spec.y_label || spec.y}` }], extra: tooltipExtra(spec, p.r, ctx), source: ctx.source(p.r) });
      grp.setAttribute("tabindex", "0");
      grp.addEventListener("focus", (e) => { grp.classList.add("hot"); showTip(e, build()); });
      grp.addEventListener("blur", () => { grp.classList.remove("hot"); hideTip(); });
      return { p, grp, build };
    });
    const overlay = s("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: H - m.t - m.b, class: "it-overlay" }, svg);
    let hot = null;
    overlay.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = ((e.clientX - r.left) / r.width) * width, py = ((e.clientY - r.top) / r.height) * H;
      let best = null, bd = 1e9;
      marks.forEach((mk) => { const d = Math.hypot(sx(mk.p.x) - px, sy(mk.p.y) - py); if (d < bd) { bd = d; best = mk; } });
      if (hot && hot !== best) hot.grp.classList.remove("hot");
      if (best && bd < 40) { hot = best; best.grp.classList.add("hot"); showTip(e, best.build()); } else { hideTip(); if (hot) hot.grp.classList.remove("hot"); hot = null; }
    });
    overlay.addEventListener("pointerleave", () => { hideTip(); if (hot) hot.grp.classList.remove("hot"); hot = null; });
    return svg;
  }

  // ------------------------------------------------------------------ heatmap
  function heatmap(panel, spec, rows, ctx, width) {
    const xf = spec.x_format || "num";
    const xs = [...new Set(rows.map((r) => r[spec.x]))].sort((a, b) => a - b);
    const order = {};
    rows.forEach((r) => { const k = String(r[spec.y]); if (!(k in order)) order[k] = isNum(r[spec.y_order_field]) ? r[spec.y_order_field] : Object.keys(order).length; });
    const ys = Object.keys(order).sort((a, b) => order[a] - order[b]);
    const left = Math.min(220, Math.max(80, Math.max(...ys.map((c) => textW(c, 12))) + 16));
    const cw = Math.max(44, Math.min(110, (width - left - 10) / xs.length)), ch = 34;
    const H = 34 + ys.length * ch + 26;
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg" }, panel);
    const g = s("g", {}, svg);
    stext(g, left + (cw * xs.length) / 2, 14, spec.x_label || "margin (points)", "it-axis-label", "middle");
    xs.forEach((x, i) => stext(g, left + i * cw + cw / 2, 30, axisFmt(xf)(x), "it-tick", "middle"));
    let k = 0;
    ys.forEach((y, yi) => {
      stext(g, left - 10, 34 + yi * ch + ch / 2 + 4, y, "it-cat", "end");
      xs.forEach((x, xi) => {
        const r = rows.find((q) => String(q[spec.y]) === y && q[spec.x] === x);
        if (!r) return;
        const v = r[spec.value];
        const grp = s("g", { class: "it-mark" }, g);
        const cell = s("rect", { x: left + xi * cw + 1, y: 34 + yi * ch + 1, width: cw - 2, height: ch - 2, rx: 3, class: "it-cell" }, grp);
        cell.style.fill = ctx.seq(v);
        const out = spec.outline_when && r[spec.outline_when.field] === r[spec.outline_when.equals_field];
        if (out) s("rect", { x: left + xi * cw + 1, y: 34 + yi * ch + 1, width: cw - 2, height: ch - 2, rx: 3, class: "it-cell-outline" }, grp);
        const t = stext(grp, left + xi * cw + cw / 2, 34 + yi * ch + ch / 2 + 4, tpl(spec.text, r), "it-cell-text" + (v > 0.55 ? " on-dark" : ""), "middle");
        void t;
        pop(grp, k++);
        hover(grp, () => ({ title: `${y} · margin ${axisFmt(xf)(x)}`, lines: [{ value: tpl(spec.text, r) + " promoted", label: out ? "(margin the run used)" : "" }], extra: tooltipExtra(spec, r, ctx), source: ctx.source(r) }));
      });
    });
    return svg;
  }

  // ------------------------------------------------------------------ segments (timeline)
  function segments(panel, spec, rows, ctx, width) {
    const ys = [...new Set(rows.map((r) => String(r[spec.y])))];
    const xs = rows.flatMap((r) => [r[spec.x0], r[spec.x1]]).filter(isNum);
    const dom = domainOf(xs, "zero", { pad: 0.01 });
    const left = Math.max(80, Math.max(...ys.map((c) => textW(c, 12))) + 16), right = 20;
    const rowH = 30, H = 8 + ys.length * rowH + 44;
    const svg = s("svg", { viewBox: `0 0 ${width} ${H}`, width: "100%", height: H, class: "it-svg" }, panel);
    const sx = lin(dom, [left, width - right]);
    const g = s("g", {}, svg);
    xAxis(g, sx, dom, 8, 8 + ys.length * rowH, spec.x_format || "num", spec.x_label, width - left - right, { nozero: true });
    rows.forEach((r, i) => {
      const yi = ys.indexOf(String(r[spec.y]));
      const name = String(r[spec.y]);
      const col = colorVar(spec.color_value && !(ctx.colors && name in ctx.colors) ? colorSlot(spec.color_value, ctx.colors) : colorSlot(name, ctx.colors));
      const grp = s("g", { class: "it-mark" }, g);
      const x0 = sx(r[spec.x0]), x1 = Math.max(sx(r[spec.x1]), x0 + 3);
      const rect = s("rect", { x: x0, y: 8 + yi * rowH + 7, height: rowH - 14, rx: 3, fill: col, class: "it-bar" }, grp);
      tween(800, i * 120, (p) => rect.setAttribute("width", Math.max(0, (x1 - x0) * p)));
      stext(g, left - 10, 8 + yi * rowH + rowH / 2 + 4, String(r[spec.y]), "it-cat", "end");
      hover(grp, () => ({ title: String(r[spec.y]), lines: [{ color: col, value: `${fmt(r[spec.x0], "num")} → ${fmt(r[spec.x1], "num")} min`, label: "" }], extra: tooltipExtra(spec, r, ctx), source: ctx.source(r) }));
    });
    return svg;
  }

  // ------------------------------------------------------------------ legend (toggles series; colour follows the entity)
  function legend(container, names, ctx, state, onChange, kind) {
    if (names.length < 2) return;
    const box = h("div", "it-legend", null, container);
    names.forEach((n) => {
      const b = h("button", "it-leg" + (state.hidden.has(n) ? " off" : ""), null, box);
      b.type = "button";
      const sw = h("span", "it-sw " + (kind || "dot"), null, b);
      sw.style.background = colorVar(colorSlot(n, ctx.colors));
      h("span", null, n, b);
      b.setAttribute("aria-pressed", state.hidden.has(n) ? "false" : "true");
      if (onChange) b.addEventListener("click", () => { if (state.hidden.has(n)) state.hidden.delete(n); else state.hidden.add(n); onChange(); });
      else b.disabled = true;
    });
  }

  window.ITCharts = { s, h, fmt, axisFmt, tpl, isNum, domainOf, ticks, colorSlot, colorVar, showTip, hideTip, hover, dotCI, bars, lines, scatter, heatmap, segments, legend,
    setAnimation: (on) => { animOn = on && !REDUCED; }, animation: () => animOn };
})();
