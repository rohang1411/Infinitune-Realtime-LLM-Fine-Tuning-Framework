"use strict";
// Results page: draws every chart, headline number and insight from the data bundle (GET /api/results, or the JSON embedded by
// `infinitune results build`) and the registry inside it. No number is written in this file. Every value from a result file is
// written with textContent. Plain JS, no build step, CSP-safe.
(function () {
  const C = window.ITCharts;
  const { h, fmt, tpl, isNum } = C;
  const $ = (id) => document.getElementById(id);
  const EMBED = document.getElementById("results-data");
  const SERVER = !EMBED && location.protocol.startsWith("http");
  const PRESENT_SECONDS_DEFAULT = 120;

  let B = null;           // data bundle
  let REG = null;         // registry (inside the bundle)
  const state = {
    view: "story", filters: {}, pick: {}, legend: {}, live: SERVER, fp: null, timer: null,
    observers: [], renderers: [], exploreTable: null, explore: {}, showHiddenFiles: false, clientFiles: [],
  };

  // ------------------------------------------------------------------ small helpers
  function clear(n) { while (n && n.firstChild) n.removeChild(n.firstChild); }
  function toast(msg, err) {
    const t = h("div", "toast" + (err ? " err" : ""), msg, $("toasts"));
    setTimeout(() => t.remove(), err ? 7000 : 4000);
  }
  function eq(a, b) { return a === b || (a !== null && a !== undefined && b !== null && b !== undefined && typeof a === typeof b && a === b); }
  function matchOne(v, cond) {
    if (cond && typeof cond === "object" && !Array.isArray(cond)) {
      for (const op in cond) {
        const arg = cond[op];
        if (op === "in" && !arg.some((c) => eq(v, c))) return false;
        if (op === "not_in" && arg.some((c) => eq(v, c))) return false;
        if (op === "ne" && eq(v, arg)) return false;
        if (op === "gte" && (v === null || v === undefined || !(v >= arg))) return false;
        if (op === "lte" && (v === null || v === undefined || !(v <= arg))) return false;
        if (op === "contains" && (v === null || v === undefined || !String(v).includes(String(arg)))) return false;
        if (op === "exists" && ((v !== null && v !== undefined) !== !!arg)) return false;
      }
      return true;
    }
    if (Array.isArray(cond)) return cond.some((c) => eq(v, c));
    return eq(v, cond);
  }
  function select(rows, where) {
    if (!where) return rows.slice();
    return rows.filter((r) => Object.keys(where).every((k) => matchOne(r[k] === undefined ? null : r[k], where[k])));
  }
  function table(name) { return (B.tables[name] || { rows: [], columns: [] }); }
  function srcPath(i) { return isNum(i) && B.sources[i] ? B.sources[i].path : ""; }
  function rowSource(r) { return r.file || srcPath(r._src); }
  function uniq(arr) { return [...new Set(arr)]; }
  function sortVals(vals) {
    return vals.slice().sort((a, b) => (isNum(a) && isNum(b) ? a - b : String(a).localeCompare(String(b), "en", { numeric: true })));
  }
  function shortLabel(v) {
    const s = String(v);
    const i = s.indexOf(": ");
    const t = i > 0 && i < 40 ? s.slice(i + 2) : s;
    return t.length > 60 ? t.slice(0, 57) + "…" : t;
  }
  function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

  // ------------------------------------------------------------------ facts (headline numbers)
  const SIGNED = new Set(["pts", "snum3", "snum4"]);
  function commonSuffix(a, b) {
    let i = 0;
    while (i < a.length && i < b.length && a[a.length - 1 - i] === b[b.length - 1 - i] && !/[0-9]/.test(a[a.length - 1 - i])) i++;
    return a.slice(a.length - i);
  }
  function factText(fid) {
    const f = B.facts[fid];
    if (!f) return null;
    const fm = f.format || "num";
    if (fm === "kofn") return `${f.k} of ${f.n}`;
    if (fm === "list") return (Array.isArray(f.value) ? f.value : [f.value]).map((v) => fmt(v)).join(" and ");
    if (isNum(f.lo) && isNum(f.hi) && f.lo !== f.hi) {
      const a = fmt(f.lo, fm), b = fmt(f.hi, fm);
      const suf = commonSuffix(a, b);
      const sep = SIGNED.has(fm) ? " to " : "–";
      return (suf && suf.trim() ? a.slice(0, a.length - suf.length) : a) + sep + b;
    }
    return fmt(f.value, fm);
  }
  function factTip(fid) {
    const f = B.facts[fid];
    if (!f) return { title: "not found in the loaded files", lines: [{ value: fid, label: "fact" }] };
    const srcs = (f.sources || []).map(srcPath).filter(Boolean);
    return {
      title: f.label,
      lines: [{ value: factText(fid), label: "" }],
      extra: [["rows used", String(f.n_rows)]].concat(srcs.slice(0, 4).map((p, i) => [i ? "" : "files", p])).concat(srcs.length > 4 ? [["", `and ${srcs.length - 4} more`]] : []),
    };
  }
  // text with {fact_id} -> nodes, each fact a hoverable span
  function richText(parent, str) {
    const parts = String(str || "").split(/(\{[\w.]+\})/);
    parts.forEach((p) => {
      const m = p.match(/^\{([\w.]+)\}$/);
      if (!m) { if (p) parent.appendChild(document.createTextNode(p)); return; }
      const t = factText(m[1]);
      const sp = h("span", "fact" + (t === null ? " missing" : ""), t === null ? "not measured" : t, parent);
      C.hover(sp, () => factTip(m[1]));
    });
    return parent;
  }
  function factsPresent(ids) { return (ids || []).every((id) => B.facts[id]); }
  function textFacts(str) { return (String(str || "").match(/\{([\w.]+)\}/g) || []).map((x) => x.slice(1, -1)); }

  // ------------------------------------------------------------------ chart context (colours, formats, domains, sources)
  function metricMeta(row) { return (REG.metric_meta || {})[row && row.metric] || {}; }
  const ctx = {
    get colors() { return REG.colors || {}; },
    metricFmt: (row) => metricMeta(row).format || "num3",
    deltaFmt: (row) => { const f = metricMeta(row).format || "num3"; return /^pct/.test(f) ? "pts" : "snum3"; },
    metricDomain: (row) => metricMeta(row).domain || "auto",
    source: rowSource,
    seq: (v) => `color-mix(in oklab, var(--series-1) ${Math.round(8 + 82 * Math.max(0, Math.min(1, isNum(v) ? v : 0)))}%, var(--surface))`,
  };

  // ------------------------------------------------------------------ global filters (dataset / model / hardware / evidence)
  const FILTER_DIMS = [["dataset", "Dataset"], ["model_label", "Model"], ["hardware", "GPU"], ["evidence", "Evidence"]];
  function filterValues(dim) {
    const vals = new Set();
    Object.values(B.tables).forEach((t) => { if (!t.generic) t.rows.forEach((r) => { if (r[dim] !== null && r[dim] !== undefined && r[dim] !== "" && r[dim] !== "unknown") vals.add(r[dim]); }); });
    return sortVals([...vals]);
  }
  function applyFilters(rows) {
    const act = Object.entries(state.filters).filter(([, s]) => s.size);
    if (!act.length) return rows;
    return rows.filter((r) => act.every(([k, s]) => r[k] === null || r[k] === undefined || r[k] === "" || s.has(r[k])));
  }
  function renderFilters() {
    const box = $("filters");
    clear(box);
    const nAct = Object.values(state.filters).reduce((a, s) => a + s.size, 0);
    const tg = h("button", "btn small", nAct ? `Filters · ${nAct} on` : "Filters", box);
    tg.type = "button";
    tg.setAttribute("aria-expanded", state.filtersOpen ? "true" : "false");
    tg.addEventListener("click", () => { state.filtersOpen = !state.filtersOpen; renderFilters(); });
    if (!state.filtersOpen) return;
    FILTER_DIMS.forEach(([dim, lab]) => {
      const vals = filterValues(dim);
      if (vals.length < 2) return;
      if (!state.filters[dim]) state.filters[dim] = new Set();
      h("span", "lab", lab, box);
      vals.forEach((v) => {
        const b = h("button", "chip" + (state.filters[dim].has(v) ? " on" : ""), String(v), box);
        b.type = "button";
        b.setAttribute("aria-pressed", state.filters[dim].has(v) ? "true" : "false");
        b.addEventListener("click", () => {
          const s = state.filters[dim];
          if (s.has(v)) s.delete(v); else s.add(v);
          renderFilters();
          rerenderView();
        });
      });
    });
    const any = Object.values(state.filters).some((s) => s.size);
    if (any) {
      const b = h("button", "chip", "clear filters", box);
      b.type = "button";
      b.addEventListener("click", () => { Object.values(state.filters).forEach((s) => s.clear()); renderFilters(); rerenderView(); });
      h("span", "lab", "· headline numbers are not filtered", box);
    }
  }

  // ------------------------------------------------------------------ data tables (sortable, CSV export)
  function cellText(v, f) {
    if (v === null || v === undefined || v === "") return "";
    if (typeof v === "object") return JSON.stringify(v);
    if (f) return fmt(v, f);
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(+v.toPrecision(6));
    return fmt(v);
  }
  function dataTable(parent, rows, cols, opt) {
    opt = opt || {};
    const wrap = h("div", "tablewrap", null, parent);
    const t = h("table", "dtable", null, wrap);
    const thead = h("thead", null, null, t), tb = h("tbody", null, null, t);
    let sortCol = null, dir = 1;
    const limit = opt.limit || 1000;
    function body() {
      clear(tb);
      let rs = rows.slice();
      if (sortCol !== null) {
        const k = cols[sortCol][0];
        rs.sort((a, b) => {
          const x = a[k], y = b[k];
          if (x === y) return 0;
          if (x === null || x === undefined) return 1;
          if (y === null || y === undefined) return -1;
          return (isNum(x) && isNum(y) ? x - y : String(x).localeCompare(String(y), "en", { numeric: true })) * dir;
        });
      }
      rs.slice(0, limit).forEach((r) => {
        const tr = h("tr", null, null, tb);
        cols.forEach(([k, , f]) => {
          const v = r[k];
          const td = h("td", (isNum(v) ? "num" : "") + (k === "file" ? " file" : ""), cellText(v, f), tr);
          if (typeof v === "boolean") td.className = v ? "ok-yes" : "ok-no";
        });
      });
      if (rs.length > limit) { const tr = h("tr", null, null, tb); const td = h("td", "muted", `… ${rs.length - limit} more rows (download the CSV for all)`, tr); td.colSpan = cols.length; }
    }
    const hr = h("tr", null, null, thead);
    cols.forEach(([k, lab], i) => {
      const th = h("th", null, lab || k, hr);
      th.title = k;
      th.tabIndex = 0;
      const go = () => {
        dir = sortCol === i ? -dir : 1; sortCol = i;
        [...hr.children].forEach((c) => c.classList.remove("sorted-asc", "sorted-desc"));
        th.classList.add(dir > 0 ? "sorted-asc" : "sorted-desc");
        body();
      };
      th.addEventListener("click", go);
      th.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
    });
    body();
    return wrap;
  }
  function csvOf(rows, cols) {
    const q = (v) => { const s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
    return [cols.map((c) => q(c[0])).join(",")].concat(rows.map((r) => cols.map((c) => q(r[c[0]])).join(","))).join("\n");
  }
  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: type || "text/csv" }));
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  function autoCols(rows) {
    const names = [];
    rows.slice(0, 500).forEach((r) => Object.keys(r).forEach((k) => { if (k !== "_src" && !names.includes(k)) names.push(k); }));
    return names.map((k) => [k, k]);
  }
  function specCols(spec, rows) {
    if (spec.columns) return spec.columns;
    const ks = [];
    const add = (k) => { if (k && !ks.includes(k) && rows.some((r) => r[k] !== undefined)) ks.push(k); };
    [spec.pick, spec.facet, spec.y, spec.series_field, spec.group, spec.color, spec.x, spec.lo, spec.hi, spec.value, spec.x0, spec.x1].forEach(add);
    (spec.series || []).forEach((se) => { add(se.x); add(se.lo); add(se.hi); });
    (spec.tooltip || []).forEach((t) => add(t[0]));
    ["seed", "n", "evidence", "file"].forEach(add);
    if (!ks.includes("file")) ks.push("_source");
    return ks.map((k) => [k, k]);
  }

  // ------------------------------------------------------------------ repeated rows (the same result delivered another way)
  // A button and note under a table; `onToggle` redraws with or without the rows whose `fold.field` is set.
  function foldNote(parent, fold, count, onToggle) {
    const p = h("p", "fold-note", null, parent);
    const txt = h("span", null, null, p);
    const b = h("button", "btn small", null, p);
    b.type = "button";
    let shown = false;
    const paint = () => {
      txt.textContent = `${count} repeated row${count === 1 ? "" : "s"} ${shown ? "shown" : "left out"}. ${fold.note}.`;
      b.textContent = shown ? "Leave out" : "Show";
      b.setAttribute("aria-expanded", shown ? "true" : "false");
    };
    b.addEventListener("click", () => { shown = !shown; paint(); onToggle(shown); });
    paint();
    return p;
  }

  // ------------------------------------------------------------------ per-panel chart settings
  // "{delta_label}" in an axis label is named by the metric of the rows in that panel, so it cannot name another metric.
  function panelSpec(spec, rows) {
    let out = spec;
    if (String(spec.x_label || "").includes("{delta_label}")) {
      const r = rows[0] || {};
      out = Object.assign({}, out, { x_label: spec.x_label.replace("{delta_label}", metricMeta(r).delta_label || r.metric_label || r.metric || "difference") });
    }
    if (spec.bands) out = Object.assign({}, out, { band_ranges: damageRanges(spec, rows), band_label: spec.bands.label });
    return out;
  }
  // The windows of the runs in these rows, turned from training steps into the chart's x values.
  function damageRanges(spec, rows) {
    const windows = table(spec.bands.table).rows;
    const out = [], seen = new Set();
    uniq(rows.map((r) => JSON.stringify([r.experiment, r.run, r.seed]))).forEach((key) => {
      const [experiment, run, seed] = JSON.parse(key);
      let ws = windows.filter((w) => w.experiment === experiment && w.seed === seed);
      if (ws.some((w) => w.run === run)) ws = ws.filter((w) => w.run === run);
      const pts = [...new Map(rows.filter((r) => r.experiment === experiment && r.run === run && r.seed === seed && isNum(r.step)).map((r) => [r.step, r[spec.x]]))]
        .map(([step, x]) => [step, typeof x === "string" ? Date.parse(x) : x]).filter((p) => isNum(p[1])).sort((a, b) => a[0] - b[0]);
      const at = (step) => {                                   // x of a training step: a check's own x, else between its neighbours
        if (!pts.length) return null;
        if (step <= pts[0][0]) return pts[0][1];
        for (let i = 1; i < pts.length; i++) {
          if (step <= pts[i][0]) return pts[i - 1][1] + ((step - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0])) * (pts[i][1] - pts[i - 1][1]);
        }
        return pts[pts.length - 1][1];
      };
      ws.forEach((w) => {
        const x0 = at(w.start_step), x1 = at(w.end_step), k = `${x0}|${x1}`;
        if (x0 !== null && x1 !== null && x1 > x0 && !seen.has(k)) { seen.add(k); out.push([x0, x1]); }
      });
    });
    return out;
  }
  // A panel whose every plotted value is zero draws nothing worth reading: it is named under the chart instead.
  function allZero(spec, rows) {
    const keys = spec.series && spec.type === "dot_ci" ? spec.series.map((se) => se.x) : [spec.type === "heatmap" ? spec.value : spec.type === "line" ? spec.y : spec.x];
    const vals = rows.flatMap((r) => keys.map((k) => r[k])).filter(isNum);
    return vals.length > 0 && vals.every((v) => v === 0);
  }

  // ------------------------------------------------------------------ chart cards
  function chartRows(spec) {
    return applyFilters(select(table(spec.table).rows, spec.where));
  }
  function facetOrder(spec, rows) {
    const vals = uniq(rows.map((r) => r[spec.facet]));
    let order = spec.facet_order;
    if (!order && REG.labels && REG.labels[spec.facet]) order = Object.values(REG.labels[spec.facet]);
    if (!order && spec.facet === "dataset") order = Object.values((REG.labels || {}).dataset || {});
    if (!order) return spec.facet_sort === "none" ? vals : sortVals(vals);
    return vals.slice().sort((a, b) => { const ia = order.indexOf(a), ib = order.indexOf(b); return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || String(a).localeCompare(String(b)); });
  }
  function seriesNames(spec, rows) {
    if (spec.series) return spec.series.filter((se) => rows.some((r) => isNum(r[se.x]))).map((se) => se.label);
    if (spec.type === "line") return uniq(rows.map((r) => (spec.series_label ? tpl(spec.series_label, r) : spec.series_field ? String(r[spec.series_field]) : "value")));
    if (spec.type === "bar" && spec.group) return uniq(rows.map((r) => String(r[spec.group])));
    if (spec.color) return uniq(rows.map((r) => String(r[spec.color])));
    return [];
  }

  function cardShell(parent, spec, opt) {
    opt = opt || {};
    const card = h("article", "card", null, parent);
    card.id = "chart-" + spec.id;
    const head = h("div", "head", null, card);
    const tbox = h("div", null, null, head);
    h("h3", null, spec.title || spec.id, tbox);
    const badges = h("div", null, null, head);
    if (spec.hero && !opt.present) h("span", "badge hero", "headline", badges);
    if (spec.evidence) {
      const b = h("span", "badge", spec.evidence, badges);
      const lv = (REG.evidence_levels || []).filter((e) => String(spec.evidence).includes(e.id));
      if (lv.length) C.hover(b, () => ({ title: "Evidence", extra: lv.map((e) => [e.id, e.text]) }));
    }
    if (spec.subtitle) h("p", "sub", spec.subtitle, card);
    return card;
  }

  function renderCard(parent, spec, opt) {
    opt = opt || {};
    const all = chartRows(spec);
    const card = cardShell(parent, spec, opt);
    const wide = opt.wide || (spec.wide !== undefined ? spec.wide : (spec.hero || spec.facet || ["table", "hypotheses", "checks"].includes(spec.type)));
    if (wide) card.classList.add("wide");
    if (!all.length) {
      const p = h("div", "pending", null, card);
      if (spec.pending) { h("b", null, "Not run yet. ", p); p.appendChild(document.createTextNode(spec.pending)); }
      else p.appendChild(document.createTextNode(Object.values(state.filters).some((s) => s.size) ? "No rows match the current filters." : "No rows for this chart in the loaded files."));
      return card;
    }
    // picker (e.g. seed, study): one panel at a time
    let rows = all;
    const fold = spec.fold && all.some((r) => r[spec.fold.field]) ? spec.fold : null;
    let unfolded = false;
    const listed = () => (fold && !unfolded ? all.filter((r) => !r[fold.field]) : all);
    const pickBox = h("div", "picker", null, card);
    if (spec.pick) {
      const vals = sortVals(uniq(all.map((r) => r[spec.pick])).filter((v) => v !== null && v !== undefined));
      let cur = state.pick[spec.id];
      if (!vals.some((v) => v === cur)) cur = spec.pick_default === "last" ? vals[vals.length - 1] : vals[0];
      state.pick[spec.id] = cur;
      if (vals.length > 1) {
        h("span", "lab", (spec.pick_label || spec.pick.replace(/_label$/, "").replace(/_/g, " ")) + ":", pickBox);
        vals.forEach((v) => {
          const b = h("button", "seg", shortLabel(v), pickBox);
          b.type = "button";
          b.title = String(v);
          b.setAttribute("aria-pressed", v === cur ? "true" : "false");
          b.addEventListener("click", () => { state.pick[spec.id] = v; redraw(); [...pickBox.querySelectorAll(".seg")].forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false")); });
        });
      }
    }
    if (!pickBox.children.length) pickBox.remove();
    const legendBox = h("div", null, null, card);
    const body = h("div", "panels", null, card);
    const lstate = state.legend[spec.id] || (state.legend[spec.id] = { hidden: new Set() });
    let lastW = 0;
    function redraw(noAnim) {
      rows = spec.pick ? listed().filter((r) => r[spec.pick] === state.pick[spec.id]) : listed();
      clear(body); clear(legendBox);
      card.querySelectorAll(".zero-note").forEach((n) => n.remove());
      const names = seriesNames(spec, rows);
      const toggle = ["line", "scatter"].includes(spec.type);
      if (names.length > 1) C.legend(legendBox, names, ctx, lstate, toggle ? () => redraw(true) : null, spec.type === "line" ? "line" : spec.type === "bar" ? "bar" : "dot");
      const prev = C.animation();
      if (noAnim) C.setAnimation(false);
      try {
        drawBody(body, spec, rows, lstate);
      } finally { C.setAnimation(prev); }
      lastW = body.clientWidth;
    }
    redraw();
    let closeData = () => {};
    if (fold) foldNote(card, fold, all.filter((r) => r[fold.field]).length, (on) => { unfolded = on; closeData(); redraw(true); });
    if (spec.bands && !damageRanges(spec, rows).length) h("p", "card-note", "Damaged-data periods are not shaded: no prep manifest with their steps is among the loaded files.", card);
    if (spec.expect) {
      const have = all.some((r) => matchOne(r[spec.expect.field], spec.expect.value));
      if (!have && spec.pending) { const p = h("div", "pending", null, card); h("b", null, "Not run yet. ", p); p.appendChild(document.createTextNode(spec.pending)); }
    }
    if (spec.takeaway && factsPresent(textFacts(spec.takeaway))) richText(h("p", "takeaway", null, card), spec.takeaway);
    if (spec.caveat) richText(h("p", "card-caveat", null, card), spec.caveat);
    if (!opt.present) {
      const act = h("div", "card-actions", null, card);
      const tb = h("button", "btn small", "Show data", act);
      tb.type = "button";
      tb.setAttribute("aria-expanded", "false");
      let tbl = null;
      const cols = () => specCols(spec, all).map((c) => c[0] === "_source" ? ["_source", "file"] : c);
      const withSrc = () => listed().map((r) => Object.assign({ _source: rowSource(r) }, r));
      closeData = () => { if (tbl) tb.click(); };
      tb.addEventListener("click", () => {
        if (tbl) { tbl.remove(); tbl = null; tb.textContent = "Show data"; tb.setAttribute("aria-expanded", "false"); return; }
        tbl = dataTable(card, withSrc(), cols());
        card.insertBefore(tbl, act.nextSibling);
        tb.textContent = "Hide data"; tb.setAttribute("aria-expanded", "true");
      });
      const cb = h("button", "btn small", "CSV", act);
      cb.type = "button";
      cb.title = "Download the rows behind this chart";
      cb.addEventListener("click", () => download(spec.id + ".csv", csvOf(withSrc(), cols())));
      const srcs = uniq(all.map(rowSource).filter(Boolean));
      const s = h("span", "src", `${all.length} row${all.length === 1 ? "" : "s"} from ${srcs.length} file${srcs.length === 1 ? "" : "s"}`, act);
      C.hover(s, () => ({ title: "Raw files behind this chart", extra: srcs.slice(0, 10).map((p) => ["", p]).concat(srcs.length > 10 ? [["", `and ${srcs.length - 10} more`]] : []) }));
    }
    // re-draw when the card changes width (window resize, theme of layout)
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(debounce(() => { if (Math.abs(body.clientWidth - lastW) > 24) redraw(true); }, 150));
      ro.observe(body);
      state.observers.push(ro);
    }
    return card;
  }

  function panelWidth(panel) { return Math.max(280, Math.floor(panel.getBoundingClientRect().width || panel.parentNode.getBoundingClientRect().width || 520)); }

  function drawBody(body, spec, rows, lstate) {
    if (spec.type === "checks") return drawChecks(body, spec, rows);
    if (spec.type === "hypotheses") return drawHypotheses(body, spec, rows);
    if (spec.type === "table") {
      body.classList.remove("panels");
      let rs = rows.slice();
      if (spec.sort) rs.sort((a, b) => { for (const k of spec.sort) { const x = a[k], y = b[k]; if (x !== y) return isNum(x) && isNum(y) ? x - y : String(x).localeCompare(String(y), "en", { numeric: true }); } return 0; });
      return dataTable(body, rs, spec.columns || autoCols(rs));
    }
    let groups = spec.facet ? facetOrder(spec, rows).map((v) => [v, rows.filter((r) => r[spec.facet] === v)]) : [[null, rows]];
    groups = groups.filter(([, rs]) => rs.length);
    const zero = spec.facet ? groups.filter(([, rs]) => allZero(spec, rs)) : [];
    groups = groups.filter((g) => !zero.includes(g));
    if (groups.length > 1) body.classList.add("multi");
    const fn = { dot_ci: C.dotCI, bar: C.bars, line: C.lines, scatter: C.scatter, heatmap: C.heatmap, segments: C.segments }[spec.type];
    if (!fn) { h("p", "muted", `unknown chart type "${spec.type}"`, body); return; }
    // create every panel first so the grid has its final columns, then measure each one and draw
    const made = groups.map(([v, rs]) => {
      const panel = h("div", "panel", null, body);
      if (v !== null) {
        const ph = h("div", "panel-h", String(v), panel);
        if (spec.facet_sub) h("span", null, tpl(spec.facet_sub, rs[0]), ph);
      }
      return [panel, rs];
    });
    made.forEach(([panel, rs]) => fn(panel, panelSpec(spec, rs), rs, ctx, panelWidth(panel), lstate));
    if (zero.length) {
      // after the grid, not in it: a row spanning the grid would keep a second column open and shrink the drawn panels
      const names = zero.map(([v, rs]) => String(v) + (spec.facet_sub ? ` (${tpl(spec.facet_sub, rs[0])})` : ""));
      body.after(h("p", "card-note zero-note", `Not drawn because every value is zero: ${names.join("; ")}.`));
    }
  }

  function drawChecks(body, spec, rows) {
    body.classList.remove("panels");
    const passed = rows.filter((r) => r.ok === true).length;
    const top = h("p", "sub", null, body);
    h("b", null, `${passed} of ${rows.length} passed`, top);
    const meta = rows[0] || {};
    top.appendChild(document.createTextNode(` · ${[meta.run, meta.hardware && meta.hardware !== "unknown" ? meta.hardware : null, meta.evidence, meta.seed !== undefined ? "seed " + meta.seed : null].filter(Boolean).join(" · ")}`));
    const box = h("div", "checks", null, body);
    rows.forEach((r, i) => {
      const c = h("div", "check", null, box);
      const ic = h("span", "ic " + (r.ok ? "pass" : "fail"), r.ok ? "✓" : "✗", c);
      ic.setAttribute("aria-label", r.ok ? "passed" : "failed");
      const t = h("div", null, null, c);
      h("b", null, `${r.check} · ${r.what}`, t);
      h("span", null, r.detail || "", t);
      if (C.animation()) { c.classList.add("it-pop"); c.style.animationDelay = i * 40 + "ms"; }
    });
  }

  function perSeedText(ps) {
    if (!ps) return "";
    const list = Array.isArray(ps) ? ps : Object.entries(ps).map(([k, v]) => Object.assign({ seed: k }, v));
    return list.map((o) => {
      const bits = Object.entries(o).filter(([k]) => k !== "seed").map(([k, v]) => {
        if (!isNum(v)) return `${k.replace(/_/g, " ")} ${fmt(v)}`;
        if (/points|_pts$/.test(k)) return `${k.replace(/_points|_pts/, "").replace(/_/g, " ")} ${fmt(v / 100, "pts")}`;
        if (v >= 0 && v <= 1 && !Number.isInteger(v)) return `${k.replace(/_/g, " ")} ${fmt(v, "pct1")}`;
        return `${k.replace(/_/g, " ")} ${fmt(v)}`;
      });
      return `seed ${o.seed}: ${bits.join(", ")}`;
    }).join(" | ");
  }
  function drawHypotheses(body, spec, rows) {
    body.classList.remove("panels");
    const box = h("div", "hyp", null, body);
    rows.forEach((r) => {
      const row = h("div", "hyp-row", null, box);
      h("div", "id", r.id, row);
      const mid = h("div", null, null, row);
      h("div", "crit", r.criterion, mid);
      const ps = perSeedText(r.per_seed);
      if (ps) h("div", "seeds", ps, mid);
      h("span", "verdict " + (r.holds ? "holds" : "fails"), r.holds ? "HOLDS" : "DOES NOT HOLD", row);
    });
  }

  // lazy: draw a card when it scrolls into view (so its animation is seen), and only once
  function lazyCard(parent, spec, opt) {
    const holder = h("div", "card-holder", null, parent);
    holder.id = "hold-" + spec.id;
    const wide = spec.wide !== undefined ? spec.wide : (spec.hero || spec.facet || ["table", "hypotheses", "checks"].includes(spec.type));
    if (wide) holder.classList.add("wide");
    holder.className += " lazy";
    const draw = () => {
      if (holder.dataset.drawn) return;
      holder.dataset.drawn = "1";
      const card = renderCard(holder, spec, Object.assign({ wide: holder.classList.contains("wide") }, opt));
      holder.replaceWith(card);
      requestAnimationFrame(() => requestAnimationFrame(() => card.classList.add("in")));
    };
    if (!window.IntersectionObserver || !C.animation()) { draw(); return; }
    const io = new IntersectionObserver((ents) => { if (ents.some((e) => e.isIntersecting)) { io.disconnect(); draw(); } }, { rootMargin: "120px" });
    io.observe(holder);
    state.observers.push(io);
  }

  // ------------------------------------------------------------------ KPIs and insights
  function countUp(el, fid) {
    const f = B.facts[fid];
    const fm = f && f.format;
    const final = factText(fid);
    el.textContent = final;
    if (!C.animation() || !f || !isNum(f.value) || (isNum(f.lo) && f.lo !== f.hi) || fm === "kofn" && !isNum(f.k)) return;
    const target = fm === "kofn" ? f.k : f.value;
    if (target === 0) return;
    const t0 = performance.now(), ms = 900;
    const step = (now) => {
      const p = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - p, 3);
      el.textContent = p >= 1 ? final : fm === "kofn" ? `${Math.round(target * e)} of ${f.n}` : fmt(target * e, fm);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function renderKpis(parent, kpis) {
    const box = h("div", "kpis", null, parent);
    kpis.forEach((k) => {
      if (!B.facts[k.fact]) return;
      const a = h("a", "kpi " + (k.tone || ""), null, box);
      a.href = "#ch-" + (k.chapter || "");
      const v = h("div", "v", null, a);
      const vv = h("span", null, null, v);
      countUp(vv, k.fact);
      richText(h("div", "t", null, a), k.title);
      if (k.sub) richText(h("div", "s", null, a), k.sub);
      const ch = (REG.chapters || []).find((c) => c.id === k.chapter);
      if (ch) h("span", "tag", "§" + ch.n, a);
      C.hover(v, () => factTip(k.fact));
    });
    return box;
  }
  function insightEl(parent, ins) {
    if (!factsPresent(ins.needs)) return null;
    const d = h("div", "insight", null, parent);
    h("span", "kind " + (ins.kind || "finding"), { finding: "finding", negative: "negative result", method: "method", caveat: "caveat" }[ins.kind] || ins.kind, d);
    richText(d, ins.text);
    return d;
  }

  // ------------------------------------------------------------------ views
  function resetObservers() { state.observers.forEach((o) => o.disconnect()); state.observers = []; }

  function renderStory(main) {
    const hero = h("section", "hero", null, main);
    h("h1", null, REG.title || "Results", hero);
    if (REG.subtitle) h("p", "sub", REG.subtitle, hero);
    const meta = h("div", "meta", null, hero);
    const nRec = B.sources.filter((s) => s.extractor !== "generic table").length;
    h("span", null, `${B.files_seen} files read · ${nRec} recognised as results`, meta);
    h("span", null, `built ${B.generated_at.replace("T", " ").replace("Z", " UTC")}`, meta);
    h("span", null, EMBED ? "static snapshot (no server)" : `from ${B.roots.join(", ")}`, meta);
    if ((B.skipped || []).length) h("span", "muted", `${B.skipped.length} large folder${B.skipped.length > 1 ? "s" : ""} not read (see Sources)`, meta);
    if (B.warnings.length) { const w = h("span", null, `${B.warnings.length} reader warning${B.warnings.length > 1 ? "s" : ""} (see Sources)`, meta); w.className = "muted"; }
    renderKpis(hero, REG.kpis || []);
    const lv = REG.evidence_levels || [];
    if (lv.length) {
      const m = h("div", "method", null, hero);
      const d0 = h("div", null, null, m);
      h("b", null, "How to read this page", d0);
      d0.appendChild(document.createTextNode("Hover any number or mark for its exact value and the raw file it came from. Badges say how strong each result is."));
      lv.slice(0, 4).forEach((e) => { const d = h("div", null, null, m); h("b", null, e.id, d); d.appendChild(document.createTextNode(e.text)); });
    }
    (REG.chapters || []).forEach((ch) => {
      const sec = h("section", "chapter", null, main);
      sec.id = "ch-" + ch.id;
      const hd = h("header", null, null, sec);
      h("div", "n", String(ch.n), hd);
      const tt = h("div", null, null, hd);
      h("h2", null, ch.title, tt);
      if (ch.lede) h("p", "lede", ch.lede, tt);
      const ins = (REG.insights || []).filter((i) => i.chapter === ch.id);
      if (ins.length) { const box = h("div", "ch-insights", null, sec); ins.forEach((i) => insightEl(box, i)); }
      const charts = (REG.charts || []).filter((c) => c.chapter === ch.id);
      if (charts.length) {
        const grid = h("div", "grid", null, sec);
        charts.forEach((c) => lazyCard(grid, c));
        // a half-width card with no partner on its row takes the full row instead of leaving a hole
        const items = [...grid.children];
        let col = 0;
        items.forEach((el, i) => {
          if (el.classList.contains("wide")) { col = 0; return; }
          const next = items[i + 1];
          if (col === 0 && (!next || next.classList.contains("wide"))) { el.classList.add("wide"); el.dataset.lone = "1"; return; }
          col = (col + 1) % 2;
        });
      }
      if (ch.id === "coverage") renderCoverage(sec);
    });
    const nav = $("chap-nav");
    clear(nav);
    (REG.chapters || []).forEach((ch) => { const a = h("a", null, `${ch.n} ${ch.short || ch.title.split(/[?:-]/)[0].trim()}`, nav); a.href = "#ch-" + ch.id; a.dataset.ch = ch.id; a.title = ch.title; });
    if (window.IntersectionObserver) {
      const io = new IntersectionObserver((ents) => {
        ents.forEach((e) => { if (e.isIntersecting) [...nav.children].forEach((a) => a.classList.toggle("on", a.dataset.ch === e.target.id.slice(3))); });
      }, { rootMargin: "-30% 0px -60% 0px" });
      main.querySelectorAll(".chapter").forEach((s) => io.observe(s));
      state.observers.push(io);
    }
  }

  function renderCoverage(sec) {
    if ((REG.not_run || []).length) {
      h("div", "section-h", "Not run yet", sec);
      const box = h("div", "cover", null, sec);
      REG.not_run.forEach((x) => {
        const r = h("div", "cover-row", null, box);
        h("div", "st", x.status || "NOT RUN", r);
        const d = h("div", null, x.what, r);
        if (x.note) h("small", null, x.note, d);
      });
    }
    if ((REG.not_claimable || []).length) {
      h("div", "section-h", "In the repository but not claimed as results", sec);
      const box = h("div", "cover", null, sec);
      REG.not_claimable.forEach((x) => {
        const r = h("div", "cover-row", null, box);
        h("div", "st nc", "NOT CLAIMED", r);
        const d = h("div", null, x.what, r);
        h("small", null, `${x.why} (${x.where})`, d);
      });
    }
  }

  function renderRuns(main) {
    const hero = h("section", "hero", null, main);
    h("h1", null, "Every run, in one place", hero);
    h("p", "sub", "Each table lists the runs a study produced, read from the raw files. Sort by any column; the CSV button exports the full table.", hero);
    const cat = REG.catalog || [];
    // what-was-run matrix
    const summary = [];
    cat.forEach((c) => {
      const rs = applyFilters(select(table(c.table).rows, c.where));
      if (!rs.length) return;
      const by = {};
      rs.forEach((r) => {
        const k = [r.dataset || "–", r.model_label || "–"].join("|");
        (by[k] = by[k] || []).push(r);
      });
      Object.entries(by).forEach(([k, grp]) => {
        const [ds, ml] = k.split("|");
        summary.push({ study: c.title, dataset: ds, model: ml, rows: grp.length,
          seeds: uniq(grp.map((r) => r.seed).filter((v) => v !== undefined && v !== null)).length || null,
          hardware: uniq(grp.map((r) => r.hardware).filter((v) => v && v !== "unknown")).join(", ") || (c.hardware || ""),
          evidence: uniq(grp.map((r) => r.evidence).filter(Boolean)).join(", ") || (c.evidence || ""),
          files: uniq(grp.map(rowSource).filter(Boolean)).length });
      });
    });
    if (summary.length) {
      const card = h("article", "card wide in", null, main);
      h("h3", null, "What was run", card);
      h("p", "sub", "One line per study, dataset and model. Seeds = distinct training seeds; rows = runs, cycles or checks, depending on the study.", card);
      dataTable(card, summary, [["study", "study"], ["dataset", "dataset"], ["model", "model"], ["rows", "rows"], ["seeds", "seeds"], ["hardware", "GPU"], ["evidence", "evidence"], ["files", "files"]]);
    }
    cat.forEach((c) => {
      const every = applyFilters(select(table(c.table).rows, c.where)).map((r) => Object.assign({ file: rowSource(r) }, r));
      const fold = c.fold && every.some((r) => r[c.fold.field]) ? c.fold : null;
      let rs = fold ? every.filter((r) => !r[fold.field]) : every;
      const card = h("article", "card wide in", null, main);
      card.id = "runs-" + c.table;
      const head = h("div", "head", null, card);
      h("h3", null, `${c.title} · ${rs.length}`, head);
      if (c.evidence) h("span", "badge", c.evidence, head);
      if (c.subtitle) h("p", "sub", c.subtitle, card);
      if (!rs.length) { h("div", "pending", c.pending || "No rows in the loaded files.", card); return; }
      const bar = h("div", "toolbar", null, card);
      const lab = h("label", null, "search", bar);
      const q = h("input", null, null, lab);
      q.type = "search";
      q.placeholder = "filter rows…";
      const cols = (c.columns || autoCols(rs)).concat(c.columns && !c.columns.some((x) => x[0] === "file") ? [["file", "file"]] : []);
      const dl = h("button", "btn small", "CSV", bar);
      dl.type = "button";
      let tbl = dataTable(card, rs, cols);
      let shown = rs;
      dl.addEventListener("click", () => download(c.table + ".csv", csvOf(shown, cols)));
      const search = () => {
        const s = q.value.trim().toLowerCase();
        shown = s ? rs.filter((r) => cols.some(([k]) => String(r[k] === undefined || r[k] === null ? "" : r[k]).toLowerCase().includes(s))) : rs;
        const nt = dataTable(card, shown, cols);
        tbl.replaceWith(nt); tbl = nt;
      };
      q.addEventListener("input", debounce(search, 150));
      if (fold) foldNote(card, fold, every.length - rs.length, (on) => { rs = on ? every : every.filter((r) => !r[fold.field]); search(); });
    });
  }

  // ------------------------------------------------------------------ explore: any table, any columns (new metrics need no code)
  function colInfo(t) { return (t.columns || []); }
  function guessFormat(rows, k) {
    const vs = rows.map((r) => r[k]).filter(isNum);
    if (!vs.length) return "num";
    if (vs.every((v) => v >= 0 && v <= 1) && /acc|rate|share|f1|frac|ratio_|_pct|precision|recall|coverage|exact|pass/i.test(k)) return "pct1";
    if (vs.every((v) => Number.isInteger(v))) return "int";
    return "num";
  }
  function renderExplore(main) {
    const hero = h("section", "hero", null, main);
    h("h1", null, "Explore any result table", hero);
    h("p", "sub", "Every file the loader read is here, including files it does not recognise (any CSV, Excel sheet, JSON or JSONL). Pick a table and two columns; the chart type follows the column types. New metrics appear here with no code change; to give one a permanent chart, add an entry to results_registry.yaml.", hero);
    const names = Object.keys(B.tables).filter((n) => B.tables[n].rows.length);
    const rec = names.filter((n) => !B.tables[n].generic).sort();
    const gen = names.filter((n) => B.tables[n].generic && (state.showHiddenFiles || !B.tables[n].hidden)).sort();
    const nHidden = names.filter((n) => B.tables[n].generic && B.tables[n].hidden).length;
    if (!state.exploreTable || !B.tables[state.exploreTable]) state.exploreTable = rec[0] || gen[0];
    const card = h("article", "card wide in", null, main);
    const bar = h("div", "toolbar", null, card);
    const lt = h("label", null, "table", bar);
    const sel = h("select", "wide", null, lt);
    [["Recognised results", rec], ["Other files", gen]].forEach(([lab, list]) => {
      if (!list.length) return;
      const og = h("optgroup", null, null, sel);
      og.label = lab;
      list.forEach((n) => { const o = h("option", null, `${n} (${B.tables[n].rows.length} rows)`, og); o.value = n; if (n === state.exploreTable) o.selected = true; });
    });
    sel.addEventListener("change", () => { state.exploreTable = sel.value; state.explore = {}; rerenderView(); });
    if (nHidden) {
      const hb = h("button", "btn small", state.showHiddenFiles ? `hide ${nHidden} per-run telemetry files` : `show ${nHidden} per-run telemetry files`, bar);
      hb.type = "button";
      hb.addEventListener("click", () => { state.showHiddenFiles = !state.showHiddenFiles; rerenderView(); });
    }
    const t = B.tables[state.exploreTable];
    if (!t) { h("p", "muted", "No tables loaded.", card); return; }
    const rows = applyFilters(t.rows);
    const cols = colInfo(t);
    const numCols = cols.filter((c) => c.type === "number").map((c) => c.name);
    const anyCols = cols.filter((c) => c.type !== "object" && c.type !== "empty").map((c) => c.name);
    const catCols = cols.filter((c) => (c.type === "string" || c.type === "bool") && c.distinct <= 40).map((c) => c.name);
    const ex = state.explore;
    if (!ex.x || !anyCols.includes(ex.x)) ex.x = cols.find((c) => c.type === "date") ? cols.find((c) => c.type === "date").name : (numCols.find((c) => /step|year|epoch|time|round|corruption|margin|n$/i.test(c)) || catCols[0] || numCols[0]);
    if (!ex.y || !numCols.includes(ex.y)) ex.y = numCols.find((c) => c !== ex.x && !/seed|^n$|step|_lo$|_hi$/.test(c)) || numCols.find((c) => c !== ex.x);
    const multi = catCols.filter((c) => { const ci = cols.find((x) => x.name === c); return ci && ci.distinct >= 2 && ci.distinct <= 12 && c !== ex.x; });
    if (ex.color === undefined) ex.color = multi.find((c) => /arm|system|series|variant|metric|kind|model|dataset|label|trained|probe|seed/.test(c)) || multi[0] || "";
    const mk = (label, key, opts, allowNone) => {
      const l = h("label", null, label, bar);
      const s = h("select", null, null, l);
      if (allowNone) { const o = h("option", null, "(none)", s); o.value = ""; }
      opts.forEach((n) => { const o = h("option", null, n, s); o.value = n; if (n === ex[key]) o.selected = true; });
      s.addEventListener("change", () => { ex[key] = s.value; drawExplore(); });
    };
    mk("x", "x", anyCols);
    mk("y (number)", "y", numCols);
    mk("colour", "color", catCols, true);
    const lk = h("label", null, "chart", bar);
    const ks = h("select", null, null, lk);
    ["auto", "scatter", "line", "bar"].forEach((n) => { const o = h("option", null, n, ks); if ((ex.kind || "auto") === n) o.selected = true; });
    ks.addEventListener("change", () => { ex.kind = ks.value; drawExplore(); });
    const out = h("div", null, null, card);
    function drawExplore() {
      clear(out);
      if (!ex.y || !ex.x) { h("p", "muted", "This table has no numeric column to plot; its rows are below.", out); return; }
      const xcol = cols.find((c) => c.name === ex.x) || {};
      let kind = ex.kind && ex.kind !== "auto" ? ex.kind : null;
      if (!kind) {
        if (xcol.type === "string" || xcol.type === "bool") kind = "bar";
        else {
          const groups = uniq(rows.map((r) => (ex.color ? r[ex.color] : 1)));
          const dup = groups.some((g) => { const xs = rows.filter((r) => (ex.color ? r[ex.color] : 1) === g).map((r) => r[ex.x]); return uniq(xs).length < xs.length; });
          kind = xcol.type === "date" || /step|year|epoch|time|round/i.test(ex.x) ? (dup ? "scatter" : "line") : "scatter";
        }
      }
      const yf = guessFormat(rows, ex.y), xf = xcol.type === "date" ? "date" : xcol.type === "number" ? (/year/i.test(ex.x) ? "year" : guessFormat(rows, ex.x)) : null;
      const spec = { id: "explore", title: `${ex.y} by ${ex.x}`, x: ex.x, y: ex.y, x_label: ex.x, y_label: ex.y, x_format: xf || "num", y_format: yf };
      const panel = h("div", "panel", null, out);
      const lst = state.legend.explore || (state.legend.explore = { hidden: new Set() });
      if (kind === "bar") {
        // one bar per category (mean when a category has several rows), sorted, with min-max whiskers
        const groupKey = (r) => String(r[ex.x]) + (ex.color ? " · " + r[ex.color] : "");
        const agg = {};
        rows.forEach((r) => { if (!isNum(r[ex.y])) return; const k = groupKey(r); (agg[k] = agg[k] || { cat: k, vals: [], file: rowSource(r) }).vals.push(r[ex.y]); });
        let bars = Object.values(agg).map((a) => ({ cat: a.cat, v: a.vals.reduce((s, x) => s + x, 0) / a.vals.length, n: a.vals.length, lo: a.vals.length > 1 ? Math.min(...a.vals) : null, hi: a.vals.length > 1 ? Math.max(...a.vals) : null, file: a.file }));
        bars.sort((a, b) => b.v - a.v);
        const capped = bars.length > 40;
        bars = bars.slice(0, 40);
        const many = bars.some((b) => b.n > 1);
        Object.assign(spec, { y: "cat", x: "v", lo: "lo", hi: "hi", x_format: yf, x_domain: "zero", x_label: many ? `${ex.y} (mean; whiskers = min to max)` : ex.y, color_value: "Fine-tuned (LoRA)", tooltip: [["n", "rows", "int"]] });
        C.bars(panel, spec, bars, ctx, panelWidth(panel));
        if (capped) h("p", "muted", "Showing the 40 largest categories.", out);
      } else {
        Object.assign(spec, { series_field: ex.color || null, color: ex.color || null, color_value: ex.color ? null : "Fine-tuned (LoRA)", x_domain: "auto", y_domain: "auto" });
        const names = ex.color ? uniq(rows.map((r) => String(r[ex.color]))) : [];
        if (names.length > 1) C.legend(out.insertBefore(h("div"), panel), names, ctx, lst, () => drawExplore(), kind === "line" ? "line" : "dot");
        const capped = rows.length > 5000 ? rows.slice(0, 5000) : rows;
        (kind === "line" ? C.lines : C.scatter)(panel, spec, capped, ctx, panelWidth(panel), lst);
        if (rows.length > 5000) h("p", "muted", "Showing the first 5,000 rows.", out);
      }
    }
    drawExplore();
    h("div", "section-h", `Columns of ${state.exploreTable}`, card);
    const cg = h("div", "colgrid", null, card);
    cols.forEach((c) => {
      const d = h("div", "colcard", null, cg);
      h("b", null, c.name, d);
      const bits = [c.type];
      if (c.type === "number") { const f = /year/i.test(c.name) ? "year" : undefined; bits.push(`${fmt(c.min, f)} to ${fmt(c.max, f)}`); }
      if (c.distinct !== undefined) bits.push(`${c.distinct} distinct`);
      if (c.missing) bits.push(`${c.missing} missing`);
      h("span", null, bits.join(" · "), d);
    });
    h("div", "section-h", "Rows", card);
    const tcols = autoCols(rows);
    const dl = h("button", "btn small", "Download CSV", card);
    dl.type = "button";
    dl.addEventListener("click", () => download(state.exploreTable.replace(/[^\w.-]+/g, "_") + ".csv", csvOf(rows, tcols)));
    dataTable(card, rows, tcols, { limit: 500 });
  }

  // ------------------------------------------------------------------ sources + loading more data
  function sizeText(bytes) {
    return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.ceil(bytes / 1e3)} KB`;
  }
  function renderSources(main) {
    const hero = h("section", "hero", null, main);
    h("h1", null, "Where every number comes from", hero);
    h("p", "sub", "Every file read, which reader recognised it, its size and a content hash. Charts and headline numbers are computed from these files each time the page loads; nothing is typed in by hand.", hero);
    const card = h("article", "card wide in", null, main);
    h("h3", null, "Load results", card);
    const drop = h("div", "drop", null, card);
    h("p", null, SERVER ? "Drop files anywhere on the page, or use Add files: zip archives (nested zips too), CSV/TSV, Excel (.xlsx), JSON, JSONL and Parquet. They are copied next to the service's data and read with the rest." : "This is a static snapshot. Drop CSV, JSON or JSONL files to explore them here; zip, Excel and Parquet need the local service (`infinitune ui --results <folder>`).", drop);
    if (SERVER) {
      const bar = h("div", "toolbar", null, card);
      const l = h("label", null, "add a folder or file on this computer", bar);
      const inp = h("input", null, null, l);
      inp.type = "text";
      inp.placeholder = "C:\\runs\\colab_results  or  /home/me/results.zip";
      inp.size = 48;
      const go = h("button", "btn", "Add folder", bar);
      go.type = "button";
      go.addEventListener("click", async () => {
        try { await api("/api/results/folder", { method: "POST", body: JSON.stringify({ path: inp.value }) }); toast("Folder added"); await reload(true); }
        catch (e) { toast(e.message, true); }
      });
      const rs = h("button", "btn", "Forget uploads", bar);
      rs.type = "button";
      rs.addEventListener("click", async () => { try { await api("/api/results/reset", { method: "POST", body: "{}" }); toast("Back to the original folders"); await reload(true); } catch (e) { toast(e.message, true); } });
    }
    const dl = h("button", "btn small", "Download the whole data bundle (JSON)", card);
    dl.type = "button";
    dl.addEventListener("click", () => download("infinitune_results.json", JSON.stringify(B, null, 1), "application/json"));

    const s = h("article", "card wide in", null, main);
    h("h3", null, `${B.sources.length} files used · ${B.files_seen} files seen`, s);
    h("p", "sub", `Folders: ${B.roots.join(", ") || "(none)"} · fingerprint ${B.fingerprint} · built ${B.generated_at}`, s);
    if ((B.skipped || []).length) {
      h("div", "section-h", "Folders not read by default", s);
      const ul = h("ul", "srclist skipped", null, s);
      B.skipped.forEach((k) => {
        const li = h("li", null, null, ul);
        h("b", null, k.folder, li);
        li.appendChild(document.createTextNode(`: ${fmt(k.files, "int")} file${k.files === 1 ? "" : "s"}, ${sizeText(k.bytes)}. To include it, add that folder by its own path (Add folder above), or start with `));
        h("code", null, k.include, li);
      });
    }
    if (B.warnings.length) {
      h("div", "section-h", "Reader warnings", s);
      const ul = h("ul", "warn-list", null, s);
      B.warnings.forEach((w) => h("li", null, w, ul));
    }
    const skipped = (REG.insights || []).filter((i) => !factsPresent(i.needs));
    const missingFacts = Object.keys(REG.facts || {}).filter((f) => !B.facts[f]);
    if (skipped.length || missingFacts.length) {
      h("div", "section-h", "Not shown because the files for them were not found", s);
      const ul = h("ul", "srclist", null, s);
      skipped.forEach((i) => h("li", null, `insight ${i.id} (needs ${i.needs.filter((n) => !B.facts[n]).join(", ")})`, ul));
      missingFacts.forEach((f) => h("li", null, `headline number ${f}: ${(REG.facts[f] || {}).label || ""}`, ul));
    }
    h("div", "section-h", "Files", s);
    const rows = B.sources.map((x, i) => Object.assign({ i }, x));
    dataTable(s, rows, [["path", "file"], ["extractor", "read as"], ["bytes", "bytes", "int"], ["sha256", "sha-256 (first 16)"], ["origin", "origin"]], { limit: 2000 });
  }

  // ------------------------------------------------------------------ present mode: a 2-minute walk-through
  function slides() {
    const out = [];
    out.push({ kind: "title" });
    (REG.chapters || []).forEach((ch) => {
      const hero = (REG.charts || []).filter((c) => c.chapter === ch.id && c.hero);
      const ins = (REG.insights || []).filter((i) => i.chapter === ch.id && factsPresent(i.needs));
      if (!hero.length && !ins.length) return;
      if (ch.id === "coverage") return;
      hero.forEach((c, j) => { if (chartRows(c).length) out.push({ kind: "chart", ch, chart: c, insight: j === 0 ? ins[0] : ins[j] || null }); });
      if (!hero.length && ins.length) out.push({ kind: "text", ch, insights: ins });
    });
    out.push({ kind: "coverage" });
    return out;
  }
  function present() {
    const list = slides();
    let i = 0, dirBack = false;
    const budget = REG.present_seconds || PRESENT_SECONDS_DEFAULT;
    const t0 = Date.now();
    const root = h("div", "present", null, document.body);
    root.setAttribute("role", "dialog");
    root.setAttribute("aria-label", "presentation");
    const bar = h("div", "bar", null, root);
    const count = h("span", null, "", bar);
    const prog = h("div", "prog", null, bar);
    const pi = h("i", null, null, prog);
    const timer = h("span", "timer", "", bar);
    const close = h("button", "btn small", "Esc", bar);
    close.type = "button";
    const stage = h("div", null, null, root);
    stage.className = "slide-stage";
    const nav = h("div", "nav", null, root);
    const prev = h("button", "btn", "← Back", nav); prev.type = "button";
    const next = h("button", "btn primary", "Next →", nav); next.type = "button";
    document.body.style.overflow = "hidden";
    function show() {
      clear(stage);
      const s = list[i];
      const sl = h("div", "slide" + (dirBack ? " back" : ""), null, stage);
      count.textContent = `${i + 1} / ${list.length}`;
      pi.style.width = ((i + 1) / list.length) * 100 + "%";
      if (s.kind === "title") {
        h("h2", null, REG.title, sl);
        h("p", "say", REG.present_intro || REG.subtitle || "", sl);
        renderKpis(sl, (REG.kpis || []).slice(0, REG.present_kpis || 8));
      } else if (s.kind === "chart") {
        h("h2", null, `${s.ch.n}. ${s.ch.title}`, sl);
        if (s.insight) richText(h("p", "say", null, sl), s.insight.text);
        const ks = (REG.kpis || []).filter((k) => k.chapter === s.ch.id);
        if (ks.length && !s.insight) renderKpis(sl, ks);
        renderCard(sl, s.chart, { present: true }).classList.add("in");
      } else if (s.kind === "text") {
        h("h2", null, `${s.ch.n}. ${s.ch.title}`, sl);
        s.insights.forEach((x) => insightEl(sl, x));
      } else {
        h("h2", null, "What is not claimed", sl);
        const sc = (REG.insights || []).find((x) => x.chapter === "coverage");
        if (sc) richText(h("p", "say", null, sl), sc.text);
        renderCoverage(sl);
      }
      prev.disabled = i === 0;
      next.textContent = i === list.length - 1 ? "Finish" : "Next →";
    }
    function go(d) {
      if (i + d < 0) return;
      if (i + d >= list.length) { end(); return; }
      dirBack = d < 0; i += d; show();
    }
    function tick() {
      const left = budget - Math.round((Date.now() - t0) / 1000);
      const a = Math.abs(left);
      timer.textContent = (left < 0 ? "+" : "") + Math.floor(a / 60) + ":" + String(a % 60).padStart(2, "0");
      timer.classList.toggle("over", left < 0);
    }
    const iv = setInterval(tick, 500);
    tick();
    function key(e) {
      if (["ArrowRight", "PageDown", " ", "Enter"].includes(e.key)) { e.preventDefault(); go(1); }
      else if (["ArrowLeft", "PageUp", "Backspace"].includes(e.key)) { e.preventDefault(); go(-1); }
      else if (e.key === "Escape") end();
    }
    function end() { clearInterval(iv); document.removeEventListener("keydown", key); root.remove(); document.body.style.overflow = ""; C.hideTip(); }
    document.addEventListener("keydown", key);
    prev.addEventListener("click", () => go(-1));
    next.addEventListener("click", () => go(1));
    close.addEventListener("click", end);
    show();
    next.focus();
  }

  // ------------------------------------------------------------------ view switching
  function rerenderView() {
    resetObservers();
    C.hideTip();
    const main = $("main");
    const y = window.scrollY;
    clear(main);
    $("chap-nav").hidden = state.view !== "story";
    if (state.view === "story") renderStory(main);
    else if (state.view === "runs") renderRuns(main);
    else if (state.view === "explore") renderExplore(main);
    else renderSources(main);
    if (state.keepScroll) { window.scrollTo(0, y); state.keepScroll = false; }
  }
  function setView(v) {
    state.view = v;
    document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", t.dataset.view === v ? "true" : "false"));
    rerenderView();
    window.scrollTo(0, 0);
  }

  // ------------------------------------------------------------------ data loading, live reload, uploads
  async function api(path, opts) {
    const res = await fetch(path, Object.assign({ credentials: "same-origin", headers: { "Content-Type": "application/json" } }, opts || {}));
    let body = null;
    try { body = await res.json(); } catch (_) { body = null; }
    if (!res.ok) {
      const e = new Error((body && body.error && body.error.message) || res.statusText || "request failed");
      e.status = res.status;
      throw e;
    }
    return body;
  }
  function accept(bundle) {
    B = bundle;
    REG = bundle.registry || {};
    state.clientFiles.forEach((f) => addClientTable(f.name, f.rows, f.bytes));
    renderFilters();
  }
  async function reload(keepScroll) {
    const b = await api("/api/results?full=1");
    state.fp = b.fingerprint;
    accept(b);
    state.keepScroll = !!keepScroll;
    rerenderView();
  }
  async function poll() {
    if (!state.live || document.hidden) return;
    try {
      const r = await api("/api/results/fingerprint");
      if (state.fp && r.fingerprint !== state.fp) {
        const before = B.sources.length;
        await reload(true);
        toast(`Results updated: ${B.sources.length} files used (was ${before}).`);
      }
    } catch (e) { if (e.status === 401) { state.live = false; syncLive(); } }
  }
  function syncLive() {
    $("live-btn").setAttribute("aria-pressed", state.live ? "true" : "false");
    $("live-dot").classList.toggle("on", state.live);
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    if (state.live) state.timer = setInterval(poll, 4000);
  }

  // client-side reading (static snapshot): CSV/TSV/JSON/JSONL become generic tables
  function parseDelimited(text) {
    const lines = text.replace(/\r\n?/g, "\n").split("\n").filter((l) => l.trim().length);
    if (!lines.length) return [];
    const first = lines[0];
    const delim = [",", "\t", ";", "|"].sort((a, b) => first.split(b).length - first.split(a).length)[0];
    const split = (line) => {
      const out = []; let cur = "", q = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (q) { if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
        else if (ch === '"') q = true; else if (ch === delim) { out.push(cur); cur = ""; } else cur += ch;
      }
      out.push(cur);
      return out;
    };
    const head = split(first).map((x) => x.trim());
    const coerce = (v) => { const t = v.trim(); if (t === "") return null; if (/^(true|false)$/i.test(t)) return /^t/i.test(t); const n = Number(t.replace(/%$/, "")); if (isFinite(n) && /^[-+]?[\d.]+(e[-+]?\d+)?%?$/i.test(t)) return t.endsWith("%") ? n / 100 : n; return t; };
    return lines.slice(1).map((l) => { const v = split(l); const o = {}; head.forEach((k, i) => { o[k || "col" + (i + 1)] = coerce(v[i] === undefined ? "" : v[i]); }); return o; });
  }
  function flatten(o, pre, out) {
    out = out || {};
    Object.entries(o || {}).forEach(([k, v]) => { const kk = pre ? pre + "." + k : k; if (v && typeof v === "object" && !Array.isArray(v)) flatten(v, kk, out); else out[kk] = v; });
    return out;
  }
  function describe(rows) {
    const names = uniq(rows.slice(0, 2000).flatMap((r) => Object.keys(r)));
    return names.map((n) => {
      const vs = rows.map((r) => r[n]).filter((v) => v !== null && v !== undefined && v !== "");
      const t = !vs.length ? "empty" : vs.every((v) => typeof v === "boolean") ? "bool" : vs.every(isNum) ? "number" : vs.some((v) => typeof v === "object") ? "object" : "string";
      const c = { name: n, type: t, missing: rows.length - vs.length };
      if (t === "number") { c.min = Math.min(...vs); c.max = Math.max(...vs); }
      if (t === "string" || t === "bool") c.distinct = uniq(vs.map(String)).length;
      return c;
    });
  }
  function addClientTable(name, rows, bytes) {
    const key = "file: " + name + " (added in browser)";
    const src = B.sources.length;
    B.sources.push({ path: name, bytes, sha256: "", extractor: "generic table", origin: "browser" });
    rows.forEach((r) => { r._src = src; });
    B.tables[key] = { rows, columns: describe(rows), generic: true };
    return key;
  }
  async function readClientFile(file) {
    const ext = file.name.toLowerCase().split(".").pop();
    if (!["csv", "tsv", "txt", "json", "jsonl", "ndjson"].includes(ext)) throw new Error(`${file.name}: zip, Excel and Parquet need the local service (infinitune ui --results <folder>)`);
    const text = await file.text();
    let rows;
    if (ext === "json") {
      const d = JSON.parse(text);
      const arr = Array.isArray(d) ? d : Object.values(d).find((v) => Array.isArray(v) && v.length && typeof v[0] === "object") || [d];
      rows = arr.map((x) => (x && typeof x === "object" ? flatten(x) : { value: x }));
    } else if (ext === "jsonl" || ext === "ndjson") {
      rows = text.split(/\r?\n/).filter((l) => l.trim()).map((l) => flatten(JSON.parse(l)));
    } else rows = parseDelimited(text);
    if (!rows.length) throw new Error(`${file.name}: no rows`);
    state.clientFiles.push({ name: file.name, rows, bytes: file.size });
    return addClientTable(file.name, rows, file.size);
  }
  async function handleFiles(files) {
    files = [...files];
    if (!files.length) return;
    if (SERVER) {
      let ok = 0;
      for (const f of files) {
        try {
          const res = await fetch("/api/results/upload?filename=" + encodeURIComponent(f.name), { method: "POST", credentials: "same-origin", body: f, headers: { "Content-Type": "application/octet-stream" } });
          if (!res.ok) { let m = res.statusText; try { m = (await res.json()).error.message; } catch (_) { /* keep status text */ } throw new Error(`${f.name}: ${m}`); }
          ok++;
        } catch (e) { toast(e.message, true); }
      }
      if (ok) { toast(`${ok} file${ok > 1 ? "s" : ""} added; re-reading results…`); await reload(true); }
      return;
    }
    let last = null;
    for (const f of files) { try { last = await readClientFile(f); } catch (e) { toast(e.message, true); } }
    if (last) { state.exploreTable = last; state.explore = {}; toast(`${files.length} file${files.length > 1 ? "s" : ""} added to Explore`); setView("explore"); }
  }

  // ------------------------------------------------------------------ boot
  function theme(t) {
    document.documentElement.dataset.theme = t;
    $("theme-btn").textContent = t === "dark" ? "Light" : "Dark";
    try { localStorage.setItem("it-theme", t); } catch (_) { /* storage blocked: the theme just is not remembered */ }
  }
  function fatal(title, lines) {
    const main = $("main");
    clear(main);
    const d = h("div", "fatal", null, main);
    h("h2", null, title, d);
    lines.forEach((l) => h("p", null, l, d));
  }
  async function boot() {
    let saved = null;
    try { saved = localStorage.getItem("it-theme"); } catch (_) { saved = null; }
    theme(saved || (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
    if (!C.animation()) { $("motion-btn").setAttribute("aria-pressed", "false"); document.body.classList.add("no-anim"); }
    document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setView(t.dataset.view)));
    $("theme-btn").addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    $("motion-btn").addEventListener("click", () => {
      const on = !C.animation();
      C.setAnimation(on);
      $("motion-btn").setAttribute("aria-pressed", C.animation() ? "true" : "false");
      document.body.classList.toggle("no-anim", !C.animation());
    });
    $("present-btn").addEventListener("click", () => B && present());
    $("load-btn").addEventListener("click", () => $("file-input").click());
    $("file-input").addEventListener("change", (e) => { handleFiles(e.target.files); e.target.value = ""; });
    $("live-btn").addEventListener("click", () => { if (!SERVER) { toast("Live reload needs the local service (infinitune ui)."); return; } state.live = !state.live; syncLive(); });
    if (!SERVER) $("home-link").hidden = true;
    // drag and drop anywhere
    let veil = null, depth = 0;
    document.addEventListener("dragenter", (e) => { if (![...(e.dataTransfer.types || [])].includes("Files")) return; depth++; if (!veil) veil = h("div", "drop-veil", "Drop result files to add them", document.body); });
    document.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth && veil) { veil.remove(); veil = null; } });
    document.addEventListener("dragover", (e) => e.preventDefault());
    document.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; if (veil) { veil.remove(); veil = null; } if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files); });
    document.addEventListener("keydown", (e) => { if (e.key === "p" && !e.ctrlKey && !e.metaKey && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && !document.querySelector(".present") && B) present(); });
    window.addEventListener("scroll", () => C.hideTip(), { passive: true });

    try {
      if (EMBED) { accept(JSON.parse(EMBED.textContent)); rerenderView(); }
      else if (SERVER) { await reload(false); }
      else { fatal("No data", ["Open this page through the InfiniTune service (infinitune ui) or build a static copy with: infinitune results build reports --out results.html"]); return; }
    } catch (e) {
      if (e.status === 401) fatal("This page needs the launch token", ["Open the Results link printed by `infinitune ui` (it ends with ?token=…). The token is new for each launch."]);
      else fatal("Could not load the results", [e.message]);
      return;
    }
    syncLive();
    if (location.hash && location.hash.startsWith("#ch-")) { const t = document.querySelector(location.hash); if (t) t.scrollIntoView(); }
  }
  boot();
})();
