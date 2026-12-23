/* Charts. Each is drawn at the pixel width of its container and redrawn when that changes, so text never shrinks.
 * Colours are classes (c-tuned, c-prompt, c-simple, c-c3, c-c4) that set --c; nothing here names a colour. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, s = ITR.s;
  var C = ITR.charts = {};

  /* ---------------------------------------------------------------- scales */
  C.ticks = function (lo, hi, n) {
    if (!(hi > lo)) return [lo];
    var raw = (hi - lo) / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw))), step = mag;
    [1, 2, 2.5, 5, 10].some(function (m) { step = m * mag; return step >= raw; });
    var out = [], v = Math.ceil(lo / step - 1e-9) * step;
    for (; v <= hi + step * 1e-6; v += step) out.push(Math.round(v / step) * step);
    return out;
  };
  /* Short tick text in the unit of the chart. */
  function tickText(v, kind, ticks) {
    if (Math.abs(v) < 1e-9) v = 0;                                  /* no "-0" */
    var step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : Math.abs(v) || 1;
    var scale = kind === "percent" ? 100 : 1;
    var places = Math.max(0, Math.min(4, -Math.floor(Math.log10(step * scale) + 1e-9)));
    if (step * scale * Math.pow(10, places) % 1 > 1e-6) places += 1;
    var text = (v * scale).toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places });
    return text.replace("-", "\u2212") + (kind === "percent" ? "%" : "");
  }
  function linear(d0, d1, r0, r1) { return function (v) { return r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0); }; }
  function fit(text, px) {                                        /* about 6.6 px a character at 13 px */
    var max = Math.max(4, Math.floor(px / 6.8));
    return text.length > max ? text.slice(0, max - 1) + "\u2026" : text;
  }
  function textEl(x, y, text, cls, anchor, full) {
    var t = s("text", { x: x, y: y, class: cls || null, "text-anchor": anchor || null }, text);
    if (full && full !== text) t.appendChild(s("title", null, full));
    return t;
  }

  /* ---------------------------------------------------------------- the frame around every chart */
  /* The first column and those listed in `words` hold text; the rest are figures, set right.
   * `stack`: for wide tables, one block per row on a phone instead of columns that run off the screen. */
  C.table = function (head, rows, words, stack) {
    function cls(i) { return i && (words || []).indexOf(i) < 0 ? "n" : null; }
    return C.scroller(h("table", { class: stack ? "stack" : null },
      h("thead", null, h("tr", null, head.map(function (x, i) { return h("th", { class: cls(i) }, x); }))),
      h("tbody", null, rows.map(function (r) { return h("tr", null, r.map(function (x, i) { return h("td", { class: cls(i), "data-label": stack && i ? head[i] : null }, x); })); }))));
  };
  /* A box a wide table scrolls in. Only when it is cut off does it show an edge and take the keyboard. */
  C.scroller = function (content) {
    var box = h("div", { class: "scroll" }, content);
    if (window.ResizeObserver) new ResizeObserver(function () {
      var cut = box.scrollWidth > box.clientWidth + 1;
      box.classList.toggle("cut", cut);
      if (cut) { box.setAttribute("tabindex", "0"); box.setAttribute("role", "region"); box.setAttribute("aria-label", "Table, scrolls sideways"); }
      else { box.removeAttribute("tabindex"); box.removeAttribute("role"); box.removeAttribute("aria-label"); }
    }).observe(box);
    return box;
  };
  /* spec: {title, note, label (states the finding), draw(width) -> svg | null, table: {head, rows}, legend: [{name, color}], empty} */
  /* When the reader adds or removes a configuration, its dots and lines slide from where they were (250 ms). */
  function centre(el) {
    if (el.tagName === "circle") return [Number(el.getAttribute("cx")), Number(el.getAttribute("cy"))];
    return [(Number(el.getAttribute("x1")) + Number(el.getAttribute("x2"))) / 2, Number(el.getAttribute("y1"))];
  }
  var was = null, forget = null;
  C.remember = function (root) {
    was = {};
    root.querySelectorAll("[data-key]").forEach(function (el) { was[el.getAttribute("data-key")] = centre(el); });
    clearTimeout(forget);
    forget = setTimeout(function () { was = null; }, 1000);
  };
  function slide(root) {
    if (!was || ITR.still()) return;
    root.querySelectorAll("[data-key]").forEach(function (el) {
      var from = was[el.getAttribute("data-key")];
      if (!from || !el.animate) return;
      var to = centre(el), dx = from[0] - to[0], dy = from[1] - to[1];
      if (dx || dy) el.animate([{ transform: "translate(" + dx + "px, " + dy + "px)" }, { transform: "none" }], { duration: 250, easing: "ease-out" });
    });
  }

  C.figure = function (spec) {
    var box = h("div", { class: "plot" });
    var fig = h("figure", { class: "fig", "aria-label": spec.label || spec.title || null });
    if (spec.title) fig.appendChild(h("h3", null, spec.title));
    if (spec.note) fig.appendChild(h("p", { class: "cap" }, spec.note));
    if (spec.legend && spec.legend.length > 1) fig.appendChild(h("div", { class: "leg" }, spec.legend.map(function (l) { return h("span", { class: "c-" + l.color }, l.name); })));
    fig.appendChild(box);
    var width = 0;
    function paint() {
      var w = Math.floor(box.clientWidth);
      if (!w || w === width) return;
      width = w;
      box.textContent = "";
      var svg = spec.draw(w);
      if (!svg) { box.appendChild(h("p", { class: "small" }, spec.empty || "Not measured.")); return; }
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", spec.label || spec.title || "chart");
      box.appendChild(svg);
      slide(svg);
    }
    if (window.ResizeObserver) new ResizeObserver(paint).observe(box); else setTimeout(paint, 0);
    if (spec.table) {
      var holder = h("div", { class: "as-table", hidden: true });
      /* which tables the reader opened outlives a redraw */
      var at = ITR.state ? ITR.state.place + "/" + ITR.state.id + "/" + (spec.title || spec.label) : spec.title;
      var button = h("button", { type: "button", class: "link table-toggle", "on:click": function () { show(holder.hidden); } });
      var show = function (open) {
        ITR.ui.tables[at] = open;
        if (open && !holder.firstChild) holder.appendChild(C.table(spec.table.head, spec.table.rows));
        holder.hidden = !open;
        button.textContent = open ? "Hide table" : "Show as table";
        button.setAttribute("aria-expanded", String(open));
      };
      show(!!ITR.ui.tables[at]);
      fig.appendChild(button);
      fig.appendChild(holder);
    }
    return fig;
  };

  function svgOf(w, ht) { return s("svg", { width: w, height: ht, viewBox: "0 0 " + w + " " + ht }); }

  /* ---------------------------------------------------------------- bars: HTML, from zero, value printed at the end */
  C.bars = function (items, opts) {
    opts = opts || {};
    var values = items.map(function (i) { return ITR.num(i.value) === null ? 0 : i.value; });
    var max = opts.max || Math.max.apply(null, values.concat([1e-9]));
    var box = h("div", { class: "bars" + (opts.big ? " big" : "") });
    items.forEach(function (item) {
      var bar = h("i", { class: "c-" + (item.color || "tuned"), "aria-hidden": "true" });
      /* the room kept for the printed value is the same for every bar, so the scale is too */
      bar.style.width = "calc((100% - 9em) * " + Math.max(0, Math.min(1, (ITR.num(item.value) || 0) / max)).toFixed(4) + ")";
      box.appendChild(h("span", { class: "l" }, item.label));
      box.appendChild(h("span", { class: "t" }, bar, h("b", { class: "num" }, ITR.num(item.value) === null ? "not measured" : item.text)));
    });
    return box;
  };

  /* ---------------------------------------------------------------- interval dots: one dot per run, its 95% line, a shared axis
   * spec: {rows: [{label, color, dots: [{v, lo, hi, tip: [..]}]}], fmt, domain?, ref?, refName?} */
  C.dots = function (spec) {
    var all = [];
    spec.rows.forEach(function (r) { r.dots.forEach(function (d) { [d.v, d.lo, d.hi].forEach(function (x) { if (ITR.num(x) !== null) all.push(x); }); }); });
    if (ITR.num(spec.ref) !== null) all.push(spec.ref);
    return function (w) {
      if (!all.length) return null;
      var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
      if (spec.domain) { lo = Math.min(lo, spec.domain[0]); hi = Math.max(hi, spec.domain[1]); }
      var pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
      lo -= pad; hi += pad;
      var wide = w >= 560, labelW = wide ? 200 : 0, x = linear(lo, hi, labelW + 8, w - 16);
      var y = spec.ref !== undefined && spec.refName ? 18 : 6, parts = [], rows = [];
      spec.rows.forEach(function (row) {
        var top = y, lab = wide ? 0 : 20, n = Math.max(1, row.dots.length), height = n * 14 + 10;
        rows.push(textEl(0, wide ? top + height / 2 + 4 : top + 13, fit(row.label, wide ? labelW - 12 : w), "ink", null, row.label));
        row.dots.forEach(function (d, i) {
          var cy = top + lab + 12 + i * 14;
          var key = row.key ? row.key + "|" + i : null;
          if (ITR.num(d.lo) !== null && ITR.num(d.hi) !== null) rows.push(s("line", { x1: x(d.lo), x2: x(d.hi), y1: cy, y2: cy, class: "stroke soft c-" + row.color, "data-key": key ? key + "|range" : null }));
          if (ITR.num(d.v) !== null) {
            var dot = s("circle", { cx: x(d.v), cy: cy, r: 4.5, class: "mark c-" + row.color, "data-key": key });
            if (d.tip) ITR.tip(dot, d.tip);
            rows.push(dot);
          }
        });
        if (!row.dots.some(function (d) { return ITR.num(d.v) !== null; })) rows.push(textEl(labelW + 8, top + lab + 16, "not measured"));
        y = top + lab + height + 4;
      });
      var svg = svgOf(w, y + 26);
      var ticks = C.ticks(lo, hi, w < 500 ? 3 : 5);
      ticks.forEach(function (t) {
        parts.push(s("line", { x1: x(t), x2: x(t), y1: spec.refName ? 18 : 4, y2: y, class: "grid" }));
        parts.push(textEl(x(t), y + 18, tickText(t, spec.fmt, ticks), null, x(t) < 24 ? "start" : "middle"));
      });
      if (ITR.num(spec.ref) !== null) {
        parts.push(s("line", { x1: x(spec.ref), x2: x(spec.ref), y1: spec.refName ? 18 : 4, y2: y, class: "refline" }));
        if (spec.refName) parts.push(textEl(Math.max(labelW + 40, Math.min(w - 60, x(spec.ref))), 12, spec.refName, null, "middle"));
      }
      parts.concat(rows).forEach(function (p) { svg.appendChild(p); });
      return svg;
    };
  };

  /* ---------------------------------------------------------------- lines
   * spec: {series: [{name, color, points: [[x, y]], raw?: [[x, y]]}], yFmt, xFmt(v), xName, yDomain?, bands?: [{from, to, name}], height?, refs?: [{y, name}]} */
  C.lines = function (spec) {
    var series = spec.series.filter(function (q) { return q.points.length; });
    return function (w) {
      if (!series.length) return null;
      var xs = [], ys = [];
      series.forEach(function (q) { q.points.concat(q.raw || []).forEach(function (p) { xs.push(p[0]); ys.push(p[1]); }); });
      var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
      var y0 = spec.yDomain ? spec.yDomain[0] : Math.min(0, Math.min.apply(null, ys)), y1 = spec.yDomain ? spec.yDomain[1] : Math.max.apply(null, ys) * 1.05;
      var ht = spec.height || (w < 500 ? 220 : 260), left = 46, right = 12, top = 10, bottom = spec.xName ? 40 : 24;
      var x = linear(x0, x1, left, w - right), y = linear(y0, y1, ht - bottom, top);
      var svg = svgOf(w, ht);
      (spec.bands || []).forEach(function (b) {
        var rect = s("rect", { x: x(Math.max(x0, b.from)), y: top, width: Math.max(0, x(Math.min(x1, b.to)) - x(Math.max(x0, b.from))), height: ht - bottom - top, class: "band" });
        if (b.name) rect.appendChild(s("title", null, b.name));
        svg.appendChild(rect);
      });
      var yt = C.ticks(y0, y1, 4), xt = C.ticks(x0, x1, w < 500 ? 3 : 6);
      yt.forEach(function (t) {
        svg.appendChild(s("line", { x1: left, x2: w - right, y1: y(t), y2: y(t), class: "grid" }));
        svg.appendChild(textEl(left - 8, y(t) + 4, tickText(t, spec.yFmt, yt), null, "end"));
      });
      xt.forEach(function (t, i) {
        var anchor = x(t) > w - 30 ? "end" : x(t) < left + 20 ? "start" : "middle";
        if (i === 0 || x(t) - x(xt[i - 1]) > 30) svg.appendChild(textEl(x(t), ht - bottom + 17, spec.xFmt ? spec.xFmt(t) : String(t), null, anchor));
      });
      if (spec.xName) svg.appendChild(textEl((left + w - right) / 2, ht - 4, spec.xName, null, "middle"));
      (spec.refs || []).forEach(function (r) {
        svg.appendChild(s("line", { x1: left, x2: w - right, y1: y(r.y), y2: y(r.y), class: "refline" }));
        svg.appendChild(textEl(w - right, y(r.y) - 5, r.name, null, "end"));
      });
      function path(points) { return points.map(function (p, i) { return (i ? "L" : "M") + x(p[0]).toFixed(1) + " " + y(p[1]).toFixed(1); }).join(""); }
      series.forEach(function (q) {
        if (q.raw) svg.appendChild(s("path", { d: path(q.raw), class: "line faint c-" + q.color }));
        if (spec.points) q.points.forEach(function (p) { svg.appendChild(s("circle", { cx: x(p[0]), cy: y(p[1]), r: 3, class: "mark soft c-" + q.color })); });
        else if (q.points.length === 1) svg.appendChild(s("circle", { cx: x(q.points[0][0]), cy: y(q.points[0][1]), r: 4, class: "mark c-" + q.color }));
        else svg.appendChild(s("path", { d: path(q.points), class: "line c-" + q.color }));
      });
      /* hover and keyboard: up to 40 columns, each naming the value of every line there */
      var uniq = xs.slice().sort(function (a, b) { return a - b; }).filter(function (v, i, a) { return !i || v !== a[i - 1]; });
      var every = Math.ceil(uniq.length / 40);
      uniq.filter(function (_, i) { return i % every === 0; }).forEach(function (v) {
        var lines = [(spec.xName ? spec.xName + " " : "") + (spec.xFmt ? spec.xFmt(v) : v)];
        series.forEach(function (q) {
          var p = q.points.filter(function (pt) { return pt[0] === v; })[0];
          if (p) lines.push(q.name + ": " + ITR.fmt(p[1], spec.yFmt));
        });
        var col = (w - left - right) / Math.max(1, Math.ceil(uniq.length / every));
        var hit = s("rect", { x: x(v) - col / 2, y: top, width: Math.max(2, col), height: ht - bottom - top, class: "hit" });
        svg.appendChild(ITR.tip(hit, lines));
      });
      return svg;
    };
  };

  /* ---------------------------------------------------------------- dot strip: every value, the median marked
   * spec: {rows: [{label, color, values: [{v, tip}], marks?: [{v, name}]}], fmt, zero?} */
  C.strip = function (spec) {
    var all = [];
    spec.rows.forEach(function (r) { r.values.forEach(function (d) { all.push(d.v); }); });
    return function (w) {
      if (!all.length) return null;
      var lo = spec.zero ? 0 : Math.min.apply(null, all), hi = Math.max.apply(null, all);
      var pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
      if (!spec.zero) lo -= pad;
      hi += pad;
      var wide = w >= 560, labelW = wide ? 160 : 0, x = linear(lo, hi, labelW + 8, w - 20);
      var y = 4, parts = [];
      spec.rows.forEach(function (row) {
        var lab = wide ? 0 : 20, height = row.marks ? 46 : 30, cy = y + lab + (row.marks ? 28 : 15);
        parts.push(textEl(0, wide ? cy + 4 : y + 14, fit(row.label, wide ? labelW - 12 : w), "ink", null, row.label));
        row.values.forEach(function (d) {
          var dot = s("circle", { cx: x(d.v), cy: cy, r: 4, class: "mark soft c-" + row.color });
          if (d.tip) ITR.tip(dot, d.tip);
          parts.push(dot);
        });
        (row.marks || []).forEach(function (m, i) {
          parts.push(s("line", { x1: x(m.v), x2: x(m.v), y1: cy - 9, y2: cy + 9, class: "refline" }));
          var two = row.marks.length === 2;                     /* two marks: one label on each side of the pair, so they never meet */
          var at = two ? (i ? Math.max(labelW + 27, x(m.v) + 3) : Math.max(labelW + 22, x(m.v) - 3)) : Math.max(labelW + 24, Math.min(w - 30, x(m.v)));
          parts.push(textEl(at, cy - 13, m.name, null, two ? (i ? "start" : "end") : "middle"));
        });
        y += lab + height + (row.marks ? 10 : 2);
      });
      var svg = svgOf(w, y + 26), ticks = C.ticks(lo, hi, w < 500 ? 3 : 5);
      ticks.forEach(function (t) {
        svg.appendChild(s("line", { x1: x(t), x2: x(t), y1: 4, y2: y, class: "grid" }));
        svg.appendChild(textEl(x(t), y + 18, tickText(t, spec.fmt, ticks), null, "middle"));
      });
      parts.forEach(function (p) { svg.appendChild(p); });
      return svg;
    };
  };

  /* ---------------------------------------------------------------- timeline: what was in use, from when to when
   * spec: {segments: [{from, to, label, color, tip}], max, unit} */
  C.timeline = function (spec) {
    return function (w) {
      if (!spec.segments.length || !spec.max) return null;
      var x = linear(0, spec.max, 8, w - 20), svg = svgOf(w, 80);
      C.ticks(0, spec.max, w < 500 ? 3 : 6).forEach(function (t) {
        svg.appendChild(s("line", { x1: x(t), x2: x(t), y1: 24, y2: 56, class: "grid" }));
        svg.appendChild(textEl(x(t), 72, t + " " + spec.unit, null, t === 0 ? "start" : "middle"));
      });
      spec.segments.forEach(function (g) {
        var rect = s("rect", { x: x(g.from), y: 28, width: Math.max(2, x(g.to) - x(g.from)), height: 22, rx: 3, class: "mark c-" + g.color });
        svg.appendChild(g.tip ? ITR.tip(rect, g.tip) : rect);
        if (x(g.to) - x(g.from) > g.label.length * 7 + 8) svg.appendChild(textEl(x(g.from), 18, g.label, "ink"));
      });
      return svg;
    };
  };

  /* ---------------------------------------------------------------- 2 by 2 (or 2 by 3) table of counts: counts first, tint second */
  C.matrix = function (cols, rows, counts, correct) {
    var total = [].concat.apply([], counts).reduce(function (a, b) { return a + b; }, 0) || 1;
    var box = h("table", { class: "cm cols-" + cols.length });
    box.appendChild(h("thead", null, h("tr", null, h("td", null), cols.map(function (c) { return h("th", { scope: "col" }, c); }))));
    box.appendChild(h("tbody", null, rows.map(function (r, i) {
      return h("tr", null, h("th", { scope: "row" }, r), counts[i].map(function (n, j) {
        var said = correct ? correct(i, j) : i === j;                 /* true / false, or [words, good] */
        var good = Array.isArray(said) ? said[1] : said, words = Array.isArray(said) ? said[0] : (said ? "right" : "wrong");
        var cell = h("td", { class: good ? "c-tuned" : "c-simple" }, h("b", { class: "num" }, n.toLocaleString("en-US")), words);
        cell.style.backgroundColor = "color-mix(in srgb, var(--c) " + Math.round(n / total * 70 + 4) + "%, var(--page))";
        return cell;
      }));
    })));
    return box;
  };
})();
