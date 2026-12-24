/* The "Next tests" page and the Data page: every run, every table and every file behind the other pages.
 * Text from result files only ever becomes text nodes. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts;
  var PALETTE = ["tuned", "prompt", "simple", "c3", "c4", "axis"];
  var PAGE = window.matchMedia && window.matchMedia("(max-width: 600px)").matches ? 10 : 50;   /* a row is a block on a phone */
  var kept = { search: "", test: "", sort: {}, hidden: false, plot: {}, added: [] };   /* what the reader chose; survives a redraw */

  /* ---------------------------------------------------------------- next tests */
  var GROUPS = [["ready", "Ready to run", "Built, and waiting for a GPU or a machine."], ["to_build", "Needs building first", ""], ["idea", "Ideas", ""], ["done", "Done", "A result for these has been loaded."]];

  function copy(text) {
    var fail = function () { ITR.toast("Could not copy. Select the line and copy it by hand."); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(function () { ITR.toast("Copied"); }, fail); else fail();
  }
  function entry(e) {
    var done = e.status === "done", test = e.test ? ITR.test(e.test) : null;
    var facts = [e.hardware, e.time ? e.time + " (an estimate, not measured)" : null, e.depends ? "after " + e.depends : null].filter(Boolean);
    return h("div", { class: "entry", "data-id": e.id || null },
      h("h3", null, e.id ? h("span", { class: "tag" }, e.id) : null, e.question),
      e.why ? h("p", null, e.why) : null,
      e.changes ? h("p", { class: "small" }, "What it changes: " + e.changes) : null,
      !done && facts.length ? h("p", { class: "small" }, facts.join(" \u00b7 ")) : null,
      e.status === "ready" && e.command ? h("div", { class: "command" }, h("pre", { class: "cmd" }, e.command),
        h("button", { type: "button", class: "button", "aria-label": "Copy the command for " + e.id, "on:click": function () { copy(e.command); } }, "Copy")) : null,
      test ? h("p", null, h("a", { class: "link", href: ITR.link("tests", test.id) }, done ? "See the result" : "The test it belongs to: " + test.name)) : null);
  }
  ITR.views.next = function () {
    var next = ITR.data.next || { entries: [], not_claimed: [] };
    return h("div", { class: "grow" },
      h("h1", null, "Next tests"),
      h("p", { class: "lede" }, "What to run next, and what each result would change. Nothing here has been run unless it says so."),
      next.entries.length ? GROUPS.map(function (g) {
        var mine = next.entries.filter(function (e) { return e.status === g[0]; });
        return mine.length ? h("section", { id: "next-" + g[0] }, h("h2", null, g[1]), g[2] ? h("p", { class: "small" }, g[2]) : null,
          g[0] === "ready" ? h("p", { class: "small" }, "For the run-all notebook, press Run all and send back the newest progress zip. A line starting with CAMPAIGNS goes in the first code cell of notebooks/infinitune_bench_colab.ipynb instead.") : null,
          mine.map(entry)) : null;
      }) : h("p", null, "No planned tests are listed."),
      next.not_claimed.length ? h("section", { id: "next-not-claimed" }, h("h2", null, "What we do not claim"), h("ul", { class: "points" }, next.not_claimed.map(function (c) {
        return h("li", null, h("b", null, c.what), c.why, c.where ? h("span", { class: "small wrapany" }, " (" + c.where + ")") : null);
      }))) : null);
  };

  /* ---------------------------------------------------------------- shared: cells, tables, downloads */
  function cell(v) {
    if (v === null || v === undefined || v === "") return "";
    if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : String(Math.round(v * 10000) / 10000);
    if (typeof v === "boolean") return v ? "yes" : "no";
    var s = typeof v === "object" ? JSON.stringify(v) : String(v);
    return s.length > 120 ? s.slice(0, 120) + "\u2026" : s;
  }
  function columnsOf(rows) {
    var names = [];
    rows.slice(0, 2000).forEach(function (r) { Object.keys(r).forEach(function (k) { if (k !== "_src" && names.indexOf(k) < 0) names.push(k); }); });
    return names;
  }
  function csvOf(rows, cols) {
    function q(v) { var s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v); return /[",\n]/.test(s) ? "\"" + s.replace(/"/g, "\"\"") + "\"" : s; }
    return [cols.map(q).join(",")].concat(rows.map(function (r) { return cols.map(function (c) { return q(r[c]); }).join(","); })).join("\n");
  }
  function download(name, text, type) {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: type }));
    a.download = name.replace(/[^\w.-]+/g, "_");
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  function downloads(name, rows, cols) {
    var file = function (r) { return (ITR.data.sources[r._src] || {}).path || ""; };
    var out = rows.map(function (r) { var o = {}; cols.forEach(function (c) { o[c] = r[c]; }); o.source_file = file(r); return o; });
    return h("div", { class: "opener" },
      h("button", { type: "button", class: "button", "on:click": function () { download(name + ".csv", csvOf(out, cols.concat(["source_file"])), "text/csv"); } }, "Download CSV"),
      h("button", { type: "button", class: "button", "on:click": function () { download(name + ".json", JSON.stringify(out, null, 1), "application/json"); } }, "Download JSON"));
  }
  /* A table that sorts on its headings and shows 50 rows at a time. cols: [{key, label, show(row), words, wrap}]; `wrap` lets long names break. */
  function grid(id, cols, rows) {
    var shown = PAGE, box = h("div");
    var state = kept.sort[id] || (kept.sort[id] = { key: null, down: false });
    function sorted() {
      if (!state.key) return rows;
      return rows.slice().sort(function (a, b) {
        var x = a[state.key], y = b[state.key], none = function (v) { return v === null || v === undefined || v === ""; };
        if (none(x) || none(y)) return none(x) - none(y);
        var d = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), "en", { numeric: true });
        return state.down ? -d : d;
      });
    }
    function paint() { ITR.keepFocus(box, fill); }
    function fill() {
      box.textContent = "";
      var part = sorted().slice(0, shown);
      box.appendChild(C.scroller(h("table", { class: cols.length > 8 ? "stack unbroken" : "stack" },
        h("thead", null, h("tr", null, cols.map(function (c) {
          return h("th", { class: c.words ? null : "n", "aria-sort": state.key === c.key ? (state.down ? "descending" : "ascending") : null },
            h("button", { type: "button", class: "sort", "on:click": function () { state.down = state.key === c.key && !state.down; state.key = c.key; paint(); } },
              c.label + (state.key === c.key ? (state.down ? " \u2193" : " \u2191") : "")));
        }))),
        h("tbody", null, part.map(function (r) {
          return h("tr", null, cols.map(function (c, i) { return h("td", { class: c.wrap ? "wrapany" : c.words ? null : "n", "data-label": i ? c.label : null }, c.show ? c.show(r) : cell(r[c.key])); }));
        })))));
      if (rows.length > shown) box.appendChild(h("p", null, h("button", { type: "button", class: "button", "data-focus": "more-rows", "on:click": function () {
        shown += 200; paint();
        /* with nothing left to show the button is gone: the keyboard stays with the table */
        if (rows.length <= shown) { box.setAttribute("tabindex", "-1"); box.focus({ preventScroll: true }); }
      } }, "Show more (" + (rows.length - shown).toLocaleString("en-US") + " left)")));
    }
    paint();
    return box;
  }
  function select(label, options, value, change) {
    var el = h("select", { "aria-label": label, "on:change": function () { change(el.value); } }, options.map(function (o) {
      return o.group ? h("optgroup", { label: o.group }, o.options.map(function (q) { return h("option", { value: q[0], selected: q[0] === value }, q[1]); })) : h("option", { value: o[0], selected: o[0] === value }, o[1]);
    }));
    return h("label", null, label, el);
  }

  /* ---------------------------------------------------------------- every table, loaded when it is opened */
  var fetched = {};
  ITR.table = function (name) {
    var t = ITR.data.tables[name];
    if (!t) return Promise.reject(new Error("There is no table called " + name + "."));
    if (t.rows) return Promise.resolve(t.rows);
    if (ITR.offline) return Promise.reject(new Error("This table is too big for the saved copy. Open the page from infinitune ui to read it."));
    var key = ITR.data.fingerprint + " " + name;
    if (!fetched[key]) {
      fetched[key] = ITR.getJson("/api/results/table?name=" + encodeURIComponent(name)).then(function (d) { return d.rows; });
      fetched[key].catch(function () { delete fetched[key]; });
    }
    return fetched[key];
  };

  /* ---------------------------------------------------------------- data: runs */
  function kind(r) {
    var out = [r.quick ? "quick trial" : r.kind === "ablation" ? "setting change" : "default"];
    if (r.protocol === "v1") out.push("old scoring");
    return out.join(", ");
  }
  function openRun(r) {
    var test = ITR.test(r.task);
    if (!test) return "";
    var config = (test.configs || []).filter(function (c) { return c.runs.indexOf(r.entry_id) >= 0; })[0];
    return h("a", { class: "link", "aria-label": "Open " + test.name + (config ? ", " + config.label : ""), href: ITR.link("tests", test.id, { mode: "advanced", c: config ? [config.key] : [] }) }, "Open");
  }
  function runsTab() {
    var all = (ITR.data.tables.finetune_runs || {}).rows || [];
    if (!all.length) return h("p", null, "No benchmark runs are loaded.");
    var rows = all.map(function (r) {
      var test = ITR.test(r.task), fmt = ((test || {}).metric || {}).format;
      return { _src: r._src, task: r.task, entry_id: r.entry_id, test: test ? test.name : r.task, model: r.model_label, setting: r.change || "default", seed: r.seed, kind: kind(r),
        metric: r.metric_label, score: r.tuned, prompted: r.base_fewshot, hardware: r.hardware, steps: r.steps, rows: r.n, quick: r.quick, protocol: r.protocol, fmt: fmt };
    });
    var keys = ["test", "model", "setting", "seed", "kind", "metric", "score", "prompted", "rows", "hardware", "steps", "entry_id"];
    var holder = h("div");
    function paint() {
      var needle = kept.search.trim().toLowerCase();
      var mine = rows.filter(function (r) {
        return (!kept.test || r.task === kept.test) && (!needle || keys.some(function (k) { return String(r[k] === null || r[k] === undefined ? "" : r[k]).toLowerCase().indexOf(needle) >= 0; }));
      });
      var score = function (field) { return function (r) { return r[field] === null || r[field] === undefined ? "" : ITR.fmt(r[field], r.fmt); }; };
      holder.textContent = "";
      holder.appendChild(h("p", { class: "small", role: "status" }, ITR.plural(mine.length, "run") + " of " + rows.length.toLocaleString("en-US") + "."));
      holder.appendChild(grid("runs", [{ key: "test", label: "Test", words: true }, { key: "setting", label: "Setting", words: true }, { key: "seed", label: "Seed" }, { key: "kind", label: "Kind", words: true },
        { key: "metric", label: "Measure", words: true }, { key: "score", label: "Fine-tuned", show: score("score") }, { key: "prompted", label: "Prompted", show: score("prompted") },
        { key: "model", label: "Model", words: true }, { key: "hardware", label: "GPU", words: true }, { key: "open", label: "Open", show: openRun }], mine));
      holder.appendChild(downloads("runs", mine, keys));
    }
    var tests = rows.map(function (r) { return [r.task, r.test]; }).filter(function (t, i, a) { return a.findIndex(function (u) { return u[0] === t[0]; }) === i; });
    var search = h("input", { type: "search", "aria-label": "Search the runs", placeholder: "Search the runs", "on:input": function () { kept.search = search.value; paint(); } });
    search.value = kept.search;
    var box = h("div", null, h("p", null, "Every benchmark run that was recorded, including quick trials and runs scored the old way. Only default runs and setting changes scored the new way count on the other pages."),
      h("div", { class: "field" }, search, select("Test", [["", "All tests"]].concat(tests), kept.test, function (v) { kept.test = v; paint(); })), holder);
    paint();
    return box;
  }

  /* ---------------------------------------------------------------- data: tables */
  var CHECKS = ["metric_crosscheck", "eval_truncation", "gate_simulation"];
  function isCheck(name) { return CHECKS.indexOf(name) >= 0 || name.indexOf("dataset_census") >= 0; }
  function tableOptions() {
    var tables = ITR.data.tables, names = Object.keys(tables).filter(function (n) { return (tables[n].n_rows || (tables[n].rows || []).length) > 0; }).sort();
    function label(n) { return n.replace(/^file: /, "") + " (" + ITR.plural(tables[n].n_rows || tables[n].rows.length, "row") + ")"; }
    var groups = [["Checks on the evaluation itself", names.filter(isCheck)],
      ["Recognised results", names.filter(function (n) { return !isCheck(n) && !tables[n].generic; })],
      ["Other files", names.filter(function (n) { return !isCheck(n) && tables[n].generic && (kept.hidden || !tables[n].hidden); })]];
    return { names: names, hidden: names.filter(function (n) { return tables[n].hidden && !isCheck(n); }).length,
      options: groups.filter(function (g) { return g[1].length; }).map(function (g) { return { group: g[0], options: g[1].map(function (n) { return [n, label(n)]; }) }; }) };
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function distinct(values) { return values.filter(function (v, i, a) { return a.indexOf(v) === i; }); }
  function describe(rows) {
    return columnsOf(rows).map(function (name) {
      var values = rows.map(function (r) { return r[name]; }), seen = values.filter(function (v) { return v !== null && v !== undefined && v !== ""; });
      var type = !seen.length ? "empty" : seen.some(function (v) { return typeof v === "object"; }) ? "list" : seen.every(isNum) ? "number" : seen.every(function (v) { return typeof v === "boolean"; }) ? "yes or no" : "text";
      var range = type === "number" ? cell(seen.reduce(function (a, b) { return Math.min(a, b); })) + " to " + cell(seen.reduce(function (a, b) { return Math.max(a, b); }))
        : type === "text" || type === "yes or no" ? ITR.plural(distinct(seen.map(String)).length, "value") : "";
      return { name: name, type: type, range: range, missing: values.length - seen.length, count: type === "empty" || type === "list" ? 0 : distinct(seen.map(String)).length };
    });
  }
  /* The reader picks two columns; a number on both sides gives a chart of points or lines, words on one side give bars. */
  function plot(name, rows, cols) {
    var numbers = cols.filter(function (c) { return c.type === "number"; }).map(function (c) { return c.name; });
    var any = cols.filter(function (c) { return c.type !== "list" && c.type !== "empty"; }).map(function (c) { return c.name; });
    var colours = cols.filter(function (c) { return (c.type === "text" || c.type === "yes or no") && c.count >= 2 && c.count <= 6; }).map(function (c) { return c.name; });
    if (!numbers.length || any.length < 2) return h("p", { class: "small" }, "This table has no two columns that can be drawn against each other.");
    var ex = kept.plot[name] || (kept.plot[name] = {});
    if (any.indexOf(ex.x) < 0) ex.x = numbers.filter(function (c) { return /step|year|epoch|time|round|margin/i.test(c); })[0] || colours[0] || any[0];
    if (numbers.indexOf(ex.y) < 0) ex.y = numbers.filter(function (c) { return c !== ex.x && !/seed|^n$|step|_lo$|_hi$/.test(c); })[0] || numbers.filter(function (c) { return c !== ex.x; })[0] || numbers[0];
    if (ex.colour === undefined || (ex.colour && colours.indexOf(ex.colour) < 0)) ex.colour = colours.filter(function (c) { return c !== ex.x; })[0] || "";
    ex.chart = ex.chart || "auto";
    var out = h("div");
    function pairs(list) { return list.map(function (v) { return [v, v]; }); }
    function paint() {
      out.textContent = "";
      var share = rows.every(function (r) { var v = r[ex.y]; return !isNum(v) || (v >= 0 && v <= 1); }) && /acc|rate|share|f1|frac|precision|recall|coverage|exact|pass/i.test(ex.y);
      var fmt = share ? "percent" : null, numericX = numbers.indexOf(ex.x) >= 0;
      var seen = {}, repeats = rows.some(function (r) { var key = (ex.colour ? cell(r[ex.colour]) : "") + "\u0000" + cell(r[ex.x]); if (seen[key]) return true; seen[key] = true; return false; });
      /* a line only when each colour has one value at each step, or it would zigzag */
      var kind = ex.chart === "auto" ? (!numericX ? "bars" : !repeats && /step|year|epoch|time|round/i.test(ex.x) ? "lines" : "points") : ex.chart;
      if (kind !== "bars" && !numericX) kind = "bars";
      var usable = rows.filter(function (r) { return isNum(r[ex.y]) && r[ex.x] !== null && r[ex.x] !== undefined && r[ex.x] !== ""; });
      if (!usable.length) { out.appendChild(h("p", { class: "small" }, "No row has both values.")); return; }
      if (kind === "bars") {
        var groups = {};
        usable.forEach(function (r) { var key = cell(r[ex.x]) + (ex.colour && ex.colour !== ex.x ? " \u00b7 " + cell(r[ex.colour]) : ""); (groups[key] = groups[key] || []).push(r[ex.y]); });
        var bars = Object.keys(groups).map(function (k) { var v = groups[k].reduce(function (a, b) { return a + b; }, 0) / groups[k].length; return { label: k, value: v, text: fmt ? ITR.fmt(v, fmt) : cell(v), color: "tuned" }; })
          .sort(function (a, b) { return b.value - a.value; });
        out.appendChild(h("figure", { class: "fig" }, h("p", { class: "cap" }, "Average " + ex.y + " for each " + ex.x + (bars.length > 40 ? ". The 40 largest are shown." : ".")), C.bars(bars.slice(0, 40), {})));
        return;
      }
      var names = ex.colour ? distinct(usable.map(function (r) { return cell(r[ex.colour]); })) : [""];
      var series = names.map(function (n, i) {
        return { name: n || ex.y, color: PALETTE[i % PALETTE.length], points: usable.filter(function (r) { return !ex.colour || cell(r[ex.colour]) === n; }).map(function (r) { return [r[ex.x], r[ex.y]]; }).sort(function (a, b) { return a[0] - b[0]; }) };
      });
      var ys = usable.map(function (r) { return r[ex.y]; }), lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
      out.appendChild(C.figure({ title: ex.y + " by " + ex.x, legend: series,
        draw: C.lines({ series: series, yFmt: fmt, xName: ex.x, xFmt: /year/i.test(ex.x) ? String : cell, yDomain: [lo - pad, hi + pad], points: kind === "points" }) }));
    }
    var box = h("div", null, h("div", { class: "field" },
      select("Across", pairs(any), ex.x, function (v) { ex.x = v; paint(); }),
      select("Up", pairs(numbers), ex.y, function (v) { ex.y = v; paint(); }),
      select("Colour by", [["", "nothing"]].concat(pairs(colours)), ex.colour, function (v) { ex.colour = v; paint(); }),
      select("Chart", [["auto", "automatic"], ["lines", "lines"], ["points", "points"], ["bars", "bars"]], ex.chart, function (v) { ex.chart = v; paint(); })), out);
    paint();
    return box;
  }
  /* Charts asked for in a results_registry.yaml: bars, lines, points, points with ranges, or a table. */
  function ownChart(spec) {
    var rows = spec.rows || [], title = spec.title || spec.id, note = spec.takeaway || spec.subtitle || null;
    var group = typeof spec.series === "string" ? spec.series : typeof spec.color === "string" ? spec.color : null;
    function table() {
      var cols = columnsOf(rows);
      return h("figure", { class: "fig" }, h("h3", null, title), note ? h("p", { class: "cap" }, note) : null, C.table(cols, rows.map(function (r) { return cols.map(function (c) { return cell(r[c]); }); }), cols.map(function (c, i) { return i; }), true));
    }
    if (!rows.length) return h("figure", { class: "fig" }, h("h3", null, title), h("p", { class: "small" }, "No rows for this chart in the loaded files."));
    var valueKey = spec.type === "bar" || spec.type === "dot_ci" ? spec.x : spec.y, labelKey = spec.type === "bar" || spec.type === "dot_ci" ? spec.y : spec.x;
    if (!rows.some(function (r) { return isNum(r[valueKey]); })) return table();
    var fmt = /^pct/.test(spec.x_format || spec.y_format || "") ? "percent" : null;
    if (spec.type === "bar") return h("figure", { class: "fig" }, h("h3", null, title), note ? h("p", { class: "cap" }, note) : null,
      C.bars(rows.slice(0, 40).filter(function (r) { return isNum(r[valueKey]); }).map(function (r) { return { label: cell(r[labelKey]), value: r[valueKey], text: fmt ? ITR.fmt(r[valueKey], fmt) : cell(r[valueKey]), color: "tuned" }; }), {}));
    if (spec.type === "dot_ci") return C.figure({ title: title, note: note, draw: C.dots({ fmt: fmt, rows: rows.slice(0, 40).filter(function (r) { return isNum(r[valueKey]); }).map(function (r) {
      return { label: cell(r[labelKey]), color: "tuned", dots: [{ v: r[valueKey], lo: r[spec.lo], hi: r[spec.hi], tip: [cell(r[labelKey]), cell(r[valueKey])] }] };
    }) }) });
    if ((spec.type === "line" || spec.type === "scatter") && rows.every(function (r) { return r[labelKey] === null || r[labelKey] === undefined || isNum(r[labelKey]); })) {
      var usable = rows.filter(function (r) { return isNum(r[valueKey]) && isNum(r[labelKey]); });
      if (!usable.length) return table();
      var names = group ? distinct(usable.map(function (r) { return cell(r[group]); })) : [String(valueKey)];
      var series = names.map(function (n, i) {
        return { name: n, color: PALETTE[i % PALETTE.length], points: usable.filter(function (r) { return !group || cell(r[group]) === n; }).map(function (r) { return [r[labelKey], r[valueKey]]; }).sort(function (a, b) { return a[0] - b[0]; }) };
      });
      var ys = usable.map(function (r) { return r[valueKey]; }), lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
      return C.figure({ title: title, note: note, legend: series, draw: C.lines({ series: series, yFmt: fmt, xName: labelKey, yDomain: [lo - pad, hi + pad], points: spec.type === "scatter" }) });
    }
    return table();
  }
  function tablesTab(state) {
    var list = tableOptions();
    if (!list.names.length) return h("p", null, "No tables are loaded.");
    var name = list.names.indexOf(state.table) >= 0 ? state.table : list.options[0].options[0][0];
    var body = h("div", null, h("p", { class: "small" }, "Loading the table\u2026"));
    ITR.table(name).then(function (rows) {
      var cols = describe(rows);
      body.textContent = "";
      body.appendChild(plot(name, rows, cols));
      body.appendChild(h("section", null, h("h2", null, "Columns"), C.table(["Column", "Type", "Range", "Empty"], cols.map(function (c) { return [c.name, c.type, c.range, c.missing ? String(c.missing) : ""]; }), [1, 2], true)));
      var names = cols.map(function (c) { return c.name; });
      body.appendChild(h("section", null, h("h2", null, "Rows"), grid("table " + name, names.map(function (c, i) { return { key: c, label: c, words: !i || cols[i].type !== "number" }; }), rows), downloads(name, rows, names)));
    }).catch(function (err) { body.textContent = ""; body.appendChild(h("p", null, String(err.message || err))); });
    var own = ITR.data.charts || [];
    return h("div", null,
      own.length ? h("div", { id: "own-charts" }, h("h2", null, "Your charts"), own.map(ownChart)) : null,
      h("p", null, "Every table read from the result files, including files no page recognises. A table under \u201cChecks on the evaluation itself\u201d tests how the scoring works, not a model."),
      h("div", { class: "field" }, select("Table", list.options, name, function (v) { ITR.go({ table: v }); }),
        list.hidden ? h("button", { type: "button", class: "button", "data-focus": "log-files", "aria-pressed": String(kept.hidden), "on:click": function () { kept.hidden = !kept.hidden; ITR.render(); } },
          (kept.hidden ? "Hide " : "Show ") + ITR.plural(list.hidden, "per-run log file")) : null),
      body);
  }

  /* ---------------------------------------------------------------- data: files */
  function parseDelimited(text) {
    var lines = text.replace(/\r\n?/g, "\n").split("\n").filter(function (l) { return l.trim().length; });
    if (!lines.length) return [];
    var first = lines[0], delim = [",", "\t", ";", "|"].sort(function (a, b) { return first.split(b).length - first.split(a).length; })[0];
    function split(line) {
      var out = [], cur = "", quoted = false;
      for (var i = 0; i < line.length; i++) {
        var ch = line[i];
        if (quoted) { if (ch === "\"" && line[i + 1] === "\"") { cur += "\""; i++; } else if (ch === "\"") quoted = false; else cur += ch; }
        else if (ch === "\"") quoted = true; else if (ch === delim) { out.push(cur); cur = ""; } else cur += ch;
      }
      out.push(cur);
      return out;
    }
    function value(v) { var t = v.trim(); if (t === "") return null; return /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t) ? Number(t) : t; }
    var head = split(first).map(function (x) { return x.trim(); });
    return lines.slice(1).map(function (l) { var v = split(l), o = {}; head.forEach(function (k, i) { o[k || "column " + (i + 1)] = value(v[i] === undefined ? "" : v[i]); }); return o; });
  }
  function flatten(o, prefix, out) {
    Object.keys(o || {}).forEach(function (k) {
      var v = o[k], key = prefix ? prefix + "." + k : k;
      if (v && typeof v === "object" && !Array.isArray(v)) flatten(v, key, out); else out[key] = v;
    });
    return out;
  }
  /* In a saved copy there is no service to read a file, so CSV and JSON are read by the browser and added as tables. */
  function readHere(file) {
    var ext = file.name.toLowerCase().split(".").pop();
    if (["csv", "tsv", "json", "jsonl", "ndjson"].indexOf(ext) < 0) return Promise.reject(new Error(file.name + ": this saved copy reads CSV and JSON only. Zip, Excel and Parquet need infinitune ui."));
    return file.text().then(function (text) {
      var rows;
      if (ext === "csv" || ext === "tsv") rows = parseDelimited(text);
      else if (ext === "json") {
        var d = JSON.parse(text), list = Array.isArray(d) ? d : Object.keys(d).map(function (k) { return d[k]; }).filter(function (v) { return Array.isArray(v) && v.length && typeof v[0] === "object"; })[0] || [d];
        rows = list.map(function (x) { return x && typeof x === "object" ? flatten(x, "", {}) : { value: x }; });
      } else rows = text.split("\n").filter(function (l) { return l.trim(); }).map(function (l) { return flatten(JSON.parse(l), "", {}); });
      if (!rows.length) throw new Error(file.name + ": no rows");
      var name = "file: " + file.name + " (added in this browser)", src = ITR.data.sources.length;
      ITR.data.sources.push({ path: file.name, bytes: file.size, sha256: "", extractor: "generic table", origin: "browser" });
      rows.forEach(function (r) { r._src = src; });
      ITR.data.tables[name] = { rows: rows, n_rows: rows.length, generic: true, hidden: false };
      return name;
    });
  }
  function reload(message) {
    return ITR.load().then(function () { ITR.render(); if (message) ITR.toast(message); });
  }
  function send(url, options) {
    return fetch(url, Object.assign({ method: "POST", credentials: "same-origin" }, options)).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (body) {
        if (!res.ok) throw new Error((body.error && body.error.message) || res.statusText);
        return body;
      });
    });
  }
  function add(files) {
    if (!files.length) return;
    var failed = function (err) { ITR.toast(String(err.message || err)); };
    if (ITR.offline) {
      var last = null;
      return files.reduce(function (chain, f) { return chain.then(function () { return readHere(f).then(function (n) { last = n; }, failed); }); }, Promise.resolve())
        .then(function () { if (last) ITR.go({ id: "tables", table: last }); });
    }
    var ok = 0;
    return files.reduce(function (chain, f) {
      return chain.then(function () {
        return send("/api/results/upload?filename=" + encodeURIComponent(f.name), { body: f, headers: { "Content-Type": "application/octet-stream" } }).then(function () { ok++; }, failed);
      });
    }, Promise.resolve()).then(function () { if (ok) return reload(ITR.plural(ok, "file") + " added").catch(failed); });
  }
  function size(bytes) { return bytes >= 1e6 ? (bytes / 1e6).toFixed(1) + " MB" : Math.ceil(bytes / 1e3).toLocaleString("en-US") + " KB"; }
  function loader() {
    var pick = h("input", { type: "file", multiple: true, "aria-label": "Add result files", "on:change": function () { add(Array.prototype.slice.call(pick.files)); } });
    var out = [h("h2", null, "Add results"), h("p", { class: "small" }, ITR.offline
      ? "This is a saved copy. It can show CSV and JSON files you pick here, until the page is closed. Open the page from infinitune ui to add zip, Excel and Parquet files."
      : "Zip archives, CSV, Excel, JSON, JSONL and Parquet. A copy is kept beside the service's data and read with the rest."), h("div", { class: "field" }, pick)];
    if (!ITR.offline) {
      var path = h("input", { type: "text", "aria-label": "A folder or file on this computer", placeholder: "A folder or file on this computer" });
      var failed = function (err) { ITR.toast(String(err.message || err)); };
      out.push(h("div", { class: "field" }, path,
        h("button", { type: "button", class: "button", "on:click": function () {
          send("/api/results/folder", { body: JSON.stringify({ path: path.value }), headers: { "Content-Type": "application/json" } }).then(function () { return reload("Folder added"); }).catch(failed);
        } }, "Add folder"),
        h("button", { type: "button", class: "button", "on:click": function () {
          send("/api/results/reset", { body: "{}", headers: { "Content-Type": "application/json" } }).then(function () { return reload("Back to the original folders"); }).catch(failed);
        } }, "Forget added files")));
    }
    return h("section", { class: "first" }, out);
  }
  function filesTab() {
    var d = ITR.data;
    var files = d.sources.map(function (s) { return { path: s.path, reader: s.extractor, bytes: s.bytes, sha256: s.sha256 }; });
    var all = h("button", { type: "button", class: "button", "on:click": function () {
      (ITR.offline ? Promise.resolve(d) : ITR.getJson("/api/results?full=1")).then(function (full) { download("infinitune_results.json", JSON.stringify(full, null, 1), "application/json"); })
        .catch(function (err) { ITR.toast(String(err.message || err)); });
    } }, "Download all the data (JSON)");
    return h("div", null,
      loader(),
      (d.warnings || []).length ? h("section", { id: "warnings" }, h("h2", null, "Problems found while reading"), h("ul", { class: "points" }, d.warnings.map(function (w) { return h("li", { class: "wrapany" }, w); }))) : null,
      (d.skipped || []).length ? h("section", null, h("h2", null, "Folders not read by default"), h("ul", { class: "points" }, d.skipped.map(function (k) {
        return h("li", { class: "wrapany" }, h("b", null, k.folder), ITR.plural(k.files, "file") + ", " + size(k.bytes) + ". To include it, add that folder by its own path, or start with " + k.include + ".");
      }))) : null,
      h("section", null, h("h2", null, "Files used"),
        h("p", { class: "small wrapany" }, ITR.plural(d.sources.length, "file") + " used of " + d.files_seen.toLocaleString("en-US") + " seen. Folders: " + (d.roots.join(", ") || "none") + ". Read " + d.generated_at + "."),
        grid("files", [{ key: "path", label: "File", words: true, wrap: true }, { key: "reader", label: "Read as", words: true }, { key: "bytes", label: "Size", show: function (r) { return size(r.bytes); } },
          { key: "sha256", label: "Checksum", words: true, wrap: true }], files),
        downloads("files", files, ["path", "reader", "bytes", "sha256"]),
        h("div", { class: "opener" }, all)));
  }

  /* ---------------------------------------------------------------- data page */
  var TABS = [["runs", "Runs"], ["tables", "Tables"], ["files", "Files"]];
  ITR.views.data = function (state) {
    var tab = TABS.some(function (t) { return t[0] === state.id; }) ? state.id : "runs";
    return h("div", { class: "grow" },
      h("h1", null, "Data"),
      h("nav", { class: "pick", "aria-label": "Data views" }, TABS.map(function (t) { return h("a", { href: ITR.link("data", t[0]), "aria-current": t[0] === tab ? "page" : null }, t[1]); })),
      tab === "runs" ? runsTab() : tab === "tables" ? tablesTab(state) : filesTab());
  };
})();
