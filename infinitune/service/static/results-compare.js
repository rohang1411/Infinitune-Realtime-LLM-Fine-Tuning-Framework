/* Configurations of one test: look at one, or compare two to four against a baseline, row by row where answers were saved. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts, stats = ITR.stats;
  var COLORS = ["simple", "c3", "c4", "prompt"];
  var MAX = 4;
  ITR.ui.sel = {}; ITR.ui.colors = {}; ITR.ui.compareAll = {}; ITR.ui.allSettings = {};

  function config(test, key) { return test.configs.filter(function (c) { return c.key === key; })[0]; }
  function runsOf(test, key) { return config(test, key).runs.map(function (id) { return test.runs[id]; }); }
  function mean(values) { values = values.filter(function (v) { return ITR.num(v) !== null; }); return values.length ? values.reduce(function (a, b) { return a + b; }, 0) / values.length : null; }
  function average(test, key) { return mean(runsOf(test, key).map(function (r) { return r.tuned && r.tuned[0]; })); }
  function seedsOf(test) { var out = {}; Object.keys(test.runs).forEach(function (id) { out[id] = test.runs[id].seed; }); return out; }

  /* The picked configurations, as the address says (on the all-tests page, kept per test instead). */
  function selection(test, state) {
    var one = state.id !== "all";
    var picked = (one ? state.c : ITR.ui.sel[test.id] || []).filter(function (k) { return config(test, k); }).slice(0, MAX);
    if (!picked.length) picked = [config(test, "default") ? "default" : test.configs[0].key];
    var base = one ? state.base : ITR.ui.sel[test.id + "/base"];
    if (picked.indexOf(base) < 0) base = picked.indexOf("default") >= 0 ? "default" : picked[0];
    return { picked: picked, base: base };
  }
  function select(test, state, picked, base) {
    C.remember(document.getElementById("view"));
    if (state.id !== "all") return ITR.go({ c: picked.length === 1 && picked[0] === "default" ? [] : picked, base: base });
    ITR.ui.sel[test.id] = picked; ITR.ui.sel[test.id + "/base"] = base;
    ITR.render();
  }
  /* The default is always blue; another takes the next free colour when picked and keeps it until removed. */
  function colors(test, picked) {
    var map = ITR.ui.colors[test.id] = ITR.ui.colors[test.id] || {};
    Object.keys(map).forEach(function (k) { if (picked.indexOf(k) < 0) delete map[k]; });
    picked.forEach(function (k) {
      if (map[k]) return;
      var used = Object.keys(map).map(function (x) { return map[x]; });
      map[k] = k === "default" ? "tuned" : COLORS.filter(function (c) { return used.indexOf(c) < 0; })[0];
    });
    return map;
  }
  /* A difference of row scores as a difference of the metric (for a loss, the scores are its negative). */
  function inMetric(test, v) { return test.metric.higher_is_better === false ? -v : v; }
  function diffCell(test, cmp) {
    var fmt = test.metric.format, a = inMetric(test, cmp.lo), b = inMetric(test, cmp.hi);
    return [ITR.fmtDiff(inMetric(test, cmp.diff), fmt) + ITR.unit(fmt), h("br"), h("span", { class: "small" }, ITR.fmtDiff(Math.min(a, b), fmt) + " to " + ITR.fmtDiff(Math.max(a, b), fmt))];
  }

  /* ---------------------------------------------------------------- the table of picked configurations */
  function table(test, state, sel, map, scores) {
    var fmt = test.metric.format, seeds = seedsOf(test);
    /* the correction covers every configuration with saved answers, not only those picked */
    var tested = test.configs.filter(function (c) { return c.key !== sel.base && !c.differs; }).map(function (c) {
      return { key: c.key, cmp: scores ? stats.compare(scores, seeds, c.runs, config(test, sel.base).runs) : null };
    }).filter(function (x) { return x.cmp; });
    var adjusted = stats.holm(tested.map(function (x) { return x.cmp.p; }));
    var head = ["Configuration", "Average", "Difference from baseline", "Could it be chance?", "Items better / worse", "Runs", "Minutes", "Memory"];
    var box = h("div", { class: "configs", role: "table" }, h("div", { class: "config head", role: "row" }, head.map(function (x, i) { return h("span", { class: i && i !== 3 ? "n" : null, role: "columnheader" }, x); })));
    var single = false, seedNotes = [];
    sel.picked.forEach(function (key) {
      var c = config(test, key), runs = runsOf(test, key), isBase = key === sel.base;
      if (runs.length === 1) single = true;
      var diff, chance = "", counts = "";
      var cmp = !isBase && scores && !c.differs ? stats.compare(scores, seeds, c.runs, config(test, sel.base).runs) : null;
      if (isBase) diff = "baseline";
      else if (c.differs) diff = h("span", { class: "small" }, "Not the same test (" + c.differs + " differ), so no difference is shown.");
      else if (cmp) {
        diff = diffCell(test, cmp);
        var i = tested.map(function (x) { return x.key; }).indexOf(key);
        chance = i >= 0 && adjusted[i] < 0.05 ? "clear" : "could be chance";
        var link = function (n, word, good) {
          var graded = stats.threshold(scores) > 0;
          return h("a", { href: ITR.link("tests", test.id, { mode: "advanced", c: sel.picked, base: sel.base, run: cmp.runs[0], vs: cmp.baseRuns[0], group: good ? (graded ? "helped" : "fixed") : (graded ? "hurt" : "broken") }) }, n.toLocaleString("en-US") + " " + word);
        };
        counts = [link(cmp.better, "better", true), h("br"), link(cmp.worse, "worse", false)];
        seedNotes.push(c.label + ": runs " + cmp.runs.map(function (r) { return seeds[r]; }).join(", ") + " against " + cmp.baseRuns.map(function (r) { return seeds[r]; }).join(", "));
      } else {
        var a = average(test, key), b = average(test, sel.base);
        diff = a === null || b === null ? "not measured" : [ITR.fmtDiff(a - b, fmt) + ITR.unit(fmt), h("br"), h("span", { class: "small" }, "no saved answers for this run")];
      }
      var minutes = mean(runs.map(function (r) { return r.minutes; })), gb = mean(runs.map(function (r) { return r.peak_gpu_gb; }));
      var cell = function (label, content, cls) { return h("span", { class: cls === undefined ? "n" : cls, "data-label": label, role: "cell" }, content); };
      var dot = h("span", { class: "dot c-" + map[key], "aria-hidden": "true" });
      box.appendChild(h("div", { class: "config", role: "row" },
        h("span", { class: "name", role: "cell" }, dot, h("span", null, c.label, !isBase && sel.picked.length > 1 ? [h("br"), h("button", { type: "button", class: "link", "on:click": function () { select(test, state, sel.picked, key); } }, "Use as baseline")] : null)),
        cell("Average", ITR.fmt(average(test, key), fmt)), cell("Difference", diff), cell("Chance", chance, ""), cell("Items", counts), cell("Runs", String(runs.length)),
        cell("Minutes", minutes === null ? "" : ITR.fmt(minutes, "min")), cell("Memory", gb === null ? "" : ITR.fmt(gb, "gb"))));
    });
    var notes = [h("p", { class: "small" }, "Ranges are for the choice of test items. They do not include training luck." + (single ? " One of these has a single run." : "")),
      tested.length > 1 ? h("p", { class: "small" }, "\u201cClear\u201d allows for having compared " + tested.length + " configurations with the baseline (Holm\u2019s correction). The range itself is not adjusted.") : null,
      seedNotes.length ? h("p", { class: "small" }, "Saved answers compared. " + seedNotes.join(". ") + ".") : null];
    return h("div", null, box, notes);
  }

  function dotsFigure(test, sel, map) {
    var fmt = test.metric.format;
    return C.figure({
      title: test.metric.label + ", one dot per run",
      note: "Each line is the 95% range for that run\u2019s score." + (test.metric.higher_is_better === false ? " Lower is better." : ""),
      draw: C.dots({ fmt: fmt, ref: average(test, sel.base), refName: "baseline average", rows: sel.picked.map(function (key) {
        return { label: config(test, key).label, key: test.id + "|" + key, color: map[key], dots: runsOf(test, key).map(function (r) {
          var t = r.tuned || [null, null, null];
          return { v: t[0], lo: t[1], hi: t[2], tip: [config(test, key).label + ", run " + r.seed, ITR.fmt(t[0], fmt) + " (" + ITR.fmt(t[1], fmt) + " to " + ITR.fmt(t[2], fmt) + ")"] };
        }) };
      }) }),
      table: { head: ["Run", "Score", "Range"], rows: [].concat.apply([], sel.picked.map(function (key) {
        return runsOf(test, key).map(function (r) { var t = r.tuned || []; return [config(test, key).label + ", run " + r.seed, ITR.fmt(t[0], fmt), ITR.fmt(t[1], fmt) + " to " + ITR.fmt(t[2], fmt)]; });
      })) },
    });
  }

  function settings(test, sel, redraw) {
    var values = sel.picked.map(function (key) { return runsOf(test, key)[0].config || {}; });
    var names = values.reduce(function (all, v) { Object.keys(v).forEach(function (k) { if (all.indexOf(k) < 0) all.push(k); }); return all; }, []);
    var differ = names.filter(function (k) { return values.some(function (v) { return String(v[k]) !== String(values[0][k]); }); });
    var all = ITR.ui.allSettings[test.id], shown = all ? names : differ;
    var toggle = h("button", { type: "button", class: "link", "data-focus": "all-settings", "on:click": function () { ITR.ui.allSettings[test.id] = !all; redraw(); } }, all ? "Show only settings that differ" : "Show all settings");
    return h("div", { class: "fig" }, h("h3", null, all || sel.picked.length < 2 ? "Settings" : "Settings that differ"),
      sel.picked.length < 2 && !all ? h("p", { class: "small" }, "Pick a second configuration to see what differs.")
        : shown.length ? C.table(["Setting"].concat(sel.picked.map(function (k) { return config(test, k).label; })), shown.map(function (k) { return [k.replace(/_/g, " ")].concat(values.map(function (v) { return v[k] === undefined ? "not set" : String(v[k]); })); }))
          : h("p", { class: "small" }, "No recorded setting differs."), toggle);
  }

  function smooth(points) {
    return points.map(function (p, i) {
      var part = points.slice(Math.max(0, i - 4), i + 1);
      return [p[0], part.reduce(function (s, q) { return s + q[1]; }, 0) / part.length];
    });
  }
  function curves(test, sel, map) {
    var table = (ITR.data.tables.train_curves || {}).rows || [];
    var skipped = false;
    var series = sel.picked.map(function (key) {
      var id = config(test, key).runs.filter(function (r) { return table.some(function (x) { return x.run === r; }); })[0];
      var points = table.filter(function (x) { return x.run === id && ITR.num(x.loss) !== null; }).map(function (x) { return [x.step, x.loss]; }).sort(function (a, b) { return a[0] - b[0]; });
      if (points.length > 2 && points[0][1] > 3 * points[1][1]) { points = points.slice(1); skipped = true; }
      return { name: config(test, key).label, color: map[key], points: smooth(points), raw: points };
    }).filter(function (q) { return q.points.length; });
    if (!series.length) return null;
    var masked = sel.picked.map(function (k) { return String((runsOf(test, k)[0].config || {}).label_masking); });
    var mixed = masked.some(function (v) { return v !== masked[0]; });
    return C.figure({ title: "Training loss", note: "Average of the last five logged points; the faint line is each point. One run per configuration." + (skipped ? " A very large first point is left out." : "")
        + (mixed ? " A run with loss on the whole text measures its loss differently, so its height cannot be compared with the others." : ""),
      legend: series, draw: C.lines({ series: series, yFmt: "dec2", xName: "Training step" }) });
  }

  function compareAll(test, sel, scores) {
    var fmt = test.metric.format, seeds = seedsOf(test);
    var rows = test.configs.filter(function (c) { return c.key !== sel.base && !c.differs; }).map(function (c) {
      var cmp = scores ? stats.compare(scores, seeds, c.runs, config(test, sel.base).runs) : null;
      if (!cmp) return null;
      var a = inMetric(test, cmp.lo), b = inMetric(test, cmp.hi);
      return { label: c.label, v: inMetric(test, cmp.diff), lo: Math.min(a, b), hi: Math.max(a, b) };
    }).filter(Boolean);
    return C.figure({ title: "Every configuration against " + config(test, sel.base).label, note: "Difference from the baseline with its 95% range, in the order of the settings, not of the results." + (test.metric.higher_is_better === false ? " Below zero is better." : ""),
      empty: "No two configurations have saved answers to compare.",
      draw: C.dots({ fmt: fmt, ref: 0, refName: "no change", rows: rows.map(function (r) {
        return { label: r.label, color: "tuned", dots: [{ v: r.v, lo: r.lo, hi: r.hi, tip: [r.label, ITR.fmtDiff(r.v, fmt) + ITR.unit(fmt) + " (" + ITR.fmtDiff(r.lo, fmt) + " to " + ITR.fmtDiff(r.hi, fmt) + ")"] }] };
      }) }),
      table: { head: ["Configuration", "Difference", "Range"], rows: rows.map(function (r) { return [r.label, ITR.fmtDiff(r.v, fmt), ITR.fmtDiff(r.lo, fmt) + " to " + ITR.fmtDiff(r.hi, fmt)]; }) } });
  }

  function draw(test, state) {
    var box = h("div");
    if (!test.configs.length) { box.appendChild(h("p", null, "No full-size run of this test is loaded.")); return box; }
    function redraw(scores) { ITR.keepFocus(box, function () { paint(scores); }); }
    function paint(scores) {
      var sel = selection(test, state), map = colors(test, sel.picked), full = sel.picked.length >= MAX;
      box.textContent = "";
      var others = test.configs.length - 1;
      box.appendChild(h("p", null, others ? "Pick one to look at it alone, or up to four to compare them. " + (sel.picked.length < 2 ? ITR.plural(others, "other configuration") + " can be added." : "")
        : "Only the default settings have been run at full size for this test. New configurations appear here when their result files arrive."));
      box.appendChild(h("div", { class: "chips", role: "group", "aria-label": "Configurations" }, test.configs.map(function (c) {
        var on = sel.picked.indexOf(c.key) >= 0;
        return h("button", { type: "button", class: "chip" + (on ? " c-" + map[c.key] : ""), "aria-pressed": String(on), disabled: !on && full,
          title: !on && full ? "Four are selected. Remove one first." : null, "on:click": function () {
            var picked = on ? sel.picked.filter(function (k) { return k !== c.key; }) : sel.picked.concat([c.key]);
            if (picked.length) select(test, state, picked, sel.base);
          } }, h("span", { class: "dot", "aria-hidden": "true" }), c.label);
      })));
      box.appendChild(dotsFigure(test, sel, map));
      box.appendChild(table(test, state, sel, map, scores));
      if (others > 1) {
        var open = ITR.ui.compareAll[test.id];
        box.appendChild(h("button", { type: "button", class: "button", "data-focus": "compare-all", "aria-expanded": String(!!open), "on:click": function () { ITR.ui.compareAll[test.id] = !open; redraw(scores); } }, open ? "Hide the comparison of all" : "Compare all"));
        if (open) box.appendChild(compareAll(test, sel, scores));
      }
      box.appendChild(settings(test, sel, function () { redraw(scores); }));
      var loss = curves(test, sel, map);
      if (loss) box.appendChild(loss);
      if (state.id !== "all" && navigator.clipboard) {
        box.appendChild(h("p", null, h("button", { type: "button", class: "link", "on:click": function () { navigator.clipboard.writeText(location.href).then(function () { ITR.toast("Link copied"); }, function () { ITR.toast("The browser did not allow copying. Copy the address from its bar."); }); } }, "Copy a link to this comparison")));
      }
    }
    redraw(null);
    ITR.scores(test.id).then(redraw).catch(function () { /* totals only: the table says so */ });
    return box;
  }
  ITR.addSection({ id: "configs", title: "Configurations", order: 20, applies: function (t) { return t.kind === "eval"; }, draw: draw });
})();
