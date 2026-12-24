/* Advanced sections for the four system tests: the safety check, the news stream, live delivery and training speed.
 * Numbers come from the result tables; names and plain readings come from tests.yaml through the test's `text`. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts;
  var chosen = { run: null, earlier: false, technical: false };              /* what the reader picked; kept across redraws */

  function rows(name) { return ((ITR.data.tables || {})[name] || {}).rows || []; }
  function add(id, title, order, kind, draw) { ITR.addSection({ id: id, title: title, order: order, applies: function (t) { return t.kind === kind; }, draw: draw }); }
  function uniq(list) { return list.filter(function (v, i, a) { return a.indexOf(v) === i; }); }
  function sum(list, field) { return list.reduce(function (n, r) { return n + (r[field] || 0); }, 0); }
  function range(values, fmt) {
    values = values.filter(function (v) { return ITR.num(v) !== null; });
    if (!values.length) return "not measured";
    var lo = ITR.fmt(Math.min.apply(null, values), fmt), hi = ITR.fmt(Math.max.apply(null, values), fmt);
    return lo === hi ? lo : lo + " to " + hi;
  }
  function none(text) { return h("p", { class: "small" }, text); }
  function note(text) { return h("p", { class: "small" }, text); }
  function toggle(label, pressed, onClick, name) { return h("button", { type: "button", class: "button", "data-focus": name || null, "aria-pressed": String(pressed), "on:click": onClick }, label); }

  /* ---------------------------------------------------------------- the news stream */
  function experiments() {
    var out = [];
    rows("stream_series").forEach(function (r) {
      if (r.transport === "in-process" && !out.some(function (e) { return e.run === r.run && e.experiment === r.experiment; })) out.push({ experiment: r.experiment, run: r.run });
    });
    return out.sort(function (a, b) { return a.experiment < b.experiment ? -1 : a.experiment > b.experiment ? 1 : 0; });
  }
  function current() {
    var all = experiments();
    return all.filter(function (e) { return e.run === chosen.run; })[0] || all.filter(function (e) { return e.run === "main_run"; })[0] || all[0] || null;
  }
  function runName(test, run) { return (test.text.run_names || {})[run] || run; }
  function policyName(test, arm, label) { return (test.text.policy_names || {})[arm] || String(label || arm).replace(/^\w+ \u00b7 /, ""); }
  function runPicker(test) {
    var all = experiments(), now = current();
    if (all.length < 2) return null;
    return h("div", { class: "chips", role: "group", "aria-label": "Which experiment" }, all.map(function (e) {
      return h("button", { type: "button", class: "chip", "aria-pressed": String(e === now || e.run === now.run), "on:click": function () { chosen.run = e.run; ITR.render(); } }, runName(test, e.run));
    }));
  }
  var LINES = [["A", "prompt"], ["C", "simple"], ["D", "tuned"]];
  function seriesOf(exp) { return rows("stream_series").filter(function (r) { return r.run === exp.run && r.experiment === exp.experiment && r.transport === "in-process"; }); }

  /* One chart per run, the same axes in each. `field` is "acc" (next unseen news) or "anchor_acc" (the old test set). */
  function panels(test, field) {
    var exp = current();
    if (!exp) return none("No stream run is loaded.");
    var all = seriesOf(exp), seeds = uniq(all.map(function (r) { return r.seed; })).sort(), windows = rows("stream_windows");
    var kinds = test.text.window_names || {};
    return h("div", { class: "panels" }, seeds.map(function (seed) {
      var lines = LINES.map(function (l) {
        var pts = all.filter(function (r) { return r.seed === seed && r.arm_id === l[0] && ITR.num(r[field]) !== null; }).sort(function (a, b) { return a.step - b.step; });
        return { name: policyName(test, l[0]).split(":")[0], color: l[1], points: pts.map(function (r) { return [r.step, r[field]]; }) };
      }).filter(function (q) { return q.points.length; });
      var bands = windows.filter(function (w) { return w.run === exp.run && w.experiment === exp.experiment && w.seed === seed; }).map(function (w) {
        return { from: w.start_step, to: w.end_step, name: "Damaged data: " + (kinds[w.kind] || w.kind) };
      });
      var table = uniq([].concat.apply([], lines.map(function (q) { return q.points.map(function (p) { return p[0]; }); }))).sort(function (a, b) { return a - b; });
      return C.figure({
        title: "Run " + seed,
        note: bands.length ? "Shaded: damaged data, " + bands.map(function (b) { return b.name.replace("Damaged data: ", "") + " at steps " + b.from.toLocaleString("en-US") + " to " + b.to.toLocaleString("en-US"); }).join("; ") + "." : null,
        legend: lines, draw: C.lines({ series: lines, yFmt: "percent", xName: "Training step", bands: bands, yDomain: [0, 1] }),
        table: { head: ["Step"].concat(lines.map(function (q) { return q.name; })), rows: table.map(function (x) {
          return [x.toLocaleString("en-US")].concat(lines.map(function (q) { var p = q.points.filter(function (pt) { return pt[0] === x; })[0]; return p ? ITR.fmt(p[1], "percent") : ""; }));
        }) },
      });
    }));
  }
  add("accuracy", "Accuracy over time", 10, "stream", function (test) {
    return h("div", null, runPicker(test), note("Each point scores the model in use on the next batch of news it has not seen. The two experiments are never averaged together."), panels(test, "acc"));
  });

  add("forgetting", "Did it forget?", 20, "stream", function (test) {
    var exp = current();
    if (!exp) return none("No stream run is loaded.");
    var all = seriesOf(exp), seeds = uniq(all.map(function (r) { return r.seed; }));
    function of(arm) { return all.filter(function (r) { return r.arm_id === arm; }); }
    var lastStep = Math.max.apply(null, all.map(function (r) { return r.step; }));
    var ends = of(test.text.none_arm || "A").filter(function (r) { return r.step === lastStep; }).map(function (r) { return r.anchor_acc; });
    var strict = of("C"), startedWith = {};
    strict.slice().sort(function (a, b) { return a.step - b.step; }).forEach(function (r) { if (!(r.seed in startedWith)) startedWith[r.seed] = r.served; });
    var unchanged = strict.filter(function (r) { return r.served === startedWith[r.seed]; }).length;
    var say = [];
    if (strict.length) say.push("The strict check averaged " + range(seeds.map(function (s) {
      var mine = strict.filter(function (r) { return r.seed === s && ITR.num(r.anchor_acc) !== null; });
      return mine.length ? mine.reduce(function (n, r) { return n + r.anchor_acc; }, 0) / mine.length : null;
    }), "percent") + " on the old news. It was still using the model it started with at " + unchanged + " of " + strict.length + " checks" + (unchanged * 2 > strict.length ? ", so it kept the old news mainly by changing little." : "."));
    if (ends.length) say.push("With no check the model ended at " + range(ends, "percent") + " on the old news.");
    return h("div", null, say.map(function (t) { return h("p", null, t); }), note("Accuracy on a fixed set of news from before the changes. The same steps and shading as above."), panels(test, "anchor_acc"));
  });

  add("decisions", "What each policy accepted and refused", 30, "stream", function (test) {
    var exp = current();
    if (!exp) return none("No stream run is loaded.");
    var mine = rows("stream_arms").filter(function (r) { return r.experiment === exp.experiment && !r.duplicate_of && (r.run === exp.run || r.transport === "kafka"); });
    if (exp.run !== "main_run") mine = mine.filter(function (r) { return r.run === exp.run; });
    var keys = uniq(mine.map(function (r) { return r.arm_id + "|" + r.transport; })).sort();
    var table = keys.map(function (key) {
      var of = mine.filter(function (r) { return r.arm_id + "|" + r.transport === key; });
      return [policyName(test, of[0].arm_id, of[0].arm_label) + (of[0].transport === "kafka" ? " (one run, over Kafka)" : "") + (of[0].registered === "exploratory" ? " (added after the plan)" : ""),
        sum(of, "harmful_promoted") + " of " + sum(of, "harmful_total"), sum(of, "good_refused") + " of " + sum(of, "good_total"),
        range(of.map(function (r) { return r.served_acc; }), "percent"), String(of.length)];
    });
    return h("div", null, runPicker(test), C.table(["Policy", "Harmful updates accepted", "Good updates refused", "Average accuracy", "Runs"], table, null, true),
      note("Summed over the runs. Harm is judged against the version each policy was using, so the totals differ."));
  });

  function measure(test, name, value) {
    var label = (test.text.measures || {})[name] || name.replace(/_/g, " "), shown;
    if (/_in_spans$|_rate$/.test(name)) shown = ITR.fmt(value, "percent");
    else if (/points$/.test(name)) shown = ITR.fmtDiff(value, "dec2");
    else shown = typeof value === "number" ? value.toLocaleString("en-US") : String(value);
    return [label, shown];
  }
  add("predictions", "What we predicted, and what happened", 40, "stream", function (test) {
    var all = rows("stream_hypotheses").slice().sort(function (a, b) { return a.id < b.id ? -1 : 1; });
    if (!all.length) return none("No written predictions are loaded.");
    return h("div", null, note("Each was written down before its run. The plain sentence is our reading of it; the registered wording is shown as written."), all.map(function (p) {
      var seeds = (p.per_seed || []).map(function (s) { return s.seed; });
      var names = uniq([].concat.apply([], (p.per_seed || []).map(function (s) { return Object.keys(s).filter(function (k) { return k !== "seed"; }); })));
      return h("div", { class: "claim" },
        h("p", { class: "plain" }, p.id + ". " + ((test.text.predictions || {})[p.id] || p.criterion)),
        h("p", { class: "small" }, "Registered wording: ", h("span", { class: "registered" }, p.criterion)),
        h("p", { class: "outcome " + (p.holds ? "yes" : p.holds === false ? "no" : "") }, p.holds ? "Held" : p.holds === false ? "Did not hold" : "Not decided yet",
          h("span", { class: "small" }, " \u00b7 measured on " + ITR.plural(seeds.length, "run"))),
        C.table(["Measured"].concat(seeds.map(function (s) { return "Run " + s; })), names.map(function (n) {
          return [measure(test, n, 0)[0]].concat((p.per_seed || []).map(function (s) { return s[n] === undefined ? "" : measure(test, n, s[n])[1]; }));
        })));
    }));
  });

  add("drift", "How much the data drifted", 50, "stream", function () {
    var all = rows("drift_probe");
    if (!all.length) return none("The drift check is not loaded.");
    var names = uniq(all.map(function (r) { return r.trained_on; }));
    var lines = names.map(function (n, i) {
      return { name: "Model " + n, color: i ? "tuned" : "simple", points: all.filter(function (r) { return r.trained_on === n; }).sort(function (a, b) { return a.year - b.year; }).map(function (r) { return [r.year, r.accuracy]; }) };
    });
    var years = uniq(all.map(function (r) { return r.year; })).sort();
    return C.figure({ title: "A model that is never updated gets worse on newer headlines", note: "Accuracy by year on " + range(all.map(function (r) { return r.n; }), "int") + " held-out headlines per year. One run each.",
      legend: lines, draw: C.lines({ series: lines, yFmt: "percent", xName: "Year of the headlines", yDomain: [0, 1] }),
      table: { head: ["Year"].concat(lines.map(function (q) { return q.name; })), rows: years.map(function (y) {
        return [String(y)].concat(lines.map(function (q) { var p = q.points.filter(function (pt) { return pt[0] === y; })[0]; return p ? ITR.fmt(p[1], "percent") : ""; }));
      }) } });
  });

  /* ---------------------------------------------------------------- the safety check */
  function studies() {
    var out = [];
    rows("gate_cycles").forEach(function (r) { if (!r.quick && out.indexOf(r.study) < 0) out.push(r.study); });
    return out.map(function (id) {
      /* the first version of each study has no model to be compared with, so it is not a decision about an update */
      var of = rows("gate_cycles").filter(function (r) { return r.study === id && r.level_order < 99; });
      return { id: id, rows: of, margin: of.length ? of[0].margin : null, label: of.length ? String(of[0].study_label).replace(/^Colab \w+ session \w+: /, "") : id };
    }).filter(function (s) { return s.rows.length; }).sort(function (a, b) { return b.margin - a.margin; });
  }
  function levelName(r) { return r.damage === "no damage" ? "No damage" : r.damage; }
  function decisions(study) {
    var levels = uniq(study.rows.slice().sort(function (a, b) { return a.level_order - b.level_order; }).map(levelName));
    var accepted = study.rows.filter(function (r) { return r.promoted; }).length;
    return C.figure({
      title: "Change in accuracy, one dot per update",
      note: "Each line is the 95% range. An update is accepted when its whole range lies above the line, which allows a loss of " + ITR.fmtDiff(study.margin, "percent", false) + " points. Accepted here: " + accepted + " of " + study.rows.length + ".",
      draw: C.dots({ fmt: "percent", ref: -study.margin, refName: "allowed", rows: levels.map(function (level) {
        return { label: level, color: "tuned", dots: study.rows.filter(function (r) { return levelName(r) === level; }).map(function (r) {
          return { v: r.delta, lo: r.delta_lo, hi: r.delta_hi, tip: [level, ITR.fmtDiff(r.delta, "percent") + " points", r.promoted ? "Accepted" : "Refused"] };
        }) };
      }) }),
      table: { head: ["Damage", "Change", "Range", "Decision"], rows: study.rows.map(function (r) {
        return [levelName(r), ITR.fmtDiff(r.delta, "percent") + " points", ITR.fmtDiff(r.delta_lo, "percent") + " to " + ITR.fmtDiff(r.delta_hi, "percent"), r.promoted ? "Accepted" : "Refused"];
      }) },
    });
  }
  add("every-decision", "Every decision", 10, "gate", function () {
    var all = studies();
    if (!all.length) return none("No study of the safety check is loaded.");
    var main = all[0], rest = all.slice(1);
    var box = h("div", null, h("p", { class: "small" }, (rows("curve_rules").length ? "An earlier, smaller study on one dataset. " : "") + "Confirmation study, with the margin fixed before it ran: " + main.label + "."), decisions(main));
    if (rest.length) {
      var refused = rest.every(function (s) { return s.rows.every(function (r) { return !r.promoted; }); });
      box.appendChild(h("p", { class: "fig" }, toggle(chosen.earlier ? "Hide the earlier studies" : "Show the " + ITR.plural(rest.length, "earlier study", "earlier studies"), chosen.earlier, function () { chosen.earlier = !chosen.earlier; ITR.render(); }, "earlier-studies")));
      if (chosen.earlier) {
        if (refused) box.appendChild(h("p", null, "These allowed no loss at all, and refused every update, including the clean ones: a clean update measures about the same as the model before it, so its range always reaches below zero."));
        rest.forEach(function (s) { box.appendChild(h("h3", { class: "fig" }, s.label)); box.appendChild(decisions(s)); });
      }
    }
    return box;
  });
  /* The confirmation study's table, then the same for each earlier study once "Show the earlier studies" is on. */
  function perStudy(table) {
    var all = studies();
    return [table(all[0])].concat(chosen.earlier ? all.slice(1).map(function (s) {
      var one = table(s);
      return one && h("div", { class: "fig" }, h("h3", null, s.label), one);
    }) : []);
  }
  function marginTable(study) {
    var sweep = rows("gate_margin_sweep").filter(function (r) { return r.study === study.id; });
    if (!sweep.length) return null;
    var margins = uniq(sweep.map(function (r) { return r.margin; })).sort(function (a, b) { return a - b; });
    var levels = uniq(sweep.slice().sort(function (a, b) { return a.level_order - b.level_order; }).map(levelName));
    return C.table(["Damage, and loss allowed"].concat(margins.map(function (m) { var v = ITR.fmtDiff(m, "percent", false).replace(/\.0$/, ""); return v + (v === "1" ? " point" : " points") + (Math.abs(m - study.margin) < 1e-9 ? " (used)" : ""); })), levels.map(function (level) {
      return [level].concat(margins.map(function (m) {
        var r = sweep.filter(function (x) { return levelName(x) === level && x.margin === m; })[0];
        return r ? r.promoted + " of " + r.cycles : "";
      }));
    }), null, true);
  }
  function repeatsTable(study) {
    var levels = rows("gate_levels").filter(function (r) { return r.study === study.id; }).sort(function (a, b) { return a.level_order - b.level_order; });
    if (!levels.length) return null;
    return C.table(["Damage", "Updates tried", "Accepted", "95% range for the share accepted", "Average change"], levels.map(function (r) {
      return [levelName(r), String(r.cycles), String(r.promoted), ITR.fmt(r.promote_lo, "percent") + " to " + ITR.fmt(r.promote_hi, "percent"), ITR.fmtDiff(r.mean_delta, "percent") + " points"];
    }), null, true);
  }
  add("margin", "How the margin changes the outcome", 20, "gate", function () {
    var main = studies()[0];
    if (!main || !marginTable(main)) return none("No study saved the scores needed to judge it again at other margins.");
    return h("div", null, perStudy(marginTable), note("Updates accepted, when a study\u2019s saved scores are judged again allowing a different loss of accuracy. Only the margin marked \u201cused\u201d was fixed before that study ran."));
  });
  add("repeats", "Repeats per damage level", 30, "gate", function () {
    var main = studies()[0];
    if (!main || !repeatsTable(main)) return none("No study of the safety check is loaded.");
    return h("div", null, perStudy(repeatsTable), note("So few repeats per level leave wide ranges."));
  });

  /* ---------------------------------------------------------------- the safety check against graded label damage */
  add("curve", "Damage limit, step by step", 5, "gate", function (test) {
    var all = rows("curve_levels");
    if (!all.length) return none("The study with graded damage is not loaded.");
    var latest = Math.max.apply(null, all.map(function (r) { return r._src; }));
    var levels = all.filter(function (r) { return r._src === latest; }).sort(function (a, b) { return a.level_order - b.level_order; });
    var rules = rows("curve_rules").filter(function (r) { return r._src === latest; });
    var datasets = uniq(levels.map(function (r) { return r.dataset; })).sort();
    var of = function (ds) { return levels.filter(function (r) { return r.dataset === ds; }); };
    var chart = C.figure({ title: "Share of updates accepted, by share of training labels wrong", legend: datasets.map(function (ds, i) { return { name: ds, color: i ? "simple" : "tuned" }; }),
      draw: C.lines({ series: datasets.map(function (ds, i) { return { name: ds, color: i ? "simple" : "tuned", points: of(ds).map(function (r) { return [r.flipped, r.promote_rate]; }) }; }),
        yFmt: "percent", xName: "Labels wrong", xFmt: function (v) { return Math.round(v * 100) + "%"; }, yDomain: [0, 1] }),
      table: { head: ["Damage", "Dataset", "Updates tried", "Accepted", "95% range for the share accepted", "Average change"], rows: levels.map(function (r) {
        return [r.damage, r.dataset, String(r.cycles), String(r.promoted), ITR.fmt(r.promote_lo, "percent") + " to " + ITR.fmt(r.promote_hi, "percent"), ITR.fmtDiff(r.mean_delta, "percent") + " points"];
      }) } });
    var ids = uniq(rules.map(function (r) { return r.id; })).sort();
    var names = ((test.text || {}).rules || {});
    var judged = C.table(["Rule fixed before the run"].concat(datasets), ids.map(function (id) {
      var one = rules.filter(function (r) { return r.id === id; });
      return [names[id] || one[0].rule].concat(datasets.map(function (ds) { var r = one.filter(function (x) { return x.dataset === ds; })[0]; return r ? (r.met ? "Held" : "Did not hold") : "Not judged"; }));
    }), datasets.map(function (_, i) { return i + 1; }), true);
    return h("div", null, chart, h("h3", { class: "fig" }, "Rules set in advance"), judged,
      note("Each update is judged against the same first model on " + range(levels.map(function (r) { return r.n_eval; }), "int") + " test reviews, so the updates are not independent and the ranges are too narrow."));
  });

  /* ---------------------------------------------------------------- reproducing a published result */
  add("repro-runs", "Each run against the paper", 10, "repro", function () {
    var all = rows("repro_runs");
    if (!all.length) return none("No run on the paper\u2019s data is loaded.");
    var latest = Math.max.apply(null, all.map(function (r) { return r._src; }));
    var runs = all.filter(function (r) { return r._src === latest; }).sort(function (a, b) { return a.seed - b.seed; });
    var n = function (v) { return ITR.num(v) === null ? "not computed" : v.toFixed(1); };
    var word = { "REPRODUCED": "Matched", "CLOSE": "Close", "NOT REPRODUCED": "Below the paper" };
    var first = runs[0];
    return h("div", null, C.table(["Run", "BLEU", "Capital letters counted", "Before training", "Against the paper"], runs.map(function (r) {
      return [String(r.seed), n(r.bleu), n(r.bleu_case_sensitive), n(r.base_bleu), word[r.verdict] || r.verdict];
    }), [4], true), note("The paper reports " + n(first.paper_bleu) + ". Set before the run: within " + n(first.reproduced_within) + " points is a match, within " + n(first.close_within) + " is close. BLEU ignores capital letters, as the official scorer does; the stricter value is shown beside it."));
  });
  add("repro-differences", "Where we differ from the paper", 20, "repro", function () {
    var all = rows("repro_differences");
    if (!all.length) return none("No run on the paper\u2019s data is loaded.");
    return h("ul", null, all.map(function (r) { return h("li", null, r.difference); }));
  });

  /* ---------------------------------------------------------------- serving under load */
  var SERVED = { "vllm/via_infinitune": "vLLM through InfiniTune", "vllm/direct": "vLLM alone", "peft/via_infinitune": "Built-in server" };
  function servedName(r) { return SERVED[r.engine + "/" + r.path] || (r.engine === "peft" ? "Built-in server" : r.engine); }
  function latest(name) {
    var all = rows(name), paths = rows("serving_paths");
    if (!paths.length) return [];
    var src = Math.max.apply(null, paths.map(function (r) { return r._src; }));
    return all.filter(function (r) { return r._src === src; });
  }
  add("serving-levels", "Response time at each load", 10, "serving", function () {
    var paths = latest("serving_paths"), levels = latest("serving_levels");
    if (!paths.length) return none("No load test is loaded.");
    var ms = function (v) { return ITR.num(v) === null ? "not measured" : ITR.fmt(v, "int") + " ms"; };
    var drawn = paths.filter(function (p) { return levels.some(function (l) { return l.engine === p.engine && l.path === p.path; }); });
    var colors = ["tuned", "simple", "prompt"];
    var series = drawn.map(function (p, i) {
      return { name: servedName(p), color: colors[i % 3], points: levels.filter(function (l) { return l.engine === p.engine && l.path === p.path && ITR.num(l.p95_ms) !== null; })
        .sort(function (a, b) { return a.qps - b.qps; }).map(function (l) { return [l.qps, l.p95_ms]; }) };
    });
    var limit = paths[0].limit_ms;
    var chart = series.length ? C.figure({ title: "Slow end of response time (95 in 100 faster), by requests a second", legend: series,
      draw: C.lines({ series: series, yFmt: "int", xName: "Requests a second", refs: ITR.num(limit) === null ? [] : [{ y: limit, name: "limit" }], points: false }),
      table: { head: ["Server", "Requests a second", "Answered a second", "Half within", "95 in 100 within", "Failed", "Met the limit"], rows: levels.slice().sort(function (a, b) {
        return (a.engine + a.path) < (b.engine + b.path) ? -1 : (a.engine + a.path) > (b.engine + b.path) ? 1 : a.qps - b.qps;
      }).map(function (l) {
        return [servedName(l), String(l.qps), ITR.num(l.achieved_qps) === null ? "not measured" : l.achieved_qps.toFixed(2), ms(l.p50_ms), ms(l.p95_ms), ITR.fmt(l.error_rate, "percent"),
          l.result === "pass" ? "Yes" : l.result === "fail" ? "No" : "Unclear"];
      }) } }) : null;
    var notes = paths.filter(function (p) { return p.status !== "ok" || p.infeasible; }).map(function (p) {
      return h("p", null, servedName(p) + ": " + (p.status !== "ok" ? "did not run. " + (p.reason || "") : p.infeasible));
    });
    return h("div", null, chart, notes, note("Requests arrive at random moments, as from many separate users. Each level counts only after a warm-up."));
  });
  add("serving-swaps", "Swapping the model while requests run", 20, "serving", function (test) {
    var swaps = latest("serving_swaps");
    if (!swaps.length) return none("No swap test is loaded.");
    var s = swaps[0];
    if (s.status !== "ok") return h("p", null, "The swap part did not finish. " + (s.reason || ""));
    var ms = function (v) { return ITR.num(v) === null ? "not measured" : ITR.fmt(v, "int") + " ms"; };
    var names = ((test.text || {}).rules || {});
    return h("div", null, C.table(["Over " + ITR.plural(s.swaps || 0, "swap"), "Value"], [["Requests a second during the test", String(s.qps)], ["Requests in the run with swaps", String(s.requests)],
      ["Failed requests", String(s.failed)], ["95 in 100 within, no swaps", ms(s.p95_steady_ms)], ["95 in 100 within, during a swap", ms(s.p95_during_ms)],
      ["Half of swaps took", ms(s.load_p50_ms)], ["95 in 100 swaps took", ms(s.load_p95_ms)]]),
      h("h3", { class: "fig" }, "Rules set in advance"),
      C.table(["Rule", "Result"], ["S1", "S2", "S3", "S4"].map(function (id) { return [names[id] || id, s[id.toLowerCase()] ? "Held" : "Did not hold"]; })));
  });

  /* ---------------------------------------------------------------- continual updating on an undamaged stream */
  var DRIFT_LINES = [["A_no_gate", "tuned"], ["D_fresh_only", "prompt"], ["S_frozen", "simple"]];
  add("drift-time", "Accuracy over time", 10, "clean_stream", function (test) {
    var all = rows("drift_series");
    if (!all.length) return none("No clean-stream run is loaded.");
    var seeds = uniq(all.map(function (r) { return r.seed; })).sort();
    return h("div", null, note("Each point scores the model in use on news it has not seen."), h("div", { class: "panels" }, seeds.map(function (seed) {
      var lines = DRIFT_LINES.map(function (l) {
        var pts = all.filter(function (r) { return r.seed === seed && r.arm === l[0] && ITR.num(r.acc) !== null; }).sort(function (a, b) { return a.step - b.step; });
        return { name: policyName(test, l[0]).split(":")[0], color: l[1], points: pts.map(function (r) { return [r.step, r.acc]; }) };
      }).filter(function (q) { return q.points.length; });
      var steps = uniq([].concat.apply([], lines.map(function (q) { return q.points.map(function (p) { return p[0]; }); }))).sort(function (a, b) { return a - b; });
      return C.figure({ title: "Run " + seed, legend: lines, draw: C.lines({ series: lines, yFmt: "percent", xName: "Training step", yDomain: [0, 1] }),
        table: { head: ["Step"].concat(lines.map(function (q) { return q.name; })), rows: steps.map(function (x) {
          return [x.toLocaleString("en-US")].concat(lines.map(function (q) { var p = q.points.filter(function (pt) { return pt[0] === x; })[0]; return p ? ITR.fmt(p[1], "percent") : ""; }));
        }) } });
    })));
  });
  add("drift-lead", "How much of the lead is real", 20, "clean_stream", function () {
    var diffs = rows("drift_diffs").filter(function (r) { return r.pair === "A_no_gate-S_frozen"; }).sort(function (a, b) { return a.seed - b.seed; });
    if (!diffs.length) return none("No clean-stream run is loaded.");
    var later = rows("drift_posthoc").filter(function (r) { return r.pair === "A_no_gate-S_frozen"; });
    var pts = function (v) { return ITR.num(v) === null ? "not computed" : (v * 100).toFixed(1); };
    return h("div", null, C.table(["Run", "Lead over never updating, points", "Interval in the report", "Interval resampling headlines", "Lead with topics weighted equally"], diffs.map(function (r) {
      var p = later.filter(function (q) { return q.seed === r.seed && q.prereg === r.prereg; })[0] || {};
      return [String(r.seed), pts(r.diff), pts(r.lo) + " to " + pts(r.hi), pts(p.lo) + " to " + pts(p.hi), pts(p.diff_categories_equal)];
    }), null, true), note("The report\u2019s interval treats overlapping test windows as independent, so it is too narrow. The last two columns were computed after the result was seen and change no rule."));
  });
  add("drift-predictions", "What we predicted, and what happened", 30, "clean_stream", function (test) {
    var all = rows("drift_hypotheses").slice().sort(function (a, b) { return a.id < b.id ? -1 : 1; });
    if (!all.length) return none("No written predictions are loaded.");
    return h("div", null, note("Written down before the run."), all.map(function (p) {
      return h("div", { class: "claim" },
        h("p", { class: "plain" }, p.id + ". " + ((test.text.predictions || {})[p.id] || p.rule)),
        h("p", { class: "small" }, "Registered wording: ", h("span", { class: "registered" }, p.rule)),
        h("p", { class: "outcome " + (p.holds ? "yes" : p.holds === false ? "no" : "") }, p.holds ? "Held" : p.holds === false ? "Did not hold" : "Not decided yet"));
    }));
  });

  /* ---------------------------------------------------------------- live delivery */
  function realRuns() { return rows("live_runs").filter(function (r) { return r.evidence !== "toy"; }); }
  function ofRun(name, run) { return rows(name).filter(function (r) { return r.run === run.run && r.experiment === run.experiment; }); }
  add("checks", "Each check in plain words", 10, "delivery", function (test) {
    var runs = realRuns();
    if (!runs.length) return none("No run on real data is loaded.");
    return h("div", null, runs.map(function (run) {
      return C.table(["Check", "Result"].concat(chosen.technical ? ["What was checked", "What was seen"] : []), ofRun("live_checks", run).map(function (c) {
        return [(test.text.checks || {})[c.check] || c.what, c.ok ? "Passed" : "Failed"].concat(chosen.technical ? [c.check + ": " + c.what, h("span", { class: "wrapany" }, c.detail)] : []);
      }));
    }), h("p", { class: "fig" }, toggle(chosen.technical ? "Hide the technical text" : "Show the technical text", chosen.technical, function () { chosen.technical = !chosen.technical; ITR.render(); }, "technical-text")),
      note("Small trial runs on made-up data are not counted."));
  });
  add("timing", "How long an update took", 15, "delivery", function () {
    var t = rows("propagation")[0];
    if (!t) return none("No timing of update delivery is loaded.");
    var secs = function (v) { return ITR.num(v) === null ? "not measured" : v.toFixed(1) + " s"; };
    var counted = realRuns().map(function (r) { return [r.experiment, r.checks_passed, r.checks_total, r.answers, r.approved]; });
    if (!counted.some(function (r) { return r[3] === t.requests; })) counted.push(["Delivery timing run", t.checks_passed, t.checks_total, t.requests, t.swaps]);
    var whole = function (v) { return ITR.num(v) === null ? "not counted" : v.toLocaleString("en-US"); };
    return h("div", null,
      C.table(["Over " + t.swaps + " swaps", "Time"], [["Half of updates within", secs(t.p50_s)], ["95 in 100 within", secs(t.p95_s)], ["Slowest", secs(t.max_s)],
        ["Typical time sending the files", secs(t.send_p50_s)], ["Typical time loading them", secs(t.load_p50_s)], ["Limit set before the run, 95 in 100", secs(t.limit_s)]]),
      h("h3", { class: "fig" }, "Runs counted on this page"),
      C.table(["Run", "Delivery checks passed", "Requests", "Updates"], counted.map(function (r) { return [r[0], whole(r[1]) + " of " + whole(r[2]), whole(r[3]), whole(r[4])]; })),
      note("Measured on one machine, so the delay leaves out a real network."));
  });
  var VERSION_COLORS = ["prompt", "tuned", "simple", "c3", "c4"];
  function versionName(v) { return v === "v0_base" ? "Starting model" : "Update from " + String(v).replace("_", " "); }
  add("versions", "Which model answered, over the run", 20, "delivery", function () {
    return h("div", null, realRuns().map(function (run) {
      var segments = ofRun("live_versions", run).sort(function (a, b) { return a.segment - b.segment; });
      if (!segments.length) return none("No client log is loaded for this run.");
      var max = Math.max.apply(null, segments.map(function (s) { return s.end_min; }));
      return C.figure({ title: ITR.plural(segments.length - 1, "model swap"), note: "A new model can only appear after the check approved it.",
        draw: C.timeline({ max: max, unit: "min", segments: segments.map(function (s, i) {
          return { from: s.start_min, to: s.end_min, label: versionName(s.version), color: VERSION_COLORS[i % VERSION_COLORS.length], tip: [versionName(s.version), s.answers.toLocaleString("en-US") + " answers"] };
        }) }),
        table: { head: ["Model", "From minute", "To minute", "Answers", "Failed"], rows: segments.map(function (s) {
          return [versionName(s.version), s.start_min.toFixed(1), s.end_min.toFixed(1), s.answers.toLocaleString("en-US"), String(s.failed)];
        }) } });
    }));
  });
  add("response", "Response time", 30, "delivery", function () {
    return h("div", null, realRuns().map(function (run) {
      var lat = ofRun("live_latency", run)[0];
      if (!lat || !lat.n) return none("No response times are saved for this run.");
      var after = [].concat.apply([], lat.changes.map(function (c) { return c.after; }));
      var ms = function (v) { return ITR.fmt(v, "int") + " ms"; };
      var strip = [{ label: "All " + lat.n.toLocaleString("en-US") + " answers", color: "prompt", values: lat.values.map(function (v) { return { v: v }; }), marks: [{ v: lat.p50, name: "p50" }, { v: lat.p99, name: "p99" }] }];
      if (after.length) strip.push({ label: "First " + after.length + " after a swap", color: "tuned", values: after.map(function (v) { return { v: v }; }) });
      return h("div", null, C.figure({ title: "Time to answer, one dot per request", draw: C.strip({ rows: strip, fmt: "int", zero: true }) }),
        C.table(["Answers", "Time"], [["Half of answers within (p50)", ms(lat.p50)], ["95 in 100 within (p95)", ms(lat.p95)], ["99 in 100 within (p99)", ms(lat.p99)]]),
        lat.changes.length === 1 ? h("p", null, "This run had one swap, so swap cost is not measured.") : null);
    }));
  });

  /* ---------------------------------------------------------------- training speed */
  function timed() {
    var own = rows("throughput").filter(function (r) { return r.system === "infinitune_autocast"; });
    var ids = uniq(own.map(function (r) { return r.study; }));
    return { rows: rows("throughput").filter(function (r) { return ids.indexOf(r.study) >= 0; }), rounds: rows("throughput_rounds").filter(function (r) { return ids.indexOf(r.study) >= 0; }) };
  }
  function systemName(r) { return r.system === "hf_trainer" ? "Standard trainer" : r.system === "infinitune_autocast" ? "InfiniTune" : "Older loop"; }
  add("timed", "Training speed", 10, "speed", function () {
    var t = timed();
    if (!t.rows.length) return none("No timed run is loaded.");
    var presets = uniq(t.rows.map(function (r) { return r.preset; }));
    var model = function (preset) { return (t.rows.filter(function (r) { return r.preset === preset; })[0] || {}).model_label || preset; };
    return h("div", null, presets.map(function (preset) {
      var systems = t.rows.filter(function (r) { return r.preset === preset; });
      return C.figure({ title: model(preset), note: "Pieces of text per second in each timed round; the line marks the middle value.",
        draw: C.strip({ fmt: "int", zero: true, rows: systems.map(function (s) {
          return { label: systemName(s), color: s.system === "hf_trainer" ? "prompt" : s.system === "infinitune_autocast" ? "tuned" : "simple",
            values: t.rounds.filter(function (r) { return r.preset === preset && r.system === s.system; }).map(function (r) { return { v: r.tokens_per_s, tip: [systemName(s) + ", round " + r.round, ITR.fmt(r.tokens_per_s, "int")] }; }),
            marks: [{ v: s.tokens_per_s, name: ITR.fmt(s.tokens_per_s, "int") }] };
        }) }) });
    }), C.table(["Model and loop", "Speed", "Of the standard trainer", "Rounds", "Peak memory"], t.rows.map(function (r) {
      return [model(r.preset) + ", " + systemName(r), ITR.fmt(r.tokens_per_s, "int"), r.system === "hf_trainer" ? "reference" : ITR.fmt(r.speed_ratio, "percent"), String(r.rounds), ITR.fmt(r.peak_gpu_gb, "gb")];
    }), null, true));
  });
  add("memory-used", "Memory", 20, "speed", function () {
    var t = timed();
    if (!t.rows.length) return none("No timed run is loaded.");
    return h("div", null, C.table(["Model and loop", "Peak memory", "Of the standard trainer"], t.rows.map(function (r) {
      return [(r.model_label || r.preset) + ", " + systemName(r), ITR.fmt(r.peak_gpu_gb, "gb"), r.system === "hf_trainer" ? "reference" : ITR.fmt(r.memory_ratio, "percent")];
    })), note("Highest GPU memory in use during the timed rounds."));
  });
  add("faster", "What made the stream run faster", 30, "speed", function () {
    var all = rows("speed_variants");
    if (!all.length) return none("No speed study of the stream is loaded.");
    var probes = uniq(all.map(function (r) { return r.probe; })).sort().reverse();
    return h("div", null, probes.map(function (probe, i) {
      return h("div", { class: "fig" }, h("h3", null, i ? "Measured again, confirmation experiment" : "First measurement"),
        C.table(["Setting", "Seconds per step", "Times faster", "Peak memory", "Result", "Used"], all.filter(function (r) { return r.probe === probe; }).map(function (r) {
          var result = r.adapter_distance === 0 ? "same result" : r.same_math === false ? "changes the result" : "not checked";
          return [r.variant_label.replace(/ \((adopted|changes the maths)\)$/, ""), ITR.num(r.s_per_step) === null ? "not measured" : r.s_per_step.toFixed(2), ITR.num(r.speedup) === null ? "" : r.speedup.toFixed(1), ITR.fmt(r.peak_gb, "gb"), result, r.adopted ? "yes" : "no"];
        }), [4], true));
    }), note("\u201cSame result\u201d means the trained adapter came out identical. A setting that changes it is measured and not used."));
  });
  add("estimate", "Does the memory estimate hold?", 40, "speed", function () {
    var all = rows("memory_fit"), test = rows("fit_accuracy")[0];
    if (!all.length) return none("No check of the memory estimate is loaded.");
    return h("div", null, test ? h("p", null, "On " + ITR.plural(test.settings_tested, "setting") + " it was not fitted to, the estimate was typically off by " + ITR.fmt(test.median_rel_error, "percent") + (test.met ? ", within" : ", more than") + " the error allowed in advance.") : null, C.table(["Model", "Setup", "Predicted", "Measured", "Estimate is"], all.map(function (r) {
      var off = ITR.num(r.ratio) === null ? null : r.ratio - 1;
      return [r.model_label, [r.device, r.variant, r.estimator, r.source].filter(Boolean).join(", "), ITR.fmt(r.predicted_gb, "gb"), ITR.fmt(r.measured_gb, "gb"),
        off === null ? "not measured" : Math.abs(off * 100).toFixed(0) + "% " + (off < 0 ? "too low" : "too high")];
    }), [1], true), note("Too low is the risky side: a run that was said to fit could run out of memory."));
  });
})();
