/* Advanced sections for the four model-quality tests: where the answers go wrong, and the saved answers themselves. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts, stats = ITR.stats;
  var SHOWN = 10;                                                     /* answers added at a time */
  var LENGTHS = ["Under 150 words", "150 to 299 words", "300 words or more"];
  var FAILURES = ["Right", "No final number", "Arithmetic slip", "Wrong method or misreading"];
  var GROUP_NAMES = {
    prompted: { fixed: "Training fixed", broken: "Training broke", both_wrong: "Both wrong", both_right: "Both right",
      helped: "Training helped", hurt: "Training hurt", both_weak: "Both weak", both_strong: "Both strong" },
    run: { fixed: "Only this run is right", broken: "Only the other is right", both_wrong: "Both wrong", both_right: "Both right",
      helped: "This run is better", hurt: "The other is better", both_weak: "Both weak", both_strong: "Both strong" },
  };

  /* Fills `box` once every row's score has arrived, or says why it cannot. */
  function withScores(test, draw) {
    var box = h("div");
    ITR.scores(test.id).then(function (scores) { draw(box, scores); })
      .catch(function (err) { box.appendChild(h("p", { class: "small" }, "No saved answers for this test: " + String(err.message || err))); });
    return box;
  }
  function defaultRuns(test, scores) {
    var def = (test.configs || []).filter(function (c) { return c.key === "default"; })[0];
    return (def ? def.runs : []).filter(function (r) { return scores.runs[r]; });
  }
  function runName(test, id) {
    var c = (test.configs || []).filter(function (x) { return x.runs.indexOf(id) >= 0; })[0];
    return (c ? c.label : "Run") + ", run " + (test.runs[id] || {}).seed;
  }
  function seedList(test, ids) { return ids.map(function (r) { return test.runs[r].seed; }).join(" and "); }
  function choose(label, options, value, onChange) {
    var sel = h("select", { "on:change": function () { onChange(sel.value); } }, options.map(function (o) { return h("option", { value: o[0], selected: o[0] === value }, o[1]); }));
    return h("label", null, label, sel);
  }
  function planned(text) { return function () { return h("p", { class: "small" }, text); }; }
  function add(id, title, order, task, draw) {
    ITR.addSection({ id: id, title: title, order: order, applies: function (t) { return t.kind === "eval" && t.id === task; }, draw: draw });
  }

  /* ---------------------------------------------------------------- IMDb */
  add("mistakes", "Which mistakes it makes", 30, "imdb", function (test) {
    return withScores(test, function (box, scores) {
      var runs = Object.keys(scores.runs).filter(function (r) { return scores.runs[r].confusion; });
      if (!runs.length) return;
      var chosen = defaultRuns(test, scores).filter(function (r) { return scores.runs[r].confusion; })[0] || runs[0];
      function redraw() {
        box.textContent = "";
        var tables = scores.runs[chosen].confusion;
        box.appendChild(h("div", { class: "field" }, choose("Run", runs.map(function (r) { return [r, runName(test, r)]; }), chosen, function (v) { chosen = v; redraw(); })));
        box.appendChild(h("div", { class: "pair" }, [["prompted", "Prompted"], ["tuned", "Fine-tuned"]].filter(function (s) { return tables[s[0]]; }).map(function (s) {
          var t = tables[s[0]], other = t.positive.other + t.negative.other, total = 0;
          ["positive", "negative"].forEach(function (a) { ["positive", "negative", "other"].forEach(function (b) { total += t[a][b]; }); });
          var said = other ? ["positive", "negative", "other"] : ["positive", "negative"];
          return h("div", null, h("h3", null, s[1]),
            C.matrix(said.map(function (x) { return "Said " + x; }), ["Was positive", "Was negative"],
              ["positive", "negative"].map(function (a) { return said.map(function (b) { return t[a][b]; }); }), function (i, j) { return i === j; }),
            h("p", { class: "small" }, (total - other).toLocaleString("en-US") + " of " + total.toLocaleString("en-US") + " answers began with \u201cpositive\u201d or \u201cnegative\u201d."));
        })));
      }
      redraw();
    });
  });

  function byTag(test, tag, label, names, fmt) {
    return withScores(test, function (box, scores) {
      var runs = defaultRuns(test, scores);
      var tuned = stats.byTag(scores, runs, tag, "tuned"), prompted = stats.byTag(scores, runs, tag, "prompted");
      if (!tuned.length) return;
      box.appendChild(C.table([label, "Items", "Prompted", "Fine-tuned"], tuned.map(function (row, i) {
        return [names(row.key), row.n.toLocaleString("en-US"), prompted[i] ? ITR.fmt(prompted[i].mean, fmt) : "not measured", ITR.fmt(row.mean, fmt)];
      })));
      box.appendChild(h("p", { class: "small" }, test.metric.label + ", average of " + (runs.length > 1 ? "runs " : "run ") + seedList(test, runs) + " (the default settings with saved answers). Small groups are noisy."));
    });
  }
  add("length", "By review length", 40, "imdb", function (test) { return byTag(test, "length", "Review length", function (k) { return LENGTHS[k]; }, "percent"); });

  add("simple", "Against a simple method", 50, "imdb", function (test) {
    var rows = test.against_simple || [];
    if (!rows.length) return h("p", { class: "small" }, "No simpler method has been compared on the same reviews.");
    var seeds = rows.map(function (r) { return r.seed; }).filter(function (v, i, a) { return a.indexOf(v) === i; });
    var open = rows.filter(function (r) { return r.lo <= 0 && r.hi >= 0; }).length, above = rows.filter(function (r) { return r.lo > 0; }).length;
    return h("div", null, C.figure({
      title: "Fine-tuned minus word-count classifier, same reviews",
      note: "Each line is the 95% range of the difference in accuracy. Each run is set against every draw of the classifier\u2019s training data.",
      draw: C.dots({ fmt: "percent", ref: 0, refName: "no difference", rows: seeds.map(function (seed) {
        return { label: "Run " + seed, color: "tuned", dots: rows.filter(function (r) { return r.seed === seed; }).map(function (r) {
          return { v: r.delta, lo: r.lo, hi: r.hi, tip: ["Run " + seed, ITR.fmtDiff(r.delta, "percent") + " points (" + ITR.fmtDiff(r.lo, "percent") + " to " + ITR.fmtDiff(r.hi, "percent") + ")"] };
        }) };
      }) }),
      table: { head: ["Run", "Classifier", "Difference", "Range"], rows: rows.map(function (r) {
        return [String(r.seed), String(r.baseline).replace(/_/g, " "), ITR.fmtDiff(r.delta, "percent") + " points", ITR.fmtDiff(r.lo, "percent") + " to " + ITR.fmtDiff(r.hi, "percent")];
      }) },
    }), h("p", null, above + " of " + rows.length + " ranges lie above zero and " + open + " include it. Where a range includes zero, this test cannot say which of the two is better."));
  });

  /* ---------------------------------------------------------------- E2E */
  var FACTS = [["name", "Name"], ["eatType", "Type of place"], ["food", "Food"], ["priceRange", "Price"], ["customer rating", "Customer rating"], ["area", "Area"], ["near", "Nearby place"], ["familyFriendly", "Family friendly"]];
  /* Counts of missing, wrong and added facts, summed over runs: {facts, by: {attribute: [missing, wrong, added, given]}} */
  function sumSlots(list) {
    var out = { facts: 0, texts: 0, by: {} };
    list.filter(Boolean).forEach(function (c) {
      out.facts += c.facts; out.texts += c.texts;
      Object.keys(c.by).forEach(function (a) {
        out.by[a] = out.by[a] || [0, 0, 0, 0];
        c.by[a].forEach(function (n, i) { out.by[a][i] += n; });
      });
    });
    return out;
  }
  function errorRate(c) {
    if (!c.facts) return null;
    var n = Object.keys(c.by).reduce(function (s, a) { return s + c.by[a][0] + c.by[a][1] + c.by[a][2]; }, 0);
    return n / c.facts;
  }
  add("facts-missing", "Which facts go missing", 30, "e2e", function (test) {
    var box = h("div", null, h("p", { class: "small" }, "Reading the saved answers\u2026"));
    ITR.scores(test.id).then(function (scores) {
      box.textContent = "";
      var def = ((test.configs || []).filter(function (c) { return c.key === "default"; })[0] || {}).runs || [];
      var runs = def.filter(function (r) { return scores.runs[r] && scores.runs[r].slots; });
      if (!runs.length) { box.appendChild(h("p", { class: "small" }, "No answers of a default run are saved, so facts cannot be counted.")); return; }
      function of(system) { return sumSlots(runs.map(function (r) { return scores.runs[r].slots[system]; })); }
      var prompted = of("prompted"), tuned = of("tuned"), human = scores.slots_human || { facts: 0, by: {} };
      var groups = [["Prompted", prompted, "prompt"], ["Fine-tuned", tuned, "tuned"], ["Human-written", human, "c3"]].filter(function (g) { return errorRate(g[1]) !== null; });
      box.appendChild(h("p", { class: "cap" }, "Facts missing, wrong or added, as a share of the facts in the input. Lower is better. " + ITR.plural(runs.length, "run") + " with saved answers."));
      box.appendChild(C.bars(groups.map(function (g) { return { label: g[0], value: errorRate(g[1]), text: ITR.fmt(errorRate(g[1]), "percent"), color: g[2] }; }), {}));
      function cell(c, a) { var v = c.by[a]; return v ? [v[0], v[1], v[2]].map(function (n) { return n.toLocaleString("en-US"); }).join(" / ") : "not measured"; }
      box.appendChild(h("h3", { class: "fig" }, "By fact"));
      box.appendChild(C.table(["Fact"].concat(groups.map(function (g) { return g[0]; })), FACTS.map(function (f) {
        return [f[1]].concat(groups.map(function (g) { return cell(g[1], f[0]); }));
      }), null, true));
      box.appendChild(h("p", { class: "small" }, "Each cell is missing / wrong / added. The human-written column has several descriptions for every input, so its counts are larger."));
      box.appendChild(h("p", { class: "small" }, "Counted by matching words in each answer. What it reports on the human-written descriptions is partly their own slips and partly the counter\u2019s: treat a difference of that size as noise. "
        + "The counter was checked against answers read one by one by an AI agent; no person has checked those labels yet."));
    }).catch(function (err) { box.textContent = ""; box.appendChild(h("p", { class: "small" }, "Facts cannot be counted: " + String(err.message || err))); });
    return box;
  });
  add("facts", "By number of facts", 40, "e2e", function (test) { return byTag(test, "facts", "Facts in the input", function (k) { return String(k); }, "dec3"); });
  add("metrics", "Other text metrics", 50, "e2e", function (test) {
    var all = ((ITR.data.tables || {}).finetune_metrics || {}).rows || [];
    var def = ((test.configs || []).filter(function (c) { return c.key === "default"; })[0] || {}).runs || [];
    var names = [["bleu_multi_ref_sacrebleu", "BLEU, all references"], ["bleu_single_ref", "BLEU, one reference"], ["chrf", "chrF, character overlap"]];
    function mean(metric, system) {
      var v = all.filter(function (r) { return r.metric === metric && r.system === system && def.indexOf(r.run) >= 0; }).map(function (r) { return r.value; });
      return v.length ? v.reduce(function (a, b) { return a + b; }, 0) / v.length : null;
    }
    var rows = names.map(function (n) {
      var p = mean(n[0], "base_fewshot"), t = mean(n[0], "tuned");
      return t === null ? null : [n[1], p === null ? "not measured" : p.toFixed(1), t.toFixed(1)];
    }).filter(Boolean);
    if (!rows.length) return h("p", { class: "small" }, "No other text metrics are saved for this test.");
    return h("div", null, C.table(["Metric, out of 100", "Prompted", "Fine-tuned"], rows), h("p", { class: "small" }, "Average of " + def.length + " runs of the default settings."));
  });

  /* ---------------------------------------------------------------- GSM8K */
  add("fixed-broken", "What training fixed and broke", 10, "gsm8k", function (test) {
    return withScores(test, function (box, scores) {
      var runs = defaultRuns(test, scores).filter(function (r) { return scores.runs[r].prompted; });
      box.appendChild(h("div", { class: "pair" }, runs.map(function (r) {
        var g = {};
        stats.groups(scores, r, "prompted").forEach(function (x) { g[x.name] = x.n; });
        return h("div", null, h("h3", null, "Run " + test.runs[r].seed),
          C.matrix(["Fine-tuned right", "Fine-tuned wrong"], ["Prompted right", "Prompted wrong"], [[g.both_right, g.broken], [g.fixed, g.both_wrong]],
            function (i, j) { return [[["kept", true], ["broke", false]], [["fixed", true], ["still wrong", false]]][i][j]; }));
      })));
      var smallest = runs.map(function (r) { return ITR.fmtDiff(stats.smallest(scores, r), "percent", false); }).filter(function (v, i, a) { return a.indexOf(v) === i; });
      if (test.verdict.key === "no_clear_change" && smallest.length) box.appendChild(h("p", null, "This test could only notice changes of about " + smallest.join(" to ") + " points."));
    });
  });
  add("failures", "How answers fail", 30, "gsm8k", function (test) {
    return withScores(test, function (box, scores) {
      var rows = [];
      defaultRuns(test, scores).forEach(function (r) {
        [["failure_prompted", "Prompted"], ["failure", "Fine-tuned"]].forEach(function (s) {
          var list = scores.runs[r][s[0]];
          if (list) rows.push([s[1] + ", run " + test.runs[r].seed].concat(FAILURES.map(function (_, i) { return list.filter(function (v) { return v === i; }).length.toLocaleString("en-US"); })));
        });
      });
      if (!rows.length) return;
      box.appendChild(C.table(["Answers"].concat(FAILURES), rows));
      box.appendChild(h("p", { class: "small" }, "An arithmetic slip is a written calculation step whose result is wrong. Every other wrong answer with a final number counts as wrong method or misreading."));
    });
  });
  add("steps", "By number of steps in the solution", 40, "gsm8k", planned("Not shown: the saved files hold no reference solution to count steps in."));

  /* ---------------------------------------------------------------- Alpaca */
  add("loss", "Loss by run", 10, "alpaca", function (test) {
    var ids = Object.keys(test.runs), before = ids.map(function (r) { return (test.runs[r].zero_shot || [])[0]; }).filter(function (v) { return ITR.num(v) !== null; })[0];
    return C.figure({
      title: "Loss on unseen answers, one dot per run", note: "Lower is better. Each line is the 95% range for that run.",
      draw: C.dots({ fmt: "dec2", ref: before === undefined ? null : before, refName: "before training", rows: ids.map(function (r) {
        var t = test.runs[r].tuned || [];
        return { label: runName(test, r), color: "tuned", dots: [{ v: t[0], lo: t[1], hi: t[2], tip: [runName(test, r), ITR.fmt(t[0], "dec2") + " (" + ITR.fmt(t[1], "dec2") + " to " + ITR.fmt(t[2], "dec2") + ")"] }] };
      }) }),
      table: { head: ["Run", "Loss", "Range", "Before training"], rows: ids.map(function (r) {
        var t = test.runs[r].tuned || [];
        return [runName(test, r), ITR.fmt(t[0], "dec2"), ITR.fmt(t[1], "dec2") + " to " + ITR.fmt(t[2], "dec2"), ITR.fmt((test.runs[r].zero_shot || [])[0], "dec2")];
      }) },
    });
  });
  add("not-shown", "What this does not show", 30, "alpaca", function (test) {
    return h("ul", { class: "points" }, (test.not_shown || []).map(function (x) { return h("li", null, x); }));
  });
  add("answers", "Read the answers", 80, "alpaca", planned("The saved files of this test hold scores only. Answers will appear here once a judge test has saved some."));

  /* ---------------------------------------------------------------- highlighting: only ever text nodes and <mark> */
  function marked(text, pattern) {
    var out = [], last = 0, m;
    while ((m = pattern.exec(text)) !== null && m[0]) {
      out.push(text.slice(last, m.index), h("mark", null, m[0]));
      last = m.index + m[0].length;
    }
    out.push(text.slice(last));
    return out;
  }
  var FINAL = /####\s*-?\$?\s*-?\d[\d,.]*/g;
  var QUOTED = ["name", "near", "eatType", "food", "area"];          /* values an answer would normally repeat word for word */
  function literalFacts(input) {
    var out = [], re = /([A-Za-z ]+)\[([^\]]*)\]/g, m;
    while ((m = re.exec(input)) !== null) if (QUOTED.indexOf(m[1].replace(/^[\s,]+/, "").trim()) >= 0) out.push(m[2]);
    return out;
  }
  function marksFor(test, item) {
    if (test.id === "gsm8k") return { expected: function (t) { return marked(t, new RegExp(FINAL.source, "g")); }, answer: function (t) { return marked(t, new RegExp(FINAL.source, "g")); } };
    if (test.id === "e2e") return { note: function (a) {
      var missing = literalFacts(item.input).filter(function (v) { return a.text.toLowerCase().indexOf(v.toLowerCase()) < 0; });
      return missing.length ? ["Not found word for word: ", missing.map(function (v, i) { return [i ? ", " : "", h("mark", null, v)]; })] : null;
    } };
    return null;
  }

  /* ---------------------------------------------------------------- reading the answers */
  var kept = {};                                    /* test id -> what the reader chose, so that a redraw keeps it */

  function reader(test, state) {
    var one = state.id !== "all";
    var me = kept[test.id] = kept[test.id] || { shown: SHOWN, q: "" };
    var box = h("div");
    var fromAddress = one ? { run: state.run, vs: state.vs, group: state.group, row: state.row } : null;
    if (fromAddress) { me.run = fromAddress.run || me.run; me.vs = fromAddress.vs || (fromAddress.run ? "prompted" : me.vs); me.group = fromAddress.group || me.group; me.row = fromAddress.row; }

    /* Change what is shown; the address follows without redrawing the rest of the page. */
    function set(patch, push) {
      var mark = ITR.focusMark(box);
      Object.keys(patch).forEach(function (k) { me[k] = patch[k]; });
      if (one) {
        var s = {};
        Object.keys(ITR.state).forEach(function (k) { s[k] = ITR.state[k]; });
        s.run = me.run; s.vs = me.vs; s.group = me.group; s.row = me.row === undefined ? null : me.row;
        ITR.state = s;
        history[push ? "pushState" : "replaceState"](null, "", ITR.format(s));
      }
      draw();
      ITR.focusBack(box, mark);
    }

    function item(entry, limit, linked) {
      var el = ITR.example(entry, limit, marksFor(test, entry));
      el.insertBefore(h("h3", null, "Item " + (entry.index + 1),
        linked ? h("button", { type: "button", class: "link", "on:click": function () {
          set({ row: String(entry.index) }, true);
          var back = box.querySelector("button");
          if (back) back.focus({ preventScroll: true });
          box.scrollIntoView();
        } }, "Every run\u2019s answer") : null), el.firstChild);
      return el;
    }

    function oneRow(index) {
      var list = h("div");
      box.appendChild(h("p", null, h("button", { type: "button", class: "link", "on:click": function () { set({ row: null }); } }, "Back to the list")));
      box.appendChild(list);
      var got = ITR.offline ? Promise.resolve(offlineRow(index)) : ITR.getJson("/api/results/row?test=" + encodeURIComponent(test.id) + "&row=" + encodeURIComponent(index));
      got.then(function (entry) {
        if (!entry) { list.appendChild(h("p", { class: "small" }, "This offline copy does not hold that item. Open the page from infinitune ui to read it.")); return; }
        list.appendChild(item(entry, 1500, false));
        var files = entry.answers.map(function (a) { return a.file; }).filter(function (v, i, a) { return v && a.indexOf(v) === i; });
        if (files.length) list.appendChild(h("p", { class: "small wrapany" }, "Sources: " + files.join(", ")));
        jump();
      }).catch(function (err) { list.appendChild(h("p", { class: "small" }, String(err.message || err))); });
    }
    function offlineRow(index) {
      var saved = ((ITR.data.rows || {})[test.id] || {}).examples || {}, found = null;
      Object.keys(saved).forEach(function (g) { saved[g].items.forEach(function (x) { if (String(x.index) === String(index)) { found = x; found.answers.forEach(function (a) { a.file = saved[g].file; }); } }); });
      return found;
    }

    function listing(scores) {
      var runs = Object.keys(scores.runs);
      if (runs.indexOf(me.run) < 0) me.run = ITR.exampleRun(test, scores) || runs[0];
      var others = runs.filter(function (r) { return r !== me.run; });
      if (me.vs !== "prompted" && others.indexOf(me.vs) < 0) me.vs = "prompted";
      if (me.vs === "prompted" && !scores.runs[me.run].prompted) me.vs = others[0];
      if (!me.vs) { box.appendChild(h("p", { class: "small" }, "There is nothing to compare this run\u2019s answers with.")); return; }
      var groups = stats.groups(scores, me.run, me.vs);
      if (!groups.some(function (g) { return g.name === me.group; })) me.group = groups[0].name;
      var names = GROUP_NAMES[me.vs === "prompted" ? "prompted" : "run"];

      box.appendChild(h("div", { class: "field" },
        choose("Run", runs.map(function (r) { return [r, runName(test, r)]; }), me.run, function (v) { set({ run: v, shown: SHOWN }); }),
        choose("Compared with", (scores.runs[me.run].prompted ? [["prompted", "The prompted model"]] : []).concat(others.map(function (r) { return [r, runName(test, r)]; })), me.vs,
          function (v) { set({ vs: v, shown: SHOWN }); })));
      box.appendChild(h("div", { class: "chips", role: "group", "aria-label": "Which items" }, groups.map(function (g) {
        return h("button", { type: "button", class: "chip", "aria-pressed": String(g.name === me.group), "on:click": function () { set({ group: g.name, shown: SHOWN }); } },
          names[g.name] + " (" + g.n.toLocaleString("en-US") + ")");
      })));
      var search = h("input", { type: "search", placeholder: "Search the answers shown here", "aria-label": "Search the answers shown here", value: me.q });
      var count = h("p", { class: "small" }), list = h("div"), foot = h("div");
      box.appendChild(h("div", { class: "field" }, search));
      box.appendChild(count); box.appendChild(list); box.appendChild(foot);

      var loaded = [], total = 0, file = null, page = 0, reason = null;
      var here = [me.run, me.vs, me.group].join("|");
      function filter() {
        var had = foot.contains(document.activeElement);
        ITR.keepFocus(foot, paintList);
        if (had && !foot.querySelector("button")) { foot.setAttribute("tabindex", "-1"); foot.focus({ preventScroll: true }); }
      }
      function paintList() {
        var q = me.q.toLowerCase(), hits = 0, visible = loaded.slice(0, me.shown);
        list.textContent = "";
        visible.forEach(function (x) {
          var text = [x.input, x.expected].concat(x.answers.map(function (a) { return a.text; })).join(" ").toLowerCase();
          if (!q || text.indexOf(q) >= 0) { hits++; list.appendChild(item(x, 600, true)); }
        });
        count.textContent = q ? hits + " of the " + visible.length + " answers shown here contain that." : "";
        foot.textContent = "";
        if (!total) foot.appendChild(h("p", { class: "small" }, reason || "No item falls in this group."));
        else {
          var have = Math.min(me.shown, loaded.length);
          if (have < total && (loaded.length > me.shown || !ITR.offline && loaded.length < total)) {
            foot.appendChild(h("button", { type: "button", class: "button", "data-focus": "more-answers", "on:click": function () { me.shown += SHOWN; fill(); } }, "Show " + Math.min(SHOWN, total - have) + " more"));
          }
          foot.appendChild(h("p", { class: "small" }, have.toLocaleString("en-US") + " of " + total.toLocaleString("en-US") + " shown" + (ITR.offline && loaded.length < total ? " in this offline copy" : "")
            + ". The order is a fixed shuffle, so nobody picked these."));
          if (file) foot.appendChild(h("p", { class: "small wrapany" }, "Source: " + file));
        }
      }
      /* fetch pages until `shown` items are loaded, or there are no more */
      function fill() {
        if (here !== [me.run, me.vs, me.group].join("|")) return;
        if (page > 0 && (loaded.length >= me.shown || loaded.length >= total || ITR.offline)) { filter(); return; }
        ITR.examples(test.id, me.run, me.vs, me.group, page).then(function (got) {
          total = got.total; file = got.file || file; reason = got.reason || null; loaded = loaded.concat(got.items); page++;
          if (!got.items.length) total = loaded.length ? total : (got.reason ? 0 : total);
          if (got.items.length) fill(); else filter();
        }).catch(function (err) { foot.textContent = ""; foot.appendChild(h("p", { class: "small" }, String(err.message || err))); });
      }
      search.addEventListener("input", function () { me.q = search.value; filter(); });
      fill();
    }

    function draw() {
      box.textContent = "";
      if (me.row !== null && me.row !== undefined && me.row !== "") { oneRow(me.row); return; }
      var holder = h("p", { class: "small" }, "Loading answers\u2026");
      box.appendChild(holder);
      ITR.scores(test.id).then(function (scores) { box.textContent = ""; listing(scores); jump(); })
        .catch(function (err) { holder.textContent = "No saved answers for this test: " + String(err.message || err); });
    }
    /* A link that names a group or an item lands on the answers. */
    function jump() {
      if (!fromAddress || !(state.group || state.row) || ITR.ui.jumped === location.hash) return;
      ITR.ui.jumped = location.hash;
      var el = document.getElementById("sec-answers");
      if (el) el.scrollIntoView({ block: "start" });
    }
    draw();
    return box;
  }
  ["imdb", "e2e", "gsm8k"].forEach(function (task) { add("answers", "Read the answers", 80, task, reader); });
})();
