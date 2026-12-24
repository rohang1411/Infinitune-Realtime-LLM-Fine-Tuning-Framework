/* Overview, one test, and every test on one page. The words and numbers come from bundle.tests; this file only lays them out.
 * Advanced sections are registered with ITR.addSection by the files that draw them. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts;

  var VERDICTS = { clear_gain: ["good", "\u25B2"], matched_by_simple: ["warn", "\u25C6"], no_clear_change: ["flat", "\u25CF"], proxy_only: ["flat", "\u25CF"],
    clear_loss: ["bad", "\u25BC"], checks_passed: ["good", "\u25B2"], below_target: ["warn", "\u25C6"], design_not_supported: ["bad", "\u25BC"], about_equal: ["flat", "\u25CF"],
    reproduced: ["good", "\u25B2"], close: ["warn", "\u25C6"], not_reproduced: ["bad", "\u25BC"], mixed: ["warn", "\u25C6"], measured: ["flat", "\u25CF"], swaps_failed: ["bad", "\u25BC"], not_measured: ["none", "\u25CB"] };
  var GROUPS = [["quality", "Does training make the model better?"], ["learning", "Can it keep learning safely?"], ["system", "Does the system hold up?"]];
  var ROLE_COLOR = { tuned: "tuned", prompt: "prompt", simple: "simple" };

  ITR.ui = { open: {}, tables: {} };           /* which closed sections and tables the reader opened; kept across redraws */
  var sections = [];
  ITR.addSection = function (spec) { sections.push(spec); sections.sort(function (a, b) { return a.order - b.order; }); };
  function sectionsFor(test) { return sections.filter(function (s) { return s.applies(test); }); }

  ITR.verdict = function (test) {
    var v = VERDICTS[test.verdict.key] || VERDICTS.not_measured;
    return h("span", { class: "verdict " + v[0] }, h("span", { "aria-hidden": "true" }, v[1]), test.verdict.label);
  };
  ITR.testBars = function (test, big) {
    if (!test.bars.length) return h("p", { class: "small" }, "Not measured yet.");
    var max = (test.metric || {}).scale_max || Math.max.apply(null, test.bars.map(function (b) { return b.value; }));
    return C.bars(test.bars.map(function (b) { return { label: b.label, value: b.value, text: b.text, color: ROLE_COLOR[b.role] || "tuned" }; }), { max: max, big: big });
  };
  ITR.sources = function (indexes) {
    return (indexes || []).map(function (i) { return (ITR.data.sources[i] || {}).path; }).filter(Boolean);
  };
  /* The default configuration's run that has saved answers against the prompted model: the one examples come from. */
  ITR.exampleRun = function (test, scores) {
    var def = (test.configs || []).filter(function (c) { return c.key === "default"; })[0];
    return (def ? def.runs : []).filter(function (r) { return scores.runs[r] && scores.runs[r].prompted; })[0] || null;
  };
  ITR.clip = function (text, n) { return text.length > n ? text.slice(0, n).replace(/\s+\S*$/, "") + " \u2026" : text; };
  ITR.plain = function (text) { return String(text).replace(/<br\s*\/?>/gi, "\n"); };

  /* ---------------------------------------------------------------- overview */
  function detailLine(test) {
    var parts = [];
    Object.keys(test.runs || {}).forEach(function (id) {
      var r = test.runs[id], def = (test.configs[0] || {}).runs || [];
      if (def.indexOf(id) < 0 || !r.tuned) return;
      var base = r.prompted || r.zero_shot;
      if (base) parts.push("run " + r.seed + ": " + ITR.fmtDiff(r.tuned[0] - base[0], test.metric.format) + ITR.unit(test.metric.format));
    });
    var hw = Object.keys(test.runs || {}).map(function (id) { return test.runs[id].hardware; }).filter(function (v, i, a) { return v && a.indexOf(v) === i; });
    var out = [];
    if (parts.length) out.push("Change by training, " + parts.join(", "));
    if (test.n_items) out.push(test.n_items.toLocaleString("en-US") + (test.kind === "stream" || test.kind === "clean_stream" ? " checks" : " test items"));
    if (hw.length) out.push(hw.join(", "));
    return out.join(" \u00b7 ");
  }
  function overviewRow(test, state) {
    var detail = state.mode === "advanced" ? detailLine(test) : "";
    return h("a", { class: "row", href: ITR.link("tests", test.id) },
      h("div", null, h("h3", null, test.name), h("small", null, test.dataset), ITR.verdict(test)),
      h("div", null, h("span", { class: "small" }, test.caption), ITR.testBars(test), h("p", null, test.summary), detail ? h("span", { class: "detail" }, detail) : null),
      h("span", { class: "go", "aria-hidden": "true" }, "\u2192"));
  }
  function emptyState() {
    return h("div", { class: "state" }, h("h1", null, "No results yet"),
      h("p", null, "Nothing the dashboard can read as a result was found. To make one:"), h("pre", { class: "cmd" }, "infinitune bench run imdb-distilgpt2 --quick"),
      h("p", null, "Or add a folder or zip of results on the ", h("a", { href: ITR.link("data") }, "Data"), " page."));
  }
  ITR.views.overview = function (state) {
    var tests = ITR.data.tests || [];
    if (!tests.some(function (t) { return t.verdict.key !== "not_measured"; })) return emptyState();
    var unsettled = tests.filter(function (t) { return ["no_clear_change", "proxy_only", "not_measured"].indexOf(t.verdict.key) >= 0; });
    var newest = tests.map(function (t) { return t.newest_result; }).filter(Boolean).sort().pop();
    return h("div", { class: "grow" },
      h("h1", null, "What fine-tuning improved, and what it did not"),
      h("p", { class: "lede" }, "InfiniTune trains small language models and decides when an update is safe to use. These are its results on " + tests.length + " tests. Every number comes from a saved result file."),
      GROUPS.map(function (g) {
        var mine = tests.filter(function (t) { return t.group === g[0]; });
        return mine.length ? h("div", { class: "group" }, h("h2", null, g[1]), mine.map(function (t) { return overviewRow(t, state); })) : null;
      }),
      h("section", null, h("h2", null, "What is still missing"),
        h("p", null, unsettled.length ? ITR.plural(unsettled.length, "test") + " above " + (unsettled.length === 1 ? "has" : "have") + " no clear answer yet: " + unsettled.map(function (t) { return t.name.toLowerCase(); }).join(", ") + "."
          : "Every test above has an answer."),
        h("p", null, h("a", { class: "link", href: ITR.link("next") }, "See the next tests"))),
      h("p", { class: "small" }, (newest ? "Newest result " + newest + ". " : "") + ITR.plural(ITR.data.sources.length, "result file") + " read. ",
        h("a", { href: ITR.link("data") }, "See the data")));
  };

  /* ---------------------------------------------------------------- one test */
  function picker(current) {
    return h("div", { class: "pick", role: "navigation", "aria-label": "Tests" },
      (ITR.data.tests || []).map(function (t) { return h("a", { href: ITR.link("tests", t.id), "aria-current": t.id === current ? "page" : null }, t.short); }),
      h("a", { class: "all", href: ITR.link("tests", "all"), "aria-current": current === "all" ? "page" : null }, "All on one page"));
  }
  function head(test, level) {
    return [h(level, null, test.name), h("p", { class: "lede" }, test.summary), h("div", null, ITR.verdict(test)),
      h("div", { class: "fig" }, h("p", { class: "cap" }, test.caption + (test.n_items && test.kind === "eval" && !test.judged ? ", " + test.n_items.toLocaleString("en-US") + " test items" : "")), ITR.testBars(test, true))];
  }
  function meaning(test) {
    if (!test.points.length) return null;
    return h("section", null, h("h2", null, "What this means"), h("ul", { class: "points" }, test.points.map(function (p) { return h("li", null, h("b", null, p.title), " " + p.text); })));
  }

  /* One saved item. Texts longer than `limit` are cut, with the rest behind a button. `marks` may give, for the expected
   * text or an answer, the nodes to show in place of the plain text (highlighting), and a note to put under an answer. */
  ITR.example = function (item, limit, marks) {
    marks = marks || {};
    function long(tag, props, text, mark) {
      text = ITR.plain(text);
      var show = mark || function (t) { return t; };
      if (!limit || text.length <= limit) return h(tag, props, show(text));
      var el = h(tag, props, ITR.clip(text, limit), " ");
      el.appendChild(h("button", { type: "button", class: "link", "on:click": function () {
        el.textContent = "";
        [].concat(show(text)).forEach(function (n) { el.appendChild(typeof n === "string" ? document.createTextNode(n) : n); });
        el.setAttribute("tabindex", "-1");                  /* the button is gone: the keyboard stays at the text */
        el.focus({ preventScroll: true });
      } }, "Show all"));
      return el;
    }
    return h("div", { class: "ex" },
      long("div", { class: "q" }, item.input),
      h("dl", null, h("dt", null, "Expected"), long("dd", null, item.expected, marks.expected),
        item.answers.map(function (a) {
          var note = marks.note ? marks.note(a) : null;
          var shown = long("dd", null, a.text || "(no answer)", marks.answer);
          if (note) shown.appendChild(h("span", { class: "tag block-tag" }, note));
          return [h("dt", null, a.label), shown];
        })));
  };

  function oneExample(test) {
    var box = h("section", { hidden: true });
    ITR.scores(test.id).then(function (scores) {
      var run = ITR.exampleRun(test, scores);
      if (!run) return;
      var graded = scores.runs[run].tuned.some(function (v) { return v !== null && v !== 0 && v !== 1; });
      var good = graded ? "helped" : "fixed", bad = graded ? "hurt" : "broken";
      return ITR.examples(test.id, run, "prompted", good, 0).then(function (page) {
        if (!page.items.length) return;
        box.appendChild(h("h2", null, "One example"));
        box.appendChild(h("p", { class: "cap" }, "One example that training " + (graded ? "helped" : "fixed") + ", chosen at random. ",
          h("a", { href: ITR.link("tests", test.id, { mode: "advanced", group: bad }) }, "See ones it " + (graded ? "hurt" : "broke"))));
        box.appendChild(ITR.example(page.items[0], 220));
        box.hidden = false;
      });
    }).catch(function () { /* no saved answers for this test: the section stays hidden */ });
    return box;
  }

  function advancedSection(test, spec, state) {
    var el = h("section", { id: "sec-" + spec.id }, h("h2", null, spec.title));
    el.appendChild(spec.draw(test, state));
    return el;
  }

  function onePage(state) {
    return h("div", { class: "grow" }, picker("all"), h("h1", null, "Every test on one page"),
      (ITR.data.tests || []).map(function (test) {
        var block = h("div", { class: "block" }, head(test, "h2"));
        if (state.mode === "advanced") {
          var opened = h("div"), bar = h("div", { class: "opener" });
          sectionsFor(test).forEach(function (spec) {
            var key = test.id + "/" + spec.id, holder = h("div");
            var button = h("button", { type: "button", class: "button", "aria-expanded": "false" }, spec.title);
            function show(open) {
              ITR.ui.open[key] = open;
              button.setAttribute("aria-expanded", String(open));
              holder.textContent = "";
              if (open) holder.appendChild(advancedSection(test, spec, state));      /* drawn only when opened */
            }
            button.addEventListener("click", function () { show(!ITR.ui.open[key]); });
            if (ITR.ui.open[key]) show(true);
            bar.appendChild(button); opened.appendChild(holder);
          });
          block.appendChild(bar); block.appendChild(opened);
        }
        block.appendChild(h("p", null, h("a", { class: "link", href: ITR.link("tests", test.id) }, "Open this test")));
        return block;
      }));
  }

  /* Paper cannot be clicked: printing opens every closed section of the all-tests page first. */
  window.addEventListener("beforeprint", function () {
    document.querySelectorAll('.opener button[aria-expanded="false"]').forEach(function (b) { b.click(); });
  });

  ITR.views.tests = function (state) {
    if (state.id === "all") return onePage(state);
    var test = ITR.test(state.id);
    if (!test) return h("div", null, picker(null), h("h1", null, "No such test"), h("p", null, "The loaded results have no test called \u201c" + state.id + "\u201d."));
    var page = h("div", { class: "grow" }, picker(test.id));
    if (state.mode !== "advanced") {
      var quick = [head(test, "h1"), meaning(test), test.kind === "eval" && !test.judged && test.verdict.key !== "not_measured" ? oneExample(test) : null,
        h("section", null, h("a", { class: "link", href: ITR.link("tests", test.id, { mode: "advanced" }) },
          test.kind === "eval" ? "See configurations, all answers and how this was measured" : "See the details and how this was measured"))];
      quick.forEach(function add(n) { if (Array.isArray(n)) n.forEach(add); else if (n) page.appendChild(n); });
      return page;
    }
    var mine = sectionsFor(test);
    page.appendChild(h("nav", { class: "toc", "aria-label": "Sections of this test" }, mine.map(function (spec) {
      return h("a", { href: ITR.format(state), "on:click": function (e) { e.preventDefault(); var t = document.getElementById("sec-" + spec.id); if (t) t.scrollIntoView({ block: "start" }); } }, spec.title);
    })));
    head(test, "h1").forEach(function (n) { page.appendChild(n); });
    var points = meaning(test);
    if (points) page.appendChild(points);
    mine.forEach(function (spec) { page.appendChild(advancedSection(test, spec, state)); });
    return page;
  };

  /* ---------------------------------------------------------------- how this was measured: every kind of test */
  function measured(test) {
    var def = ((test.configs || [])[0] || {}).runs || [];
    var runs = def.map(function (id) { return test.runs[id]; });
    function uniq(f) { return runs.map(f).filter(function (v, i, a) { return v !== null && v !== undefined && v !== "" && a.indexOf(v) === i; }); }
    var rows = [["Model", test.model]];
    if (runs.length) {
      var cfg = runs[0].config || {};
      var parts = [];
      if (cfg.lora_r !== undefined) parts.push("LoRA rank " + cfg.lora_r);
      if (cfg.learning_rate !== undefined) parts.push("learning rate " + cfg.learning_rate);
      if (cfg.max_steps !== undefined) parts.push(cfg.max_steps.toLocaleString("en-US") + " steps of " + (cfg.batch_size * (cfg.grad_accum || 1)) + " examples");
      if (cfg.few_shot_k !== undefined) parts.push(cfg.few_shot_k + " examples in the prompt for the untrained model");
      if (parts.length) rows.push(["Default settings", parts.join(", ")]);
      rows.push(["Runs", runs.length + " of the default settings, seeds " + uniq(function (r) { return r.seed; }).join(", ")]);
    }
    if (test.n_items) rows.push([test.kind === "stream" || test.kind === "clean_stream" ? "Checks per run" : "Test items", test.n_items.toLocaleString("en-US") + (test.eval_sha ? ", the same items in every run (" + test.eval_sha + ")" : "")]);
    var hw = uniq(function (r) { return r.hardware; }), mins = uniq(function (r) { return r.minutes; }), gb = uniq(function (r) { return r.peak_gpu_gb; }), code = uniq(function (r) { return r.code; });
    if (hw.length) rows.push(["Hardware", hw.join(", ")]);
    if (mins.length) rows.push(["Time per run", ITR.fmt(Math.min.apply(null, mins), "min") + (mins.length > 1 ? " to " + ITR.fmt(Math.max.apply(null, mins), "min") : "")]);
    if (gb.length) rows.push(["Peak GPU memory", ITR.fmt(Math.max.apply(null, gb), "gb")]);
    if (code.length) rows.push(["Code version", code.join(", ")]);
    rows.push(["Why this verdict", test.verdict.why]);
    var files = ITR.sources(test.src);
    var shown = h("table", null, h("tbody", null, rows.filter(function (r) { return r[1]; }).map(function (r) { return h("tr", null, h("td", { class: "small" }, r[0]), h("td", { class: "wrapany" }, r[1])); })));
    return h("div", null, ITR.charts.scroller(shown),
      h("h3", { class: "fig" }, "What this test cannot show"), h("ul", { class: "points" }, (test.limits.length ? test.limits : ["No limits have been written for this test."]).map(function (l) { return h("li", null, l); })),
      h("h3", { class: "fig" }, "Source files"),
      h("ul", { class: "points" }, files.slice(0, 8).map(function (f) { return h("li", { class: "wrapany" }, f); }), files.length > 8 ? h("li", null, "and " + (files.length - 8) + " more, listed on the Data page") : null),
      test.kind === "eval" ? h("p", { class: "small" }, "Checks on the scoring itself (a second scorer, cut answers) are on the ", h("a", { href: ITR.link("data", "tables", { table: "metric_crosscheck" }) }, "Data"), " page.") : null);
  }
  ITR.addSection({ id: "measured", title: "How this was measured", order: 90, applies: function () { return true; }, draw: measured });
})();
