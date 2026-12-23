/* #/dev/charts: every chart with made-up fixture values, for looking at. Nothing here is a result. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h, C = ITR.charts;
  ITR.views.dev = function () {
    var long = "A configuration with a very long name that cannot fit: learning rate 0.0001, 1200 steps";
    var dot = function (v, spread) { return { v: v, lo: v - spread, hi: v + spread, tip: ["Fixture run", String(v)] }; };
    var line = function (name, color, f) { var p = []; for (var i = 0; i <= 40; i++) p.push([i * 25, f(i)]); return { name: name, color: color, points: p }; };
    var lines = [line("First", "tuned", function (i) { return 0.5 + 0.3 * Math.sin(i / 7); }), line("Second", "prompt", function (i) { return 0.4 + i / 200; }),
      line("Third", "simple", function (i) { return 0.7 - i / 120; })];
    var dots = { rows: [{ label: "Default", color: "tuned", dots: [dot(0.91, 0.02), dot(0.92, 0.015), dot(0.9, 0.02)] },
      { label: long, color: "simple", dots: [dot(0.88, 0.03)] }, { label: "No value", color: "c3", dots: [] }], fmt: "percent", ref: 0.91, refName: "baseline" };
    var negative = { rows: [{ label: "Lower", color: "c4", dots: [dot(-0.024, 0.01)] }, { label: "Higher", color: "tuned", dots: [dot(0.012, 0.01)] }], fmt: "dec3", ref: 0, refName: "no change" };
    return h("div", null,
      h("h1", null, "Charts with fixture data"),
      h("p", null, "Every value on this screen is made up. It exists to look at the charts."),
      h("section", null, h("h2", null, "Bars"), C.bars([{ label: "Prompted", value: 0.53, text: "53.0%", color: "prompt" }, { label: long, value: 0.91, text: "91.0%", color: "simple" },
        { label: "No value", value: null, color: "c3" }, { label: "Fine-tuned", value: 0.92, text: "92.0%" }], { max: 1, big: true })),
      h("section", null, h("h2", null, "Interval dots"), C.figure({ title: "Normal, one value, no value, long name", draw: C.dots(dots),
        table: { head: ["Row", "Value"], rows: [["Default", "91.0%"]] } }), C.figure({ title: "Negative values", draw: C.dots(negative) }),
        C.figure({ title: "Nothing at all", draw: C.dots({ rows: [], fmt: "percent" }) })),
      h("section", null, h("h2", null, "Lines"), C.figure({ title: "Three lines and two shaded periods", legend: lines, draw: C.lines({ series: lines, yFmt: "percent", yDomain: [0, 1],
        xName: "Training step", bands: [{ from: 200, to: 350, name: "Damaged data" }, { from: 700, to: 800, name: "Damaged data" }] }) }),
        C.figure({ title: "One point", draw: C.lines({ series: [{ name: "One", color: "tuned", points: [[1, 0.5]] }], yFmt: "percent" }) })),
      h("section", null, h("h2", null, "Dot strip"), C.figure({ title: "Every value, with marks", draw: C.strip({ fmt: "int", rows: [
        { label: "Answers", color: "tuned", values: [12, 14, 14, 15, 19, 40].map(function (v) { return { v: v, tip: ["Fixture", v + " ms"] }; }), marks: [{ v: 14.5, name: "p50" }, { v: 40, name: "p99" }] },
        { label: long, color: "prompt", values: [{ v: 22 }] }] }) })),
      h("section", null, h("h2", null, "Two by two"), C.matrix(["Said positive", "Said negative"], ["Positive", "Negative"], [[456, 44], [38, 462]])));
  };
})();
