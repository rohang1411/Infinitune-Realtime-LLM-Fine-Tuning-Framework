/* Comparisons computed in the page, so that they work offline. No page access: Node tests it against the documented numbers. */
(function (root) {
  "use strict";
  var ITR = root.ITR = root.ITR || {};
  var stats = ITR.stats = ITR.stats || {};

  /* The standard normal distribution function (West, "Better approximations to cumulative normal functions"; error under 1e-14). */
  stats.normCdf = function (x) {
    var a = Math.abs(x), c = 0, e, b;
    if (a <= 37) {
      e = Math.exp(-a * a / 2);
      if (a < 7.07106781186547) {
        b = 3.52624965998911e-02 * a + 0.700383064443688; b = b * a + 6.37396220353165; b = b * a + 33.912866078383; b = b * a + 112.079291497871;
        b = b * a + 221.213596169931; b = b * a + 220.206867912376; c = e * b;
        b = 8.83883476483184e-02 * a + 1.75566716318264; b = b * a + 16.064177579207; b = b * a + 86.7807322029461; b = b * a + 296.564248779674;
        b = b * a + 637.333633378831; b = b * a + 793.826512519948; b = b * a + 440.413735824752; c = c / b;
      } else {
        b = a + 0.65; b = a + 4 / b; b = a + 3 / b; b = a + 2 / b; b = a + 1 / b; c = e / b / 2.506628274631;
      }
    }
    return x > 0 ? 1 - c : c;
  };

  /* Row by row, a minus b. Rows without a score on either side are left out.
   * Returns the mean difference, its 95% interval, rows better / worse by more than `threshold`, and the two-sided p. */
  stats.paired = function (a, b, threshold) {
    var d = [], i;
    for (i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== null && b[i] !== null && a[i] !== undefined && b[i] !== undefined) d.push(a[i] - b[i]);
    var n = d.length;
    if (n < 2) return null;
    var mean = d.reduce(function (x, y) { return x + y; }, 0) / n;
    var sd = Math.sqrt(d.reduce(function (s, x) { return s + (x - mean) * (x - mean); }, 0) / (n - 1));
    var se = sd / Math.sqrt(n), t = (threshold || 0) + 1e-9;
    var p = se > 0 ? 2 * (1 - stats.normCdf(Math.abs(mean) / se)) : (mean === 0 ? 1 : 0);
    return { n: n, diff: mean, lo: mean - 1.959963984540054 * se, hi: mean + 1.959963984540054 * se, sd: sd,
      better: d.filter(function (x) { return x > t; }).length, worse: d.filter(function (x) { return x < -t; }).length, p: p };
  };

  /* Holm's correction: the adjusted p of each, in the order given. */
  stats.holm = function (ps) {
    var order = ps.map(function (p, i) { return [p, i]; }).sort(function (x, y) { return x[0] - y[0]; });
    var out = new Array(ps.length), running = 0;
    order.forEach(function (pair, k) {
      running = Math.max(running, Math.min(1, (ps.length - k) * pair[0]));
      out[pair[1]] = running;
    });
    return out;
  };

  /* The runs of each side that have saved rows; where both sides share seeds, only those. seeds: {runId: seed} */
  stats.sides = function (scores, seeds, ids, others) {
    var mine = ids.filter(function (r) { return scores.runs[r]; }), theirs = others.filter(function (r) { return scores.runs[r]; });
    var shared = mine.map(function (r) { return seeds[r]; }).filter(function (s) { return theirs.some(function (r) { return seeds[r] === s; }); });
    if (shared.length) {
      var keep = function (r) { return shared.indexOf(seeds[r]) >= 0; };
      mine = mine.filter(keep); theirs = theirs.filter(keep);
    }
    return [mine, theirs];
  };
  /* Each row's score averaged over some runs. */
  stats.rowMeans = function (scores, ids, system) {
    var lists = ids.map(function (r) { return scores.runs[r][system || "tuned"]; }).filter(Boolean);
    if (!lists.length) return null;
    return lists[0].map(function (_, i) {
      var sum = 0, n = 0;
      lists.forEach(function (l) { if (l[i] !== null) { sum += l[i]; n++; } });
      return n ? sum / n : null;
    });
  };
  stats.threshold = function (scores) {
    var graded = Object.keys(scores.runs).some(function (r) { return scores.runs[r].tuned.some(function (v) { return v !== null && v !== 0 && v !== 1; }); });
    return graded ? 0.05 : 0;
  };
  stats.graded = function (entry) {
    return ["tuned", "prompted"].some(function (k) { return (entry[k] || []).some(function (v) { return v !== null && v !== 0 && v !== 1; }); });
  };
  /* The same groups, in the same way, as the server makes them: rows by whether the other side and this run are good.
   * `vs` is "prompted" or another run's id. Binary scores split at one half, graded ones at this run's median. */
  stats.GROUPS = { binary: ["fixed", "broken", "both_wrong", "both_right"], graded: ["helped", "hurt", "both_weak", "both_strong"] };
  stats.groups = function (scores, run, vs) {
    var entry = scores.runs[run], other = vs === "prompted" ? entry.prompted : (scores.runs[vs] || {}).tuned;
    if (!other) return null;
    var graded = stats.graded(entry), mine = entry.tuned, cut = 0.5;
    if (graded) {
      var sorted = mine.filter(function (v) { return v !== null; }).sort(function (a, b) { return a - b; }), mid = sorted.length >> 1;
      cut = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }
    var want = [[false, true], [true, false], [false, false], [true, true]], names = stats.GROUPS[graded ? "graded" : "binary"];
    return names.map(function (name, g) {
      var n = 0;
      for (var i = 0; i < mine.length; i++) if (mine[i] !== null && other[i] !== null && (other[i] >= cut) === want[g][0] && (mine[i] >= cut) === want[g][1]) n++;
      return { name: name, n: n };
    });
  };
  /* Average score and number of items for each value of a tag (review length, number of facts). */
  stats.byTag = function (scores, ids, tag, system) {
    var values = stats.rowMeans(scores, ids, system), tags = (scores.tags || {})[tag];
    if (!values || !tags) return [];
    var keys = tags.filter(function (v, i, a) { return a.indexOf(v) === i; }).sort(function (a, b) { return a - b; });
    return keys.map(function (key) {
      var sum = 0, n = 0;
      values.forEach(function (v, i) { if (tags[i] === key && v !== null) { sum += v; n++; } });
      return { key: key, n: n, mean: n ? sum / n : null };
    });
  };
  /* The smallest change a test this size would notice 80% of the time at 5% two-sided: 2.8 standard errors of the row differences. */
  stats.smallest = function (scores, run) {
    var out = stats.paired(scores.runs[run].tuned, scores.runs[run].prompted || []);
    return out ? 2.8 * out.sd / Math.sqrt(out.n) : null;
  };
  /* Configuration `ids` against baseline `baseIds`. null when either side has no saved rows. */
  stats.compare = function (scores, seeds, ids, baseIds) {
    var sides = stats.sides(scores, seeds, ids, baseIds);
    if (!sides[0].length || !sides[1].length) return null;
    var out = stats.paired(stats.rowMeans(scores, sides[0]), stats.rowMeans(scores, sides[1]), stats.threshold(scores));
    if (out) { out.runs = sides[0]; out.baseRuns = sides[1]; }
    return out;
  };
})(typeof window !== "undefined" ? window : globalThis);
