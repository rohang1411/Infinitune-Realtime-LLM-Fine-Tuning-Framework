/* Core of the results page: addresses and state, formatting, the element builder, loading and live refresh.
 * Every file adds to one global, ITR. Text from result files only ever becomes text nodes. */
(function (root) {
  "use strict";
  var ITR = root.ITR = root.ITR || {};
  ITR.views = ITR.views || {};             /* place -> function(state) returning the screen */

  /* ---------------------------------------------------------------- addresses */
  var PLACES = ["overview", "tests", "next", "data", "dev"];
  var LIST_KEYS = ["c"];
  var KEYS = ["c", "base", "row", "group", "run", "vs", "q", "tab", "table"];

  function empty(mode) {
    var s = { place: "overview", id: null, mode: mode || "quick" };
    KEYS.forEach(function (k) { s[k] = LIST_KEYS.indexOf(k) >= 0 ? [] : null; });
    return s;
  }
  function decode(v) { try { return decodeURIComponent(v); } catch (e) { return v; } }

  /* "#/tests/imdb?mode=advanced&c=default,lora_r%3D64" -> state. Anything unknown falls back to the default. */
  ITR.parse = function (hash, defaultMode) {
    var s = empty(defaultMode === "advanced" ? "advanced" : "quick");
    var text = String(hash || "").replace(/^#\/?/, ""), cut = text.indexOf("?");
    var path = (cut < 0 ? text : text.slice(0, cut)).split("/").filter(Boolean).map(decode);
    if (PLACES.indexOf(path[0]) >= 0) { s.place = path[0]; s.id = path[1] || null; }
    if (s.place === "tests" && !s.id) s.id = "imdb";
    (cut < 0 ? [] : text.slice(cut + 1).split("&")).forEach(function (part) {
      var eq = part.indexOf("="), key = part.slice(0, eq), raw = part.slice(eq + 1);
      if (eq < 0 || !raw) return;
      if (key === "mode") { if (raw === "quick" || raw === "advanced") s.mode = raw; }
      else if (LIST_KEYS.indexOf(key) >= 0) s[key] = raw.split(",").map(decode).filter(Boolean);
      else if (KEYS.indexOf(key) >= 0) s[key] = decode(raw);
    });
    return s;
  };

  ITR.format = function (s) {
    var path = "#/" + s.place + (s.id ? "/" + encodeURIComponent(s.id) : ""), query = [];
    if (s.mode === "advanced") query.push("mode=advanced");
    KEYS.forEach(function (k) {
      var v = s[k];
      if (LIST_KEYS.indexOf(k) >= 0) { if (v && v.length) query.push(k + "=" + v.map(encodeURIComponent).join(",")); }
      else if (v !== null && v !== undefined && v !== "") query.push(k + "=" + encodeURIComponent(v));
    });
    return path + (query.length ? "?" + query.join("&") : "");
  };

  /* The address of another place, keeping the mode. */
  ITR.link = function (place, id, patch) {
    var s = empty(ITR.state ? ITR.state.mode : "quick");
    s.place = place; s.id = id || null;
    Object.keys(patch || {}).forEach(function (k) { s[k] = patch[k]; });
    return ITR.format(s);
  };

  /* ---------------------------------------------------------------- formatting */
  ITR.num = function (v) { return typeof v === "number" && isFinite(v) ? v : null; };
  ITR.fmt = function (v, kind) {
    if (ITR.num(v) === null) return "not measured";
    var out;
    if (kind === "percent") out = (v * 100).toFixed(1) + "%";
    else if (kind === "dec1") out = v.toFixed(1);
    else if (kind === "dec3") out = v.toFixed(3);
    else if (kind === "dec2") out = v.toFixed(2);
    else if (kind === "int") out = Math.round(v).toLocaleString("en-US");
    else if (kind === "gb") out = v.toFixed(1) + " GB";
    else if (kind === "min") out = (v < 10 ? v.toFixed(1) : String(Math.round(v))) + " min";
    else out = String(Math.round(v * 10000) / 10000);
    return out.replace("-", "\u2212");
  };
  /* A difference of two values of a metric: percentages are written in points. */
  ITR.fmtDiff = function (v, kind, signed) {
    if (ITR.num(v) === null) return "not measured";
    var a = Math.abs(v), body, digits = kind === "percent" ? 1 : (kind === "dec2" ? 2 : 3);
    var scale = kind === "percent" ? 100 : 1;
    body = (a * scale).toFixed(digits);
    if (a > 0 && Number(body) === 0) body = (a * scale).toFixed(digits + 1);     /* never print a non-zero end as zero */
    var sign = signed === false ? "" : (v > 0 ? "+" : v < 0 ? "\u2212" : "");
    return sign + body;
  };
  ITR.unit = function (kind) { return kind === "percent" ? " points" : ""; };
  ITR.plural = function (n, one, many) { return n.toLocaleString("en-US") + " " + (n === 1 ? one : (many || one + "s")); };

  if (typeof document === "undefined") return;          /* Node tests stop here: everything above needs no page */

  /* ---------------------------------------------------------------- elements */
  var SVG_NS = "http://www.w3.org/2000/svg";
  function add(el, child) {
    if (child === null || child === undefined || child === false) return;
    if (Array.isArray(child)) { child.forEach(function (c) { add(el, c); }); return; }
    el.appendChild(typeof child === "object" ? child : document.createTextNode(String(child)));
  }
  function set(el, props) {
    Object.keys(props || {}).forEach(function (k) {
      var v = props[k];
      if (v === null || v === undefined || v === false) return;
      if (k.slice(0, 3) === "on:") el.addEventListener(k.slice(3), v);
      else if (k === "href") { if (/^(#|https:\/\/)/.test(v)) el.setAttribute("href", v); }
      else el.setAttribute(k, v === true ? "" : String(v));
    });
  }
  ITR.h = function (tag, props) {
    var el = document.createElement(tag);
    set(el, props);
    for (var i = 2; i < arguments.length; i++) add(el, arguments[i]);
    return el;
  };
  ITR.s = function (tag, props) {
    var el = document.createElementNS(SVG_NS, tag);
    set(el, props);
    for (var i = 2; i < arguments.length; i++) add(el, arguments[i]);
    return el;
  };

  /* ---------------------------------------------------------------- data */
  ITR.data = null;
  ITR.offline = false;
  var rowCache = {};

  function getJson(url) {
    return fetch(url, { credentials: "same-origin" }).then(function (res) {
      return res.json().then(function (body) {
        if (!res.ok) throw new Error((body.error && body.error.message) || res.statusText);
        return body;
      });
    });
  }
  ITR.load = function () {
    var embedded = document.getElementById("results-data");
    if (embedded) { ITR.offline = true; return Promise.resolve(ITR.data = JSON.parse(embedded.textContent)); }
    return getJson("/api/results").then(function (d) { rowCache = {}; return (ITR.data = d); });
  };
  ITR.test = function (id) { return (ITR.data.tests || []).filter(function (t) { return t.id === id; })[0] || null; };

  /* Every row's score in every run of a test. */
  ITR.scores = function (testId) {
    if (!rowCache[testId]) {
      if (ITR.offline) {
        var kept = (ITR.data.rows || {})[testId];
        rowCache[testId] = kept ? Promise.resolve(kept.scores) : Promise.reject(new Error("this copy holds no saved answers for this test"));
      } else {
        rowCache[testId] = getJson("/api/results/rows?test=" + encodeURIComponent(testId));
        rowCache[testId].catch(function () { delete rowCache[testId]; });
      }
    }
    return rowCache[testId];
  };
  /* A page of saved answers. The offline copy holds the first few of each group for the default run against prompted. */
  ITR.examples = function (testId, run, vs, group, page) {
    if (ITR.offline) {
      var kept = (ITR.data.rows || {})[testId];
      var got = kept && kept.run === run && vs === "prompted" && page === 0 ? kept.examples[group] : null;
      return got ? Promise.resolve(got) : Promise.resolve({ total: 0, items: [], reason: "This offline copy holds answers for the default run against the prompted model only. Open the page from infinitune ui to read the others." });
    }
    var q = "test=" + encodeURIComponent(testId) + "&run=" + encodeURIComponent(run) + "&vs=" + encodeURIComponent(vs) + "&group=" + encodeURIComponent(group) + "&page=" + page;
    return getJson("/api/results/examples?" + q);
  };
  ITR.getJson = getJson;

  /* Check for changed result files every few seconds; reload the data and tell the caller. */
  ITR.watch = function (onChange) {
    if (ITR.offline) return;
    setInterval(function () {
      if (document.hidden) return;
      getJson("/api/results/fingerprint").then(function (f) {
        if (ITR.data && f.fingerprint !== ITR.data.fingerprint) return ITR.load().then(onChange);
      }).catch(function () { /* the service is restarting: try again on the next tick */ });
    }, 4000);
  };

  /* ---------------------------------------------------------------- focus and movement across a redraw */
  var FOCUSABLE = "a[href], button, input, select, textarea, summary, [tabindex]";
  function named(el) { return el.tagName + "|" + (el.getAttribute("data-focus") || el.getAttribute("aria-label") || el.textContent || "").replace(/[\u2191\u2193]/g, "").trim(); }
  /* Which control inside `root` has the keyboard, told by what it says. */
  ITR.focusMark = function (root) {
    var el = document.activeElement;
    if (!el || el === root || !root.contains(el)) return null;
    var key = named(el), same = Array.prototype.filter.call(root.querySelectorAll(FOCUSABLE), function (x) { return named(x) === key; });
    return { key: key, n: Math.max(0, same.indexOf(el)) };
  };
  /* Put the keyboard back on the control that replaced it, also when that one is drawn a moment later. */
  ITR.focusBack = function (root, mark) {
    if (!mark) return;
    function attempt(waits) {
      if (document.activeElement && document.activeElement !== document.body) return;
      var same = Array.prototype.filter.call(root.querySelectorAll(FOCUSABLE), function (x) { return named(x) === mark.key; });
      if (same.length) same[Math.min(mark.n, same.length - 1)].focus({ preventScroll: true });
      else if (waits.length) setTimeout(function () { attempt(waits.slice(1)); }, waits[0]);
    }
    attempt([50, 200, 600]);
  };
  ITR.keepFocus = function (root, redraw) { var mark = ITR.focusMark(root); redraw(); ITR.focusBack(root, mark); };
  ITR.still = function () { return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches); };

  /* ---------------------------------------------------------------- small interface pieces */
  ITR.toast = function (text) {
    var el = document.getElementById("toast");
    el.textContent = text; el.hidden = false;
    clearTimeout(ITR.toast.timer);
    ITR.toast.timer = setTimeout(function () { el.hidden = true; }, 4000);
  };
  /* A tooltip that works with a pointer, the keyboard and a tap. `lines` is a list of strings. */
  ITR.tip = function (el, lines) {
    function show() {
      var tip = document.getElementById("tip");
      tip.textContent = "";
      lines.forEach(function (l, i) { tip.appendChild(ITR.h(i ? "span" : "b", null, l)); });
      tip.hidden = false;
      var r = el.getBoundingClientRect(), w = tip.offsetWidth, ht = tip.offsetHeight, vw = document.documentElement.clientWidth;
      var x = Math.max(8, Math.min(vw - w - 8, r.left + r.width / 2 - w / 2)), y = r.top - ht - 8;
      tip.style.left = x + "px";
      tip.style.top = (y < 8 ? r.bottom + 8 : y) + "px";
    }
    function hide() { document.getElementById("tip").hidden = true; }
    el.setAttribute("tabindex", "0");
    el.addEventListener("mouseenter", show); el.addEventListener("mouseleave", hide);
    el.addEventListener("focus", show); el.addEventListener("blur", hide);
    el.addEventListener("click", show);
    el.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
    return el;
  };
})(typeof window !== "undefined" ? window : globalThis);
