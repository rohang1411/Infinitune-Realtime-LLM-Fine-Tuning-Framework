/* Last script: header controls, the router, loading states and live refresh. */
(function () {
  "use strict";
  var ITR = window.ITR, h = ITR.h;
  var view = document.getElementById("view");
  var last = null;
  ITR.views = ITR.views || {};

  function remembered() { try { return localStorage.getItem("itr-mode"); } catch (e) { return null; } }
  function remember(key, value) { try { localStorage.setItem(key, value); } catch (e) { /* private mode */ } }

  ITR.go = function (patch) {
    var s = {};
    Object.keys(ITR.state).forEach(function (k) { s[k] = ITR.state[k]; });
    Object.keys(patch).forEach(function (k) { s[k] = patch[k]; });
    var hash = ITR.format(s);
    if (hash === location.hash) render(); else location.hash = hash;
  };

  function header() {
    var s = ITR.state;
    document.querySelectorAll("header nav a").forEach(function (a) {
      var place = a.getAttribute("data-place");
      a.setAttribute("href", ITR.link(place, place === "tests" ? "imdb" : null));
      if (place === s.place) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    document.querySelectorAll(".seg button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-mode") === s.mode)); });
  }

  function draw(first) {
    var make = ITR.views[ITR.state.place] || ITR.views.overview;
    var node;
    try { node = make ? make(ITR.state) : h("p", null, "This screen is not built yet."); }
    catch (err) {
      console.error(err);
      node = h("div", { class: "state" }, h("h1", null, "This screen could not be drawn"), h("p", null, String(err.message || err)),
        h("p", null, "The other screens still work. The numbers are also in reports/RESULTS.md."));
    }
    view.textContent = "";
    view.appendChild(node);
    /* bars grow once, when the screen is opened; a later redraw of it never replays that */
    if (!first) node.classList.remove("grow");
    else setTimeout(function () { node.classList.remove("grow"); }, 700);
  }

  function render() {
    var s = ITR.state = ITR.parse(location.hash, "quick");
    var placeChanged = !last || last.place !== s.place || last.id !== s.id;
    var top = window.scrollY;
    header();
    var go = function () {
      /* parts of a screen arrive after it: hold the height, so that the reader is not moved meanwhile */
      var mark = placeChanged ? null : ITR.focusMark(view);
      if (!placeChanged) view.style.minHeight = view.offsetHeight + "px";
      clearTimeout(render.release);
      draw(placeChanged);
      if (!last) return;
      if (placeChanged) {
        window.scrollTo(0, 0);
        var h1 = view.querySelector("h1");
        if (h1) { h1.setAttribute("tabindex", "-1"); h1.focus({ preventScroll: true }); }
      } else {
        window.scrollTo(0, top);
        ITR.focusBack(view, mark);
        render.release = setTimeout(function () { view.style.minHeight = ""; }, 1000);
      }
      if (placeChanged) view.style.minHeight = "";
    };
    if (placeChanged && last && document.startViewTransition && !ITR.still()) {
      var fade = document.startViewTransition(function () { go(); last = s; });
      /* a second change of place before the first fade ends skips it, which is not an error */
      [fade.ready, fade.finished].forEach(function (p) { p.catch(function () {}); });
    }
    else { go(); last = s; }
    ITR.drawnOnce = true;
  }
  ITR.render = render;

  function skeleton() {
    view.textContent = "";
    view.appendChild(h("div", { class: "skeleton", "aria-label": "Loading results" }, h("i"), h("i"), h("i"), h("i"), h("i")));
  }

  document.querySelectorAll(".seg button").forEach(function (b) {
    b.addEventListener("click", function () {
      var mode = b.getAttribute("data-mode");
      remember("itr-mode", mode);
      if (ITR.data) ITR.go({ mode: mode });
    });
  });
  document.getElementById("theme").addEventListener("click", function () {
    var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    remember("itr-theme", next);
  });
  document.getElementById("skip").addEventListener("click", function (e) { e.preventDefault(); document.getElementById("main").focus(); });
  window.addEventListener("hashchange", function () { document.getElementById("tip").hidden = true; if (ITR.data) render(); });
  document.addEventListener("click", function (e) { if (!e.target.closest || !e.target.closest("[tabindex]")) document.getElementById("tip").hidden = true; });

  var slow = setTimeout(skeleton, 300);
  ITR.load().then(function () {
    clearTimeout(slow);
    /* the address wins; with no mode in it, the first screen uses the last one chosen */
    if (location.hash.indexOf("mode=") < 0 && remembered() === "advanced") {
      var s = ITR.parse(location.hash, "advanced");
      history.replaceState(null, "", ITR.format(s));
    }
    render();
    ITR.watch(function () { last = ITR.state; render(); ITR.toast("New results loaded"); });
  }).catch(function (err) {
    clearTimeout(slow);
    view.textContent = "";
    view.appendChild(h("div", { class: "state" }, h("h1", null, "The results could not be loaded"), h("p", null, String(err.message || err)),
      h("p", null, "Open the link that infinitune ui printed: it carries the access token.")));
  });
})();
