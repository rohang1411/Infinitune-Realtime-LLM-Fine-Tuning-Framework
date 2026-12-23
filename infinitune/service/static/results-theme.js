/* Runs in the head, before anything is painted: the saved theme, else the system's. */
(function () {
  "use strict";
  var saved = null;
  try { saved = localStorage.getItem("itr-theme"); } catch (e) { /* private mode */ }
  var dark = saved ? saved === "dark" : window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
})();
