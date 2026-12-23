/* Comparisons computed in the page, so that they work offline. No page access: Node tests it. */
(function (root) {
  "use strict";
  var ITR = root.ITR = root.ITR || {};
  ITR.stats = ITR.stats || {};
})(typeof window !== "undefined" ? window : globalThis);
