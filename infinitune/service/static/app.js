"use strict";
// Plain JS, no build step. Every value from the server or from a data file is written with textContent, never parsed as markup.
const $ = (id) => document.getElementById(id);
const GB = 1e9;
const fmt = (b) => (b / GB).toFixed(1) + " GB";

async function api(path, opts = {}) {
  const res = await fetch(path, { credentials: "same-origin", ...opts, headers: { "Content-Type": "application/json", ...(opts.headers || {}) } });
  let body = null;
  try { body = await res.json(); } catch (_) { /* non-JSON error page */ }
  if (!res.ok) {
    const e = (body && body.error) || { message: res.statusText };
    const err = new Error(e.message || "request failed");
    err.detail = e;
    throw err;
  }
  return body;
}

window.__api = api;

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function showError(node, e) {
  clear(node);
  node.appendChild(el("p", e.message, "err"));
  const issues = e.detail && e.detail.issues;
  if (issues) {
    const ul = el("ul");
    issues.forEach((i) => ul.appendChild(el("li", `${i.path || "<root>"}: ${i.message}` + (i.suggestion ? ` (did you mean "${i.suggestion}"?)` : ""))));
    node.appendChild(ul);
  }
}

async function loadMachine(refresh) {
  try {
    const m = await api(refresh ? "/api/machine/refresh" : "/api/machine", refresh ? { method: "POST", body: "{}" } : {});
    const d = m.device;
    const lines = [
      `${m.os} · ${m.cpu}`,
      `RAM ${fmt(m.ram_total)} (${fmt(m.ram_available)} free now) · device ${d.kind} (${d.name})`,
      `usable for training: ${fmt(d.usable_bytes)} · bf16 ${d.bf16 ? "works" : "not available"}`,
      `matmul fp32 ${d.tflops_fp32 ? d.tflops_fp32.toFixed(2) + " TFLOP/s" : "not measured"} · bf16 ${d.tflops_bf16 ? d.tflops_bf16.toFixed(3) + " TFLOP/s" : "n/a"}`,
      `numbers from: ${d.source}`,
    ].concat(m.notes || []);
    $("machine").textContent = lines.join("\n");
    $("status").textContent = "connected";
  } catch (e) { $("machine").textContent = "could not read machine: " + e.message; $("status").textContent = "not connected"; }
}

function renderProfile(r) {
  const out = $("data-result");
  clear(out);
  if (r.status !== "ok") {
    out.appendChild(el("p", `Result: ${r.status}` + (r.error ? ` — ${r.error}` : ""), r.status === "error" ? "err" : ""));
    const q = (r.detection && r.detection.questions) || [];
    q.forEach((t) => out.appendChild(el("p", t)));
    ((r.detection && r.detection.evidence) || []).forEach((t) => out.appendChild(el("p", t, "muted")));
    return;
  }
  const d = r.detection, p = r.profile || {};
  out.appendChild(el("p", `Detected: ${d.canonical} (${d.format}), confidence ${(d.confidence * 100).toFixed(0)}%, ${r.n_rows} rows read`));
  const t = el("table");
  Object.entries(p).forEach(([k, v]) => { const tr = el("tr"); tr.appendChild(el("th", k)); tr.appendChild(el("td", String(v))); t.appendChild(tr); });
  out.appendChild(t);
  ((r.inspection && r.inspection.warnings) || []).forEach((w) => out.appendChild(el("p", `${w.severity}: ${w.message}${w.fix ? " — " + w.fix : ""}`, w.severity === "error" ? "err" : "muted")));
  const rej = ((r.dlq_read && r.dlq_read.rejected) || 0) + ((r.dlq_normalize && r.dlq_normalize.rejected) || 0);
  if (rej) out.appendChild(el("p", `${rej} rows could not be read and were set aside with reasons.`, "muted"));
  window.lastProfile = p;
}

async function inspectData() {
  const out = $("data-result");
  out.textContent = "reading…";
  try {
    const file = $("data-file").files[0];
    let body = { path: $("data-path").value.trim(), max_seq_length: Number($("seq").value) || null, sample: 8 };
    if (file) {
      const up = await fetch("/api/data/upload?filename=" + encodeURIComponent(file.name), { method: "POST", body: file, credentials: "same-origin" });
      const j = await up.json();
      if (!up.ok) throw Object.assign(new Error(j.error.message), { detail: j.error });
      body = { upload_id: j.upload_id, max_seq_length: Number($("seq").value) || null, sample: 8 };
    } else if (!body.path) { throw new Error("give a path or choose a file"); }
    const prof = await api("/api/data/profile", { method: "POST", body: JSON.stringify(body) });
    renderProfile(prof);
    if (window.renderSample) window.renderSample(prof);
  } catch (e) { showError(out, e); }
}

function renderAdvice(r) {
  const a = r.advice, out = $("fit-result");
  clear(out);
  const head = el("p");
  const b = el("span", a.label, "badge " + a.verdict);
  head.appendChild(b);
  head.appendChild(document.createTextNode("  " + a.headline));
  out.appendChild(head);
  out.appendChild(el("pre", r.text, "out"));
  if (a.fixes.length) {
    out.appendChild(el("h3", "Fixes, in order"));
    const ol = el("ol");
    a.fixes.forEach((f) => ol.appendChild(el("li", `${f.text} → ${fmt(f.peak_bytes)} (${f.verdict})` + (f.quality && f.quality !== "none" ? ` — quality: ${f.quality}` : ""))));
    out.appendChild(ol);
  }
}

async function checkFit() {
  const out = $("fit-result");
  out.textContent = "checking…";
  try {
    const config = { model: { name: $("model").value.trim(), precision: $("precision").value, max_seq_length: Number($("seq").value) },
                     dataset: { name: "from-ui" }, training: { batch_size: Number($("batch").value) } };
    const body = { config, machine: $("machine-pick").value, profile: window.lastProfile || null };
    renderAdvice(await api("/api/check", { method: "POST", body: JSON.stringify(body) }));
  } catch (e) { showError(out, e); }
}

async function loadRuns() {
  const ul = $("runs");
  try {
    const rs = await api("/api/runs");
    clear(ul);
    if (!rs.length) ul.appendChild(el("li", "No runs yet.", "muted"));
    rs.forEach((r) => ul.appendChild(el("li", `${r.run_id} — ${r.state}`)));
  } catch (e) { clear(ul); ul.appendChild(el("li", e.message, "err")); }
}

$("refresh-machine").addEventListener("click", () => loadMachine(true));
$("data-go").addEventListener("click", inspectData);
$("fit-go").addEventListener("click", checkFit);
loadMachine(false);
loadRuns();
