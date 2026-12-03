"use strict";
// Second half of the UI: configure, evals, probe/cycle jobs, registry, playground, feedback, notifications.
// Same rule as app.js: every server or file value is written with textContent, never parsed as markup.
(function () {
  const $ = (id) => document.getElementById(id);
  const api = window.__api || (async (path, opts = {}) => {
    const res = await fetch(path, { credentials: "same-origin", ...opts, headers: { "Content-Type": "application/json", ...(opts.headers || {}) } });
    let body = null;
    try { body = await res.json(); } catch (_) { /* non-JSON error page */ }
    if (!res.ok) {
      const e = (body && body.error) || { message: res.statusText };
      throw Object.assign(new Error(e.message || "request failed"), { detail: e });
    }
    return body;
  });
  const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
  const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); };
  const fail = (node, e) => {
    clear(node);
    node.appendChild(el("p", e.message, "err"));
    const issues = e.detail && e.detail.issues;
    if (issues) { const ul = el("ul"); issues.forEach((i) => ul.appendChild(el("li", `${i.path || "<root>"}: ${i.message}` + (i.suggestion ? ` (did you mean "${i.suggestion}"?)` : "")))); node.appendChild(ul); }
  };
  function table(headers, rows) {
    const t = el("table"), h = el("tr");
    headers.forEach((x) => h.appendChild(el("th", x)));
    t.appendChild(h);
    rows.forEach((r) => { const tr = el("tr"); r.forEach((c) => tr.appendChild(el("td", c === null || c === undefined ? "" : String(c)))); t.appendChild(tr); });
    return t;
  }
  function config() {
    let c;
    try { c = JSON.parse($("cfg-json").value); } catch (e) { throw new Error("the config box is not valid JSON: " + e.message); }
    if (typeof c !== "object" || c === null || Array.isArray(c)) throw new Error("the config must be a JSON object");
    return c;
  }

  // ---------------------------------------------------------------- configure
  $("cfg-build").addEventListener("click", () => {
    const model = ($("model") && $("model").value.trim()) || "distilgpt2";
    const cfg = {
      model: { name: model, precision: $("precision") ? $("precision").value : "fp32", max_seq_length: Number($("seq") ? $("seq").value : 512) },
      dataset: { name: $("cfg-data").value.trim() },
      objective: { type: $("cfg-objective").value },
      lora: { r: Number($("cfg-r").value) },
      training: { batch_size: Number($("batch") ? $("batch").value : 4), learning_rate: Number($("cfg-lr").value), max_steps: Number($("cfg-steps").value) },
    };
    $("cfg-json").value = JSON.stringify(cfg, null, 2);
  });

  $("cfg-validate").addEventListener("click", async () => {
    const out = $("cfg-result");
    out.textContent = "validating…";
    try {
      const r = await api("/api/config/resolve", { method: "POST", body: JSON.stringify({ raw: config() }) });
      clear(out);
      out.appendChild(el("p", `Valid. Config hash ${r.config_hash.slice(0, 12)}.`));
      (r.warnings || []).forEach((w) => out.appendChild(el("p", "warning: " + (w.message || w), "muted")));
      if ((r.changes || []).length) {
        out.appendChild(el("h3", "Changes made for you"));
        const ul = el("ul");
        r.changes.forEach((c) => ul.appendChild(el("li", typeof c === "string" ? c : JSON.stringify(c))));
        out.appendChild(ul);
      }
    } catch (e) { fail(out, e); }
  });

  $("cfg-evals").addEventListener("click", async () => {
    const out = $("evals-result");
    out.textContent = "planning…";
    try {
      const plan = await api("/api/eval/plan", { method: "POST", body: JSON.stringify({ config: config() }) });
      clear(out);
      out.appendChild(el("h3", `Primary metric: ${plan.primary || "none"}`));
      const active = new Set(plan.active || []);
      const rows = [];
      Object.entries(plan.groups || {}).forEach(([bucket, ms]) => ms.forEach((m) => rows.push([m.id, bucket, active.has(m.id) ? "runs" : "", m.implemented ? "yes" : "no", m.reason || m.fix || ""])));
      out.appendChild(table(["metric", "bucket", "scheduled", "built here", "why"], rows));
      (plan.warnings || []).forEach((w) => out.appendChild(el("p", "warning: " + w, "muted")));
    } catch (e) { fail(out, e); }
  });

  // ---------------------------------------------------------------- jobs (probe, cycle) + notifications
  const watching = new Map();
  function toast(text) { const d = el("div", text); $("toasts").appendChild(d); setTimeout(() => d.remove(), 30000); }
  function notify(title, body) {
    toast(`${title}: ${body}`);
    if ($("notify-on").checked && "Notification" in window && Notification.permission === "granted") { new Notification(title, { body }); }
  }
  $("notify-on").addEventListener("change", async () => {
    if ($("notify-on").checked && "Notification" in window && Notification.permission === "default") { try { await Notification.requestPermission(); } catch (_) { /* in-page toasts still work */ } }
  });
  function renderJob(j) {
    const out = $("job-result");
    clear(out);
    out.appendChild(el("p", `${j.kind} job ${j.job_id}: ${j.state}`, j.state === "failed" ? "err" : ""));
    if (j.result) out.appendChild(el("pre", JSON.stringify(j.result, null, 2), "out"));
  }
  async function startJob(path, body) {
    const out = $("job-result");
    out.textContent = "starting…";
    try {
      const j = await api(path, { method: "POST", body: JSON.stringify(body) });
      renderJob(j);
      watching.set(j.job_id, "job");
    } catch (e) { fail(out, e); }
  }
  $("cfg-probe").addEventListener("click", () => { try { startJob("/api/probe", { config: config() }); } catch (e) { fail($("job-result"), e); } });
  $("cfg-cycle").addEventListener("click", () => {
    try {
      const body = { config: config() };
      if ($("cfg-eval").value.trim()) body.eval_path = $("cfg-eval").value.trim();
      startJob("/api/cycles", body);
    } catch (e) { fail($("job-result"), e); }
  });
  async function poll() {
    for (const [id] of Array.from(watching)) {
      try {
        const j = await api("/api/jobs/" + encodeURIComponent(id));
        if (j.state !== "running") {
          watching.delete(id);
          renderJob(j);
          notify(`${j.kind} ${j.state}`, j.kind === "cycle" && j.result ? (j.result.promoted ? `promoted ${j.result.version}` : "not promoted: " + (j.result.reason || "").slice(0, 120)) : "see the Configure section");
          loadRegistry();
        }
      } catch (e) { watching.delete(id); }
    }
    try {
      const rs = await api("/api/runs?limit=20");
      rs.forEach((r) => {
        const prev = watching.get("run:" + r.run_id);
        if (prev && prev !== r.state && ["completed", "failed", "stopped"].includes(r.state)) notify("Run " + r.state, r.run_id);
        if (["queued", "running", "finishing"].includes(r.state)) watching.set("run:" + r.run_id, r.state);
        else if (prev) watching.delete("run:" + r.run_id);
      });
    } catch (_) { /* the runs card reports connection problems */ }
  }
  setInterval(poll, 5000);

  // ---------------------------------------------------------------- registry
  async function loadRegistry() {
    const out = $("registry");
    try {
      const r = await api("/api/registry");
      clear(out);
      out.appendChild(el("p", r.promoted ? `Serving version: ${r.promoted}` : "No version promoted: the base model is the incumbent."));
      const vs = Object.entries(r.versions || {});
      if (vs.length) out.appendChild(table(["version", "promoted", "gate said", "metrics", "base model"], vs.map(([v, m]) => [v, v === r.promoted ? "yes" : "", m.metrics && m.metrics.gate_promote === true ? "promote" : m.metrics && m.metrics.gate_promote === false ? "refuse" : "", JSON.stringify(m.metrics), m.base_model])));
      const hist = (r.history || []).slice(-8).reverse();
      if (hist.length) { out.appendChild(el("h3", "Recent decisions")); out.appendChild(table(["action", "version", "manual", "actor"], hist.map((h) => [h.action, h.version, h.manual ? "yes" : "", h.actor || h.reason || ""]))); }
    } catch (e) { fail(out, e); }
  }
  $("reg-promote").addEventListener("click", async () => {
    try {
      await api("/api/registry/promote", { method: "POST", body: JSON.stringify({ version: $("reg-version").value.trim(), reason: $("reg-reason").value.trim() }) });
      toast("promoted " + $("reg-version").value.trim());
    } catch (e) { toast("not promoted: " + e.message); }
    loadRegistry();
  });
  $("reg-rollback").addEventListener("click", async () => {
    try { const r = await api("/api/registry/rollback", { method: "POST", body: JSON.stringify({ reason: $("reg-reason").value.trim() }) }); toast("rolled back to " + r.promoted); }
    catch (e) { toast("not rolled back: " + e.message); }
    loadRegistry();
  });

  // ---------------------------------------------------------------- playground
  api("/api/playground/config").then((c) => { if (c.enabled) $("playground-card").hidden = false; }).catch(() => { /* playground stays hidden */ });
  $("pg-send").addEventListener("click", async () => {
    const out = $("pg-out");
    out.textContent = "thinking…";
    try {
      const r = await api("/api/playground", { method: "POST", body: JSON.stringify({ model: $("pg-model").value.trim() || "promoted", max_tokens: Number($("pg-max").value) || 64, messages: [{ role: "user", content: $("pg-msg").value }] }) });
      out.textContent = `${r.choices[0].message.content}\n\n[model ${r.model}, ${r.usage.completion_tokens} tokens]`;
    } catch (e) { out.textContent = "error: " + e.message; }
  });

  // ---------------------------------------------------------------- feedback
  $("fb-send").addEventListener("click", async () => {
    const out = $("fb-result");
    try {
      const ev = { event_id: "ui-" + Date.now() + "-" + Math.random().toString(16).slice(2, 8), tenant: $("fb-tenant").value.trim(), prompt: $("fb-prompt").value, response: $("fb-response").value, signal: { type: "rating", value: Number($("fb-rating").value) } };
      const r = await api("/api/feedback", { method: "POST", body: JSON.stringify(ev) });
      out.textContent = `${r.status}` + (r.redacted && Object.keys(r.redacted).length ? `; redacted ${JSON.stringify(r.redacted)}` : "");
    } catch (e) { out.textContent = "error: " + e.message; }
  });
  $("fb-sum").addEventListener("click", async () => {
    const out = $("fb-result");
    try { const r = await api("/api/feedback/" + encodeURIComponent($("fb-tenant").value.trim())); out.textContent = `${r.events} events: ${JSON.stringify(r.by_signal)}`; }
    catch (e) { out.textContent = "error: " + e.message; }
  });

  // ---------------------------------------------------------------- data studio: show how the columns were read
  window.renderSample = function (r) {
    const out = $("data-sample");
    clear(out);
    if (!r.sample) return;
    out.appendChild(el("h3", "How your columns were read"));
    out.appendChild(el("p", JSON.stringify(r.sample.mapping), "muted"));
    const keys = Array.from(new Set(r.sample.normalized.flatMap((x) => Object.keys(x)))).slice(0, 6);
    out.appendChild(table(keys, r.sample.normalized.map((x) => keys.map((k) => typeof x[k] === "object" ? JSON.stringify(x[k]) : x[k]))));
    if (r.label_map) out.appendChild(el("p", "Label map: " + JSON.stringify(r.label_map), "muted"));
  };

  loadRegistry();
})();
