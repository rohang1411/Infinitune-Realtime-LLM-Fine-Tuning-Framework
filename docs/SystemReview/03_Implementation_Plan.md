# InfiniTune: Implementation Plan v4 (complete fine-tuning suite)

Date: 3 December 2026. Supersedes v3 (kept at `archive/03_Implementation_Plan_v3.md`). Inputs: `01_Market_and_Landscape_Research.md`, `02_Code_Architecture_and_Evaluation_Review.md` (finding IDs F1 to F8, A1 to A19), and the reference data collected for this version in `reference/` (hardware, model, memory, data-format, eval and advisor catalogs).

**What v4 adds over v3:** a data layer that accepts any common dataset shape; a fit checker that says before anything downloads whether a config will run, struggle or fail on this machine, why, and how to fix it; automatic, custom and off evaluation modes driven by a metric registry that knows which metrics fit the task; a local web UI with the CLI and UI as two clients of one API; and a set of quality-of-life features that turn InfiniTune from a streaming trainer into a complete fine-tuning suite. §13 records seven review passes and what each changed.

---

## 0. Product definition

**One sentence:** InfiniTune is a local-first fine-tuning suite that takes any common dataset or live stream, tells you up front what will run on your machine, trains LoRA adapters, evaluates them with metrics that suit the task, and, when you want it to, keeps the model learning in production behind a promotion gate with rollback.

**Who it is for** (each journey in §2 is tested end to end):

| Persona | Typical machine | What success looks like |
|---|---|---|
| P1 Hobbyist / student | CPU laptop or free Colab T4 | Fine-tunes a small model on a CSV in one sitting, sees an honest before/after, exports to Ollama/llama.cpp. |
| P2 Applied ML engineer | 24 GB GPU or Mac | Keeps a support-bot or classifier adapter fresh from user feedback; bad updates never reach users. |
| P3 Researcher | Colab A100 / lab GPU | Compares methods with paired tests, CIs and provenance; reproduces a run months later. |
| P4 Rohan (maintainer) | Windows laptop, two M4 Macs, Colab | Every resume and README number is reproducible from a committed summary; agents can implement work packages without his laptop. |

**Where it competes and where it does not** (from `reference/landscape_ui_suites.md`): Unsloth Studio (local UI, launched March 2026), LLaMA-Factory's LlamaBoard and Transformer Lab already offer train, chat and export in a UI. InfiniTune does not try to beat their kernels or data recipes. It differentiates on four things no listed suite combines: (1) fit verdicts with ranked fixes before any download, (2) task-aware automatic evaluation that explains what it chose, (3) the continual loop stream → train → gate → promote → serve → rollback, and (4) provenance on every number. Where a competitor is stronger, InfiniTune integrates it (an optional Unsloth trainer backend on CUDA, GGUF export through llama.cpp's converter).

**Defaults carried from v3** (still open for you to flip): Kafka optional with a zero-infrastructure default; adapters move by signed reference; Python 3.11+; control plane over existing serving engines rather than a new engine.

**New defaults chosen in v4** (flip any of them):
- **Scope: decoder-only causal LMs, text only, LoRA/QLoRA** in v1. Full fine-tuning, seq2seq/encoder models, vision and tool-call training are rejected with a clear message until a later phase adds them.
- **UI: FastAPI service + React/TypeScript single-page app**, built in CI and shipped as static files inside the Python wheel, so users never install Node. Reasoning in §6.1.
- **Local single-user** by default (binds 127.0.0.1, token required for any other bind). Team mode is Phase 7.
- **No telemetry.** Nothing leaves the machine unless the user configures a remote store, Hub push or judge endpoint.
- **Two modes in every client: Simple and Advanced.** Simple asks for data, goal and a time budget, then recommends a model and settings that fit the machine (WP-3.10). Advanced exposes every field. Both write the same config.

---

## 1. Principles (every work package)

1. **Real or fail** (from v3). A path that cannot measure something records `status: error` with the reason. It never writes a number it did not measure. Enforced by the CI lint (WP-0.3).
2. **Provenance on every number** (from v3): `{run_id, code_sha, config_hash, dataset_sha, eval_set_sha, model_revision, adapter_sha, hardware, n, seed, ci, metric_version}`.
3. **Measure, then estimate, never guess.** Static estimates are labeled as estimates and are replaced by measurements as soon as one exists (probe run, doctor micro-benchmarks, calibration log).
4. **Explain every automatic choice.** Anything the system picks (profile, batch size, metrics, split, template) is shown with its source and reason, and can be overridden. `config explain` and the UI show the same explanation.
5. **Nothing silent.** No auto-change of a user's setting without showing it; no dropped records without a dead-letter entry; no hidden metric without a stated reason.
6. **One engine, many clients.** CLI, UI, Python SDK and notebook call the same service API. The UI has no logic of its own. Every UI action has a CLI equivalent, and the UI shows it.
7. **Config is the source of truth.** UI edits produce a YAML diff that is saved with the run. A run is reproducible from its resolved config plus its lock file.
8. **Safe by default.** safetensors only, `trust_remote_code` off per model unless enabled, signed adapter manifests, local bind, PII hooks available, licenses checked.
9. **Recommend instead of letting users fail.** Flows start from what is known (machine, data, goal, time budget) and offer only choices that fit, rather than letting a user pick a model and discover an OOM an hour later.
10. **Small PRs with tests** (from v3). Unit tests hermetic, under 60 s on CPU. Every WP states what it cannot verify in a cloud session (GPU, Mac) and marks those measurements NOT RUN rather than inventing them (see `04_Agent_Friendliness_Recommendations.md` §3 item 8).

---

## 2. User journeys the system must pass (acceptance tests for the whole plan)

| ID | Journey | Must hold |
|---|---|---|
| J1 First run | `pipx install infinitune` (or `uv tool install`), `infinitune quickstart` | On a CPU laptop, a tiny instruct model trains on a bundled sample, evaluates, serves and answers a chat prompt in **under 10 minutes excluding the model download**. The UI opens at the run page. |
| J2 Bring your data | Drop a CSV/JSONL/Parquet or paste an HF dataset id | Format detected with evidence, field mapping proposed, template preview shows which tokens are trained, profile shows lengths, labels, duplicates, contamination and PII warnings. User confirms in one screen. |
| J3 Will it run? | Pick model + settings, or press "Recommend for me" | A **static verdict in under 2 s, before anything downloads**: **Runs / Tight / Won't run**, in plain language first ("Too big for this laptop's memory; two free fixes bring it to 3 GB") with details on expand, the bottleneck named (system vs config), ranked fixes with one-click Apply, and the download size. After the user agrees to the download, a **probe in under 2 min** confirms it and gives an ETA range. "Recommend for me" lists only models that fit, ranked by expected quality and ETA. |
| J4 Train and watch | Start | Live loss, eval, throughput, memory, step-time breakdown, ETA and a live bottleneck panel. Pause, resume, stop, change live-safe settings. Survives a crash or laptop sleep and resumes. |
| J5 Evaluate | Auto (default), Custom, or Off | Auto picks metrics from the task profile and says why; Custom shows a checklist grouped into recommended / optional / not applicable (with reasons) / unavailable (with fix). Baselines (base model, trivial) are always shown next to the fine-tuned result. |
| J6 Compare and decide | Playground and run comparison | Same prompt through base, previous and candidate side by side; run-vs-run metric table with paired tests and CIs. |
| J7 Promote and serve | Manual or gated auto-promotion | Gate decision explained; rollback in one click; serving shows the live version. |
| J8 Keep learning | Feedback or stream | Feedback events attributed to the adapter version; triggers (N new examples, drift, schedule) start training; budgets cap compute. |
| J9 Export and share | Export | Merged weights, adapter, GGUF, MLX, HF Hub push, Ollama Modelfile, plus a generated model card with evals and data license. |
| J10 Reproduce | `infinitune reproduce <run_id>` | Re-runs from the manifest and reports what differs. |

---

## 3. Architecture

```
                 ┌───────────── clients ─────────────┐
   Web UI (React, static)   CLI (typer)   Python SDK   Notebook
                 └──────────────┬────────────────────┘
                     Local service API (FastAPI, OpenAPI, SSE events)
   ┌──────────┬───────────┬──────────┬───────────┬──────────┬──────────┐
   Catalogs   Doctor &    Data       Run         Eval       Registry &
   (hw/model/ Fit system  layer      orchestrator planner +  serving
   evals/     (estimate,  (sources,  (jobs, state runners    control
   advisor)   probe,      detect,    machine,     (registry, (promotion,
              advisor)    normalize, live config) cache)     backends)
                          profile,
                          split)
   ────────── Run store (SQLite + run directories) · Event bus · Provenance ──────────
   Trainer backends: torch-peft (CPU/CUDA/MPS/XPU) · mlx · unsloth (opt.)
   Transports: in-process queue (default) · file tail · HTTP ingest · Kafka/Redpanda
   Serving backends: built-in (ASGI, micro-batching) · vLLM · llama.cpp · mlx-lm
```

**Run directory** (`runs/<run_id>/`): `config.resolved.yaml`, `config.diff.yaml` (vs template), `manifest.json` (provenance, hardware, lock hash), `events.jsonl` (state changes, config revisions, gate decisions), `metrics.jsonl`, `evals/<eval_id>/{summary.json, predictions.jsonl}`, `checkpoints/`, `logs/`. A ≤ 20 KB `summary.json` per run is the only thing committed to git (agent report §3 item 3).

**Run state machine:** `created → validating → fit_check → probing → queued → running ⇄ paused → finishing → completed | failed | stopped`. Every transition is an event; `resume` works from `paused`, `failed` (if a checkpoint exists) and after a reboot.

**Memory co-residency.** On a 16 GB laptop, a trainer, an evaluator and a server that each load the base model would need three copies. The run plan therefore lists every process that holds weights, and the fit check adds them up. On machines where that does not fit, the default is one process that holds the base once and switches adapters for training, eval and serving (eval and serving pause training briefly), and the verdict says so. Separate processes are used only where memory allows.

**Live-safe settings.** The config schema marks each field `live: true|false`. Live fields (LR multiplier, eval cadence, push interval, gate thresholds, replay ratio, budgets, logging) can change during a run; the change is recorded as a config revision event with a timestamp and step. Everything else (model, rank, targets, seq length, precision) needs a new run, and the UI says so instead of greying out silently.

---

## 4. Phases and work packages

Phases are ordered by dependency. Each WP lists acceptance criteria; effort is in §11.

### Phase 0: restore trust (unchanged from v3; do first)

| WP | What | Acceptance |
|---|---|---|
| 0.1 | Remove fabrication in `rescore_run.py`, `streaming_quality.py`, `ablation.py`, scripted ADWIN input (F1, F3, F4, F5) | Lint finds no banned patterns; a forced model-load failure yields `status: error` and no prediction file |
| 0.2 | Claims ledger reads only provenance-backed manifests; remove hardcoded values, resume templates, MCC CI bug (F6 to F8) | Empty `reports/` gives all `NOT RUN` with no numbers |
| 0.3 | CI on Python 3.11/3.12 + fabrication lint; CPU unit tests on Linux, **Windows** and macOS runners (Rohan's laptop is Windows; GitHub's macOS runners do not expose MPS, so MPS stays a manual check) | A deliberately bad commit fails CI; suite green on all three OSes |
| 0.4 | One `pyproject.toml` with extras, `kafka-python>=2.1`, `uv` lock, delete committed `__pycache__` | All tests collect on 3.13 (measured: 10 failed with 2.0.2, 239 pass after upgrade) |
| 0.5 | Make `test_rescore_run_smoke` hermetic | 240/240 in a clean clone |
| 0.6 | Real re-score of run10 on the laptop | Reports measured correct count and real `other_rate` (expected 8 to 11%) |
| 0.7 | Correct the docs | Every number links to a provenance summary or is removed |

### Phase 1: core correctness and platform

| WP | What | Acceptance |
|---|---|---|
| **1.0** | **Package restructure.** Move `trainer.py`, `producer.py`, `inference.py`, `evaluate.py` and `utils/` into an `infinitune/` package (`config`, `data`, `train`, `eval`, `serve`, `registry`, `fit`, `service`, `cli`). Old scripts stay as thin shims that print a deprecation note for one release. Do this first so every later WP lands in its final place | Old commands still work; tests unchanged and green; import graph has no cycles |
| 1.1 | **Promotion gate + rollback** (v3), deciding on the task's **primary metric** with guardrails (WP-2.0) | 5% label-flip injection blocked; rollback < 5 s on CPU |
| 1.2 | **Crash-safe state** (v3): adapter + optimizer + scheduler + scaler + RNG + offsets/stream position; commit after durable checkpoint | kill -9 and resume: nothing skipped, nothing trained twice beyond one checkpoint window |
| 1.3 | **Secure by default** (v3) + `trust_remote_code` per-model allowlist (models and dataset scripts) + local bind. **Localhost is not a security boundary:** any web page the user visits can send requests to 127.0.0.1, so the service requires a per-launch token even locally (as Jupyter does), checks Host and Origin headers against DNS rebinding and CSRF, allows no state-changing GET, and limits upload size and type. Secrets (HF token, webhook URLs, judge keys) come from the OS keychain or environment, never written to configs, manifests or logs | Unsigned manifest rejected; remote-code model refused until allowed; a cross-origin POST from a test page is refused; a grep of run directories finds no token |
| 1.4 | **Typed config v2.** Pydantic model with `schema_version`, migrations from v1 YAML, field metadata (`live`, `advanced`, `unit`, `help`, `range`, `recommended`), JSON Schema export for the UI, layered resolution (defaults → template → file → overlay → auto-profile → CLI/UI) with source tracking | All six shipped configs migrate and validate; `config explain` prints source per field; a typo fails with a suggestion |
| 1.5 | **Chat templates and model variety** (v3, extended): `apply_chat_template` when present; system-role merge for templates that reject it; multi-EOS stop ids (`generation_config.eos_token_id` lists); `max_position_embeddings` check; `all-linear` default targets via PEFT; don't overwrite `pad_token`; labels verified as tokens | Golden tests: train/serve token ids identical for 5 model families; Gemma-style template without system role works |
| 1.6 | **Trainer efficiency** (v3): no per-step `gc`/`empty_cache`, background tokenization, length bucketing, packing behind a flag with per-example attention | Tokens/s measured before/after on the same machine; report the measured ratio |
| 1.7 | Rename router (v3) | Old import warns |
| **1.8** | **Run store + event bus.** SQLite index of runs; run directories as above; event bus with SSE fan-out; run state machine | A run started by CLI appears in the UI with live events; state survives process restart |
| **1.9** | **Response-only lm_head.** Compute hidden states, gather labeled positions, apply lm_head and loss only there. Default on for classification/short-answer tasks; falls back automatically for models whose forward cannot expose hidden states | Loss equal to the full-logits loss within 1e-5 on a fixed batch; measured peak memory and tokens/s reported for Qwen2.5-0.5B (estimate in `reference/memory_model.md` §3: ~3 GB less peak at seq 512, micro-batch 4) |
| **1.10** | **Objectives as plugins:** `sft` (prompt-completion and chat, assistant-only loss), `cpt` (plain text), `classification` (label tokens, or a classification head option), `dpo`/`kto`/`orpo` via TRL (moved earlier from Phase 5 because the data layer can now recognize preference data) | Each objective trains one step on its tiny fixture in CI |
| **1.11** | **Tokenized dataset cache** keyed by `(dataset_sha, tokenizer_sha, template_hash, max_seq_length)` in Arrow format, so re-runs and sweeps skip tokenization | Second run on the same data does no tokenization (asserted by a counter) |

### Phase D: data layer (new)

| WP | What | Acceptance |
|---|---|---|
| D.1 | **Sources:** HF Hub dataset (with config/split, streaming), local JSONL/JSON/CSV/Parquet/TXT, directory of files, Kafka topic, HTTP ingest, feedback events. One `Source` interface yielding records with a stable content hash | Each source has a fixture test; gated datasets fail early with the license URL |
| D.2 | **Format detection** from `reference/dataset_formats.yaml`: OpenAI messages, ShareGPT, Alpaca, TRL preference/KTO, prompt-completion and synonyms (question/answer, input/output, source/target), text + label, plain text. Returns a guess, its evidence and confidence; ambiguous cases (e.g. both `messages` and `text` present) ask the user. Files where rows disagree: per-row validation, failures to the DLQ, and the run stops to ask if more than 2% of rows fail (threshold configurable) | A committed fixture set of 30 public dataset schemas (column names, types and 5 license-safe rows each, built as part of this WP) plus fuzzed column names; precision ≥ 95%, every miss falls back to "ask" (never a wrong silent guess) |
| D.3 | **Normalization** to canonical types (language_modeling, prompt_completion, conversational, preference, unpaired_preference, classification) with a stored mapping. ShareGPT roles mapped; Alpaca instruction/input merged with a visible template | Round-trip tests; mapping saved in the run manifest |
| D.4 | **Template and masking engine:** one function builds token ids and loss masks for training, eval and serving alike; assistant-only loss for multi-turn; response kept and prompt cut from the left on truncation (existing behaviour); EOS appended; visible preview with trained tokens highlighted. Assistant masks come from the template's generation markers when it has them, otherwise from rendering the conversation prefix up to each assistant turn and diffing token positions. The template's hash is stored in the adapter manifest, and serving refuses an adapter whose template differs from the one it would apply | Golden token-id tests per model family; the UI preview equals what the trainer sees (same function); a template mismatch at serve time is refused |
| D.5 | **Data inspector** (`infinitune data inspect`): token-length histogram with the chosen tokenizer (p50/p95/p99, % truncated at current `max_seq_length`), label distribution and majority baseline, label tokenization check (multi-token or shared-prefix labels), exact + near-duplicates (MinHash), empty/malformed rows, language mix (if available), PII regex scan, encoding issues, order effects (sorted by label or time), timestamp detection | Runs on 100k rows in under 60 s on a laptop (estimate; measure); every check has a fixture |
| D.6 | **Splits and contamination:** three-way **train / dev / test**. Dev drives canaries, checkpoint selection, early stopping and the gate; test is reported only at the end of a run or on promotion, and every access is counted in provenance so repeated peeking is visible. Stratified for labels, random otherwise, temporal when a timestamp exists; splits frozen and hashed; train-vs-eval exact and near-duplicate check; for streams, held-out sampled before streaming and excluded by hash | No eval row's hash appears in training; contamination report in every run |
| D.7 | **Stream validation:** per-record schema check against the normalized type; failures go to the existing dead-letter queue with a reason; per-source rate and rejection metrics. **Open label sets:** a label never seen before goes to the DLQ and raises an alert; the user can add it to the label map, which starts a new eval series | A malformed record never reaches the trainer; DLQ entry has the reason; a new label mid-stream alerts and does not train |
| D.8 | **Privacy hooks:** pluggable redaction (regex default, Presidio optional), retention TTL for raw events, per-tenant isolation flag | Redaction applied before persistence; tests for each hook |

### Phase 2: evaluation framework and suites

**WP-2.0 Eval framework (new, before the suites).**
- **Registry** from `reference/eval_registry.yaml`: each metric declares kind (forward, generate, logprob, judge, stream, suite, system), output kinds it fits, requirements, default class, cost and CI method.
- **TaskProfile** derived automatically from config + data inspection + backend probe: output kind (closed label, multi-label, ordinal or numeric score, short span, numeric answer, structured JSON, code, free text, preference pair, plain LM), number of classes, imbalance, references present, structured source present, multi-turn, logprobs available, judge configured, continual mode, eval n.
- **Primary metric and guardrails.** The profile also proposes one primary metric (e.g. macro-F1 or MCC when labels are imbalanced, accuracy when balanced, MAE for ratings, slot fact recall for data-to-text, judge win-rate for chat) and guardrails (format-valid rate, stop rate, anchor regression). The user can change them; they are fixed before training starts and recorded. The gate, early stopping and checkpoint selection use only the primary metric on dev, with a pre-declared paired test; every other metric is descriptive. When a user gates on several metrics, Holm correction applies. This keeps a dashboard of 15 metrics from producing chance "improvements".
- **Base-model check before training.** The base model (zero-shot, and few-shot when the template allows) is scored on dev first. If it already meets the user's target, the UI says fine-tuning may not be needed; if it is near chance, the UI says so too. Either way the user decides.
- **Modes:** `evaluation.mode: auto | custom | off`.
  - *auto* runs the recommended set at a planned cadence.
  - *custom* shows four groups: recommended, optional, not applicable (hidden by default, with the reason), unavailable (with the fix, e.g. "needs a judge model", "backend has no logprobs"). Not-applicable metrics can be forced, and are then labeled "forced, not meaningful for this task" everywhere.
  - *off* disables scheduled evals. Auto-promotion then becomes impossible, and the UI and CLI say so; manual promotion still works.
- **Planner** sets sizes and cadence: n from the target CI half-width (n ≈ z²p(1−p)/h², ≈ 2,200 for ±1.5 points at 85%), canary 200 per checkpoint, full set only for promotion candidates, sequential stopping for clear promotion decisions, and a budget rule (warn when eval time > 20% of wall time).
- **Always-on context:** baselines (majority class, base model zero-shot, and for classification a TF-IDF + logistic regression line) are computed once per eval set and shown next to every fine-tuned number.
- **Cache:** results keyed by `(adapter_sha, eval_set_sha, decoding_config_hash, metric_version)`; identical triples are never re-scored.
- **Eval-set versioning:** eval sets are content-hashed; changing one starts a new comparison series instead of silently mixing.

Acceptance: for the three reference tasks the planner produces exactly the sets below, and every hidden metric has a reason.

| Task | Recommended (auto) | Optional | Not applicable (reason shown) |
|---|---|---|---|
| IMDb sentiment (closed label, 2 classes) | held-out loss, accuracy + majority baseline, forced-choice accuracy, macro-F1 over real classes, MCC, per-class F1, confusion matrix, format-valid rate, stop rate | ECE, AUROC, balanced accuracy | BLEU/ROUGE/chrF/BERTScore, judge win-rate |
| E2E data-to-text (free text + structured source) | held-out loss, slot fact recall, contradiction rate, chrF, repetition, length, stop rate | ROUGE-L, BLEU, BERTScore, judge | accuracy, MCC, macro-F1 |
| Chat SFT (free text, no reference) | held-out loss, judge pairwise win-rate vs base and previous (if a judge is configured; else listed as unavailable with the fix), repetition, refusal rate, length, anchor regression | rubric judge, bits-per-byte | accuracy, MCC, BLEU |

**Suites 2.1 to 2.9** (from v3, now built on WP-2.0; each uses the dev/test split and the primary metric):

| WP | Suite | Measures | Data | Notes |
|---|---|---|---|---|
| **2.1** `baselines` | Where a score sits | Forced-choice zero-shot base; TF-IDF + logistic regression; offline multi-epoch LoRA on the same rows | IMDb, task-specific | Gives every headline number context. The reference point is 88.89% for the 2011 bag-of-words model on IMDb ([IMDb page](https://ai.stanford.edu/~amaas/data/sentiment/)). |
| **2.2** `prequential` | Learning from the stream | Test-then-train accuracy on each incoming batch, plus held-out curve; **plateau detection** that recommends stopping | Any stream | Run10 would have flagged a plateau around step 600 to 850 of 1,563 (review §2.1). |
| **2.3** `drift` | Adapting to change | Recovery time after a real shift; ADWIN delay and false alarms on the **model's own** per-batch accuracy | Wild-Time HuffPost/arXiv (time-ordered), or a domain sequence IMDb → Yelp → Amazon | Replaces scripted ADWIN input (F5). |
| **2.4** `forgetting` | Retention | Accuracy matrix over task sequences; BWT/FWT only across tasks; plus a small general-ability anchor for instruct models | Task sequence + anchor set | Renames within-task "BWT" to "late-run variability" (review §4.3). |
| **2.5** `freshness` | Speed of improvement reaching users | Time from a **probe fact or label pattern** entering the stream to the served model's behaviour changing on a probe prompt, broken into ingest/train/eval/publish/apply | Synthetic probe records mixed into a real stream | The current freshness suite measures only publish-to-version. |
| **2.6** `ablation` (real) | Which training choices matter | Train real arms (masking, truncation, clipping, rank, LR) for N seeds; paired comparison on identical eval IDs | IMDb standard profile (1,000/200), 3 seeds | Replaces F4. Runs on CPU in the standard profile. |
| **2.7** `serving_under_swap` | Serving cost of updates | p50/p95/p99 end-to-end, TTFT and inter-token latency (needs streaming, Phase 4), error rate, with and without swaps at fixed open-loop load | Fixed prompt set | ≥1,000 requests per arm for p99, as the context doc already requires. |
| **2.8** `faithfulness` (E2E) | Fact errors in generation | 3-state per-slot scorer (`e2e_facts.py`, real) on all 1,484 fixed MRs; **measured** scorer-vs-human kappa on 100 annotated rows | GEM E2E validation | Report Wilson CIs on every rate. |
| **2.9** `gate_safety` | Does the gate stop bad updates | Poisoned/label-flipped/stylistically-toxic injections; promoted-version outcome; time to rollback | Synthetic injections over a real stream | Directly tests WP-1.1. |

Two additions:
- **2.10 Anchor evals via lm-evaluation-harness** for instruct models: a small general-ability subset run before promotion to catch damage outside the task.
- **2.11 Judge framework:** pairwise with both orders (position-bias control, Zheng et al. 2023), ties allowed, a cost cap, judge identity in provenance, and an agreement check against 50 human-labeled pairs before a judge may drive promotion.

### Phase 3: hardware awareness, fit verdicts and bottlenecks

| WP | What | Acceptance |
|---|---|---|
| 3.1 | **Doctor (measure):** device type (CUDA, ROCm, MPS, XPU, CPU), usable memory (CUDA free VRAM; `torch.mps.recommended_max_memory()`; RAM minus OS reserve), dtype support tested with a real op, a 5-second matmul probe (fp32/bf16/fp16), a bandwidth probe, disk free, power/battery and thermal state where readable, installed backends and versions, HF token validity, network reachability of Hub/Kafka | `doctor` output saved to every run manifest; probes finish in < 15 s |
| 3.2 | **Static estimator** (`reference/memory_model.md`): reads the model's config.json and safetensors sizes from the Hub API (no weights download) and computes weights, LoRA state, activations, logits, overheads, disk and download size, FLOPs per token and an ETA range | Under 2 s; unit tests on the catalog models; CI test checks `model_catalog.yaml` against real configs |
| 3.3 | **Probe run + calibration:** only after the user accepts the download (size shown). Load every process the run plan needs (§3 co-residency), run 2 optimizer steps on a **worst-case batch** (full `max_seq_length`, the longest response the data allows, the configured micro-batch) plus one eval generation step, measure peak memory and step time, then extrapolate ETA. Every real run appends predicted vs measured to `~/.infinitune/calibration.jsonl`; per-machine correction factors update the estimator | Probe < 2 min for ≤ 3B models on Rohan's machines; after 3 calibrated runs the median absolute error of peak memory ≤ 15% on the test matrix (§10); **no "Runs" verdict OOMs on the matrix** |
| 3.4 | **Advisor** (`reference/advisor_rules.yaml`): verdict **Runs / Tight / Won't run**, the dominant memory consumer, the system bottleneck (capacity, compute, bandwidth, disk, network) and config bottlenecks (seq length vs data p99, truncation share, eval too heavy, checkpoint I/O, padding waste, unused headroom), ranked fixes with effect and quality cost, one-click Apply that writes a config diff. Every verdict leads with one plain-language sentence for non-experts; the technical breakdown sits under it | Rule tests per check; the three worked examples in §5.1 reproduce |
| 3.5 | **Auto-profiles and auto-batch** (v3): profile picks model size, precision, checkpointing, micro-batch; auto-batch halves on OOM and keeps the effective batch through accumulation, logged as an event | Forced OOM in a test recovers and logs |
| 3.6 | **Trainer backends** (v3): torch-peft, mlx, unsloth (optional on CUDA); same adapter format; MLX ↔ PEFT key converter with round-trip test | Each backend passes the same smoke test on its platform (Mac and CUDA marked NOT RUN in cloud CI) |
| 3.7 | **Runtime profiler:** per-step breakdown (data wait, forward, backward, optimizer, eval, checkpoint I/O), device utilization, padding share; feeds the live bottleneck panel and runtime advisor rules. **Swap watch:** on CPU and Apple unified memory, running out of memory usually means swapping, not an exception, and the run silently becomes 10 to 100 times slower. The profiler watches swap growth and step time; on a sustained jump it pauses the run and offers the memory fixes | Synthetic slow data source is reported as input-bound; a test that inflates memory triggers the swap pause |
| 3.8 | **What-if planner:** pick any catalog machine (e.g. "Colab L4") to get the same verdict without owning it, plus Colab compute-unit estimate from the user-measured rates in `hardware_catalog.yaml` | Reproduces the T4/L4 rows of the verdict table |
| 3.9 | **Laptop care:** block sleep during runs (macOS `caffeinate`, Windows `SetThreadExecutionState`, Linux `systemd-inhibit` where present), warn on battery, back off when thermal throttling is detected | Manual check on each OS, recorded |
| 3.10 | **Recommend for me:** given machine, data profile, goal and time budget, list catalog and user-added models whose verdict is Runs or Tight, ranked by expected quality (model size and family, from catalog notes) and ETA, each with its fit details. Classification with more than ~50 labels also suggests a classification-head objective instead of generated label words | For each of Rohan's machines the top suggestion fits the §10 matrix result |

### Phase U: UI and control (new)

| WP | What | Acceptance |
|---|---|---|
| U.1 | **Service API:** FastAPI app exposing runs, configs, data, doctor, fit, evals, registry, serving and events (SSE). Typed client generated from OpenAPI for the UI and SDK. The existing Flask control panel's safety rule carries over: the browser never builds shell commands, every field is validated server-side | OpenAPI schema test; CLI and UI hit the same endpoints |
| U.2 | **App shell:** Home (recent runs, machine summary from doctor, quick start), Data, Configure, Runs, Evals, Playground, Models (registry), Serving, Settings. A Simple/Advanced switch on every page. Basic accessibility from the component library (keyboard navigation, contrast, labels); light and dark themes | Playwright smoke test clicks through every page; axe accessibility check has no serious violations |
| U.3 | **Configure page:** forms generated from the config JSON Schema with curated widgets for the important fields (model picker with search and size, method, rank, seq length with the data's p95/p99 marked, precision, batch), an advanced drawer, a YAML tab with live validation, a diff view against the template, **and the fit verdict panel updating live as fields change** (debounced static estimate; "Run probe" button) | Changing seq length updates the verdict within 1 s; saving writes valid YAML |
| U.4 | **Data page (data studio):** upload or Hub id, detected format with evidence, column mapping UI, template preview with trained tokens highlighted, inspector results, split controls, contamination and PII warnings | J2 passes on 5 sample datasets of different shapes |
| U.5 | **Run page:** start/pause/resume/stop, live charts (loss, eval metrics with CIs, LR, tokens/s, memory), step-time breakdown, live bottleneck panel, ETA range, events timeline, edit live-safe settings, checkpoints list with "evaluate this checkpoint" | J4 passes, including resume after killing the service |
| U.6 | **Evals page:** Auto/Custom/Off switch; grouped metric checklist with reasons; cadence and size controls showing estimated eval time; results with baselines and CIs; run-vs-run comparison with paired tests | J5 passes for the three reference tasks |
| U.7 | **Playground:** chat with base, any checkpoint, candidate and promoted version side by side; same prompt, same decoding; save interesting prompts into a regression set that future evals include | J6 passes |
| U.8 | **Models and serving:** registry of adapters with metrics and provenance, gate decisions explained, promote/rollback buttons, live serving version, export dialog | J7, J9 pass |
| U.9 | **Notifications:** in-app, desktop notification, optional webhook (Slack/Discord-compatible) and SMTP email when a run finishes, fails, plateaus or a gate blocks a candidate | Each channel has a test with a local stub |
| U.10 | **Remote access:** Colab (serve the UI through Colab's port-proxy helper inside the notebook), SSH tunnel docs for remote GPUs; token auth required on any non-local bind | Colab notebook opens the UI (manual check, recorded) |

### Phase 4: inference engineering and export (v3 + export)

| WP | Feature | Why it matters now | Acceptance |
|---|---|---|---|
| **4.1** Pluggable serving engines | `ServingBackend` interface with `apply_adapter(version, uri, digest)`, `generate`, `stream`, `health`, `metrics`. Implementations: `peft` (built-in, CPU/MPS fallback), `vllm` (`/v1/load_lora_adapter` with `load_inplace`), `llamacpp` (GGUF adapter + `/lora-adapters`), `mlx`. | vLLM and llama.cpp already hot-swap (research §3.2). InfiniTune's value moves to the control plane. | Same promotion event updates each backend; version visible via `/adapter` on all. |
| **4.2** Micro-batching in the built-in server | Collect requests for up to `batch_window_ms` (e.g. 5 to 10 ms) or `max_batch`, left-pad, one `generate` call. Replace Flask dev server with an ASGI server (FastAPI + uvicorn). | A4: per-thread generate cannot batch | Throughput at concurrency 8 vs today, same machine and model. Report the measured ratio, whatever it is. |
| **4.3** OpenAI-compatible API + streaming | `/v1/chat/completions` and `/v1/completions` with SSE streaming, `model` = adapter name/version. | Lets every existing client and eval tool talk to InfiniTune | Works with the `openai` Python client. |
| **4.4** Real latency metrics | TTFT, inter-token latency, tokens/s, queue time, per adapter version; Prometheus `/metrics` endpoint; OpenTelemetry traces optional. | Today TTFT is not measurable (non-streaming) | Dashboards show TTFT p50/p95 per version. |
| **4.5** Multi-adapter registry | Serve many adapters (per tenant/task); request picks `adapter` or follows `promoted`. On vLLM this is native multi-LoRA batching; on the built-in server, an LRU of loaded adapters. | Personalization use case (research §2.3) | 10 adapters served; per-request selection verified. |
| **4.6** Canary and shadow rollout | Route x% of traffic to the candidate, or mirror traffic to it without returning its output; compare online metrics before full promotion. | Standard safe-rollout practice | Gate can use online metrics as a second check. |
| **4.7** Engine performance passthrough | Expose engine knobs in config (quantized serving, prefix caching, speculative decoding where the engine supports it) without reimplementing them. | Users expect them; reimplementing is wasted effort | Documented per backend; benchmarked only where run. |
| **4.8** In-memory adapter push to vLLM (later) | When vLLM's in-memory LoRA loading lands (tracked in [vLLM #68777](https://github.com/vllm-project/vllm/issues/68777)), use it to skip disk. | Lower freshness latency on GPU | Measured by WP-2.5. |

Out of scope (research §3.6): prefill/decode disaggregation and cluster KV routing; run llm-d or Dynamo behind InfiniTune if needed. Added in v4:

| WP | What | Acceptance |
|---|---|---|
| 4.9 | **Export:** adapter (safetensors + manifest), merged weights, GGUF via llama.cpp's LoRA/merge converters, MLX format, HF Hub push (private by default), Ollama Modelfile | Each format loads in its target runtime in a smoke test (GPU/Mac targets NOT RUN in cloud CI) |
| 4.10 | **Model card generation:** base model and license, data sources and licenses, training config, eval results with baselines and CIs, known limitations, intended use field for the user to fill | Card renders for a demo run; non-commercial licenses flagged before Hub push |
| 4.11 | **Adapter compatibility checks** before serving: base model id and revision match, rank within engine limits (e.g. vLLM `max_lora_rank`), target modules supported by the converter | Mismatch refused with a clear message |

### Phase 5: learning from feedback (v3)

- **Event schema** (`schemas/feedback_event.json`): `{event_id, ts, tenant, prompt, response, adapter_version, signal: {type: accept|reject|rating|correction|preference, value}, metadata}`. The served response carries `adapter_version` already, so feedback can be attributed.
- **Objectives:** SFT on corrections (today's path); DPO/KTO on preferences and accept/reject; optional GRPO with a user-provided reward function. Use TRL trainers inside the `torch-peft` backend rather than writing new loss code.
- **Replay and mixing:** the existing reservoir buffer (`utils/replay_buffer.py`) mixes old examples into each batch, configurable ratio.
- **Eval:** a held-out slice of feedback events, never trained on, decides promotion.
- **Producer becomes a connector layer:** HF dataset replay (today), JSONL tail, HTTP ingest endpoint, Kafka/Redpanda topic. The dataset replayer stays for demos and benchmarks.

Additions in v4:
- **Triggers:** train when N new examples arrive, when drift fires, or on a schedule; **budgets** cap GPU-hours per day and examples per tenant.
- **Base-model migration:** a continual system must be able to move to a newer base. Training examples are retained (subject to consent and TTL) so a new base can be trained from the accumulated data and compared to the current one through the same gate.
- **Review queue:** low-confidence or outlier feedback (by rate per user, agreement with the current model, toxicity flags) waits for human approval in the UI instead of training directly. This is the main poisoning defense together with the gate.

### Phase 6: quality of life, packaging and docs

| WP | What |
|---|---|
| 6.1 | One CLI (v3) plus `quickstart`, `check` (fit), `data inspect`, `reproduce`, `export`, `ui` |
| 6.2 | Zero-infrastructure default (v3) |
| 6.3 | **Recipes** (templates with data, config and eval defaults): classification, extraction to JSON, data-to-text, chat SFT, preference (DPO), continued pretraining, continual feedback loop |
| 6.4 | **Hyperparameter defaults by model and data size**, with sources (LoRA LR around 10× full fine-tuning LR and all-layer targeting per *LoRA Without Regret*; rank 16 to 32 default), plus an optional short LR range test and a small budgeted sweep (Optuna optional) |
| 6.5 | Run report (v3), rendered only from provenance-backed values; also a run comparison report |
| 6.6 | Colab notebook rewrite (v3) using the CLI and the UI |
| 6.7 | Docs restructure (agent report); in-UI help text comes from the config schema `help` fields, so docs and UI never drift |
| 6.8 | **Install and upgrade:** `pipx`/`uv tool` install; `infinitune doctor --fix` installs the right torch build for the detected device; config and run-store migrations on upgrade; offline mode (HF_HUB_OFFLINE) honoured |
| 6.9 | **Experiment tracking exporters:** optional MLflow, W&B and TensorBoard writers fed from the same metric stream (the built-in store stays the source of truth) |

### Phase 7: scale-out and teams (only on demand)

v3 items (object-store adapters, version events, multi-replica skew, FSDP via Accelerate) plus team mode (auth, roles, shared run store) and remote job submission (SkyPilot/Slurm) if users ask.

---

## 5. Key specifications

### 5.1 Fit verdict

Pipeline: **static estimate** (no download, < 2 s) → **probe** (2 steps on the longest batch, < 2 min) → **calibrated** (after real runs on this machine). The UI and CLI always say which of the three a verdict came from.

Output contract (CLI shown; the UI renders the same JSON):

```
$ infinitune check configs/imdb.yaml
Machine   Windows laptop · Intel Core Ultra 5 · 16 GB RAM (13.0 GB usable) · no CUDA
Model     Qwen/Qwen2.5-0.5B-Instruct · 494M params · LoRA r16 all-linear · fp32
Data      25,000 rows · p99 length (measured by data inspect) · 2-token responses

Verdict   WON'T FIT AS CONFIGURED   static estimate 14.2 GB of 13.0 GB usable
          Too big for this laptop's memory. Two free fixes bring it to about 3 GB.
Biggest   activations 6.8 GB (no checkpointing) · logits 3.7 GB · weights 2.0 GB
Fixes     1. response-only logits (no quality cost)          → 10.1 GB  TIGHT
          2. + gradient checkpointing (≈20–35% slower)        →  3.1 GB  RUNS    [apply 1+2]
System    compute-bound on CPU; ETA shown after the probe
Config    eval: 4,000 rows every 100 steps; planner estimates its share of wall time after the probe
          and suggests a 200-row canary if it exceeds 20%
Source    static estimate (not yet probed on this machine)
```

The three worked examples from `reference/memory_model.md` §7 are test fixtures for WP-3.4: Qwen2.5-0.5B on the 16 GB laptop (above), Qwen2.5-7B on an M4 24 GB (won't fit in bf16; 4-bit MLX runs), and Qwen2.5-7B on a T4 (Tight with NF4; Runs with response-only logits). The numbers in the example are prototype estimates, not measurements.

Verdict rules: **Runs** = peak ≤ 75% of usable memory, every op supported, ETA within the user's budget (default 8 h, settable). **Tight** = 75 to 95%, or only fits with a quality-affecting fix, or ETA over budget. **Won't run** = > 95% after every no-quality-cost fix, or an unsupported dtype/op/backend with no fallback. The probe overrides static; calibration adjusts the coefficients.

### 5.2 Bottlenecks

Two lists, always separate, because the fixes differ:
- **System bottleneck** (the machine): memory capacity, compute, memory bandwidth (serving), disk space or speed, network (download, Kafka), power/thermal.
- **Config bottleneck** (a setting wastes what the machine has): seq length far above data p99, high truncation share, padding waste, eval too heavy or too frequent, checkpoint I/O, small micro-batch with unused headroom, LoRA dropout copying activations, logging every step.

Static rules run before training; runtime rules use the profiler (WP-3.7) and appear live on the run page. Thresholds live in `advisor_rules.yaml`, not in code.

### 5.3 Handling data variety across the whole system

Every boundary has a schema, a version and a failure path:

| Boundary | Varieties handled | Mechanism |
|---|---|---|
| Training data in | Formats in `dataset_formats.yaml`; files, Hub, streams, feedback | Detect → confirm → normalize → validate → DLQ |
| Text content | Very long docs, empty rows, non-UTF-8, control chars, mixed languages, code, numbers, PII | Inspector warnings; truncation policy per canonical type (prompt cut left, response kept; LM text chunked with overlap); redaction hook |
| Labels | Numeric ids, strings, ClassLabel, multi-label lists, imbalanced, unseen at eval | Label map with tokenization check; stratified splits; unseen labels counted as invalid with a report |
| Conversations | System/user/assistant/tool roles, multi-turn, templates without system role | Template engine; assistant-only loss; role merge rules |
| Eval sets | Same formats, or none provided | Auto held-out split; versioned by hash |
| Feedback events | accept/reject, ratings, corrections, preferences | JSON Schema; mapped to objectives (corrections → SFT, pairs → DPO, binary → KTO) |
| Inference requests | OpenAI chat/completions, raw prompt | Same template engine as training; size caps; 413/429 on abuse |
| Adapters | PEFT, MLX, Unsloth outputs; external Hub adapters | Manifest with base model id/revision; converters; compatibility checks |
| Configs | v1 YAML, v2 schema, partial UI edits | Migrations; validation with suggestions; source tracking |
| Models | Dense and MoE decoders, tied/untied embeddings, gated, remote code, GPTQ/AWQ bases | config.json read; family exceptions as data; license and remote-code checks; out-of-scope types rejected clearly |

### 5.4 Edge cases the system must handle explicitly

| Case | Behaviour |
|---|---|
| Labels that tokenize to several tokens or share a first token | Inspector flags; eval uses forced-choice over full sequences; advisor suggests distinct single-token label words |
| Source sorted by label or time (IMDb is sorted by label) | Inspector flags; shuffle on by default for static data; for streams, warns that order is the experiment |
| Eval rows duplicated in training | Contamination report; offending rows removed from eval with a count |
| Tiny dataset (< 200 rows) | Warns CIs will be wide; suggests k-fold eval option; caps epochs to avoid overfit |
| Huge dataset (> RAM) | Streaming read; inspector samples with a stated sample size |
| Model without chat template | Plain template; warns that instruct-style data may need a chat model |
| Model's context shorter than `max_seq_length` | Refuse with the model limit |
| T4 / no bf16 | fp16 with loss scaling, chosen automatically and shown |
| Mac + 4-bit request | Route to MLX backend or refuse with the reason (no bitsandbytes on MPS) |
| Gated model, no token | Stop before download with the license URL |
| Laptop sleeps mid-run | Sleep blocked; if it happens anyway, resume from the last checkpoint |
| Disk fills mid-run | Disk guard pauses the run and keeps the last good checkpoint |
| Kafka unavailable | Zero-infra transport still works; Kafka runs fail fast with a reachability message |
| Two runs that together exceed memory | The job queue refuses to start the second and says why |
| Memory runs out on CPU or a Mac | Usually swapping, not an error: swap watch pauses the run and offers fixes (WP-3.7) |
| A new label appears mid-stream | DLQ + alert; trains only after the user adds it to the label map (WP-D.7) |
| File with mixed or broken rows | Per-row validation; stops and asks above 2% failures (WP-D.2) |
| Labels 99/1 imbalanced | Primary metric becomes MCC or macro-F1, and accuracy is shown next to the majority baseline |
| Ratings or scores as labels (1 to 10) | Output kind `ordinal_score`: MAE, Spearman, within-1 accuracy instead of exact match |
| New base model released | Adapters do not transfer; the retained training data (with consent and TTL) re-trains on the new base as a new run series (Phase 5) |

---

## 6. Design decisions with reasons

### 6.1 UI technology
FastAPI + React/TypeScript (Vite), shipped prebuilt inside the wheel. Reasons: the UI needs multi-page state, live charts, schema-driven forms and run comparison, which Gradio handles awkwardly at this size; FastAPI gives OpenAPI for free so CLI, SDK and UI share one contract; prebuilt assets mean users need only Python. Cost: a Node build step in CI and a second language in the repo. Alternative if speed matters more than polish: Gradio for an MVP (LLaMA-Factory's LlamaBoard is Gradio). I recommend React because the UI is a long-lived product surface and coding agents write React well.

### 6.2 Where state lives
SQLite run index plus plain run directories. No server database, so a laptop needs nothing installed. Event log as JSONL so any tool can read it.

### 6.3 What is deliberately not built
A serving engine to rival vLLM; custom kernels (use Unsloth/Liger when present); a data-recipe builder like Unsloth's (accept their output instead); full fine-tuning in v1; vision and tool-call training in v1; multi-user auth before Phase 7.

---

## 7. Observability, reproducibility and safety

- **Metrics** to Prometheus `/metrics` and the run store; structured JSON logs; optional OpenTelemetry traces.
- **Reproducibility:** seed control, deterministic flags where supported, lock file hash and environment in the manifest, `reproduce` command, eval cache keyed by content.
- **Licenses:** model and dataset licenses recorded and shown; warnings before Hub push of derivatives of non-commercial data or models.
- **Security:** safetensors only; signed manifests; remote code allowlist; local bind; API token; size caps; path validation on every file field; dependency audit in CI.
- **Privacy:** no telemetry; redaction hooks; retention TTL; artifacts stay local unless the user configures a remote.

---

## 8. Quality bars (system-level acceptance)

| Bar | Target | How measured |
|---|---|---|
| Time to first success (J1) | < 10 min on a CPU laptop, excluding download | Scripted run on Rohan's laptop |
| Static fit verdict latency | < 2 s | Unit benchmark |
| Probe | < 2 min for ≤ 3B on Rohan's machines | Recorded |
| Peak-memory estimate error after calibration | median ≤ 15% | Test matrix (§10) |
| False "Runs" verdicts | 0 on the matrix | Test matrix |
| ETA error after the first 50 steps | within ±25% | Test matrix |
| Format detection precision | ≥ 95%, misses fall back to asking | Fixture set |
| Fabricated numbers | 0 | CI lint + provenance requirement |
| Unit test time | < 60 s CPU | CI |
| UI interaction latency | p95 < 200 ms for local API calls | Playwright timing |

---

## 9. Testing strategy

Unit (hermetic, fast); property tests for detectors and normalizers; golden token-id tests for templates; objective smoke tests on tiny models; Playwright UI smoke; chaos tests (kill -9, disk full, network loss) for the run loop; security tests (unsigned manifest, path traversal, oversized prompt); a **hardware matrix** run manually on the laptop, both M4s and Colab T4/L4 with results committed as summaries; estimator regression against the calibration log.

## 10. Hardware test matrix (for WP-3.3 and §8)

| Machine | Models × settings |
|---|---|
| Windows laptop 16 GB | distilgpt2 fp32; Qwen2.5-0.5B fp32 with and without checkpointing; SmolLM2-360M |
| MacBook Air M4 24 GB | Qwen2.5-0.5B and 1.5B bf16 MPS; Qwen2.5-3B MLX 4-bit |
| MacBook Pro M4 24 GB | Qwen2.5-3B bf16 MPS (near the Tight line); same as Air for thermal comparison |
| Colab T4 | Qwen2.5-3B fp16; Qwen2.5-7B NF4 with and without response-only logits |
| Colab L4 | Qwen2.5-7B NF4; Llama-3.1-8B NF4 (gated check) |

## 11. Sequencing, milestones, priorities and effort

Effort assumes Rohan plus coding agents, one WP per PR. These are planning estimates, not measurements; the UI is the largest uncertainty. **[HW]** marks WPs whose acceptance needs Rohan's machines or Colab; agents build code and tests for them in the cloud and mark the measurement NOT RUN until Rohan runs it.

| Milestone | Contents | Priority | Estimate |
|---|---|---|---|
| M0 Trust | Phase 0 (0.6 is [HW]) | P0 | 1 to 2 weeks |
| M1 Core platform | 1.0, 1.2 to 1.5, 1.8 to 1.11, D.1 to D.7, 3.1 to 3.5 [HW for 3.3 calibration] (CLI only) | P0 | 6 to 8 weeks |
| M2 Evals and gate | 2.0, 2.1, 2.2, 2.4, 2.6, 2.9, 1.1 | P0 | 4 to 5 weeks |
| M3 UI MVP | U.1, U.2, U.3, U.5, U.6 (Configure with live fit panel, Runs, Evals) | P1 | 3 to 4 weeks |
| M4 UI complete | U.4, U.7, U.8, 3.10 | P1 | 2 to 3 weeks |
| M5 Serving and export | 4.1 to 4.5, 4.9 to 4.11 [HW for vLLM/MLX/GGUF loads] | P1 | 4 to 5 weeks |
| M6 Continual and feedback | 2.3, 2.5, 2.7, 2.8, 2.10, 2.11, Phase 5, D.8 | P1 | 4 to 6 weeks |
| M7 Polish | 1.6, 1.7, 3.6 to 3.9 [HW], U.9, U.10, Phase 6 | P2 | 3 to 4 weeks |
| M8 Scale and teams | Phase 7 | P3 | on demand |

Total to M7: roughly 27 to 37 weeks of part-time-plus-agents work. That is a lot for one maintainer, so the plan has explicit **cut lines**:

- **Cut line A (smallest valuable slice, ~12 to 15 weeks):** M0, M1, M2 and M3. A trustworthy, laptop-runnable suite that accepts any common data shape, tells users what will run and how to fix it, evaluates with the right metrics in Auto/Custom/Off modes, gates promotion, and has a UI to configure, start and watch runs.
- **Cut line B (~20 to 25 weeks):** + M4 and M5. Complete single-user fine-tuning suite with playground, registry and export.
- **Cut line C:** + M6 and M7. The continual-learning product.
- Deferred by default even past C: Unsloth backend, Optuna sweeps, MLflow/W&B exporters, team mode, Kafka-specific features beyond what exists.

**Dependency notes:** 1.0 (package restructure) goes first in M1 so later WPs land in their final modules. 1.4 (typed config with JSON Schema) blocks U.3. D.4 (template engine) blocks 1.5, 1.9, 2.0 and serving. 1.8 (run store and events) blocks every UI page. 2.0 blocks 1.1 (gate needs the primary metric). 4.3 (streaming) blocks TTFT metrics.

## 12. Requirement traceability (this request)

| Asked for | Where |
|---|---|
| Think like a frontier-lab senior engineer, from the user's side | §0 personas, §2 journeys, §8 quality bars, §13 reviews |
| Handle any model and any dataset; variety across the system | Phase D, WP-1.5, 1.10, §5.3, §5.4 |
| Missed features, optimizations, QoL | WP-1.9 (response-only lm_head), 1.10, 3.7 to 3.9, U.7 to U.10, 4.9 to 4.11, 6.3 to 6.9, Phase 5 additions |
| Fully plug and play | J1, 6.1, 6.2, 6.8, recipes, auto-profiles |
| Tell users in advance: runs / struggles / won't run, how to fix, system vs config bottleneck | Phase 3 (3.1 to 3.4, 3.7, 3.8), §5.1, §5.2 |
| Control, edit config and start through a UI | Phase U |
| Automatic eval on/off; custom mode; system knows which metrics fit | WP-2.0, U.6, `reference/eval_registry.yaml` |
| Research once and store it | `reference/` folder (8 files with sources) |
| Review from multiple perspectives and fix | §13 |

---

## 13. Review passes (what each perspective found, and what changed)

I wrote the v4 draft, then reviewed it seven times, each from one point of view, and edited the body for every finding below. The findings are kept so the reasoning stays visible. v3's two review passes (frontier-lab product review; sequencing and cost) still apply and are in `archive/03_Implementation_Plan_v3.md` §10 to §11.

### R1. First-time user (P1 on a laptop)
1. *"The draft makes me pick a model, then tells me it won't fit."* Added **Recommend for me** (WP-3.10), Simple/Advanced modes (§0) and principle 9: start from machine, data, goal and time budget, and offer only choices that fit.
2. *"I don't know what 'activations' or 'logits' are."* Every verdict now leads with one plain sentence; the breakdown is below it (WP-3.4, §5.1 example).
3. *"'Before anything downloads' can't be true for the probe."* Split J3: the static verdict comes before any download; the probe runs only after the user accepts a download whose size is shown (WP-3.3).
4. *"My laptop is Windows."* CI now runs CPU tests on Windows and macOS runners as well as Linux (WP-0.3).

### R2. ML research and evaluation rigor
1. *"Fifteen auto-selected metrics across dozens of checkpoints will produce chance 'improvements'."* Added a **primary metric with guardrails**, fixed before training, used alone for the gate, early stopping and checkpoint selection, with a pre-declared paired test and Holm correction when gating on several (WP-2.0).
2. *"Selecting checkpoints on the same set you report on is optimistic."* Splits are now **train / dev / test**; test is touched only at run end or promotion, and every access is counted in provenance (WP-D.6).
3. *"Ratings 1 to 10 are not exact-match tasks."* Added the `ordinal_score` output kind with MAE, Spearman and within-1 accuracy (registry and §5.4).
4. *"Is fine-tuning even needed?"* The base model is scored zero-shot and few-shot on dev before training, and the UI says when the base already meets the target or sits near chance (WP-2.0).

### R3. Systems and performance
1. *"Trainer, evaluator and server each load the base: three copies on a 16 GB laptop."* Added **memory co-residency** (§3): the fit check sums every process that holds weights, and small machines default to one process that holds the base once and switches adapters.
2. *"On CPU and Macs, out-of-memory usually means swapping, not an exception; auto-batch never fires and the run quietly slows 10 to 100 times."* Added **swap watch** that pauses and offers fixes (WP-3.7, §5.4).
3. *"The probe on 'the longest batch' needs a full tokenization pass and still misses eval memory."* The probe now uses a worst-case batch (full `max_seq_length`, longest allowed response, configured micro-batch) plus one eval generation step, across every co-resident process (WP-3.3).
4. *"Sweeps and re-runs re-tokenize everything."* Added a tokenized dataset cache keyed by data, tokenizer, template and length (WP-1.11).

### R4. Security and privacy
1. *"127.0.0.1 is not a boundary: any web page in the user's browser can POST to it, and this service can start jobs and load remote code."* WP-1.3 now requires a per-launch token even locally, checks Host and Origin (DNS rebinding, CSRF), allows no state-changing GET and limits uploads.
2. *"Where does the HF token live?"* Secrets come from the OS keychain or environment and are never written to configs, manifests or logs; a test greps run directories for them (WP-1.3).
3. *"Dataset loading scripts are remote code too."* The `trust_remote_code` allowlist covers datasets as well as models (WP-1.3).

### R5. Maintainer cost and scope (Rohan plus agents)
1. *"27 to 37 weeks is a lot for one person; without cut lines it never ships."* §11 now has priorities and three cut lines. Cut line A (~12 to 15 weeks) is a complete, trustworthy laptop suite with a minimal UI.
2. *"New modules on top of four top-level scripts will tangle."* Added WP-1.0 package restructure, first in M1, with shims for old commands.
3. *"Agents can't run the hardware matrix."* WPs needing Rohan's machines are tagged **[HW]**; agents deliver code and tests and mark the measurement NOT RUN.
4. *"React adds a second language."* Kept (reasoning in §6.1), but the UI MVP is cut to three pages (Configure with the live fit panel, Runs, Evals). If you would rather ship faster with less polish, Gradio is the fallback.

### R6. Adversarial data
1. *"A file where 3% of rows are a different shape."* Per-row validation with DLQ; the run stops and asks above 2% failures (WP-D.2).
2. *"A new label appears in the stream."* Open-label handling: DLQ + alert, trains only after the user adds it (WP-D.7).
3. *"99/1 class balance."* Primary metric becomes MCC or macro-F1 automatically, and accuracy always sits next to the majority baseline (WP-2.0, §5.4).
4. *"500 intents."* The advisor suggests a classification-head objective above ~50 labels (WP-3.10, advisor rules).
5. *"Multi-turn chats on a model whose template has no generation markers."* Assistant masks fall back to prefix rendering and token-position diffing; the template hash goes in the adapter manifest and serving refuses a mismatch (WP-D.4).

### R7. Honesty and agent-implementability
1. *"The §5.1 example said eval takes 30% of wall time. Where did 30% come from?"* It came from nowhere. Removed; the example now says the planner estimates the share after the probe.
2. *"'95% precision on 30 public schemas' needs a fixture set nobody has built."* D.2 now includes building and committing that fixture set (schemas plus five license-safe rows each).
3. *"Model architecture numbers in the catalog were not re-fetched."* Stated in `reference/model_catalog.yaml`; WP-3.2 adds a CI test that checks them against real configs.
4. Every number in the plan is now either a measurement already made in the review (239 tests, run10 values), a cited figure, or labeled as a prototype estimate.

### Final consistency pass
Checked: every journey J1 to J10 maps to WPs; every WP referenced in §11 exists; every reference file named in the plan exists in `reference/`; dependencies in §11 are acyclic (1.0 → 1.4 → U.3; D.4 → 1.5/1.9/2.0; 2.0 → 1.1; 1.8 → U.*); no metric in the §4 reference-task table is missing from `eval_registry.yaml`.

## 14. Decisions you may want to change

| Decision | Default | Alternative | What changes if you flip it |
|---|---|---|---|
| UI stack | FastAPI + React, prebuilt | Gradio | Faster MVP (~1 to 2 weeks less), less polished multi-page UX |
| v1 model scope | Decoder-only LMs, LoRA/QLoRA, text | + full fine-tuning, seq2seq, vision | +3 to 6 weeks; bigger fit model and test matrix |
| Small-machine process layout | One process, shared base | Separate trainer/eval/server always | Simpler code; roughly 2 to 3× memory on laptops |
| Kafka | Optional | Required | Back to a three-terminal setup; breaks J1 |
| Telemetry | None | Opt-in anonymous fit-calibration sharing | Better estimates for everyone; needs a privacy policy and a backend |
| First milestone after M0 | M1 core platform | UI first | Faster demo; UI built on code that will move (WP-1.0) |
