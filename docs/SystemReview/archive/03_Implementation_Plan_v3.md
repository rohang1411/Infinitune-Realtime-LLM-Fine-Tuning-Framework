# InfiniTune: Implementation Plan (v3, reviewed and refined)

Date: 2 December 2026. Based on `01_Market_and_Landscape_Research.md` and `02_Code_Architecture_and_Evaluation_Review.md` in this folder. Finding IDs (F1 to F8, A1 to A19) refer to the review.

This plan was written once, reviewed from the perspective of a senior engineer at a frontier lab shipping this as a product for a large community (§10), revised, and reviewed again (§11). The version below is the result. The review notes are kept so the reasoning stays visible.

---

## 0. Product definition (the decision everything else follows from)

**What InfiniTune becomes:** *the control plane for continually adapted LoRA models.* It ingests a stream of examples or feedback, trains adapters on whatever hardware is present, evaluates each candidate honestly, promotes only candidates that win, and hot-swaps them into the serving engine you already use (built-in PEFT server, llama.cpp, mlx-lm or vLLM). It runs on a CPU laptop with no Kafka and scales to GPU servers.

**What it stops trying to be:** a faster serving engine than vLLM, or a distributed RL framework. The research (§3.2 to §3.3 of the research report) shows both are well covered by 98k-star and 24k-star projects.

Defaults chosen where the request forked (say so if you want the other branch):
- **Kafka becomes optional, not removed.** The default transport is an in-process/local-file queue so the system runs with zero infrastructure. Kafka (and Redpanda, which speaks the Kafka API) stays as the production data transport.
- **Weights move by reference, not by Kafka frames.** Adapters are written once (safetensors + signed manifest) to a local directory or object store, and a small event announces "version N at URI with digest D". Protocol v2's hashing and HMAC are reused for the manifest. The existing Kafka-frame path stays behind a flag for backward compatibility.
- **Python 3.11+ only**, with `kafka-python>=2.1` (or `confluent-kafka`), because 2.0.2 cannot import on 3.12+ (review A2).

---

## 1. Principles for every work package

1. **Real or fail.** Any code path that cannot measure something raises an error and records `status: "error"` with the traceback. It never writes a number it did not measure. Enforced by a CI lint (WP-0.3).
2. **Every number has provenance.** Each metric record carries `{run_id, code_sha, config_hash, dataset_sha, model_revision, adapter_sha, hardware, n, seed, ci}`. A number without provenance cannot be rendered in reports or ledgers.
3. **Hardware-honest.** Results are always labeled with the hardware profile they ran on. No extrapolation to other hardware.
4. **One small PR per work package**, with tests. Unit tests stay hermetic and under 60 s on CPU.
5. **Docs follow code.** Any behaviour change updates the one relevant doc page in the same PR (see the agent-friendliness report for the doc restructure).

---

## 2. Phase 0: restore trust (P0, do first, ~1 week)

| WP | What | Files | Acceptance criteria | Expected improvement |
|---|---|---|---|---|
| **0.1** Remove fabrication | Delete the synthetic-prediction fallback in `rescore_run.py` (F1). Delete the formula curves in `streaming_quality.py` (F3) and either implement real checkpoint scoring there or remove the suite. Mark `ablation.py` (F4) as **not implemented** and rewrite it to train real arms (WP-2.6). Feed ADWIN the model's per-batch response-token accuracy (F5). | `benchmarks/rescore_run.py`, `streaming_quality.py`, `ablation.py`, `run.py` | `grep -nE "rng\.(normal\|uniform)\|acc *= *0\.[0-9]\|consistent predictions" benchmarks/` returns nothing outside tests. A test forces a model-load failure and asserts the stage status is `error` with no prediction file. | Benchmark outputs go from "unknown which are real" to "every output came from a model run or is an explicit error". |
| **0.2** Rebuild the claims ledger from data | `claims.py` reads metrics **only** from run manifests that carry provenance. Remove every hardcoded value and fallback (F6, F7). Remove resume-bullet templates from the engine (they belong in a personal doc, not the product). Fix the MCC CI (F8). Drop DS-4 (tautology) and DS-6 (dataset size). | `benchmarks/claims.py`, `reports/claims/CLAIMS.md`, `tests/test_claims.py` | With an empty `reports/`, every row is `NOT RUN` with no numbers in the text. A test feeds a manifest with a known value and checks it appears unchanged. | The ledger becomes a faithful view of what was measured. |
| **0.3** CI guard against fabrication | GitHub Actions: `pytest` on Python 3.11 and 3.12 (CPU), plus a lint script that fails on banned patterns in `benchmarks/` and `utils/` (random draws producing metrics, `except Exception: pass` around model calls, numeric literals assigned to metric keys). | `.github/workflows/ci.yml`, `scripts/lint_no_fabrication.py` | CI is green on the PR; a deliberately bad commit fails it. | Prevents regression. Also catches the Python 3.12 import failure automatically. |
| **0.4** Fix dependencies | One `pyproject.toml` with extras `[train]`, `[serve]`, `[eval]`, `[kafka]`, `[mlx]`, `[vllm]`, `[llamacpp]`, `[dev]`. Remove unused `trl`/`wandb` from base (re-add `trl` under `[feedback]` in Phase 5). `kafka-python>=2.1`. Lock file via `uv`. Delete committed `__pycache__`. | `pyproject.toml`, `requirements*.txt` (kept as thin wrappers for one release), `.gitignore` | On Python 3.13: all tests collect. I measured today: **10 modules fail to collect with the pinned 2.0.2; 239 pass after upgrading.** | Colab and any Python ≥3.12 machine can import the Kafka path. |
| **0.5** Make the one non-hermetic test hermetic | `tests/test_rescore.py::test_rescore_run_smoke` uses a 20-row fixture CSV and a tiny model (A18). | `tests/` | Passes in a clean clone. | 240/240 pass in a clean clone. |
| **0.6** Re-score run10 for real (on the laptop) | Run the fixed `rescore_run.py` on the 33 local checkpoints with the **training** prompt template and truncation. Save per-example predictions. | laptop run, results under `reports/benchmark_runs/` (git-ignored) plus a small committed summary JSON with provenance | Final checkpoint correct count reported as measured. If it is not 3,306, document why (e.g. eval code changed) rather than forcing it. Report the real `other_rate` (expected 8 to 11% from the F1 algebra in review §1). | The headline number becomes re-derivable. |
| **0.7** Correct the docs | Context doc §19 and README: remove "production-grade", "distributed", "Kafka streams" for run10, "Qwen2.5" accuracy claims, ADWIN-in-trainer, "33% dilution resolved", "1,484 fixed MRs" for run5. | `docs/`, `README.md` | Every number in docs links to a provenance-backed summary or is removed. | Readers and agents stop being misled. |

---

## 3. Phase 1: correctness and safety of the core loop (P1, ~2 weeks)

| WP | What | Why (finding) | Acceptance |
|---|---|---|---|
| **1.1 Promotion gate + rollback** | New `utils/promotion.py`. The trainer saves a **candidate**. An evaluator worker scores it on (a) a fast canary set, (b) the task held-out, (c) a forgetting/anchor set. It is promoted only if it beats the live adapter by a minimum effect with a one-sided paired test (bootstrap or McNemar on identical IDs) **and** regresses no anchor metric beyond tolerance. Promotion writes `promoted.json` (version, digest, metrics, provenance). Serving follows `promoted`, not `latest`. `infinitune rollback <version>` re-points it. | A3: today any adapter goes live within 60 s | Injection test: stream 5% label-flipped records, the gate blocks the candidate, serving version unchanged, rollback < 5 s on CPU. |
| **1.2 Crash-safe training state** | Checkpoint = adapter + optimizer + scheduler + scaler + RNG + **consumer offsets**. `enable_auto_commit=False`; commit offsets only after the checkpoint that covers them is durable (write temp, fsync, rename, then commit). `--resume` restarts from the last checkpoint and seeks to its offsets. | A5 | Kill -9 mid-run, restart: no record skipped, none trained twice beyond the last checkpoint window; loss curve continues. |
| **1.3 Secure by default** | HMAC on adapter manifests is required unless `--insecure-dev`. `/generate` gets `max_prompt_tokens`, `max_new_tokens` caps, optional API key, bounded queue with 429 on overflow. | A6, A7 | Unsigned manifest rejected; 100k-character prompt rejected with 413. |
| **1.4 Typed config** | One Pydantic `InfiniTuneConfig` with defaults and validation; `load_config` defined once; unknown keys are errors; `infinitune config explain <file>` prints the resolved config with where each value came from (default, file, overlay, auto-profile, CLI). | A14 | All 6 shipped configs validate; a typo fails with a clear message. |
| **1.5 Chat templates and current models** | If the tokenizer has a chat template, prompts are built with `apply_chat_template` for training, eval and serving alike. Add presets for current small instruct models (Qwen2.5-0.5B/1.5B/3B-Instruct, and newer small open models as they appear). Do not overwrite an existing `pad_token`. | A8 | Train/serve prompt token IDs identical in a test. |
| **1.6 Trainer efficiency** | Remove per-step `gc.collect()`/`empty_cache()` (do it on idle only). Tokenize in a background thread with a prefetch queue. Length-bucketed or packed batches (packing behind a flag; must keep response-only masks correct). Remove the unused `TrainingArguments`. | A10, A11, A13 | Measure tokens/s before and after on the same machine and config. Expected gain is unknown until measured; report it, do not assume it. |
| **1.7 Rename router** | `DoubleBufferedAdapterRouter` → `LockedAdapterRouter` with a deprecation alias. | A19 | Old import still works with a warning. |

---

## 4. Phase 2: evaluation that tests what the system promises (P1, ~3 weeks)

The evaluation is reorganized around the product promise in review §4.1. Each item below is one suite with real-or-fail semantics.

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

**Adaptive evaluation (requested: "evals should also adapt").** One `EvalPlanner` chooses sizes and cadence from the hardware profile, the task and the required precision:

- Sample size from the target confidence half-width: `n = z² · p(1-p) / h²`. At p ≈ 0.85, ±1.5 points needs n ≈ 2,180, and ±1 point needs n ≈ 4,900. On a CPU laptop the planner uses the smaller set and says so in the report.
- **Tiered cadence:** a 200-example canary set at every checkpoint (cheap), the full held-out only for promotion candidates, and the forgetting set before promotion.
- **Sequential testing for promotion:** stop scoring early when a paired test is already decisive (e.g. group-sequential bounds), which cuts promotion-eval cost when the answer is clear.
- **Task-aware metrics:** classification → forced-choice + generated accuracy, MCC, `other_rate`, ECE; extraction/maths → normalized exact match; data-to-text → fact recall/contradiction; open-ended → reference-free judges are optional and must be labeled as model-judged.
- **Model-aware decoding:** chat template if present; label tokens verified to be single tokens or scored by sequence log-prob.

---

## 5. Phase 3: hardware-adaptive runtime (P1/P2, ~3 weeks)

### 5.1 `infinitune doctor` and auto-profiles

`infinitune doctor` probes: device type (CUDA/ROCm/MPS/XPU/CPU), VRAM or unified memory, free RAM, bf16/fp16 support, CPU cores, disk, installed backends (bitsandbytes, mlx, vllm, llama.cpp), Kafka reachability. It prints a profile and the resolved plan, and writes `hardware_profile.json` into every run manifest.

Memory budget used by the planner (weights only; LoRA trainable params, optimizer state and activations come on top and are estimated separately from rank, layers and sequence length):

| Base params | fp32 | bf16/fp16 | 4-bit NF4 (≈0.55 to 0.6 B/param incl. overhead) |
|---|---|---|---|
| 0.5B | 2 GB | 1 GB | ~0.3 GB |
| 1.5B | 6 GB | 3 GB | ~0.9 GB |
| 3B | 12 GB | 6 GB | ~1.8 GB |
| 7 to 8B | 28 to 32 GB | 14 to 16 GB | ~4.5 GB |

The 4-bit column follows QLoRA, which fine-tuned a 65B model on one 48 GB GPU (Dettmers et al., arXiv 2305.14314).

### 5.2 Profiles and what each one selects

| Profile | Example machine | Train | Serve | Default eval |
|---|---|---|---|---|
| `cpu-small` | Rohan's Windows laptop, 16 GB, Intel Core Ultra 5 | ≤0.5B, fp32 or bf16 if supported, rank 8, seq ≤256, micro-batch 1 to 2 with accumulation | Built-in PEFT server with micro-batching, or llama.cpp GGUF for ≤3B quantized | Canary 200, held-out ≤1,000 |
| `apple-mlx` | MacBook Air/Pro M4, 24 GB | MLX backend: ≤3B 4-bit (QLoRA-style) or ≤1.5B bf16 | mlx-lm server, adapters loaded per version | Canary 200, held-out ≤2,000 |
| `gpu-16` | Colab T4 16 GB | QLoRA ≤7B, **fp16** (T4 has no bf16) | Built-in or vLLM | Full held-out |
| `gpu-24` | RTX 4090 / L4 | bf16 LoRA ≤3B, QLoRA ≤8B | vLLM with runtime LoRA | Full |
| `gpu-80` | A100/H100 80 GB | bf16 LoRA 8 to 14B; separate train and serve GPUs | vLLM multi-LoRA, in-place reload | Full + anchors |

Selection rule: pick the largest preset model whose estimated peak memory is ≤ 80% of available memory; then **auto-batch**: start at the profile's micro-batch, halve on OOM, and record the final value. Every auto-choice is printed and overridable from config or CLI, and recorded with its source (WP-1.4).

### 5.3 Backends

- `TrainerBackend` interface: `torch-peft` (today's trainer, CPU/CUDA/MPS/XPU), `mlx` (Apple, via mlx-lm's LoRA trainer), optional `unsloth` on CUDA. All emit the same adapter format (safetensors + manifest); MLX adapters are converted on export.
- **Precision policy stays as the context doc already decided:** fp32 LoRA parameters with a half-precision frozen base where supported. Add NF4 via bitsandbytes on CUDA (fixing A9).

---

## 6. Phase 4: inference engineering (P2, ~4 weeks)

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

Out of scope for this project (research §3.6): prefill/decode disaggregation and cluster KV routing. Users who need them should run llm-d or Dynamo behind InfiniTune's control plane.

---

## 7. Phase 5: learning from feedback (P2, ~3 weeks)

- **Event schema** (`schemas/feedback_event.json`): `{event_id, ts, tenant, prompt, response, adapter_version, signal: {type: accept|reject|rating|correction|preference, value}, metadata}`. The served response carries `adapter_version` already, so feedback can be attributed.
- **Objectives:** SFT on corrections (today's path); DPO/KTO on preferences and accept/reject; optional GRPO with a user-provided reward function. Use TRL trainers inside the `torch-peft` backend rather than writing new loss code.
- **Replay and mixing:** the existing reservoir buffer (`utils/replay_buffer.py`) mixes old examples into each batch, configurable ratio.
- **Eval:** a held-out slice of feedback events, never trained on, decides promotion.
- **Producer becomes a connector layer:** HF dataset replay (today), JSONL tail, HTTP ingest endpoint, Kafka/Redpanda topic. The dataset replayer stays for demos and benchmarks.

---

## 8. Phase 6: quality of life and plug-and-play (runs alongside 1 to 5)

| WP | Feature |
|---|---|
| **6.1** One CLI | `infinitune init` (pick a template), `doctor`, `train`, `serve`, `eval`, `promote`, `rollback`, `status`, `config explain`. Replaces the three-terminal recipe. |
| **6.2** Zero-infrastructure default | In-process queue + local adapter store, so `infinitune run --config configs/imdb.yaml` works on a laptop with nothing else installed. `docker compose up` for the Kafka path. |
| **6.3** Templates | `classification`, `extraction`, `data-to-text`, `chat-sft`, `preference-feedback`, each with a config, a tiny sample dataset and default evals. |
| **6.4** Run report | One HTML/Markdown report per run: hardware profile, resolved config, learning curve with CIs, gate decisions, serving metrics. Reuse the existing dashboard but only render provenance-backed values. |
| **6.5** Colab notebook rewrite | Uses the CLI, pins Python-3.12-compatible deps, shows the hardware profile and runs a real `smoke` + `standard` profile. |
| **6.6** Docs restructure | See `04_Agent_Friendliness_Recommendations.md`: short README, one page per subsystem, historical docs archived. |

---

## 9. Phase 7: scale-out (P3, only when there is demand)

- Adapter store on S3/GCS/Azure/HF Hub; version events on Kafka, Redis Streams or HTTP webhooks; each replica pulls and applies independently, so replicas no longer share a consumer group (review §3.3).
- Version-skew metric across replicas and a "all replicas on version N" barrier for promotion.
- Multi-GPU training through Accelerate (FSDP) for big models; Ray only if users ask.

---

## 10. Review pass 1: senior engineer at a frontier lab, shipping this to a large community

I reviewed the first draft of this plan as if I owned it at a lab shipping to millions of users. Comments, and what changed:

1. **"Your first draft spent Phase 4 rebuilding a serving engine. Don't."** The draft had continuous batching and paged KV in the built-in server. Changed: the built-in server only gets micro-batching for CPU/MPS (WP-4.2), and real performance comes from engine backends (WP-4.1). This removes several weeks of work that would not beat vLLM or llama.cpp.
2. **"Kafka as a hard requirement will kill adoption."** Most users try a tool on a laptop first. Changed: zero-infrastructure default (WP-6.2); Kafka moved to an extra. Kafka stays the right choice for teams that already run it.
3. **"Shipping weights over Kafka frames is clever but fights the ecosystem."** Engines load adapters from paths/URIs. Changed: weights by reference with a signed manifest; Kafka frames kept behind a flag.
4. **"The gate is the product."** Draft had the promotion gate in Phase 3. Changed: moved to Phase 1 (WP-1.1), because without it continual training in production is unsafe and nobody at a lab would ship it.
5. **"Evaluation must survive adversarial review."** Draft had baselines optional. Changed: baselines (WP-2.1) and real ablations (WP-2.6) are required before any claim; fabrication CI guard (WP-0.3) added.
6. **"Abuse surface."** A public tool that trains on user feedback can be poisoned. Changed: gate-safety suite (WP-2.9), rate limits and HMAC default (WP-1.3), and a per-tenant isolation rule (one tenant's feedback never trains another's adapter unless configured).
7. **"Privacy."** Feedback events contain user prompts. Added: configurable PII redaction hook in the connector layer, retention TTL on raw events, and the rule that eval/training artifacts never leave the machine unless the user configures a remote store.
8. **"Observability before scale."** Added Prometheus/OTel (WP-4.4) to Phase 4 rather than Phase 7.
9. **"Make defaults correct for the model."** Added chat templates and modern instruct presets (WP-1.5), and LoRA learning-rate/rank defaults from published guidance (LoRA LR ≈10× the full fine-tuning LR, and small ranks are enough for RL; [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)).

## 11. Review pass 2: refinement for correctness, cost and sequencing

1. **Sequencing check.** Phase 0 must finish before any new claim. WP-1.1 (gate) depends on WP-1.4 (config) only for configuration; build it with the old config loader first if needed. WP-2.5 (freshness) needs WP-1.1 so it measures time to the **promoted** version. WP-4.4 TTFT needs WP-4.3 streaming.
2. **Cost check (Rohan's hardware).** Every Phase 0 to 2 suite has a `standard` profile that runs on the 16 GB CPU laptop or an M4 in under an hour **(inference: from smoke-stage durations in context doc §13.5 scaled by row counts; verify on first run)**. GPU-only items (QLoRA, vLLM backend, 3B models) go to Colab.
3. **Smallest valuable slice.** If time is short, do 0.1 to 0.7, 1.1, 1.2, 2.1, 2.2, 6.1 and 6.2. That gives a trustworthy, safe, laptop-runnable system with honest evals.
4. **Things I removed after review.** A custom KV-cache manager, a custom Triton LoRA kernel, a custom distributed trainer, and a web UI rewrite. All are covered by existing tools or have low value for the target user.
5. **Risks.**
   - The real re-score (WP-0.6) may not reproduce 3,306/4,000 because evaluation code has changed since April. Mitigation: report what is measured and pin the eval code version in provenance.
   - vLLM runtime LoRA updating is still labeled a development feature, and its API moves quickly. Mitigation: a thin backend adapter, version-pinned, with an integration test.
   - MLX and torch adapters differ in key names. Mitigation: a converter with a round-trip test.

## 12. Final check against the request

| Requirement from the request | Where it is covered |
|---|---|
| All issues and their best fixes | Phase 0 to 1 map one-to-one to review F1 to F8 and A1 to A19 |
| Evals, performance, working, code quality | Phases 2, 1.6/4.2, 1.x, 0.3/1.4/6.x |
| Runs from non-GPU laptops to big GPUs | Phase 3 profiles and backends |
| Adapts to hardware, config, data, model; evals adapt too | `doctor` + planner (5.1 to 5.2), `EvalPlanner` (Phase 2), chat-template/model presets (1.5) |
| Plug-and-play and QoL | Phase 6 |
| Current needs, inference engineering | Phases 4 and 5 |
| Honest improvement estimates and critical blockers | `00_Summary.md` |
