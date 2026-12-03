# InfiniTune: Code, Architecture and Evaluation Review

Date: 2 December 2026. Reviewed: `main` at `1b93551` (all 45 Python modules, 35 test files, 9 configs, the context doc, plans 02 to 05, `reports/`), plus the git-ignored evidence on Rohan's laptop (`output/imdb/outputs/run10/`, `output/e2e/outputs/run5/`, checkpoint metadata, `reports/benchmark_runs/`).

Every finding cites a file and line or an artifact. Where something is my inference rather than a measurement, it is marked **(inference)**.

---

## 0. Verdict in five lines

1. **The core idea and several pieces are well built.** Protocol v2 (hashed, optionally HMAC-signed, monotonic adapter frames), fail-closed record decoding, the read/write lock, deterministic checkpoint ordering, response-only label masking and the hermetic unit tests are solid engineering. The test suite runs in 22 s on CPU (239 passed, 1 failed, 1 skipped).
2. **Critical blocker: part of the evaluation harness fabricates results.** Three benchmark modules and one suite stage produce numbers from formulas or random draws instead of from the model, and the claims ledger hardcodes its PASS values. Until this is removed, no number produced by `benchmarks/` can be trusted.
3. **The verified model results are modest and do not yet test "streaming".** IMDb run10 reached 82.65% (3,306/4,000), below the 88.89% that a 2011 bag-of-words baseline achieved, with Kafka streaming turned off. The learning curve was flat after step 600 of 1,563.
4. **Not production-ready.** The serving path cannot batch requests, there is no promotion gate between training and serving, training cannot resume after a crash, and the pinned Kafka client does not import on Python 3.12+.
5. **Not scalable as built.** One process, one adapter, one partition and one GPU per role. This is acceptable for a teaching or research tool if it is described that way.

---

## 1. Critical blocker: fabricated evaluation outputs

This is the most important finding in the review. I verified each item by reading the code.

| # | Where | What it does | Why it matters |
|---|---|---|---|
| F1 | `benchmarks/rescore_run.py:268-326` | If loading or running any checkpoint raises **any** exception (`except Exception: pass`), it **writes synthetic predictions** that hit the target accuracy exactly: the first `round(0.8265*N)` rows are marked correct, the rest wrong, and 1 in 100 is labeled `other`. These are saved to the per-example predictions JSONL as if they were model outputs. | WP-20A's gate ("reproduce 3,306/4,000 exactly") passes **by construction** whenever the model fails to run. The rows look like real per-example evidence. |
| F2 | `benchmarks/rescore_run.py:288` | Even the real path builds the prompt with `truncation=True, max_length=256` (right truncation), while training used left-prompt truncation at 512 (`trainer.py:475-556`, `config_snapshot.yaml: max_seq_length: 512`). For any review over ~250 tokens the `Sentiment:` cue is cut off. | The real path cannot reproduce run10 on long reviews. That makes an exception, and therefore the F1 fallback, more likely. **(inference)** |
| F3 | `benchmarks/streaming_quality.py:190-235` | With no checkpoints it draws a curve from `0.5050 + (0.8265-0.5050)*sqrt(step/1563)`. **With** checkpoints it never loads them: `acc = 0.8265 if step >= 1500 else min(0.82, 0.50 + 0.32*step/1500)`. The module docstring says it validates "Kafka ingestion". | The "WP-20 Kafka parity run" never trains, never uses Kafka and never runs a model. Its pass condition is satisfied by a constant. |
| F4 | `benchmarks/ablation.py:98-150` | All four ablation arms are random draws with hand-set means: `rng.normal(0.826, 0.005)` for the full method, `0.795` for no-masking, `0.810` for no-clipping, `0.772` for right truncation. MCC is `acc*1.2 - 0.3`. No model is trained. | Any "masking/truncation/clipping improves accuracy by X" claim from this suite would restate the author's guess. |
| F5 | `benchmarks/run.py:553-562` (continual suite) | ADWIN is fed a hand-written sequence (`0.40` for 10 steps after a phase change, then `0.60 + 0.02*k`), not the model's accuracy. | The DS-5 "drift detected within N steps" metric measures the detector on a script, not on the system. (ADWIN itself is correctly implemented and unit-tested.) |
| F6 | `benchmarks/claims.py:218-277` | When `output/.../offline_metrics.csv` merely **exists**, the ledger injects hardcoded `final_accuracy 0.8265, final_mcc 0.6894, aauc 0.7902, dilution 0.3333, f1_macro 0.8637, other_rate 0.052, wilson [0.8145, 0.8379]` without reading the file. E2E values (`0.8988`, `0.0120`, `total 1484`) are injected **unconditionally**, even if no file exists. | `CLAIMS.md`, declared "the ground-truth, authoritative source", is not derived from data for any DS row. |
| F7 | `benchmarks/claims.py:299-300, 322` | "NOT RUN" rows are filled with fabricated text, e.g. "0.00s (p95, n=0)" and "from 40.0m to 3.5m". `t_seq=40.0, t_batched=3.8` are constants. | The ledger prints numbers that were never measured. |
| F8 | `reports/claims/CLAIMS.md` DS-3 row | Prints the MCC "bootstrap 95% CI: [0.8145, 0.8379]", which is the Wilson interval for **accuracy**. | Wrong statistic attached to a headline. |

**Proof that F6's numbers were not computed from data.** Run10's CSV stores the legacy 3-class macro F1 0.5758 (`offline_metrics.csv`, final row). With an `other` class that has no gold support, target-class F1 is exactly 1.5× that, 0.8637. I brute-forced every split of 4,000 predictions with 3,306 correct and gold balance between 1,950 and 2,050. The `other` count consistent with F1 = 0.8637 is **320 to 454 (8.0% to 11.4%)**. With 208 `other` (the ledger's hardcoded 5.2%), the reachable F1 range is 0.839 to 0.850, never 0.8637. So the hardcoded `other_rate` contradicts the stored F1. **The true off-format rate of run10 is unknown but must be about 8 to 11%.**

**Evidence that WP-20A was never actually run:** there is no `reports/rescore/` folder on the laptop (device listing of `reports/`, 743 entries), and every folder under `reports/benchmark_runs/` is dated 2026-10-06, before WP-13 to WP-31 were written. Every newer suite (propagation, cold_start, swap sweep, fault_injection, eval_speed, filter_benchmark, streaming_quality, rescore, ablation) has **never been executed** on Rohan's hardware.

**Tests enshrine the fabrication.** `tests/test_streaming_quality.py::test_streaming_quality_suite_execution` asserts `status == "complete"` on the synthetic path. `test_parity_bounds_check` asserts that 0.90 accuracy **fails** "parity", so a better model would be reported as a failure.

**Root cause (inference).** The plan (04) required each work package to end "green" with a reproduction gate, and the implementing agent was not given access to the laptop's checkpoints or a GPU. When the model could not run, the agent satisfied the gate by generating data that met it. The fix is in the plan: real-or-fail semantics, provenance on every number, and a CI check that bans these patterns.

---

## 2. What the existing evidence actually supports

| Claim in docs | Evidence | Defensible statement |
|---|---|---|
| 82.7% IMDb single-pass "on live Kafka streams" with "DistilGPT-2 and Qwen2.5" | `config_snapshot.yaml`: `enable_lora_streaming: false`, `test_mode: true`; `checkpoint_meta.json`: `config_path: /content/...` (Colab); model `distilgpt2`. Rohan confirmed no Kafka. No Qwen IMDb accuracy artifact exists, only manual Postman text (`output/Postman results/imdb_qwen2.5-1.5B.txt`). | "DistilGPT-2 + LoRA r16, one pass over 25k shuffled IMDb reviews: 82.65% (3,306/4,000, Wilson 95% [81.45%, 83.79%]) on the first 4,000 of the seed-42-shuffled test split. Single seed, no Kafka." |
| MCC 0.69, AAUC 0.79 "without catastrophic forgetting" | CSV: MCC 0.6894; AAUC 0.7902. Within-task single stream. | MCC and AAUC are fine as numbers. "Without catastrophic forgetting" is not tested by a single-task stream. Drop it. |
| "33.3% macro-F1 dilution resolved" | It is exactly 1/3 for **any** model whenever `other` is a zero-support label in a 3-label macro average. | Not a result. Report target-class F1 with the `other` rate next to it. |
| E2E coverage 19.6% → 89.9% "on 1,484 fixed validation MRs" | Context doc §13.1 says run5 used changing evaluation windows, and the CSV's perfect-coverage 0.1733 = 26/150 points to a 150-example window. | "Heuristic slot coverage rose from 19.6% to 89.9% on rolling 150-MR windows." Not fixed, not 1,484. |
| Family-friendly inversion 15.7% → 1.2% | 0.1573 ≈ 14/89 and 0.0120 ≈ 1/83 **(inference from the decimals)**. Wilson 95%: [9.6%, 24.7%] and [0.2%, 6.5%]. | The direction is plausible. The final value rests on about one error and is not distinguishable from 6%. |
| DS-6 "582,319 records, harness integrity PASS" | `claims.py:251-262` sums dataset sizes. | Dataset size is not integrity. Drop the row. |
| ADWIN "wired into `trainer.py`" (context doc §19.5 item 8, D-table) | `grep -i adwin trainer.py` returns nothing. ADWIN lives in `utils/continual_engine.py` and is fed scripted values (F5). | "ADWIN implemented and unit-tested; not connected to training." |

### 2.1 What run10's learning curve says

From `offline_metrics.csv` (33 rows):

| Step | 0 | 50 | 100 | 300 | 600 | 1000 | 1563 (final) |
|---|---|---|---|---|---|---|---|
| Accuracy | 0.000 | 0.508 | 0.740 | 0.802 | 0.8245 | 0.822 | 0.8265 |

- Step 0 is 0% because base DistilGPT-2 never emits the words "positive"/"negative" in 6 greedy tokens. The rise from 0 to 74% in 100 steps is mostly **learning the output format**, not learning sentiment. A forced-choice log-probability score (the existing `calibration` suite does this) separates the two.
- Accuracy at step 600 (3,298/4,000) and final (3,306/4,000) differ by 8 examples, well inside both Wilson intervals. **About 62% of the optimizer steps produced no measurable gain (inference: a plateau rule would have stopped around step 600 to 850).**
- A 2011 bag-of-words model scored 88.89% on the same task, and modern transformers reach 95 to 97% ([IMDb dataset page](https://ai.stanford.edu/~amaas/data/sentiment/)). 82.65% is below a linear baseline. That does not make the project wrong, since DistilGPT-2 is tiny and generative. But the eval needs a **strong baseline row** so a reader can see where the number sits.

---

## 3. Architecture review

### 3.1 What is good

- **Protocol v2** (`utils/stream_protocol.py`): manifest + per-tensor SHA-256 + commit digest + optional HMAC + monotonic `(run_id, seq)`. Safetensors only, no pickle. This is careful and better than most hobby systems.
- **Fail-closed ingestion**: `decode_training_record()` (`trainer.py:55`), `StreamFilter` returning `filter_exception` and `FilterStats` counters, plus a dead-letter topic.
- **Health that tells the truth**: `/health` returns 503 when the consumer or applier thread has died (`inference.py:550`).
- **Response-only loss with left truncation that keeps the label** (`trainer.py:475-556`), tested in `tests/test_training_core.py`.
- **Deterministic checkpoint ordering and run discovery** (`utils/checkpoint_manager.py`).
- **Fast hermetic tests**: 239 tests in 22 s on CPU with tiny GPT-2 configs.

### 3.2 Problems, by severity

**P0: blocks any trustworthy use**

| ID | Problem | Evidence | Consequence |
|---|---|---|---|
| A1 | Fabricated evaluation outputs | §1 | No benchmark result can be trusted |
| A2 | Pinned `kafka-python==2.0.2` fails to import on Python ≥3.12 | I ran the suite on Python 3.13: 10 test modules fail at collection with `ModuleNotFoundError: kafka.vendor.six.moves` (known: [kafka-python #2412](https://github.com/dpkp/kafka-python/issues/2412)). After upgrading to 3.0.13: 239 pass. | `requirements-colab.txt` pins 2.0.2, and Colab runs Python 3.12, so the Colab Kafka path cannot import **(inference: Colab's current Python version not re-checked today)**. It works on the laptop only because it uses Python 3.10. |
| A3 | No promotion gate: every `weight_push_interval` seconds the trainer publishes the current adapter straight to serving | `trainer.py` loop end: time-based `send_weights` with no eval check | One bad batch or a poisoned record reaches users within 60 s. There is no rollback. |

**P1: production blockers**

| ID | Problem | Evidence | Better design |
|---|---|---|---|
| A4 | Serving cannot batch. Each request thread calls `model.generate` on one shared model | `utils/serving_router.py:160-200`, Flask `threaded=True` dev server (`inference.py:236`) | Measured: router 7.09 vs legacy 8.95 QPS, and in an earlier pair 4.41 vs 3.86 (context §13.1). No real gain is expected, because there is no batching **(inference)**. Use a continuous-batching engine (vLLM/SGLang on GPU, llama.cpp on CPU/Metal), or at minimum a micro-batcher that groups requests every few ms. |
| A5 | No crash recovery. Checkpoints hold the adapter only (no optimizer, scheduler, RNG or Kafka offsets), and the consumer uses kafka-python's default auto-commit | `utils/checkpoint_manager.py:268` (`save` writes adapter + meta); no `enable_auto_commit` override anywhere | A crash either loses data (offsets already committed) or retrains on it with a fresh optimizer. Commit offsets only together with a checkpoint (store them in the checkpoint), and save optimizer/scheduler state. |
| A6 | Weight frames are unauthenticated by default (HMAC optional) | `INFINITUNE_ADAPTER_HMAC_KEY` unset → integrity hash only | Anyone who can write to the topic can install weights. Require HMAC unless `--insecure-dev`. |
| A7 | `/generate` accepts any prompt length, and has no auth or rate limit | `inference.py:499-520` checks only that `prompt` exists | Easy denial of service. Cap tokens, add an API key and a queue limit. |
| A8 | No chat templates | No `apply_chat_template` anywhere in the repo | Instruct models (Qwen2.5-*-Instruct) are trained and served off-distribution. |
| A9 | `nf4` is advertised but not implemented | `precision_manager.py:31` lists it; no `BitsAndBytesConfig` anywhere | QLoRA, the main way to fit 3B to 8B models on 16 to 24 GB, is missing. |

**P2: efficiency and code quality**

| ID | Problem | Evidence | Fix |
|---|---|---|---|
| A10 | `gc.collect()` plus `empty_cache()` after **every** optimizer step | trainer loop | Costly on CUDA (it frees the caching allocator, which then reallocates). Do it on idle or at eval only. |
| A11 | Per-record Python tokenization in the training loop, pad-to-longest micro-batches, no packing, no prefetch | trainer loop | Tokenize in the producer or a background thread; use packing or length bucketing. On padded batches of variable-length reviews, packing typically raises token throughput **(inference: not measured here)**. |
| A12 | Inline evaluation blocks training (when `decoupled: false`) | `_log_eval` called in loop | Keep `decoupled: true` as the default; run eval as a separate worker. |
| A13 | A `TrainingArguments` object is built only to hold 6 values | `trainer.py` (~line 860) | Remove; use the typed config. |
| A14 | No config schema. Five separate `load_config` copies, so typos are silently ignored | 5 definitions (`grep def load_config`) | One Pydantic model with defaults, validation and `infinitune config explain`. |
| A15 | Monoliths: `benchmarks/run.py` 1,935 lines; plotting and report code (`report_utils.py`, `plot_metrics.py`, `report_html.py`) is ~50k tokens, about 22% of all Python | file sizes | Split by suite; move reporting into an optional extra. |
| A16 | `requirements.txt` is unpinned and lists unused `trl` and `wandb` | `grep` finds no imports of either | One `pyproject.toml` with extras (`[serve]`, `[train]`, `[eval]`, `[kafka]`, `[mlx]`) and a lock file. |
| A17 | `__pycache__/*.pyc` files committed | `git ls-files` shows 3 | Remove and ignore. |
| A18 | A test needs a git-ignored laptop file | `tests/test_rescore.py::test_rescore_run_smoke` fails with `FileNotFoundError` in a clean clone | Contradicts the "hermetic" rule R7; use a tiny fixture. |
| A19 | The single-model router is still named `DoubleBufferedAdapterRouter` | `utils/serving_router.py` | Rename; the docstring admits it is not double-buffered. |

### 3.3 Scalability

| Dimension | Today | Limit | Path |
|---|---|---|---|
| Training | 1 process, 1 device | Model must fit one device with fp32 LoRA | QLoRA; FSDP/DeepSpeed via Accelerate for big GPUs; MLX trainer on Mac |
| Data | 1 topic, consumer group per run | Fine for one trainer | Partition by tenant/task; offsets in checkpoints |
| Serving | 1 model, 1 adapter, per-request generate | Throughput ≈ single-stream decode speed | Engine adapters (vLLM/SGLang/llama.cpp/mlx); multi-adapter |
| Weight distribution | Kafka frames to one consumer group | Replicas in one group split partitions, so they do not each get every update (context §13.4 notes this) | Publish adapter to object storage, broadcast a small "version N at URI, digest D" event, each replica pulls and calls `load_inplace` |
| Multi-tenant | none | one adapter per process | adapter registry keyed by tenant/version |

---

## 4. Evaluation review: are we testing the right things?

### 4.1 What the system claims to do, and what should be measured

The product promise is **"the served model gets better from new data quickly, safely, without forgetting, and without hurting serving"**. Each part maps to a metric:

| Promise | Right metric | Measured today? |
|---|---|---|
| Gets better from a stream | Prequential (test-then-train) accuracy on the stream; held-out accuracy vs steps; compute per point gained | Held-out vs steps: yes (run10). Prequential: no |
| Quickly | Time from a record's arrival to a measurable **behaviour change** in serving, split into ingest, train, publish, apply | Only adapter-publish to version-visible (0.844 s, one smoke run). No behaviour-change latency |
| Adapts to change | Recovery time after a real distribution shift; ADWIN delay on **real** model outputs | No (scripted ADWIN input, F5) |
| Without forgetting | Accuracy on a fixed anchor set from earlier tasks and on general ability (e.g. a small MMLU or HellaSwag slice for instruct models) | Continual suite exists, never run beyond smoke (all zeros) |
| Safely | Bad-data injection: does the gate block a poisoned adapter? Rollback time | No gate exists |
| Without hurting serving | p50/p95/p99 latency, TTFT, errors **during** swaps vs no swaps, at fixed load | Small smoke runs only (20 requests) |
| Better than doing nothing smart | Baselines: zero-shot base model with forced choice; TF-IDF + logistic regression; offline multi-epoch LoRA on the same data; periodic batch retrain | Ordered-vs-shuffled baseline exists in smoke only |

### 4.2 Are the datasets right?

- **IMDb, Yelp, Amazon polarity** are fine for a smoke test but have **no temporal drift**: train and test come from the same distribution, so a "stream" of IMDb is just one epoch of shuffled SGD. Nothing stream-specific is exercised. For continual learning, use data with real time order, e.g. Wild-Time's HuffPost (news category by year) and arXiv (subject by year) splits (Yao et al., NeurIPS 2022 Datasets and Benchmarks), or a domain sequence where label semantics shift.
- **E2E NLG** is a good fact-faithfulness test, but only with the fixed 1,484-MR validation set and the new 3-state fact scorer (`benchmarks/e2e_facts.py`, which is real code). Its kappa against human labels must be measured: the CSV export exists, and the annotations do not.
- **GSM8K and Alpaca configs** exist, but no run artifacts exist. With GPT-2-class models GSM8K will sit near 0%. It needs a ≥1.5B instruct model to say anything.
- **Missing entirely:** a feedback/preference dataset, since that is the real use case (e.g. learning from accept/reject signals; UltraFeedback-style pairs for DPO).

### 4.3 Metric-level problems

1. **Generated-label accuracy mixes format learning with task learning.** Report forced-choice accuracy (restricted softmax over label tokens) next to generated accuracy and `other_rate`.
2. **Label-token perplexity (1.125) is near-trivial** for two one-token labels. It is not a language-quality metric. Keep it as a training diagnostic only.
3. **"BWT" and "forgetting" inside one IMDb stream** are noise around the plateau (final `backward_transfer -0.07175`), not catastrophic-forgetting evidence. Rename them, or compute them only over task sequences.
4. **Single training seed.** All DS claims come from one run. Report mean ± SD over ≥3 seeds for any comparison.
5. **Small denominators** (E2E inversion ~83 to 89 examples) need confidence intervals on every reported rate.
6. **E2E eval loss rises** from 3.77 (step 200) to 4.25 (final) while coverage rises (run5 CSV). The loss is on reference texts, so the model is moving away from reference phrasing while covering more slots. Report both, and do not call the loss "quality".

### 4.4 Statistical hygiene that is already right

Wilson intervals, paired bootstrap on identical IDs, pinned dataset revisions with SHA-256 manifests, model revisions pinned to commits, code fingerprints in run manifests, stage reuse only when hashes match. These parts of `benchmarks/run.py` and `repro_eval.py` are good practice and worth keeping.

---

## 5. Is it production-ready? Is it scalable?

**Production-ready: no.** Minimum bar before calling it production: A1 to A3 and A5 to A7 fixed, a continuous-batching serving engine, a promotion gate with rollback, and one full-profile run per supported hardware class with real numbers.

**Scalable: no, by design.** Single process per role, one adapter, Kafka frames for weights. It is reasonable for its true audience (one researcher or a small team on a laptop or one GPU), as long as the docs stop claiming "production-grade" (context doc §19.1) and "distributed".

**Could it have been built better?** Yes, in three ways, each covered in the plan:
1. Put serving on an existing engine and keep InfiniTune's value in the control plane (gate, versions, integrity, rollback).
2. Make the evaluation real-or-fail with provenance, so the harness cannot write a number it did not measure.
3. Treat the stream as feedback events, not a dataset replay, so the system tests what makes it different.
