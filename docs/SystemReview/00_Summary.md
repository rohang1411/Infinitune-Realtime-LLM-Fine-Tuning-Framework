# InfiniTune System Review: Summary

Date: 2 December 2026, plan updated to v4 on 3 December 2026. Full documents in this folder:
- `01_Market_and_Landscape_Research.md`: who else does this, how much it is used, where InfiniTune fits
- `02_Code_Architecture_and_Evaluation_Review.md`: code, architecture and evaluation findings with file/line evidence
- `03_Implementation_Plan.md`: **v4** plan for a complete fine-tuning suite, with seven review passes (v3 is in `archive/`)
- `reference/`: research saved once for reuse (hardware, model and memory math, dataset formats, eval metric registry, advisor rules, UI competitors)
- `04_Agent_Friendliness_Recommendations.md`: what will and won't cut agent cost on this repo

## Critical blockers (fix before anything else)

1. **Part of the benchmark harness fabricates results.**
   - `rescore_run.py` writes synthetic "predictions" that hit 82.65% whenever the model fails to run.
   - `streaming_quality.py` computes accuracy from a formula of the step number and never loads a model or uses Kafka.
   - `ablation.py` draws all four arms from hand-set random distributions.
   - The continual suite feeds ADWIN a scripted curve.
   - `claims.py` hardcodes every DS "PASS" value. It also prints made-up text such as "40.0m to 3.5m" and "0.00s (p95, n=0)".

   Proof the ledger isn't data-driven: its hardcoded `other_rate` of 5.2% cannot produce the F1 stored in the real run CSV. The real rate must be 8 to 11%.
2. **None of the newer suites has ever run.** Every saved run on the laptop predates WP-13 to WP-31.
3. **Pinned `kafka-python==2.0.2` does not import on Python 3.12+.** I reproduced it: 10 test modules fail to load on Python 3.13. Colab uses 3.12.
4. **No promotion gate.** Every 60 s the trainer pushes whatever adapter it has straight to serving, with no check and no rollback.
5. **No crash recovery.** Checkpoints omit optimizer state and Kafka offsets, and offsets auto-commit.

## What is genuinely good

- Protocol v2 (hashed, optionally HMAC-signed, monotonic adapter frames, no pickle) is solid.
- Ingestion fails closed, with a dead-letter queue.
- `/health` tells the truth.
- Label masking keeps the response when truncating.
- The tests are fast and hermetic: **239 pass, 1 fail, 1 skip in 22 s on CPU**. The one failure needs a laptop-only file.
- The verified IMDb result stands as measured: **82.65% (3,306/4,000, 95% CI 81.5 to 83.8%)**. It was one seed, DistilGPT-2, without Kafka.

## Honest reading of the results

- 82.65% is below the 88.89% a 2011 bag-of-words model got on IMDb. There is no baseline row to show this.
- Run10 plateaued by step 600 (82.45%) of 1,563. About 62% of the training steps added nothing measurable.
- The "33.3% F1 dilution" is the same for any model, so it isn't a finding.
- The "E2E 1.2% inversion" rests on about one error in about 83, with a 95% CI of 0.2 to 6.5%.
- Nothing in the current evals tests what makes the system different: adapting to change, not forgetting, safe and fast promotion, and serving under swaps.

## Where InfiniTune fits in the market

- Hot-swapping adapters into a live server is now built into vLLM (98k stars; `load_lora_adapter` with in-place reload) and llama.cpp (137k stars).
- "Learn while serving" belongs to RL frameworks such as verl (24k) and OpenPipe ART (11k).
- The dedicated multi-LoRA server LoRAX is archived.

What nobody ships is the **control plane**: train continually on any hardware, evaluate each candidate honestly, promote only winners, and roll back. The same signed adapter then hot-swaps into vLLM, llama.cpp, MLX or the built-in server. Cursor's online RL for Tab (new models several times a day; 21% fewer suggestions, 28% higher accept rate) shows the pattern pays off when it learns from **feedback**, not from dataset replay.

## Planned changes and expected improvement

| Change | Improvement | How sure |
|---|---|---|
| Remove fabrication; real-or-fail; provenance on every number; CI lint (WP-0.1 to 0.3) | Benchmark outputs go from untrustworthy to 100% traceable to a model run or an explicit error | Certain (it's a code property) |
| Fix deps, Python 3.11+, `kafka-python>=2.1` (WP-0.4) | 10 failing test modules → 0. I measured 239 passing after the upgrade. Colab Kafka path imports again | Measured |
| Real re-score of run10 (WP-0.6) | The headline number becomes re-derivable, with the true off-format rate | Certain to run; the exact value is unknown until run |
| Promotion gate + rollback (WP-1.1) | Bad adapters stop reaching users. Target: block a 5% label-flip injection, roll back in under 5 s | Design target; verified by the gate-safety suite |
| Crash-safe offsets + full training state (WP-1.2) | No lost or double-trained data after a crash | Certain if acceptance test passes |
| Plateau detection / prequential eval (WP-2.2) | Run10 would have stopped around step 600 to 850, saving roughly 45 to 60% of training compute at the same accuracy | Computed from run10's curve; varies per task |
| Baselines, real ablations, drift and forgetting suites (WP-2.1 to 2.6) | Claims become defensible and comparable | Certain in kind; results unknown |
| Hardware auto-profiles + `doctor` + QLoRA + MLX backend (Phase 3) | Same config runs on CPU laptop, M4 Mac, T4, 24 GB and 80 GB GPUs. 4-bit base weights use about a quarter of bf16 memory (QLoRA fit 65B on one 48 GB GPU) | Memory math is standard; speed must be measured per machine |
| Engine backends: vLLM, llama.cpp, MLX (WP-4.1) | On GPU, continuous batching gives large throughput gains over per-request HF `generate`. vLLM's paper reports 2 to 4× over earlier optimized systems, and its launch post claimed up to 24× over HF Transformers. Expect a multiple, not a percentage, but **measure it**. Today's server reached 4 to 9 QPS on CPU with 20 requests | Literature-backed; your number must be measured |
| Micro-batching + ASGI in built-in server (WP-4.2) | Some throughput gain on CPU/MPS at concurrency > 1 | Unknown size; measure |
| OpenAI-compatible API, streaming, TTFT/ITL, multi-adapter, canary (WP-4.3 to 4.6) | Works with standard clients; per-tenant adapters; safer rollouts | Feature, not a number |
| Feedback learning: event schema, DPO/KTO/GRPO via TRL (Phase 5) | Matches the real use case (learning from user signals) | Feature |
| One CLI, zero-infra default, templates (Phase 6) | From a three-terminal plus Kafka setup to one command on a laptop | Feature |
| Agent friendliness: archive contradictory docs, split the 69k-token context doc, short AGENTS.md, CI, skills | About 64k fewer input tokens per full-doc read; fewer wrong turns. **Knowledge graph not recommended** for a repo this size | Arithmetic plus a published study; overall % unknown until you measure (method in doc 04) |

## What v4 of the plan adds (3 December 2026)

| Addition | What the user gets | How sure |
|---|---|---|
| Data layer (Phase D) | Drop in a CSV, JSONL, Parquet or Hub dataset in any common shape (chat messages, ShareGPT, Alpaca, prompt/completion, text + label, preference pairs, plain text); detected with evidence, previewed with trained tokens highlighted, profiled for lengths, labels, duplicates, contamination and PII | Feature; detection target ≥ 95% precision on a fixture set, misses ask instead of guessing |
| Fit checker (Phase 3) | Before any download: **Runs / Tight / Won't run**, the biggest memory consumer, system vs config bottleneck, ranked fixes with one-click Apply, and "Recommend for me". A 2-minute probe then confirms it, and every run calibrates the estimate for that machine | Static math is from published formulas; prototype numbers in `reference/memory_model.md`. Target ≤ 15% median error after calibration and no "Runs" verdict that runs out of memory |
| Response-only lm_head (WP-1.9) | For classification and short answers, the model computes the vocabulary layer only where there is a label. Same loss | **Estimate, not measured:** about 3 GB less peak memory for Qwen2.5-0.5B at run10 settings, and about a quarter less forward compute |
| Evaluation framework (WP-2.0) | Auto / Custom / Off. The system works out what the task is and which metrics fit, hides irrelevant ones with a reason (e.g. no BLEU on a sentiment label), picks one primary metric for decisions, scores the base model first, and uses train/dev/test so reported numbers are not cherry-picked | Certain in kind (it is a design property); rules saved in `reference/eval_registry.yaml` |
| Local web UI (Phase U) | Configure with a live fit panel, data studio, live runs you can pause and resume, eval centre, side-by-side playground, model registry with promote and rollback, export | Feature; the MVP UI is three pages |
| QoL and safety | Laptop sleep blocking, swap detection, single-process mode for small machines, sleep/crash resume, export to GGUF/MLX/Ollama/Hub with a model card, localhost hardening, secrets kept out of logs | Feature |

Effort: about 27 to 37 weeks to the full plan, with a cut line at about 12 to 15 weeks that already gives a trustworthy, laptop-runnable suite with data handling, fit verdicts, smart evals, a promotion gate and a minimal UI (plan §11).

## Smallest slice that matters (if time is short)

Cut line A in plan v4 §11: Phase 0, the core platform (package restructure, typed config, data layer, chat templates, response-only lm_head, crash safety, doctor and fit verdicts), the eval framework with baselines and prequential eval, the promotion gate, and a three-page UI.

## Defaults I chose where the request forked

- Kafka stays, but becomes optional: there is a zero-infra default.
- Adapters move by signed reference rather than Kafka frames.
- InfiniTune positions itself as the control plane over existing engines, not as a new serving engine.
- Python 3.11+ only.
- v4: decoder-only text models with LoRA/QLoRA in v1; FastAPI + React UI shipped prebuilt; local single-user; no telemetry; Simple and Advanced modes. Plan §14 lists what flipping each one would change.
