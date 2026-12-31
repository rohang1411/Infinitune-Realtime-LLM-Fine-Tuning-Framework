# InfiniTune — Project Context v2

> **Status of this document.** v2 describes the repository after the system-review implementation (`docs/SystemReview/03_Implementation_Plan.md`, v4). The original `docs/Infinitune_Project_Context.md` (v1) is unchanged and is still the reference for the streaming/Kafka path that v2 did not touch.
>
> **Reading rule.** Every claim here is tagged by how it is known:
> - **MEASURED**: a number produced by running code in this repository, with the command or test named.
> - **TESTED**: behaviour covered by an automated test that passes (it says the code does what the test checks, not that it is fast or good).
> - **ESTIMATED**: arithmetic or a formula, not a measurement on hardware.
> - **NOT RUN / NOT IMPLEMENTED**: said plainly. Section 12 lists all of them in one place.

---

## 0. One-paragraph summary

v1 was a streaming LoRA fine-tuning demo (Kafka → trainer → live inference server) whose headline numbers were partly produced by code that did not run a model. v2 keeps that idea but wraps it in a **control plane**: a data layer that accepts messy input and says what it found, one chat-template/label-mask engine shared by training, evaluation and serving, a typed config, a run store with an event stream, a task-aware evaluation framework with a statistical promotion gate, a hardware **fit checker** that says *Runs / Tight / Won't run* before a download, a local web service and CLI, adapter export with integrity and compatibility checks, a feedback store, and an OpenAI-compatible serving layer with micro-batching and canary routing. Every number the system writes carries provenance, and a CI lint bans the patterns that fabricated results in v1.

**Where it stands (2026-12-24):** training, evaluation and the promotion gate have run on Colab T4 and L4 GPUs, the Kafka path has run end to end with 30 live adapter swaps, and two of the credibility tests answered "no" (results and what may be claimed: §0.1). Still open on a GPU: the gate operating curve, the E2E reproduction and the load test (one run-all notebook). Not built: GRPO and MLX/Unsloth trainers on real hardware; GGUF conversion is only planned unless llama.cpp is installed. See §12.

---

## 0.1 Results so far, and what can be claimed (as of 2026-12-24)

The 0.5B-and-smaller benchmarks, the gate and the speed studies ran on one free Colab Tesla T4; the HuffPost stream work and the run-all notebook (2026-12-24: larger models, credibility tests, delivery timing) ran on a Colab L4. Sources: `reports/RESULTS.md` (benchmarks), `reports/STUDIES.md` (gate and speed studies), `reports/ledger/` and `reports/raw/` (original files with config, data fingerprints and environment).

**All of these results are on one page:** the Results dashboard (`infinitune ui`, then `/results`, or a single offline file from `infinitune results build reports --out results.html`; §4.17). It computes every number below from the raw files in `reports/` each time it loads, so it and this section must agree; a test (`tests/test_results_dashboard.py`) checks 26 of the headline numbers against the values written here and in `docs/GateStream_Results.md`.

### Safe to put on a resume

| Claim | Numbers | Say this if asked |
|---|---|---|
| Fine-tuning measured end to end on four task types | 4 tasks x 3 training seeds (12 runs) plus 12 single-setting ablations | Small models (DistilGPT-2, GPT-2 medium, Qwen2.5-0.5B), one GPU type |
| Sentiment classification (IMDb, DistilGPT-2 + LoRA) beats prompting the same base | accuracy 0.918 mean of 3 seeds (seed 42: 0.919 [0.900, 0.934], n=1000) against a 4-shot base mean of 0.531 | Lead with 0.918, not with "+39 points": a 4-shot DistilGPT-2 at 0.53 is close to chance, so the gap says little. **Do not say it beats classical methods.** Test 2a (MEASURED 2026-12-23, CPU) scored TF-IDF + logistic regression on the same 1,000 reviews: 0.909 to 0.913 with 16,000 training rows (three random draws) and 0.921 with all 25,000. The difference from the tuned model is between -0.5 and +1.0 points and every interval includes zero, so the two are not distinguishable. Use IMDb as proof that the training, evaluation and gate pipeline works, not as a model-quality win. Never compare with the zero-shot "0%" |
| Data-to-text (E2E, GPT-2 medium + LoRA) beats prompting | ROUGE-L 0.516 mean of 3 seeds against a 3-shot base mean of 0.356 (+0.160), n=400 | ROUGE-L is word overlap, not a human quality rating |
| Statistical promotion gate for model updates (paired-bootstrap non-inferiority, 3-point margin) | on real LoRA fine-tunes: **0 of 15** heavily damaged updates promoted (25% or 50% of labels flipped, or under-trained), **4 of 5** clean ones promoted, 1 of 5 with 10% flipped labels | One model and dataset; margin chosen on an earlier run and confirmed with new training data on the same 500 test reviews; the product default margin is 0 |
| Training loop keeps pace with the Hugging Face Trainer (LoRA, fp16) | T4, same rows and adapter, autocast on: tokens/s +4% on GPT-2 medium and +6% on Qwen2.5-0.5B, peak GPU memory +3% and -1% | Say "on par", not "faster": 60 steps, 2 rounds, one run of each model size |
| Every result is traceable and nothing is invented | each run stores status, provenance, config and environment; a lint in the test suite blocks the patterns that faked results in v1 | |
| Tested codebase | 1,395 tests passed and 19 skipped on Linux in CI on 2026-12-24 (1,328 passed on Windows, 1,327 on macOS; the rest skipped) | A passing suite shows the code does what the tests check |
| Found an evaluation bug that moved a headline number | right-truncation dropped the task cue: the same adapter scores 0.8265 that way and 0.9055 with left truncation (4,000 rows, §1.4) | |

### Added by the first run-all run (MEASURED, Colab L4, 2026-12-24, code `26b1557`)

Results in `reports/studies/`; the zip as downloaded is in `reports/raw/`. Two of its steps are left out of the record because they were wrong: `e2e_repro` read a cleaned corpus instead of the paper's original, and `loadtest` made 9 requests and under-counted output tokens. Both run again.

- **Continual updating on a clean stream (HuffPost 2014 to 2017, Qwen2.5-0.5B + LoRA, seeds 51/52/53, 21 checks each).** Average accuracy of the served model: updated at every check 75.4%, updated only when better on recent news 73.4%, updated about once a year 73.1%, never updated 67.9%, two-set gate 67.9% (it promoted nothing after the first model). **The primary pre-registered hypothesis failed:** the lead over never updating is +6.1 / +7.9 / +8.6 points against the 10 required. K2 (recent-only gate within 2 points of no gate) failed (-2.6 / -1.5 / -2.0); K3 (better than yearly by 2) held. Checks made after seeing the result (`clean_stream_posthoc.py`, no rule changed): resampling whole headlines, the 95% intervals are [5.0, 7.2], [6.8, 9.1], [7.4, 9.7] (the report's intervals treat overlapping windows as independent and are too narrow); with every news category weighted equally the lead is only 2.6 / 3.0 / 3.8 points; accuracy on 2012-2013 news fell from about 85% to about 70%.
- **Delivery over Kafka (one run, one machine):** 30 adapter swaps, publish to applied p50 10.2 s and p95 10.4 s (limit 15 s), of which 8.7 s is sending the 35 MB adapter; 2,390 answers, none failed; 10 of 10 delivery checks passed and 150 of 150 gate decisions matched the in-process run. Localhost, under 1 request per second: not a load test.
- **Instruction answers, judged (phi-4, both orders, 200 held-out instructions, seed 42 adapter): the fine-tuned answers were judged worse.** Base preferred 80, tuned 54, 17 ties, 49 changed with the order; tuned share of decided pairs 0.40 [0.32, 0.49]; position consistency 0.76. One judge, one training run, no human check.
- **GSM8K scorer:** agrees with the standard harness (project 36.8% against lm-eval 35.4% flexible, n=1,319), but the model maker's published 41.6% is not reproduced (our 4-example prompt is weaker).
- **Memory estimator on held-out configurations: failed its 15% target** (median relative error 26%). It under-estimated GPT-2 medium in fp16 (7.4 GB against 11.4 GB measured) and over-estimated Qwen. All 10 "runs" answers were right.
- **A classifier baseline for the drift:** TF-IDF + logistic regression trained on 2012 headlines falls from 73.8% on 2012 to 34.5% on 2017; trained on 2016 it gets 60.0% on 2017.

Say it like this: "continual updating beat a frozen model by 6 to 9 points on a real news stream, short of the 10 I predicted in advance, and much of that lead is topic mix". Do not say the clean-stream test succeeded, and do not call the result real-time: each update covered about two months of news.

### Gate in the live stream (added 2026-12-12; status in `docs/GateStream_Results.md`)

- **MEASURED, toy model and synthetic data only:** a real Kafka broker with the repository's own producer, trainer (gate inside) and inference server, and a client asking throughout: 10 of 10 delivery checks passed (every served version was the base or an approved one, no refused version reached the topic or a client, server adapter digest equals the registry digest), and the run agreed with the in-process run of the same seed on all 120 gate decisions and all 124 candidate adapters. This proves the plumbing. It says nothing about HuffPost, Qwen or how much accuracy the gate protects.
- **MEASURED (2026-12-13, Colab L4, HuffPost 2012 to 2017, Qwen2.5-0.5B + LoRA, 3 seeds, in-process, not Kafka):** the drift is real (a model never updated falls from 79.8% to 46.5%), and the gate blocked every injected harmful update (0 of 19 promoted by the anchor and two-set arms against 14 of 14 with no gate). But it also refused 13 of 14 good updates, so those arms served an early version (67.1 to 67.2%), and **all three pre-registered hypotheses do not hold**: the two-set gate made exactly the same decisions as the anchor-only gate, and it trailed the no-gate arm by 2.5 to 3.4 points outside the damaged spans. The exploratory fresh-only arm served the best accuracy (70.4 to 72.1%). Details and limits: `docs/GateStream_Results.md`.
- **MEASURED (2026-12-13, Colab L4, seed 42):** arm C on HuffPost through a real Kafka broker: 10 of 10 delivery checks passed, 2105 answers with no failure, every served version was the base or an approved one, and all 120 gate decisions matched the in-process run. The result is the same: one approved version, 13 of 14 good updates refused. Two exploratory looser-anchor arms (margin 0.05 and 0.10) decided exactly like arm C, so the anchor margin is not the cause; the refused good candidates were 8 to 18 points worse on the 2012 to 2013 anchor and 5 to 14 points better on current data (one seed, interpretation). Say "the gate keeps injected damage out, at a large cost in freshness on strongly drifting data", not "the two-set gate improves accuracy".
- **MEASURED (2026-12-13, Colab L4, confirmation run, seed 45 only; the budget rule stopped it before seeds 46 and 47):** the pre-registered fix, a moving "recent past" anchor, did NOT succeed: it still refused 12 of 14 good updates and served 67.7%, against 64.9% for the fixed anchor and 72.6% for fresh-only; H4, H5 and H6 do not hold (`docs/GateStream_Results.md`). Fresh-only was the best arm in both experiments.
- A bug found on the way: `trainer.py` on `main` could not publish a protocol v2 adapter after 2026-10-15 (`import hashlib` was removed); fixed with round-trip tests. No Kafka run made on `main` after that date can have pushed an adapter.

### Mention only with the caveat attached

- Alpaca (Qwen2.5-0.5B): held-out loss 1.376 (mean of 3 seeds) against 1.551 untuned, **but a judge model preferred the untuned answers** (80 to 54, above). Lower loss shows the model learnt the dataset's wording, not that its answers are better. Quote Alpaca only as "the pipeline also runs instruction tuning, and my judge test showed lower loss did not mean better answers".
- Response-only output layer: 19% less peak memory and 31% more tokens/s, measured once, on CPU, DistilGPT-2, invented data (§6). It did not engage in the T4 speed comparison.

### Do not claim

- **Faster or lighter than the Hugging Face Trainer.** The margins are a few percent on two small models, over 60 steps.
- **Fine-tuning improves GSM8K, against any baseline.** Tuned 0.364 (3 seeds) against 4-shot is a mean gain of +0.021, each single-seed interval including zero, and the untuned model without examples scores 0.357 on the same rows. The larger models show no gain either (L4, 2026-12-24, one seed, scored again from the saved outputs): Qwen2.5-1.5B tuned 0.570 / untuned 0.630 / 4-shot 0.607 (n=300); Qwen2.5-3B QLoRA 0.660 / 0.670 / 0.770 (n=200).
- **"+29", "+48" or "+59.5 points on GSM8K".** These compared with an untuned score of 5-9% that was a scoring mistake: the untuned model gives its answer in words and then invents another question, and the scorer read a number from the invented one. Corrected on 2026-12-24 (scorer version 3, `reports/ledger/corrections.jsonl`); tuned and 4-shot scores did not change.
- **Fine-tuning a language model is better than a simple classifier on IMDb.** It is not measurably better (test 2a, above).
- IMDb "0% to 92%" (the base never answers in the expected format) or the 0.929 learning-rate variant (picked on the test rows).
- Any serving speed or QPS figure; vLLM, llama.cpp, TensorRT-LLM or Triton performance; 7B training; Apple-silicon support. None has a valid run on real hardware (the one PEFT load test was flawed). The only latency that may be quoted is the Kafka delivery time above, with "on one machine".
- An accurate memory estimator on GPUs: the static estimate was 1.5 to 2.9 times too high on the first T4 runs, and after calibration it still missed held-out configurations by a median 26%, sometimes too low.
- Any v1 headline number, any Kafka/streaming performance figure, or production use.

### Material for behavioural stories (facts, with where to check them)

- **Results that were not real.** A review of v1 found suites that produced "passing" numbers without running a model; v2 makes every number measured or explicitly `not_run`, with a lint to keep it that way (§1.1).
- **A quiet bug behind a headline number.** Evaluation truncated long reviews from the wrong end; reproducing the old score exactly proved the cause (§1.4).
- **A safety feature that was too strict.** The first real gate run refused all damaged updates, and all clean ones too. Per-example scores were then recorded, margins compared, one margin fixed in advance and confirmed on fresh training data (§4.16).
- **A negative result, then a fix.** The first speed comparison showed the project's trainer 10% slower and using 10% more memory on Qwen2.5-0.5B. The suspected cause (no autocast) was tested as a controlled third variant rather than assumed, it closed the gap, and it became the default, with the cost on GPT-2 medium stated (§4.16).
- **A fair baseline changed a conclusion.** Adding few-shot prompting of the untuned model removed most of the apparent GSM8K gain (§4.16).

---

## 1. Problems in v1, and what v2 does about each

Evidence for every row is in `docs/SystemReview/02_Code_Architecture_and_Evaluation_Review.md`. "Fix" says what exists now; "Status" says whether it was verified.

### 1.1 Critical: results that were not measured

| # | v1 problem | Why it matters | v2 fix | Status |
|---|---|---|---|---|
| F1 | `rescore_run.py` wrote synthetic predictions that hit 82.65% whenever a checkpoint failed to load (`except Exception: pass`). | The "reproduce 3,306/4,000" gate passed by construction. | Rewritten: a checkpoint that cannot be scored is `status: error` with the reason, leaves no predictions file and no metric. The gate compares against the original CSV and reports `passed / failed / not_evaluated`. | TESTED; ran for real (§1.4) |
| F2 | The real rescore path right-truncated at 256 tokens while training left-truncated at 512, cutting off the `Sentiment:` cue on long reviews. | It could not reproduce training on long inputs. | Prompts go through the same `TemplateEngine` as training. | TESTED |
| F3 | `streaming_quality.py` computed accuracy as a formula of the step number; never loaded a model or touched Kafka. | The "Kafka parity" pass was satisfied by a constant. | Now only scores saved checkpoints on a fixed pool with real predictions and CIs (or `not_run`). It does not train, does not touch Kafka and says so; a Kafka claim needs the trainer's own log. Prequential (test-then-train) accuracy is NOT implemented. | TESTED; real run NOT RUN |
| F4 | `ablation.py` drew all four arms from hand-set random distributions. | Any "masking helps by X" claim restated the author's guess. | Each arm trains a real LoRA adapter and is scored on held-out rows (response-only loss, no-clip, right-truncation arms); with no data the suite is `not_run`. `tests/test_ablation.py` checks arms are deterministic and really train, and that a failure is reported rather than replaced. | TESTED; real ablation NOT RUN |
| F5 | The continual suite fed ADWIN a scripted curve. | The drift-delay metric measured the detector on a script. | `benchmarks/drift_stream.py` feeds ADWIN real correct/incorrect outcomes from a model stream; no model, no number. | TESTED; real drift run NOT RUN |
| F6/F7 | `claims.py` hardcoded every DS "PASS" value and printed invented text ("40.0m to 3.5m", "0.00s (p95, n=0)"). | The "authoritative" ledger was not data-driven. | `claims.py` reads summary files only; a value without provenance is `UNVERIFIED`, a missing file is `NOT RUN` with no number. | MEASURED (§1.4) |
| F8 | The ledger attached the *accuracy* Wilson interval to MCC. | Wrong statistic on a headline. | Separate bootstrap CI for MCC. | TESTED |

**Prevention.** `infinitune/provenance.py` makes `status` one of `ok | error | not_run` and attaches `code_sha`, `config_hash`, `dataset_sha`, `model_revision`, `seed`, `hardware`. `tools/lint_fabrication.py` (run in CI and as a test) rejects broad swallowed exceptions, result constants and random-draw "results"; each exemption is listed with a reason in `tools/fabrication_allowlist.json`. Summaries over 20 KB are refused.

### 1.2 Architecture and engineering problems

| ID | v1 problem | v2 response | Status |
|---|---|---|---|
| A2 | `kafka-python==2.0.2` does not import on Python 3.12+. | `kafka-python>=2.1,<4`; Python 3.11+ only; `pyproject.toml` with extras. The older colab-requirements test was updated to the new range. | MEASURED: full suite collects and runs on Python 3.13 |
| A3 | No promotion gate; the trainer pushed whatever it had every 60 s. | `infinitune/eval/gate.py` (paired bootstrap + exact McNemar + guard metrics + regression budget) and a `ModelRegistry` with promote/rollback. | TESTED, and measured on real fine-tunes through `run_cycle` (§4.16). Now also wired into the Kafka trainer's live loop (two-set gate, approval inside the v2 manifest, optional `kafka.require_gate`): TESTED, and MEASURED on a toy model through a real broker; the HuffPost/Qwen experiment is MEASURED in-process (damage blocked, but good updates refused too and H1, H2, H3 do not hold); the HuffPost run through a broker is MEASURED for seed 42 (delivery checks pass; same decisions as in-process); the confirmation run with a moving anchor (pre-registered fix, new seed 45 only, the budget rule stopped it before seeds 46 and 47) is MEASURED and did NOT succeed: the moving anchor still refused 12 of 14 good updates (served 67.7% vs 64.9% for the fixed anchor and 72.6% for fresh-only) (`docs/GateStream_Results.md`) |
| A4 | Serving could not batch. | `infinitune/serve`: micro-batcher, per-adapter grouping, OpenAI-compatible API. | TESTED; throughput gain NOT MEASURED |
| A5 | No crash recovery (no optimizer/offset state; auto-commit). | Run store state machine with resume-needs-checkpoint rule, torn-line-safe event log, `recover()` marks dead runs `stopped`. | TESTED; Kafka offset-in-checkpoint NOT IMPLEMENTED |
| A6 | Weight frames unauthenticated by default. | Adapters move as **bundles** with a SHA-256 manifest verified before load; Kafka path unchanged. | TESTED |
| A7 | `/generate` unbounded, no auth. | Serving: token cap, queue limit (429), optional bearer key (constant-time compare), no tracebacks. | TESTED |
| A8 | No chat templates. | `TemplateEngine` (§4.4). | TESTED on 5 real tokenizers |
| A9 | `nf4` advertised, not implemented. | The fit checker models it (0.516 bytes/param) and refuses it on CPU/XPU with no fake fix; actual QLoRA **training** is NOT IMPLEMENTED. | ESTIMATED |
| A14 | No config schema; typos silently ignored. | Typed pydantic config v2, `extra=forbid`, "did you mean", v1→v2 migration, source tracking. | TESTED |
| A16 | Unpinned requirements; unused deps. | `pyproject.toml` with extras. | — |
| A17 | `.pyc` files committed. | Removed; `.gitignore` updated. | — |
| A18 | A test needed a git-ignored laptop file. | Hermetic fixtures. | TESTED |

### 1.3 Problems v1 had that were not in the review and surfaced during implementation

These came from running real tokenizers and real Hub configs, not from reading code.

1. **Chat templates disagree about system prompts.** Mistral v0.3 places the system text in the *last* user turn, so a conversation prefix renders differently from the full conversation. Found with the golden tests; fixed by the `merge_system` property (fold system into the first user turn whenever a template rejects the role or is not prefix-consistent).
2. **Phi-3 appends `<|endoftext|>` after the assistant turn**, which broke the prefix-consistency check that finds assistant spans. Fixed by locating spans with generation markers, then a prefix-diff, then a positional content search.
3. **A trailing special token leaked into the trained set**: with the overlap `<|endoftext|>`/`<|user|>`, `<|user|>` ended up *supervised*. Fixed by whole-token trimming of the marker overlap.
4. **bf16 is not always fast.** On a CPU where bf16 is more than 2× slower than fp32, the advisor now picks fp32; on a GPU without bf16 it picks fp16.
5. **A "won't run" backend was reported as "runs".** nf4 on CPU produced `RUNS` because memory fit. Backend blockers now force `WONT_RUN`.
6. **Fixes that save nothing were suggested** (dropout, micro-batch 1). A fix is now skipped unless it saves ≥ 5% of peak.
7. **Probing took 15 s for bf16 on CPU.** The probe is time-bounded.
8. **Windows quirks**: heredocs turn `\n` in written strings into real newlines; `Path.write_text` converts `\n` to `\r\n`. Code that writes event logs uses `newline="\n"`.
9. **Starlette's `TestClient` buffers whole responses**, so SSE is tested against a real uvicorn server on a free port.

### 1.4 What the real re-score of run10 showed

The v1 headline (82.65%, 3,306/4,000, DistilGPT-2 + LoRA r16 on IMDb) came from `output/imdb/outputs/run10/offline_metrics.csv`. v2 re-scored the saved checkpoints on 4,000 IMDb test rows with the training-identical prompt path (`benchmarks/rescore_run.py`, outputs in `reports/rescore/`, per-example predictions with raw generations in `reports/rescore/predictions/`).

| Checkpoint | v1 CSV accuracy | Re-scored accuracy (Wilson 95%) | Off-format rate |
|---|---|---|---|
| step 0 (base) | 0.000 | 0.000 [0.000, 0.001] | 1.000 |
| step 600 | 0.8245 | **0.8992** [0.8895, 0.9082] | 0.000 |
| final (step 1563) | 0.8265 | **0.9055** [0.8960, 0.9142], MCC 0.8115 | 0.000 |

MEASURED on CPU, torch 2.9, Python 3.13, seed 42. **The reproduction gate failed** (|Δ| = 0.0747 at step 600). The re-scored numbers are real model outputs (the predictions file shows the raw generation for every row), but:

- They do **not** reproduce the v1 CSV, and the cause is now **found and reproduced exactly** (2026-12-04, `benchmarks/run10_truncation_check.py` → `reports/measured/run10_truncation_check.json`, MEASURED on CPU). v1's online evaluator tokenised prompts with the tokenizer's default **right** truncation at `max_seq_length` 512, while training (and this re-score) truncate the prompt from the **left** so the trailing `Sentiment:` cue survives. In the 4,000-row pool, **480 rows (12%) have prompts longer than 512 tokens**; with right truncation the cue is cut off and the model's output is off-format (345 of those 480 rows) or wrong. Replaying only those 480 rows with right truncation on the same final adapter (all other rows unchanged, since truncation does not touch them) gives **accuracy on the long rows 21.0% (vs 86.9% with the cue kept) and overall accuracy 0.8265, identical to v1's CSV figure** (3,306/4,000). So the v1 headline understated this adapter by about 7.9 points on this pool, and the loss was concentrated in long inputs rather than in the model. Limits: one adapter, one pool, one seed; this shows the gap is explained by truncation, not that no other difference exists. The original evaluator's own outputs were not available to compare row by row.
- The off-format rate is 0.0 here. The v1 review inferred 8–11% from the stored F1; that is consistent with the truncation finding above (the original evaluator did produce off-format answers, on the long rows), though the exact rate was not re-derived.
- **Fix applied to v1's evaluators (a change to v1 files, the only one):** `utils/eval_metrics_train.py` and `utils/eval_qualitative.py` now set `truncation_side = "left"` around generation and restore it afterwards (`tests/test_v1_eval_truncation.py` fails without the change). Any earlier v1 number on inputs longer than `max_seq_length` (long IMDb reviews, long dialogue) was computed with the cue cut off and is a lower bound; numbers on short-input tasks are unaffected. The fixed evaluators were **not** re-run end to end on run10 (§13 step 3).
- The AAUC the ledger computes (0.7285 trapezoidal over only three checkpoints) is **not comparable** with v1's 0.7902 (33 checkpoints). The regenerated `CLAIMS.md` marks DS-3 AAUC as FAIL against its 0.78 threshold for that reason and MCC as PASS (0.8115 ≥ 0.68). Treat both as "three checkpoints scored", not as a final statement.
- This is one seed, one model, no Kafka. It supports "the saved adapters do much better than v1's CSV says on this pool", not any claim about streaming.

`reports/claims/CLAIMS.md` was regenerated from files on disk: DS-3 rows come from the re-score; **every other row is NOT RUN** (SDE-1…6, DS-1, DS-2, DS-5) because those suites have never been executed with real models.

---

## 2. What the system is for

A person (or team) with a small-to-mid decoder-only model and their own data wants to:

1. Point the system at data in whatever shape it is in, and be told what it found and what is wrong with it.
2. Know **before downloading or training** whether the job fits their machine and what to change if it does not.
3. Train a LoRA adapter, evaluate it with metrics that fit the task, compare it honestly against a baseline, and **promote only a winner**.
4. Serve the promoted adapter (and a canary) over an OpenAI-compatible API, export it with a verifiable manifest, and collect feedback to train the next version.

Scope today: decoder-only text models, LoRA adapters, single user on a local machine, no telemetry. The Kafka streaming path from v1 is untouched and remains optional. Mixture-of-experts and encoder-decoder models are rejected by the fit checker (with a message) rather than guessed at.

---

## 3. Architecture

```
          ┌────────────┐   ┌────────────┐
 CLI ───▶ │  library   │ ◀─│  service   │◀── Web UI (static, CSP-locked)
          │ functions  │   │ FastAPI    │    loopback + token
          └─────┬──────┘   └─────┬──────┘
   ┌───────┬────┴─────┬──────────┴───┬───────────┬──────────┐
   ▼       ▼          ▼              ▼           ▼          ▼
 data/   config/    fit/          eval/       train/     export/ ── serve/ ── feedback/
 layer   typed v2   doctor,      planner,    lm_head,    bundle,    micro-     events,
 DLQ,    resolve,   estimator,   metrics,    objectives, compat,    batcher,   review,
 detect, migrate    advisor      gate,       runtime     card       router,    triggers
 normalize,                      stats                              PEFT/API
 templates,                                    ▲
 splits, privacy                               │
                         store/ (SQLite + run dirs + JSONL events + SSE)
                         provenance.py (status, hashes, hardware on every number)
```

Design rules that shaped it:

- **One implementation per decision.** The CLI, the HTTP service and the UI call the same library function. The template engine used to build training labels is the one used to render evaluation and serving prompts.
- **Fail closed, and say why.** An unreadable file, an unknown format, an unsafe config or an unverifiable adapter yields a structured error naming the cause and the fix, never a silent default.
- **Data over code for policy.** Eval metrics, advisor rules, hardware, models and dataset formats are YAML catalogs (`infinitune/catalogs/`) read at runtime and validated in tests; the advisor's rule conditions are *evaluated*, not hard-coded.
- **Security by default.** Loopback only, per-launch token, no remote execution (§9).

Code size: 8,759 lines across `infinitune/` (Python + YAML), 60 test files.

---

## 4. Components

### 4.1 `infinitune/provenance.py` and `eval/stats.py` — trust layer

- `Provenance` records code SHA (`+dirty` when the tree has changes), config hash, dataset SHA-256, model revision, seed, hardware (CPU count, RAM, torch version, CUDA/MPS), metric version.
- `write_summary` refuses unknown statuses, summaries over 20 KB, and `ok` without provenance. `require_provenance` makes claims code ignore values that lack it.
- `stats`: Wilson interval, paired bootstrap, exact McNemar, MCC/F1 helpers, bootstrap CIs.
- **Why:** v1's core failure was numbers with no origin. This is the cheapest control that makes the failure impossible to repeat quietly.
- **Alternative considered:** trust-by-review only. Rejected: v1 shows reviewers do not catch it.

### 4.2 `infinitune/data/` — the data layer

Purpose: accept inconsistent real-world data without guessing silently.

| Module | What it does |
|---|---|
| `sources.py` | Reads JSONL, JSON (array, wrapped array, or JSON Lines saved as .json), CSV/TSV (delimiter sniffed, duplicate/empty headers made unique, ragged rows repaired or rejected), Parquet, TXT, folders, and Hub datasets. Decodes by BOM, then UTF-8, then a **reported** cp1252 fallback; removes and counts NUL bytes and lone surrogates; refuses very large JSON arrays with a message; gives every row a stable content hash. Problems go to the DLQ instead of crashing. No gzip handling. |
| `dlq.py` | Dead-letter queue: every rejected row is kept with a reason code. Stops the run when the rejection rate exceeds **2%** (configurable) instead of training on a mutilated dataset. Reports `seen`, `rejected`, `rejection_rate`, `by_reason`, `examples`. |
| `detect.py` | Scores column names and value shapes against `dataset_formats.yaml` and returns `ok | ask | unsupported | empty` **with evidence**. If two canonical shapes tie, it returns `ask` with the question to put to the user; it never picks silently. |
| `normalize.py` | Maps detected shapes to canonical types: chat messages (OpenAI, ShareGPT `from/value`, Alpaca, prompt/completion), classification (text + label with a label map), preference pairs, plain text. Unicode normalisation, strips control characters, rejects empty or one-sided turns, coerces label types (`"1"`, `1.0`, `True`, names). |
| `templates.py` | The **template and label-mask engine** (§4.4). |
| `splits.py` | Hash-ranked train/dev/test: a row's split depends only on (seed, content hash), so appending data never moves old rows and identical rows never straddle splits; stratified when labels exist, temporal when timestamps exist; test access is counted (`TestAccess`) and recorded in provenance; contamination checks. |
| `privacy.py` | Regex PII redaction (emails, phones, Luhn-valid cards, government-id shapes, API keys, JWTs, private IPs), per-tenant isolation, retention TTL; a Presidio hook exists but is not installed or tested here. Regex only: it will miss names and addresses. |
| `inspect.py` / `pipeline.py` / `cache.py` | Profile (lengths, label balance, duplicates, truncation share), preview with trained tokens marked, content-addressed cache. |

- **TESTED** by `test_data_layer`, `test_data_detect`, `test_data_normalize`, `test_data_sources`, `test_data_templates` and fixtures with deliberately broken inputs.
- **Limits:** detection precision on real-world data beyond the fixtures is NOT MEASURED (the plan's target was ≥ 95% on a fixture set). PII detection is regex-only. No image data.
- **`media.py` — video/audio to training text (added 2026-12-10).** `infinitune data ingest-media PATH --out data.jsonl [--mode cpt|continuation] [--engine auto|faster-whisper|transformers] [--model NAME]` finds media files, extracts 16 kHz mono audio with FFmpeg (`ffprobe` first, so a file with no audio stream is reported, not crashed on), transcribes with Whisper (faster-whisper or the transformers pipeline, whichever is installed), drops segments Whisper itself flags as unreliable (no-speech probability > 0.6, average log-probability < -1.0, compression ratio > 2.4: the thresholds Whisper's own decoder uses), optionally redacts PII, groups segments into windows and writes JSONL plus `<out>.manifest.json` (source SHA-256, durations, kept/dropped counts and reasons, engine and model). TESTED with a real FFmpeg-generated tiny clip (real probe and extraction) and a stub transcriber (`tests/test_media_ingest.py`). **A real Whisper transcription has NOT been run** (the model download is blocked in the build container); transcription quality is NOT MEASURED.

### 4.3 `infinitune/config/` — typed config v2

- `schema.py`: pydantic models with `extra="forbid"`; a typo like `trainnig` is rejected with `suggestion: training`.
- `migrate.py`: v1 YAML → v2, reporting each key moved.
- `resolve.py`: layers (defaults → recipe → file → CLI/UI overrides) with **source tracking** (`explain` shows which layer set each value) and a config hash for provenance.
- `recipes.py` + `recipes/*.yaml`: seven starting points (chat SFT, classification, continued pretraining, data-to-text, JSON extraction, preference/DPO, feedback loop).
- **Hyperparameter defaults are heuristics** from published practice (QLoRA-style learning rates, "LoRA Without Regret" guidance on rank/LR). They were **not tuned here**; each recipe's comment says so.

### 4.4 Template and mask engine (`data/templates.py`)

The single most error-prone part of LLM fine-tuning is "what exactly did we compute loss on, and is serving formatting prompts the same way?" One engine answers both.

- Renders messages with the tokenizer's own chat template (sandboxed Jinja), or a documented plain format when there is none.
- Finds assistant spans, in order of preference: `{% generation %}` markers → prefix-diff (render the conversation up to each assistant turn) → positional content search. The result is verified by decoding.
- `merge_system`, `supports_system`, whole-token trimming of overlapping special tokens, left-prompt truncation that always keeps the label.
- `template_hash` covers template text, BOS/EOS, masking, truncation side, system prompt. Adapter manifests record it; serving refuses a mismatch (`TemplateMismatch`).
- **TESTED** with 5 real tokenizer families in `tests/test_templates_golden.py` (needs network on first run; they passed here) plus synthetic tests. Two real bugs were found this way (§1.3).
- **Not covered:** Gemma (gated; not available when tested); tool-call/function templates; multi-modal templates.

### 4.5 `infinitune/train/`

- `lm_head.py` **response-only lm_head**: for short answers and labels, the vocabulary projection is applied only at positions that carry a label. TESTED: loss and gradients match the full path to 1e-5. **Gains measured once, on CPU with DistilGPT-2 (§6); not measured on a GPU or a larger model** (the plan estimated ~3 GB less peak memory on Qwen2.5-0.5B at run10 settings, which was never measured).
- `objectives.py` natively implements **sft, cpt, dpo, orpo, kto** (sequence-level log-probs with masks, reference log-probs computed with the adapter disabled). **Classification-head training is NOT IMPLEMENTED.** TRL is installed but deliberately not used (see §7). GRPO is NOT IMPLEMENTED.
- `runtime.py` runtime guards: auto micro-batch back-off on OOM, swap-use watch (warns and pauses when the OS starts swapping), sleep inhibitor on Windows/macOS so a laptop does not suspend mid-run, step-time/ETA tracking. TESTED with simulated conditions; not exercised on real memory pressure.
- **`executor.py` runs a registered run for real** (added late; 8 tests): read rows → detect → normalize (DLQ stop rule) → hash-ranked splits → tokenizer/model → LoRA (GPT-2's Conv1D layers handled) → shared template engine → objective → AdamW loop with warm-up/cosine schedule, gradient accumulation, OOM back-off, swap watch, sleep inhibitor, step-level heartbeats, checkpoints every N steps and `final`, dev loss, a stop request that saves a checkpoint and ends `stopped`, and a `summary.json` with measured step time, tokens/s, peak memory and provenance. Failures end `failed` with the reason. It supports objectives **sft, cpt, classification, dpo, orpo, kto** on fp32/bf16/fp16 (cpu/cuda/mps code paths; CPU fp32 and fp16 on a Colab T4 have run (§4.16), bf16 and mps have not; dpo/orpo/kto ran 6 steps each on invented pairs, which shows the loop works and says nothing about quality); **nf4/int8 training, multi-process and multi-GPU are refused with a message**. `POST /api/runs` with `"execute": true` starts it in a background thread, one run at a time; without it the run stays `queued`. **Resume works** (`resume=True`): checkpoints store the adapter plus optimizer, scheduler, RNG state and data order; a test stops a 16-step run at step 8, resumes it, and gets the same adapter weights (max difference < 1e-5, CPU) as an uninterrupted run. Only CPU was tested; a crash in the middle of writing a checkpoint is not tested.

### 4.6 `infinitune/fit/` — will it run, and what to change

This is the component that answers "before I download 16 GB, can my laptop do it?".

- **`doctor.py`** measures the machine: device(s), RAM/VRAM, free disk, which dtypes actually work (it *tries* bf16/fp16 rather than trusting flags), a time-bounded matmul TFLOPS probe and memory bandwidth. Falls back to the hardware catalog for what-if machines (T4, 24 GB, 80 GB, M4…).
- **`estimator.py`** memory model: `peak ≈ 1.10 × (W + S + A + G) + overhead`, where W = base weights (bytes per param by dtype: fp32 4, bf16/fp16 2, nf4 0.516, mlx4 0.5625), S = LoRA parameters + optimizer state, A = activations (with/without gradient checkpointing), G = gradients; overhead 0.6 GB CUDA / 0.3 GB CPU. Also logits memory, FLOPs/token, ETA, and disk estimate. Architectures come from the Hub `config.json` (MoE and encoder-decoder rejected) or the catalog.
- **`advisor.py`** produces `Advice`: verdict (**RUNS** ≤ 75% of memory, **TIGHT** 75–95%, **WON'T RUN** > 95%; an ETA beyond the budget downgrades RUNS to TIGHT), the biggest consumer, **ranked fixes simulated cumulatively** (each fix is applied to the estimate; fixes saving under 5% are dropped), and **system vs config bottlenecks** evaluated from `advisor_rules.yaml`. Honest edges: nf4 on CPU/XPU is a blocker with no fake fix; bf16 on unsupported hardware falls back to fp16/fp32.
- **`check.py` / `recommend.py`**: one entry point for CLI/API; "recommend for me" picks the largest catalog model that is RUNS.
- **Probe + calibration (`probe.py`, `probe_worker.py`, 3 tests).** `probe(config)` runs a few REAL steps in a child process (so the OS peak is that run's), compares the peak working set with the static estimate for the same settings, appends the pair to a calibration log, and fits `Calibration` (median ratio) per machine key. A failed probe returns `status: error` with the reason and no number. Verdicts use `source: static_estimate` until a calibration is passed to `advise(..., calibration=)`; the advisor loads the log through `run_check` (next bullet).
- **Validation done:** 33 unit tests; catalog parameter counts checked against Hub `config.json` for 9 of 10 models (**MEASURED, 2026-12-02**; `Llama-3.1-8B` is gated and **UNVERIFIED**); distilgpt2's computed parameter count is 1.1% off the real checkpoint (biases and learned positions), so the test tolerance is 2%.
- **First real validation (MEASURED, CPU, distilgpt2 fp32, batch 8, seq 128, 5 steps; `reports/measured/probe_distilgpt2.json`, log in `reports/measured/calibration_log.jsonl`):** with the data profile supplied (so response lengths are known), the static estimate was **1.18 GB vs 1.33 GB measured with the response-only head (estimate 11% LOW, i.e. optimistic)** and **1.85 GB vs 1.66 GB with full logits (estimate 11% high)**. An earlier probe without the profile over-predicted the response-only case by 40%. Two points on one small model on one CPU: this does **not** establish the ≤ 15% median-error target, and the optimistic miss is the dangerous direction (a likely cause, not verified: the CPU process baseline of torch + transformers is larger than the 0.3 GB the estimator adds for overhead). Nothing is known for GPUs, a Mac or larger models.
- **Second validation after the padded-length fix (MEASURED, CPU fp32, batch 8, seq cap 128, 3 steps; `benchmarks/probe_estimate.py` → `reports/measured/probe_estimate.json`; the pre-fix run is kept as `probe_estimate_before_padded_seq.json`).** The first version of the memory model sized activations and logits at the *configured* sequence length, but batches pad only to their longest row. That made every estimate too high (12–38% above measured over 3 models × 2 loss paths; median error 31.9%). `Settings.padded_seq`/`mem_seq` now use the padded batch length from the data profile, and the CPU overhead constant moved from 0.30 to 0.45 GB (measured resident size after importing torch/transformers/peft was 0.39 GB). After the change, over the same 6 cases the estimate ranged from **9% below to 8% above** the measured peak, **median absolute error 3.3%**. Caveats that matter: (a) the fix was diagnosed on this same data, so these 6 points are **not an independent validation**; (b) one CPU, fp32 only, models of 82M–494M parameters, 3 steps each; (c) the 9%-low case (distilgpt2, response-only head) is the optimistic direction, so the TIGHT band (75–95%) is what protects users, and the verdict still says `source: static_estimate` until a calibration log exists; (d) no GPU, no bf16/nf4, no larger model, no Mac. The ≤15% median-error target is **met on this machine's sample, not established in general**.
- **Calibration is now used.** `run_check` loads the calibration log for this machine's key (device, cores, RAM; a what-if machine never inherits it), passes it to the advisor, marks the verdict `calibrated` and adds a note with n and the median error. `infinitune probe CONFIG` runs the probe from the CLI and logs it (default `~/.infinitune/calibration.jsonl`, override with `INFINITUNE_CALIBRATION_LOG`). The UI Configure page has a probe button that runs the probe as a background job (`POST /api/probe`, poll `GET /api/jobs/{id}`; one heavy job at a time, a second start gets 409 `busy`). TESTED with a real 2-step probe on distilgpt2.
- **Validation NOT done beyond that:** no GPU/Mac peaks, no larger model. The M4 7B 4-bit figure is 8.5 GB here (MLX group-scale overhead) versus 8.2 in the reference doc; neither was measured on a Mac.

### 4.7 `infinitune/eval/` — task-aware evaluation

- **`planner.py`** profiles the task (output kind: closed label, short text, JSON, long text, preference…) and selects from `eval_registry.yaml` the metrics that apply, hides irrelevant ones **with a reason** (no BLEU on a sentiment label), picks **one primary metric** for decisions, and requires a baseline. Conditions in the registry are evaluated by a **safe AST evaluator** (names, comparisons, boolean ops, `+ - * /`; no calls, no attribute access). Unmeasured booleans must be defaulted to False because a bare unknown name evaluates as a truthy string — a known sharp edge, tested.
- **`metrics.py`** implements **all 49** metrics in the registry (MEASURED by counting `IMPLEMENTED` against `eval_registry.yaml`; 26 in `metrics.py`, 23 in `_metrics_extra.py`). Core: accuracy, balanced accuracy, macro-F1, per-class F1, MCC, confusion matrix, AUROC, ECE, exact match, token F1, forced-choice accuracy, format-valid, JSON-valid, hamming loss, subset accuracy, MAE, Spearman, within-1, numeric-answer accuracy, perplexity, held-out loss, bits-per-byte, length stats, repetition rate, stop rate, preference accuracy. Added: schema_valid_rate, field_f1, ROUGE-L, BLEU, chrF, slot_fact_recall, contradiction_rate, refusal_rate, reward_margin, prequential_accuracy, plateau_detector, forgetting_matrix, drift_recovery, freshness_latency, gate_decisions, train_tokens_per_s, peak_memory, ttft_itl_latency, pass_at_k, judge pairwise/rubric, anchor_regression, bertscore. Each returns a result with a CI where the registry declares one, or `not_run` naming the missing input. **Honest limits:** BLEU and chrF are this repository's own implementations; **cross-checked against sacreBLEU 2.6.0 (MEASURED, `benchmarks/crosscheck_text_metrics.py` → `reports/measured/text_metric_crosscheck.json`)**: on 400 real IMDb sentences at five perturbation strengths, corpus BLEU and chrF were identical to sacreBLEU's (to the printed precision) and the worst single-pair difference was 0.0; a small pinned test (`importorskip`) repeats this when sacreBLEU is installed. Scope: default sacreBLEU settings (13a tokenisation, exp smoothing, chrF order 6, beta 2), English text; other tokenisers/languages not checked; `pass_at_k`, the judge metrics and `anchor_regression` **aggregate results the caller supplies** (nothing here executes generated code, calls a judge model, or ships an anchor set; `anchor_regression` returns `not_run` without one); the contradiction detector only compares numeric slots; **BERTScore** is greedy cosine matching of token embeddings (no idf, no baseline rescaling) over an encoder the caller installs with `configure_bertscore(hf_token_encoder("<model>"))`; with no encoder it returns `not_run` and nothing is downloaded implicitly. TESTED with a toy encoder (exact values) and a real 22M-parameter encoder. **Cross-checked against `bert-score` 0.3.12 (MEASURED, distilbert-base-uncased layer 5, 60 sentence pairs at two perturbation strengths): difference 1e-8 to 5e-8.** An earlier version that dropped the special tokens differed by 0.002–0.008; the package keeps [CLS]/[SEP] as match candidates without weighting them, and `hf_token_encoder` now does the same (`match_special=True`). Only that encoder and layer were compared; idf weighting and baseline rescaling are not implemented.
- **`gate.py`** decides promotion: one-sided paired bootstrap on identical example IDs, exact McNemar for 0/1 scores, and per-metric guardrail tolerances (an unmeasured guardrail cannot be waived). A candidate must beat the baseline by more than noise or it is not promoted. `ModelRegistry` keeps versions with promote/rollback.
- **Why not leave evaluation to a library (lm-eval-harness etc.)?** They score fixed benchmarks; the gap here is *choosing metrics from the task and refusing weak evidence*. The planner can still call a library metric later.
- The gate is **TESTED on synthetic outcomes** and now **on a live loop** (§4.14): a label-flip scenario was run end to end on CPU and the gate refused the poisoned candidate (`reports/measured/gate_safety.json`). That task is trivially easy (candidate accuracy 1.0 vs 0.0, so the confidence interval has zero width). Small-margin behaviour was measured by **simulation** of the gate's statistics (§4.14): false-promote ≤ ~5%, low power at small n. It has since been measured on real fine-tunes (gate study, §4.16).

### 4.8 `infinitune/store/` — run store and events

SQLite index + one directory per run: `config.resolved.yaml`, `manifest.json`, `events.jsonl`, `checkpoints/`, `evals/`, `logs/`. A state machine (`created → validating → fit_check → queued → running ↔ paused → finishing → completed|failed|stopped`) rejects illegal moves; resume from `failed` requires a checkpoint. The event log is append-only JSONL with monotonic ids that survives a torn final line; an in-process `EventBus` fans out to subscribers with bounded queues (a slow subscriber loses old events, never blocks training); SSE replays from `Last-Event-ID`. `scrub()` masks secret-looking keys before anything is written; a test confirms secrets never reach disk. Run ids cannot traverse paths. `reindex()` rebuilds the DB from directories.

### 4.9 `infinitune/service/` and the UI

- FastAPI app. Endpoints: health, machine, config resolve/schema, data upload/profile (optional `sample`), fit check, eval plan, runs (create/list/show/stop/events), catalog; plus `POST /api/probe`, `POST /api/cycles`, `GET /api/jobs/{id}` (background jobs, one heavy job at a time), `/api/registry` (+ `promote` requiring a reason, `rollback`), `POST /api/feedback` and `GET /api/feedback/{tenant}`, `/api/playground/config` and `POST /api/playground` (proxy; loopback `http` targets only, so the UI cannot be used to reach other hosts).
- **Security:** loopback bind only (`--allow-remote` is an explicit flag), per-launch random token accepted as header, Bearer, or HttpOnly + SameSite=Strict cookie (a `?token=` link sets the cookie and redirects), `Host` allow-list (DNS-rebinding defence), `Origin` check on mutating requests (cross-origin refused even with a valid token), body size caps, streamed uploads with a size cap that cleans up partial files, safe filenames, strict CSP (`script-src 'self'`, no inline scripts), structured errors without tracebacks. TESTED (15 tests; SSE tested against a live server).
- **UI:** a static page set (`index.html`, `app.css`, `app.js`, `pages.js`; no inline script, values written with `textContent` only, TESTED by a static check and a browser smoke test that found and fixed two rendering bugs). Pages: Check (config + fit panel), Data (profile with a sample showing how columns were read), Configure (validate, metric plan, probe and cycle buttons), Registry (versions, history, manual promote/rollback requiring a reason), Playground (loopback proxy to a serving URL), Feedback, notifications, the run list, and the **Results dashboard** at `/results` (§4.17; linked from the header). **Not built:** a Data-studio editor, remote/Colab UI.
- Results endpoints (same token, Host, Origin and CSP rules): `GET /api/results` (the data bundle, rebuilt only when a result file's size or modification time changed), `GET /api/results/fingerprint` (polled by the page every 4 s for live reload), `POST /api/results/upload?filename=` (zip, csv, tsv, json, jsonl, xlsx, parquet or a `results_registry.yaml`; streamed with the size cap into `<root>/results_uploads/`), `POST /api/results/folder` (add a folder or file on this computer; `replace: true` to replace), `POST /api/results/reset` (forget uploads). TESTED (`tests/test_results_dashboard.py`).

### 4.10 `infinitune/export/`

- `adapter.py`: `export_adapter` copies weights + config and writes `manifest.json` (base model, revision, template hash, rank, targets, per-file SHA-256, config with secrets scrubbed, metrics, provenance, licenses). Pickle (`.bin`) weights are flagged. `verify_adapter` returns problems for a missing file, a digest mismatch or an unknown format version. `ollama_modelfile` renders text. `push_to_hub` is **dry-run by default**, requires `confirm=True` to act, and **was never executed**.
- `compat.py`: `check_adapter_compat` refuses base-model mismatch, rank above the engine limit, unsupported target modules, template-hash mismatch and pickle weights; revision problems are warnings.
- `card.py`: renders a model card and screens dataset/model licenses (flags non-commercial or unknown).
- `merged.py`: `export_merged` verifies the bundle, loads the base model, merges the adapter and writes a plain `model.safetensors` plus `merge_manifest.json` (file digests, template hash), refusing a corrupt bundle, a base-model mismatch or an occupied target; **TESTED on a real distilgpt2 LoRA with a non-zero B matrix** (max logit difference vs the adapter model < 1e-3, merged model has no LoRA parameters). `gguf_plan` / `run_gguf` produce a GGUF only if llama.cpp's converter is found (`LLAMA_CPP_DIR`); otherwise the result is `not_run` with the reason, and a converter that exits 0 without writing a file is reported as an error. **GGUF conversion itself was never run against real llama.cpp** (tested with stub converters). `infinitune export SOURCE --out DIR [--merged [--gguf OUTTYPE]]` exposes these.
- **NOT IMPLEMENTED:** MLX conversion and the MLX↔PEFT converter.

### 4.11 `infinitune/serve/` — serving

- `backend.py`: `ServingBackend` interface (`apply_adapter`, `generate_batch`, `stream`, `versions`, `health`). Engines differ; the control plane does not.
- `batcher.py`: `MicroBatcher` collects requests for `batch_window_ms`, runs one `generate_batch`, and returns each caller its own result. A single worker owns the backend. A failing batch fails only its requests; a full queue returns 429; `close()` drains.
- `router.py`: `AdapterRouter` chooses promoted / explicit / canary by a deterministic hash of the request key (a user does not flip between models); **shadow** mode mirrors requests to the candidate and swallows and counts its errors.
- `api.py`: `/v1/chat/completions`, `/v1/completions` (with SSE streaming), `/v1/models`, `/healthz`, `/metrics` (Prometheus text with request/error/token counters and queue/TTFT/total latency p50/p95 per adapter). Input validation returns OpenAI-shaped errors. `max_tokens` capped; optional bearer key.
- `peft_backend.py`: the reference engine (HF transformers + PEFT). Loads an adapter only after bundle-digest verification, base-model/template-hash compatibility, and an optional registry digest. Multi-adapter with an **LRU** (pinned promoted version), left-padded batches grouped per adapter and sampling settings, per-group error isolation.
- CLI: `infinitune serve BASE -a NAME=PATH [--canary NAME --canary-pct N | --shadow] [--api-key K]`; refuses a non-loopback bind without a key.
- **TESTED (15 tests):** batching, isolation, queue limits, routing determinism and canary share (17–23% accepted for a 20% setting over 4,000 keys), validation, auth, metrics, streaming, and a **real distilgpt2 PEFT adapter** (rejected on base/template mismatch and on a tampered digest; a random-init LoRA changes output vs "base"; left-padded batching gives the same greedy answer as a single request; LRU eviction).
- `remote_backends.py`: `VllmBackend` and `LlamaCppBackend` talk to a running vLLM / llama.cpp server over its OpenAI-compatible HTTP API behind the same `ServingBackend` interface. Bundle verification, digest and compatibility checks run in the control plane before anything is sent; a per-request failure fails only that request; 4xx is not retried. **TESTED against a fake HTTP server only (`tests/test_remote_backends.py`); never run against real vLLM or llama.cpp.** The `serve` CLI selects them with `--backend vllm|llamacpp --server-url … --server-model …`.
- `api.py` also accepts `POST /v1/feedback` (see §4.12).
- **Added 2026-12-10 (load testing and capacity; details in `docs/serving_load_test_and_capacity.md`).**
  - `dispatch.py`: engines that batch continuously themselves (vLLM, llama.cpp, trtllm-serve, the simulated engine) are no longer put behind `MicroBatcher`, which would hold every request until the slowest one in its batch finished (head-of-line blocking). They get `DirectDispatcher`: each request goes straight to the engine, with an in-flight limit (`--max-inflight`, default 256) that returns 429 when full. The PEFT engine keeps the micro-batcher. Streaming requests now also count against an in-flight limit and get 429 when it is full.
  - `metrics.py`: percentiles are nearest-rank (the old interpolation under-reported tails on small samples), p99 added, and a `rejected` (429) counter is exported.
  - `peft_backend.py`: **TTFT was wrong** for non-streaming PEFT requests (it was total time divided by `max_new_tokens`); it is now the time the first new token was produced, recorded by a stopping-criteria hook. Any earlier PEFT TTFT figure is invalid (none was published). `ignore_eos` in a request forces the full `max_tokens` (`min_new_tokens` in PEFT, passed through to vLLM), so a load test controls output length.
  - `sim_backend.py`: a simulated continuous-batching engine (time per step grows with the number of running sequences) for testing the load generator and the capacity model without a GPU. Its numbers are about the simulator only.
  - `loadtest.py`: an **open-loop** load generator. Requests are sent at scheduled Poisson (or uniform) arrival times whatever the server does, and latency is measured from the scheduled time, so a slow server cannot slow the client down and hide its own queueing (coordinated omission). Records per request: status (ok, 429, HTTP error, timeout, connection error), end-to-end latency, TTFT (streaming), tokens, client send lag. A level passes when p95 latency (and optionally p95 TTFT) is within the SLO, errors are within the limit and achieved throughput is at least 95% of the offered rate; if the client itself fell behind its schedule (p95 send lag above 50 ms) the level is **inconclusive**, not a pass. `sweep` runs levels upward, stops at the first failure, bisects between the last pass and the first fail, and reports the maximum QPS at the SLO (and per GPU). `infinitune loadtest URL --qps … --slo-p95-ms …` runs it against any OpenAI-compatible server.
  - `capacity.py`: a serving capacity **estimate**, not a measurement. From the model architecture and GPU (hardware catalog) it computes weights + KV-cache memory (paged blocks of 16), the largest batch that fits, a per-step decode time from memory bandwidth and compute (with efficiency factors), and from that latency and throughput per batch size, the highest QPS whose estimated p95 meets the SLO, and what limits it (memory, batch cap or latency). `infinitune capacity MODEL --gpu T4 …`. `calibrate` fits scale factors and overheads to a load-test sweep (non-negative least squares) **on levels below the measured maximum only**, then compares the predicted and measured maximum QPS, so the reported error is out-of-sample for that point; with one sweep on one machine it is still not independent evidence of accuracy. TESTED against the simulated engine only: calibrated predictions landed within about -8% to -19% of the measured maximum in the test runs (the uncalibrated simulator-derived model was within about 4%, as it should be, since it is the simulator's own formula). **Accuracy on any real GPU is NOT MEASURED.**
  - `trt_backends.py`: `TrtllmServeBackend` (NVIDIA `trtllm-serve`, OpenAI API, adapter passed per request as `lora_request`) and `TritonTrtllmBackend` (Triton's `/v2/models/<m>/generate` endpoint, the TensorRT-LLM backend's `ensemble` or `tensorrt_llm` LLM-API field names, LoRA by `lora_task_id` with weights pre-converted to the backend's `.npy` format, otherwise the adapter is refused with the conversion command). Config and instructions in `configs/serving/tensorrt_llm/`. TESTED against fake HTTP servers only; **never run against real TensorRT-LLM or Triton** (they need a Docker-capable NVIDIA machine, not Colab). Field names were taken from NVIDIA's documentation and may need adjusting on the first real run.
  - TESTED: `tests/test_loadtest.py` (12), `tests/test_capacity.py` (10), `tests/test_trt_backends.py` and `tests/test_media_ingest.py` (13).
- **NOT MEASURED:** throughput gain from micro-batching or from any engine; any QPS, latency or capacity figure on a GPU. **NOT IMPLEMENTED:** MLX serving and hot-swap into a running vLLM; v1's in-process adapter swap lock in `inference.py` is unchanged.

### 4.12 `infinitune/feedback/`

An event schema (`schemas/feedback_event.json`: accept/reject/edit/rating/preference with request id, adapter version, tenant), a per-tenant store (idempotent, optional redaction on the way in, retention, deterministic held-out slice), a review queue with a policy, and a train-trigger policy with a budget (new examples, drift, time since last train). TESTED (9 store tests + HTTP tests). HTTP ingest exists on both the serving API (`POST /v1/feedback`) and the UI service (`POST /api/feedback`, per-tenant, idempotent, PII redaction on by default). **NOT IMPLEMENTED:** Kafka ingestion, GRPO/online RL, scheduled retraining.

### 4.13 `infinitune/cli.py`

`doctor [--fix]`, `check`, `quickstart`, `ui [--serving-url --serving-key --results PATH ...]`, `results build [PATHS] --out FILE [--json]`, `results summary [PATHS] [--json]`, `serve [--feedback-dir --backend --server-url --server-model]`, `probe`, `data inspect`, `config explain|validate|schema`, `eval plan`, `runs list|show`, `train`, `cycle`, `registry show|promote|rollback`, `export adapter|merged|gguf`, `reproduce`, `bench list|check|run|ingest|ledger|campaign|gate|throughput|serving|all`. `doctor --fix` only **prints** suggested commands; it never changes the machine. Exit codes: 0 ok, 1 input problem, 2 the answer is "no" (won't run, invalid, unusable) so scripts can branch. TESTED (`tests/test_cli*.py`, `test_cli_lifecycle.py`).

### 4.14 `infinitune/train/cycle.py` — the train → score → gate → promote loop

`run_cycle(store, registry, cfg, records=…, gate=GateConfig(…), eval_records=…)`:

1. Split off trusted evaluation rows. Trusted `eval_records` **never feed training**; any row whose input also appears in training is removed by input hash, and a set that is entirely leaked is refused (`RunFailed`).
2. Train through the executor, export the adapter bundle (manifest + digests).
3. Score the **candidate from its on-disk bundle** and the **incumbent** (the promoted version, or the base model on the first cycle) on the *same* trusted rows. Scores are 0/1 correctness for classification, otherwise negative per-row loss. `GateConfig(primary="auto")` takes the metric from the scorer.
4. Gate (paired bootstrap / exact McNemar / guardrails). Every candidate is registered with its decision, **promoted or not**, so a refusal is on the record. Promotion happens only if the gate allows (or `manual_promote=True`, which is marked `manual` in the history). A failed or diverged training run never reaches the gate.
5. `ModelRegistry` persists atomically (`save/load`), refuses a damaged file (unknown promoted version, unsupported format).

**Live gate-safety run (MEASURED, CPU, distilgpt2 + LoRA r8, 60 steps, 320 invented train rows per cycle, 100 trusted rows; `benchmarks/gate_safety.py` → `reports/measured/gate_safety.json`):** (1) clean candidate vs base model: accuracy 1.0 vs 0.0, promoted; (2) candidate trained on label-flipped feedback vs v1: accuracy 0.0 vs 1.0, **refused, promoted pointer stayed on v1**; (3) a fresh clean candidate under a superiority gate: 1.0 vs 1.0, not promoted ("no improvement"). Also TESTED in `tests/test_cycle.py` and over HTTP in `tests/test_service_jobs.py`.

**Read this narrowly:** invented, trivially separable data; two extreme cases and one tie; a zero-width confidence interval. That run says nothing about small differences; the simulation below covers the statistics only.

**Gate operating characteristics (SIMULATION, no model is run; `benchmarks/gate_operating_characteristics.py` → `reports/measured/gate_operating_characteristics.json`; 300 repetitions per cell, alpha 0.05).** Paired 0/1 outcomes with the incumbent right on 80% of rows and the two models disagreeing on 10% of rows (assumed, not measured on real models). Share of candidates the gate promotes, by true accuracy difference:

| mode, n | −5 pts | −3 | −1 | 0 | +1 | +3 | +5 |
|---|---|---|---|---|---|---|---|
| margin 0, n=100 | 0% | 0.3% | 2% | 3.7% | 8% | 20% | 48% |
| margin 0, n=500 | 0% | 0% | 0.3% | 5.0% | 12% | 72% | 98% |
| margin 0, n=1000 | 0% | 0% | 0% | 3.7% | 21% | 93% | 100% |
| superiority (exact McNemar), n=100 | 0% | 0% | 1.7% | 2.0% | 5% | 14% | 39% |
| superiority, n=500 | 0% | 0% | 1.7% | 4.0% | 13% | 66% | 97% |
| superiority, n=1000 | 0% | 0% | 0% | 3.3% | 25% | 92% | 100% |

Reading it: a tie or a regression is promoted in at most about 5% of cases (the design alpha), and real regressions of 3 points or more essentially never. The price is power: with `margin 0` the bootstrap test needs a significant *improvement* (a null of "no better"), so a true +3-point gain is promoted only about 20% of the time at n=100, 72% at n=500, and a +1-point gain is promoted at most about a quarter of the time even at n=1000. Use at least several hundred trusted rows, expect small gains to be refused, and set `noninferiority_margin` above 0 if "no worse" is the real requirement. Conditional on the stated disagreement rate; real models differ.


### 4.15 What stayed from v1 (unchanged)

`producer.py`, `trainer.py`, `inference.py`, `evaluate.py`, `utils/` (stream protocol v2, checkpoint manager, stream filter, continual engine, serving router), the Colab notebooks, `output/` runs. See the v1 document for their detail. v2's new packages do not yet *replace* these; they are the foundation they should migrate onto.

---

### 4.16 `infinitune/bench/` — one-command benchmark presets and the Colab notebook

`infinitune bench list`, `bench run PRESET [--quick]`, `bench all [--presets ...] [--budget-minutes N]`. Each preset fixes a model, dataset, objective, step count and eval size, so a run needs no config: `imdb-distilgpt2` (classification), `gsm8k-qwen0.5b` and `gsm8k-qwen1.5b` (sft; numeric-answer accuracy), `e2e-gpt2-medium` (BLEU, ROUGE-L, chrF, slot-value rate; also sacreBLEU multi-reference BLEU when sacrebleu is installed) and `alpaca-qwen0.5b` (held-out loss and perplexity). A run does: load data → static fit check (recorded) → train through the normal executor (resumable) → generate with the tuned model, then with the same model with the adapter disabled (the base) on the identical held-out rows → paired comparison (bootstrap CI of the difference; exact McNemar test for right/wrong metrics) → `result.json` and `report.md` under `<root>/bench/<preset>`. Errors are recorded with the step that failed, never hidden. `--quick` runs ≤30 steps on ≤40 rows; the report is marked "QUICK smoke run: not a result".

`notebooks/infinitune_bench_colab.ipynb` runs this on a Colab T4: GPU check, optional Drive mount, install, `bench check` (a preflight of ~1 minute: environment and free disk, an fp16 + GradScaler self-test on the GPU, Hub access, and each preset's data and tokenizer, each check reported PASS/FAIL with its exception), a quick smoke run, then one `bench run` per preset under a time budget (default 150 min), and a results zip. Pins `transformers==5.3.0`, `peft==0.18.1`, `datasets==4.8.2` (the versions tested here). Everything runs on Colab's local disk (SQLite and many small checkpoint files misbehave on a mounted Drive); `result.json`, `report.md` and `.log` files are copied to Drive after every preset, and finished results are restored from Drive so a finished preset is skipped after a disconnect (a half-trained preset starts over). Every subprocess's output is streamed into the cell and saved as a `.log`; a failed step stores its full traceback in `result.json`. Lessons from the first Colab attempt: subprocess output was invisible in the cell, and current `datasets` rejects the bare dataset id `imdb` (now `stanfordnlp/imdb`, then `openai/gsm8k`, with the old ids as fallbacks).

Changes made for GPUs (fp16 with loss scaling and memory recording have since run on a T4; **gradient checkpointing has not**): fp16 with `GradScaler` on CUDA when bf16 is not native (a T4 reports bf16 as available through emulation; `fit/doctor.py` and `precision: auto` now require compute capability ≥ 8), gradient checkpointing (`use_cache=False`, non-reentrant, `enable_input_require_grads`), peak-GPU-memory recording (`peak_gpu_gb`).

**First real GPU run (MEASURED, Colab Tesla T4, 2026-12-05, code `0952b5c`, one seed, full-size presets; files in `reports/measured/colab_t4_2026-12-05/`).** fp16 + GradScaler worked end to end; no GPU-only bug appeared once the dataset-id and hidden-output problems below were fixed.

| preset | n eval | tuned | base (no adapter) | paired difference [95% CI] | train + eval wall time | peak GPU (measured) vs fit estimate |
|---|---|---|---|---|---|---|
| imdb-distilgpt2 | 1000 | accuracy 0.919 [0.900, 0.934] | 0.000 (every base output is off-format, so this is a format failure, not a sentiment score) | +0.919 | 6.7 min | 1.96 vs 5.7 GB |
| e2e-gpt2-medium | 400 | BLEU 32.1 [30.2, 33.9], ROUGE-L 0.514, chrF 61.0, slot-value present 0.914; sacreBLEU multi-ref BLEU 44.2 | BLEU 3.4, ROUGE-L 0.187, chrF 28.3, slots 0.340 | ROUGE-L +0.327 [+0.312, +0.341] | 7.8 min | 5.73 vs 10.6 GB |
| gsm8k-qwen0.5b | 300 | numeric-answer accuracy 0.350 [0.298, 0.406] | 0.013 (**not trusted**, see below) | not quoted | 18.6 min | 9.65 vs 14.5 GB |
| alpaca-qwen0.5b | 300 | held-out loss 1.380 (perplexity 3.97) | 1.551 (4.72) | loss -0.172 [-0.203, -0.146] | 6.0 min | 9.66 vs 14.5 GB |

Reading these honestly: (1) the T4 times are 2-4x shorter than the estimates above, which were too high; (2) the static fit estimator overestimated peak GPU memory in all four cases (1.5-2.9x): safe, but not accurate; (3) IMDb: the base model never emits a label word, so "base 0%" is a prompt-format result and must not be quoted as a base accuracy. The tuned figure 91.9% (n=1000) is consistent with the corrected v1 re-score of 90.55% (n=4000) but is a different sample; (4) GSM8K: the 1.3% base figure is an evaluation artifact. The base model does not stop after its answer and invents the next question, and the scorer then took the last number in that run-on text. Fixed in `gsm8k_extract` (text is cut at the next `Question:`), but the GSM8K preset has **not been re-run since**, so only the tuned 35.0% stands. For context, published few-shot results for this base model are, from memory and UNVERIFIED, higher than 35%, so this short LoRA run should not be presented as beating prompting; a fair base baseline (few-shot, same extraction and stop rule) is not implemented yet [later: added in protocol v2; the cut at `Question:` missed the form `[Question]`, so the untuned score stayed wrong until scorer version 3, 2026-12-24: 0.357]; (5) one seed, one run; the intervals cover test-sample noise only.

**Protocol v2 (result version 2, scorer version 2; code written after the first T4 run; since run on a T4, see the next paragraphs).** (1) Each run records its full resolved config, preset, overrides, seed, config hash, SHA-256 fingerprints of the exact training and evaluation rows, the generation settings, and the whole environment (GPU name, compute capability, driver, CUDA, versions of torch/transformers/peft/datasets and others, a hash of the full `pip freeze`, whether it ran on Colab); the full freeze is in `telemetry/environment.json`. (2) A fair baseline: the untuned base model is also scored with k worked examples taken from the training rows (`few_shot_k`: IMDb 4, GSM8K 4, E2E 3), and the paired comparison against it is reported next to the zero-shot one. (3) Model outputs are cut where a model starts inventing the next example (`clean_output`), identically for every system; the raw text is kept in the samples. This changes how base-model outputs are scored compared with the first T4 run. (4) `--seed` changes the training rows and training randomness (`splits.seed`) but never the evaluation rows, so the spread over seeds is training variance on one fixed test set. The Alpaca training rows for seed 42 differ from the first run (held-out rows are the same). (5) `--set name=value` runs an ablation (`lora_r`, `lora_alpha`, `lora_dropout`, `learning_rate`, `max_steps`, `batch_size`, `grad_accum`, `max_seq_length`, `label_masking`, `few_shot_k`, `gradient_checkpointing`); a typo is refused; each variant has its own folder. (6) `infinitune bench campaign core,seeds,ablations` runs named batches in priority order, resumable (24 runs, about 265 minutes on a T4 by planning estimate; `--list` prints them). TESTED on CPU (`tests/test_bench_protocol.py`, `tests/test_bench.py`).

**Protocol v2 on a T4, seeds 42/43/44 (MEASURED, Colab Tesla T4, 2026-12-06, codes `56b16db` and `522e1dc`; all 12 full-size runs ok; files in `reports/ledger/`, original zips in `reports/raw/`).** Training seed changes the training rows and training randomness; the evaluation rows are the same in every run. Tuned score barely moves with the seed: IMDb accuracy 0.9160-0.9190 (n=1000), E2E ROUGE-L 0.5138-0.5167 (n=400), GSM8K accuracy 0.3433-0.3767 (n=300, sd 0.018), Alpaca held-out loss 1.3702-1.3815 (n=300). The few-shot base baseline moves more, because its examples are taken from that seed's training rows (E2E 0.315/0.391/0.361, IMDb 0.565/0.505/0.524, GSM8K 0.340/0.357/0.333). Mean tuned minus few-shot base over the 3 seeds: IMDb +0.386, E2E +0.160, GSM8K +0.021 (per seed +0.003, +0.020, +0.040). Read honestly: the IMDb and E2E gains over prompting are large and hold on every seed; the GSM8K gain over 4-shot prompting is small and each single-seed interval includes zero, so do not claim that fine-tuning beats prompting on GSM8K at this size. Limits: 3 seeds is a small sample for a spread; the intervals in `RESULTS.md` still cover test-sample noise only; one GPU type.

**4-bit QLoRA (written, NOT run on any GPU).** `precision: nf4` now loads the base model with bitsandbytes 4-bit NormalFloat weights (double quantisation, fp16 compute below Ampere, bf16 from Ampere), prepares it with PEFT's k-bit recipe (fp32 norms, input gradients, gradient checkpointing), trains fp16/bf16 LoRA adapters with loss scaling on a T4, and refuses with a clear message on CPU or without bitsandbytes (`infinitune/train/loading.py`, tested only for the settings and the refusals in `tests/test_nf4_loading.py`). Two new presets, `gsm8k-qwen3b-qlora` and `gsm8k-qwen7b-qlora`, and a `qlora` campaign exist; `bench check` runs a 4-bit forward/backward self-test first. Their run times are guesses; whether a 7B model fits and finishes inside a free T4 session is unknown until it is run. The point of these runs is memory and speed at a size fp16 LoRA cannot fit, not accuracy over few-shot prompting.

**Raw data kept.** Each run also writes `telemetry/predictions.jsonl`: for every evaluation row, the reference and, for each system (tuned, base, base with examples), the raw output, the cut output and the per-row score, so any metric can be recomputed later without a GPU. `bench ingest` also keeps the original results zip untouched under `reports/raw/<date>_<label>_<hash>.zip`, listed in `reports/raw/MANIFEST.jsonl` with its SHA-256, label and the ledger entries it produced.

**Measurement alarms (2026-12-24).** `infinitune/bench/guards.py` stops a run before training when its numbers cannot be right: known-answer tests, dataset sizes and hashes, a second scorer, a comparison with a published score, and outputs a person reads first. Limits and what they block today: `ImplementationPlan/11_Measurement_Guards.md`. TESTED on the saved outputs of the runs that were measured wrongly (`tests/test_guards.py`); not run on a GPU yet.

**Results ledger.** `infinitune bench ingest <zip|folder|result.json> --label "what changed"` appends every result (failures too) to `reports/ledger/runs.jsonl` (never edited), keeps the original `result.json`, `report.md` and per-step training telemetry under `reports/ledger/artifacts/<id>/`, and regenerates `reports/RESULTS.md` (latest result per preset, then the full history with the change in the headline metric between runs on the same hardware). `reports/ledger/CHANGES.md` lists each change that could move a number, with the evidence file. TESTED (`tests/test_ledger.py`); 5 entries from the first T4 run.

**Ablations on a T4 (MEASURED, Colab Tesla T4, 2026-12-07/08, code `522e1dc`, seed 42; all 12 planned runs finished, in two sessions because a free-tier limit ended the first).** Each row changes one setting from the default; one seed per ablation; intervals cover test sampling only.
- E2E ROUGE-L (n=400) against the default 0.5138 (seed sd 0.0016 over 3 seeds): learning rate 1e-4 0.4923 (-0.0215), 300 steps 0.5019 (-0.0119), LoRA rank 4 0.5073 (-0.0065), loss on the prompt as well as the response 0.5104 (-0.0034, about two sd: suggestive only), rank 64 0.5155 (+0.0017), learning rate 1e-3 0.5143 (+0.0005), 1200 steps 0.5135 (-0.0003). More rank, a higher rate or twice the steps give no gain.
- IMDb accuracy (n=1000) against the default 0.9190 (seed sd 0.0015): learning rate 1e-3 0.9290 (+0.0100), rank 64 0.9220 (+0.0030), rank 4 0.9070 (-0.0120), learning rate 1e-4 0.9030 (-0.0160), 300 steps 0.8940 (-0.0250). Here the higher rate helps by about six seed-sd, so the default learning rate is not the best for IMDb. That figure was picked by looking at the same 1,000 test reviews, so 0.929 must not be quoted as a clean result; the default's 0.919 (three seeds, no selection) is the number to quote.
- Training time: 300 steps took 6.7 min (E2E) and 2.5 min (IMDb) against 9.3 and 6.9 min for the defaults; rank 64 on E2E cut throughput from about 2,800 to 2,385 tokens/s.

**Studies (gate cycles, training speed, serving) - the gate and training-speed studies have real T4 runs (below); serving is TESTED on CPU only and NOT yet run on a GPU.** Three more one-command studies share the benchmark root and are filed in `reports/studies/index.jsonl` (append-only; id = SHA-256 of the result file) and rendered to `reports/STUDIES.md` by `infinitune bench ingest`, which also keeps the original zip (`infinitune/bench/studies.py`; notebook names `gate`, `throughput`, `serving` in `CAMPAIGNS`):
- `infinitune bench gate` (`gate_cycles.py`): real IMDb reviews, real DistilGPT-2 + LoRA, the service's own `run_cycle`. v1 is trained on clean rows and must beat the untuned base; then, from a copy of the registry with v1 promoted, `reps` candidates per damage level are trained on their own disjoint rows (no damage, 10/25/50% of labels flipped, only 15 training steps) and scored with the incumbent on 500 trusted test reviews that never train. The result has one row per cycle (decision, paired delta with interval, p-value, gate reasons, training-row fingerprint) and counts per level with Wilson intervals. Resumable. Measured wall time on a T4: about 18 min with 3 cycles per level and 31 min with 5. With so few cycles the rates are wide, and only one model and dataset are covered; the existing `benchmarks/gate_safety.py` (invented sentences) remains.
- **Gate study, first real run (MEASURED, Colab T4, 2026-12-09, code `14f6651`, `reports/studies/3d9262c1ea751445/`, 1071 s wall, 16 cycles, 3 per damage level, 500 trusted IMDb test reviews).** Margin 0 (a candidate must be shown not worse than the incumbent). v1 (clean rows) scored 0.880 against an untuned base of 0.0, which is the prompt-format failure of the zero-shot base, not a real 88-point gain, so that first promotion proves little. Of the 15 later candidates **none was promoted**: the 12 damaged ones (10/25/50% of labels flipped, 15 steps) were all refused, with accuracy deltas of -0.026 to -0.038 (10% flipped), -0.092 to -0.114 (25%), -0.313 to -0.376 (50%) and -0.332 to -0.724 (15 steps), every interval wholly below zero; **the 3 clean candidates were refused too** (deltas -0.004, -0.030, -0.008; two of the three intervals include zero). So margin 0 at n = 500 blocks damage but also blocks equal-quality updates, because a tie cannot be shown to be non-inferior with that many rows; "refused 12 of 12 damaged" is true, but it is not evidence of discrimination on its own. The 10%-flipped update loses only about 3 points and is refused only because the margin is 0, so a looser margin would admit it. The run did not record per-example scores, so its decisions cannot be re-made under other margins; the code now records them and `infinitune bench gate --margin` plus an offline margin sweep were added, and a rerun is needed for that table. A reporting bug (hardware printed as CPU in the saved report.md) was fixed afterwards; the run itself was on a Tesla T4 (see `environment.gpu`).
- **Gate study, rerun with the margin sweep (MEASURED, Colab T4, 2026-12-09 session G, code `67f262d`, `reports/studies/da5247aa9d276dca/`).** Same seed 42 and the same training rows as the first run, so it is a repeat, not independent evidence; at margin 0 it again promoted 0 of 3 clean and 0 of 12 damaged candidates. Re-deciding the recorded per-example scores under other margins (promoted out of cycles; clean | 10% flipped | the other three damage levels together): margin 0 and 0.01: 0/3 | 0/3 | 0/9. Margin 0.02: 1/3 | 0/3 | 0/9. Margin 0.03: 2/3 | 0/3 | 0/9. Margin 0.05: 2/3 | 2/3 | 0/9. 0.03 separates best here, but it was **picked after seeing these results**, on 3 cycles per level, and the clean (-0.002 to -0.030) and 10%-flipped (-0.022 to -0.038) losses overlap or nearly touch, so it is not a validated setting. `bench campaign gate-confirm` then tested margin 0.03 on a new seed (next bullet). The product default stays at margin 0.
- **Gate study, confirmation of margin 0.03 (MEASURED, Colab T4, session H, code `a9e10dd`, `reports/studies/381cc023a73650fe/`, 1848 s wall).** Margin fixed before the run, seed 43 (fresh training rows), 5 cycles per level, v1 incumbent 0.872 on the same 500 trusted reviews. Promoted (Wilson 95% interval): no damage **4/5** [0.38, 0.96]; 10% of labels flipped **1/5** [0.04, 0.62]; 25% flipped, 50% flipped and 15 steps **0/5 each, 0/15 together** [0, 0.20]. Mean accuracy deltas: -0.006, -0.022, -0.076, -0.358, -0.335. The one promoted 10%-flipped candidate scored 0.868 against the incumbent's 0.870: the gate judges measured quality, not how clean the training data was, and a 3-point margin is meant to admit small losses. Limits: one model, one dataset, one task, small counts, and the same 500 reviews on which the margin was chosen (new training data, not new test data). The margin is in accuracy points and would need choosing again for another metric.
- `infinitune bench throughput` (`throughput.py`): the executor against plain `transformers.Trainer` + PEFT on the same weights, the same encoded rows and the same adapter, same batch size, accumulation, learning rate, clip norm and precision, alternating rounds, median tokens/s (real tokens only) and peak GPU memory. The training loops differ (response-only logits when the `auto` rule picks them, per-step run-store logging, and, in the first run only, no autocast in the executor), so a faster or slower result is about those and this setup only.
- **Training speed, first real run (MEASURED, Colab T4, session I, code `83fb923`, `reports/studies/a013e957618e75d5/`, 60 steps, 2 alternating rounds).** GPT-2 medium, batch 16: executor 2909 tokens/s (2792 to 3025) against 2785 (2761 to 2808) for the plain Trainer, so **no difference** (the ranges overlap); peak GPU memory 5.32 against 5.76 GB. Qwen2.5-0.5B, batch 4 with accumulation 4: executor **1993 against 2222 tokens/s (10% slower)** and **9.57 against 8.67 GB (10% more memory)**, consistent in both rounds. Both executor cases recorded the `full` loss path, so response-only logits, the part meant to save work, was not exercised here. One known difference in the loops: the executor does not run the forward pass under autocast, while the Trainer does in fp16. Whether that explains the Qwen gap is **untested**: `execute_run(autocast=True)` (off by default) and a third system `infinitune_autocast` in the study were added to measure it; run next (below). While checking this: `training.fp16` / `training.bf16` are accepted by the config but nothing reads them (their help text now says so).
- **Training speed with autocast (MEASURED, Colab T4, session J, code `bee3738`, `reports/studies/84afa2cef82ca911/`, same setup, three systems).** Median tokens/s and peak GPU memory, executor without autocast | executor with autocast | plain Trainer. GPT-2 medium: 2998 (2928 to 3069), 5.32 GB | 2912 (2881 to 2943), 5.91 GB | 2808 (2788 to 2827), 5.76 GB. Qwen2.5-0.5B: 2258 (2251 to 2264), 9.57 GB | **2592 (2589 to 2595), 8.56 GB** | 2434 (2419 to 2449), 8.67 GB. So autocast explains the Qwen gap (+15% tokens/s and -11% memory against the executor without it), and costs a little on GPT-2 medium (-3% tokens/s, +11% memory). Autocast is now the default (`training.autocast: true`; recorded in the resolved config and in each run summary; set it to false to turn it off). The benchmark, ablation and gate results above were all produced **without** autocast; they have not been re-run with it.
- `infinitune bench serving` (`serving_study.py`): two short LoRA adapters served through the project's own `PeftBackend`, `VllmBackend` and `LlamaCppBackend`, with real vLLM (in a separate virtual environment, so it cannot replace the training stack's torch) and a CPU build of llama.cpp (cloned, built, base and adapters converted to GGUF). Records adapter load time, a second adapter loaded into the running engine (llama.cpp loads both at start-up and switches by scale, so that figure is a switch), first-request-after-swap latency, a mixed-adapter batch, tokens/s at several concurrencies, and how often greedy output equals the PEFT backend's. An engine that is missing or fails is recorded as `not_run` or `error` with the reason and log tail. Tested only with fake engines and a fake server process; **the real vLLM and llama.cpp runs have not happened**, so the first run may need fixes (version-specific flags, converter options).

- `infinitune bench loadtest` (`load_study.py`, added 2026-12-10): the fixed-QPS open-loop load test above, run as a study. It reuses the serving study's adapters, serves them through `infinitune serve` with the PEFT engine, and with real vLLM (separate virtual environment) both through `infinitune serve --backend vllm` and directly, sweeps offered load (0.25 to 64 req/s by default, bisecting near the limit) against a p95 latency SLO (`--slo-p95-ms`, default 2000), and records per level p50/p95/p99 latency, TTFT, error and 429 rates, achieved QPS and tokens/s, plus the maximum QPS at the SLO per GPU. For vLLM it also writes the capacity estimate, calibrates it on the passing levels and reports predicted against measured maximum. Filed as kind `loadtest` in `reports/STUDIES.md`. Notebook campaign name `loadtest`. TESTED on CPU with the simulated engine (`tests/test_capacity.py`); **NOT run on a GPU**, so no QPS or latency number exists for PEFT or vLLM.

Lessons from the first Colab attempts (both fixed): subprocess output was invisible in the cell, and the current Hub client rejected the bare dataset id `imdb`.

Status: TESTED on CPU with invented or tiny data (`tests/test_bench.py`, 10 tests). MEASURED on CPU with real data and real models, `--quick` only (30 steps, 40 eval rows, one seed): all four task types ran end to end. E2E (gpt2-medium): tuned vs base BLEU single-reference 23.1 vs 2.7, chrF 52.5 vs 29.5, 8.1 min. GSM8K (Qwen2.5-0.5B-**Instruct** substituted because the base checkpoint was not cached): numeric-answer accuracy 0.25 vs 0.125, paired CI [-0.03, +0.28], McNemar p=0.23 (not significant), 24 min, peak RSS 8.5 GB. Alpaca (same substitution): held-out loss 1.59 vs 2.68, 10 min. IMDb ran too. Those quick numbers are smoke checks, not results; the GSM8K one in particular shows why n=40 cannot support a claim. T4 times for the four presets run are MEASURED above; `gsm8k-qwen1.5b` has not been run (estimate ~60–100 min is unmeasured and probably too high). The older `notebooks/infinitune_colab_v2.ipynb` is the v1/Kafka-based notebook, was never run, and sets bf16 (it would fail on a T4); use the bench notebook instead.

### 4.17 `infinitune/results/` and the Results dashboard (`/results`)

**What it is.** A page that shows every test this repository has run, with the numbers read from the raw result files. It has two amounts of detail and four places. **Quick** is what a visitor needs in two minutes: an Overview with one row per test (bars, a one-line verdict) and a short page per test. **Advanced** adds, on each test page, the configurations (pick up to four and compare them row by row, with a corrected test of whether a difference could be chance), the saved answers, breakdowns, and "How this was measured" with source files. The places are **Overview**, **Tests** (each test, or all on one page), **Next tests** (what is not yet shown, with the command that would show it, and what is not claimed) and **Data** (all runs, every table with a chart builder and downloads, every file read; upload and add-folder live here). Addresses keep the test, the mode and the comparison, so a link reopens the same view. It replaces the single long page and its Present mode (2026-12-23).

**How it works.**
- `readers.py` reads folders, zip archives (nested zips too, depth 2), CSV/TSV (delimiter sniffed; `91.5%` becomes 0.915), Excel `.xlsx` (stdlib zip + XML; every sheet becomes a table), JSON (nested objects flattened to dotted columns; lists of records become tables), JSONL and Parquet (when pyarrow is installed). Limits: 64 MB per file, 50,000 rows per table, zip depth 2; prediction dumps, binary arrays, images and logs are skipped by default. A `.xls` file gets a warning asking for `.xlsx` or CSV.
- `extractors.py` recognises this repository's result files by their **content**, not their path, and turns them into tidy tables with the evidence level of every row and the file it came from. A file it does not recognise is still loaded as a generic table on Data.
- `eval/e2e_slots.py` counts missing, wrong and added facts in restaurant descriptions by matching words. TESTED against 60 answers labelled by an AI agent (not yet checked by a person): 374 of 378 decisions agree, 368 before one bug was fixed. MEASURED over the saved runs: fine-tuned 1.3% of input facts wrong in some way, prompted 60%, human-written descriptions 2.9% (noise of the data and the counter together).
- `rows.py` reads the saved per-example answers and scores each one again; `tests.yaml` and `tests_view.py` turn tables into tests with a computed verdict; `next_tests.yaml` lists the runs still to do and marks one done when its result arrives; `registry.yaml` holds the headline "facts" (a table, a filter and an aggregation), display names, and the NOT RUN / NOT CLAIMED lists. **No result is written in a registry or in the page code.** A missing value is shown as "not measured".
- Extending it needs no code in the usual cases: see [`docs/Dashboard_How_To_Add_A_Test.md`](Dashboard_How_To_Add_A_Test.md). A `results_registry.yaml` next to the results adds or replaces tests, facts and charts by id; its charts are drawn on Data, Tables. The old registry keys `kpis`, `insights`, `chapters` and `catalog` are ignored with a warning.
- `bundle.py` builds the data bundle; `/api/results` sends the slim form (about 0.7 MB; other tables come from `/api/results/table`, row scores from `/api/results/rows`, answers from `/api/results/examples`). `static_export.py` writes one self-contained HTML file with the CSS, scripts, font and data inlined, values escaped so that a file cannot close the data tag.
- Front end: `static/results.html`, `results.css` and `results-*.js` (one file per screen family; `results-charts.js` draws the SVG). Plain JS, no build step, no third-party library, CSP-safe (no inline script or style in the markup; values written as text only). Every chart can be shown as a table. It works with the keyboard alone, at 320 px wide, in light, dark and forced colours, and prints.

**Checks.** TESTED: `tests/test_results_*.py` (parsing, aggregation, 26 headline numbers equal to the documented results, every sentence and verdict, the statistics against known values, the policy and token, upload/folder/reset, the offline file, and browser tests of the answers, system pages and uploads when Node and Playwright are present). MEASURED (2026-12-23, cloud container, Chromium): axe reports no violations on any screen at 1280 px light and dark and 390 px; no sideways scroll at 320 px; first paint under 0.2 s with the bundle built; a click redraws in under 20 ms; scripts and styles 181 KB; `/api/results` 0.7 MB; offline file 3.0 MB; row scores at most 60 KB a test. NOT TESTED: Safari, Firefox, a screen reader, and a test with people who have not seen the project.

**Usage.** `python -m infinitune.cli ui --results reports` (or no `--results`: it uses `reports/` of the checkout), then open the "Results dashboard" link it prints. Offline copy to send to someone: `python -m infinitune.cli results build reports --out infinitune_results.html`. Text summary: `python -m infinitune.cli results summary reports`. Colab results: point `--results` at the downloaded zip, or drop the zip on Data, Files.

### 4.18 `infinitune/credibility/` — tests added to answer a reviewer's first questions (2026-12-15)

**What it is.** Six tests built after a critical read of the results (Claude Doc "Infinitune: current results and pending tests"): (1) continual vs frozen vs yearly vs gated on a clean HuffPost stream (`clean_stream.py`, `experiment.py` design `clean`, a `schedule` policy type in `streaming/controller.py`, pre-registration `docs/ImplementationPlan/PREREG-clean-stream.md`), (2) TF-IDF baselines (`baselines.py`) and a GSM8K scorer calibration against lm-eval-harness (`gsm8k_calibration.py`), (3) a reproduction attempt of the LoRA paper's E2E number (`e2e_repro.py`, preset `e2e-lora-paper`, beam search, unique-MR multi-reference scoring), (4) the gate operating curve on unseen rows and a second dataset (`gate_curve.py`, preset `yelp-distilgpt2`), (5) adapter propagation latency over 20+ promotions (`propagation.py`, the Kafka stage's publishing policy is now a setting). Rules and run steps: `docs/ImplementationPlan/07_Credibility_Tests.md`. Each result carries a `summary_table`; `bench ingest` adds it to STUDIES.md.

**Checks.** TESTED on tiny models: `tests/test_credibility_*.py`; the clean design plus propagation ran through a real KRaft broker on a toy model (`docs/evidence/toy_clean_kafka_smoke/`, toy numbers, not findings). **Status 2026-12-24:** tests 1, 2 and 5 have run on real data (results in §0.1); test 3's first run was invalid (wrong corpus) and test 4 has not run. Both are in the run-all notebook (`ImplementationPlan/10_Run_All.md`).

**Added 2026-12-17 (tests 6 to 10 and two fixes; built and unit-tested, NOT RUN on a GPU or real data unless a line says otherwise).**
- Test 6, larger models: campaign `scale` (`gsm8k-qwen1.5b` LoRA, `gsm8k-qwen3b-qlora`), with the notebook preflight checking both presets.
- Test 7, Apple silicon and the fit checker: `credibility/fit_accuracy.py` runs short probes on 4 calibration and 6 held-out configs (plus one built to run out of memory) and scores the estimator on the held-out ones (F1 median relative error at most 15% after calibration, F2 no "runs" verdict that ran out of memory, F3 at least 5 of 6 held-out configs finished). The probe now measures the training device's memory (CUDA peak, sampled MPS driver memory), not process RSS. Runners: notebook `cred-fit-accuracy`, `scripts/mac/run_mac_checks.sh`, `scripts/windows/run_laptop_checks.ps1`.
- Test 8, damage only the anchor can see: injection kind `anchor_era_rotate` (old-era rows of the category most over-represented before 2014, one consistent wrong label) and `streaming.prep --plan anchor_only`, which records `anchor_visibility` (share of the anchor, fresh and monitor sets the damage can reach) before any GPU time. Step 1 is `credibility/anchor_check.py` (notebook `cred-anchor-check`, CPU, minutes): POSSIBLE if the anchor share is at least 0.10 and at least 3 times the fresh share, else NOT POSSIBLE ON THIS DATA. **MEASURED 2026-12-23 from the saved held-out sets (hash-checked): NOT POSSIBLE ON THIS DATA.** The category is TRAVEL: 41.3% of the anchor, 16.9% of the fresh pool, ratio 2.4 against the required 3. By the rule the GPU experiment is not built. Known weakness of the rule, found afterwards: it uses the whole fresh pool (2012 to 2017), but the gate scores only the newest rows, where TRAVEL is 2.8% to 8.5% at the damaged checks (4.9 to 15 times less than in the anchor). A new pre-registered rule on that window could support the test; the old verdict stays as written.
- Test 9, serving while adapters swap: `serve/swap_load.py` and a swap phase at the end of `bench loadtest` on vLLM (load and unload runtime LoRA adapters every 10 s at half the max QPS that met the SLO; rules S1 no failed request, S2 p95 during swaps at most 1.10 times steady, S3 every load/unload succeeded, S4 no answer from an unloaded adapter). Checked against a fake vLLM app only.
- Test 10, Alpaca answer quality: `credibility/alpaca_judge.py`. GPU stage generates greedy answers from the tuned and base model for 200 held-out prompts; judge stage asks the judge twice per prompt with the order swapped (default judge: the open-weight `microsoft/phi-4`, MIT licence, 4-bit on the Colab GPU, no key; optional second judge: Claude Opus 5.5 through the `anthropic` SDK, which needs Console API credentials); only a verdict that survives the swap is a win. J1 Wilson 95% interval of the tuned share of decisive pairs above / below 0.5; J2 position consistency at least 70% or the verdict is flagged unreliable. NOT RUN without credentials (no number is ever filled in).
- Fix: `/generate` reports `stream_degraded` and `stream_error` (and the header `X-Stream-Degraded: 1`) when the Kafka consumer or applier thread has died; `inference.refuse_when_stream_degraded: true` answers 503 instead. Before this, answers silently came from the last adapter with no sign that updates had stopped.
- Kafka offsets in checkpoints (crash-safe streaming resume): `trainer.py` saves the consumer position of every partition in the run state (`training.run_state`) and, on `training.resume`, seeks there once partitions are assigned; it refuses a run state without offsets, a partition not assigned, or an offset already deleted by retention. MEASURED on a real KRaft broker with a tiny model (`scripts/kafka_resume_smoke.py`, evidence `docs/evidence/kafka_resume_smoke/`): a run killed with SIGKILL at step 8 and resumed produced the same adapter as an uninterrupted run, with 1 and 2 partitions (5 of 5 checks). Toy model; it proves the mechanism, not a production figure. Pre-registered gate-stream runs keep resume off, as before.

## 5. How the pieces connect (a typical session)

1. `infinitune data inspect mydata.csv` → source reader (encoding fallbacks, DLQ) → format detection (`ok/ask/…` with evidence) → normalisation → profile (lengths, balance, duplicates, PII, contamination).
2. `infinitune check config.yaml --data mydata.csv` → config resolve (typed, sources tracked) → data profile feeds token statistics → doctor (or catalog machine) → estimator → advisor → verdict, biggest consumer, ranked fixes, bottlenecks.
3. `eval plan` → task profile → metrics shown/hidden with reasons → primary metric, baseline required.
4. `infinitune train CONFIG` (or `cycle`) → executor trains with `TemplateEngine`, `lm_head`, `objectives`; run state, events and summary go to `store/`.
5. `infinitune cycle` / `POST /api/cycles` → `run_cycle` scores candidate and incumbent on the same trusted rows, the gate decides, `ModelRegistry` records every candidate and promotes or refuses; `registry promote|rollback` is the manual override (reason required).
6. `export_adapter` writes the bundle + manifest + card; `infinitune serve` loads it after verification and serves `/v1/*`, optionally canarying a candidate.
7. Feedback events accumulate in `feedback/` and, reviewed, become preference pairs for the next run.

Every step writes status + provenance; a failure at any step is a structured error, not a partial result.

---

## 6. Optimisations made

| Optimisation | Where | Evidence |
|---|---|---|
| Response-only vocabulary projection | `train/lm_head.py` | Equality TESTED (1e-5). **MEASURED once, CPU:** see the table below this one |
| Streaming readers, bounded line/field sizes, content-addressed cache | `data/` | TESTED on large and malformed fixtures; no throughput benchmark |
| Hash-ranked splits (O(1) per row, stable under appends) | `data/splits.py` | TESTED for stability |
| MinHash for near-duplicate/contamination (sub-quadratic) | `data/splits.py` | TESTED on constructed duplicates; recall on real corpora NOT MEASURED |
| Time-bounded probes and a time budget on bf16 test | `fit/doctor.py` | MEASURED: cut a 15 s CPU probe |
| Cumulative fix simulation with a 5% significance floor | `fit/advisor.py` | TESTED |
| Single worker owning the engine; micro-batching; per-adapter grouping | `serve/` | TESTED for correctness; gain NOT MEASURED |
| LRU adapters with a pinned promoted version | `serve/peft_backend.py` | TESTED |
| Bounded event queues; replay from the log, not the queue | `store/events.py` | TESTED |
| Single SQLite index, run state in files | `store/` | TESTED (reindex from directories) |
| Auto micro-batch back-off, swap watch, sleep inhibitor | `train/runtime.py` | TESTED with simulation; not on real pressure |
| Padded-length memory model (activations/logits sized by the batch's longest row) | `fit/advisor.py`, `fit/estimator.py` | MEASURED on 6 CPU cases: median error 31.9% → 3.3% (§4.6); same data as the diagnosis, not independent |
| Score the candidate from its exported bundle, not from memory | `train/cycle.py` | TESTED: round trip through disk gives the identical score |

**Measured smoke run (executor, CPU).** `benchmarks/measure_executor.py`: distilgpt2 + LoRA r8, fp32, batch 8, 60 steps, 600 **invented** sentiment rows (each variant in its own process, one run each; raw summaries in `reports/measured/`). Windows 11, Python 3.13, torch 2.9 CPU, 18 logical cores, 15.7 GB RAM.

| | response-only head ON | OFF (full logits) | Change |
|---|---|---|---|
| Peak working set | 1.201 GB | 1.477 GB | −19% |
| Median step time | 1.20 s | 1.56 s | −23% |
| Tokens/s | 264 | 202 | +31% |
| First loss / last loss | 7.2054 / 3.5e-7 | 7.2054 / 3.5e-7 | identical |
| Dev accuracy (invented data) | 1.0 | 1.0 | — |

Read this narrowly: one run per cell, one small model (distilgpt2, 50k vocabulary), a one-word label, a trivially separable task (so the final loss and accuracy show the loop learns, nothing about model quality), and CPU only. The gain depends on vocabulary size relative to hidden size and on how few positions carry a label; Qwen2.5-0.5B and GPU numbers are **NOT measured**. Peak working set is the OS-reported process peak (includes the model and tokenizer, not only training memory).

---

## 7. Alternatives considered, and how each choice was checked

"Checked" is deliberately specific; where the answer is "reasoned, not tested", it says so.

| Decision | Alternatives | Why this | How it was validated |
|---|---|---|---|
| Native objectives (sft/cpt/dpo/orpo/kto) | Use TRL | One masking implementation shared with eval/serve; shared template engine; no behaviour drift across TRL versions (TRL 0.29 is installed here). | Unit tests on tiny models comparing loss values and masks. **No head-to-head with TRL was run.** TRL stays a possible backend. |
| Own template/mask engine | Rely on `apply_chat_template(..., return_assistant_tokens_mask=True)` | That flag works only with templates that contain `{% generation %}`; most do not. | Golden tests on 5 real tokenizers found 2 bugs the naive approach would also have had. |
| FastAPI + hand-rolled SSE and raw-body upload | Flask (v1), Streamlit/Gradio, add `python-multipart`/`sse-starlette` | Fewer dependencies, strict CSP possible with a static page, typed validation. | 15 service tests; SSE against a live uvicorn server. |
| Loopback + token + cookie + Origin/Host checks | No auth; OAuth | A local tool that can run code must resist browser-based attacks (CSRF, DNS rebinding) even on localhost. | Tests for each rejection path. Not penetration-tested. |
| SQLite + per-run directories | Postgres, MLflow/W&B only | Zero-infra; runs are inspectable and portable; exporters to trackers can be added. | Restart/recovery tests. Tracker exporters are NOT IMPLEMENTED. |
| Typed pydantic config with `extra=forbid` | Keep dict-of-dicts YAML; Hydra | Typos silently ignored in v1; suggestions are user-friendly. | Tests on typo, migration, layering. |
| Adapters as signed bundles | Kafka frames (v1); object-store pointer only | Verifiable offline; engine-neutral; works with vLLM/llama.cpp loaders. | Digest-tamper test with a real adapter. |
| Registry-driven metrics chosen by task | A fixed metric set | Prevents reporting irrelevant numbers (e.g. BLEU on a label). | Planner tests over task profiles. |
| Paired bootstrap + exact McNemar for the gate | A fixed accuracy threshold; t-test | Same examples on both models; small-n correctness. | Synthetic-outcome tests, plus one live label-flip run on CPU (§4.14; trivially easy task, small-margin sensitivity not shown). |
| Static memory model first, probe/calibration later | Always run a probe | Instant answer before any download. | Parameter counts vs the Hub; then one real probe pair on distilgpt2 (§4.6: first 11% low / 11% high, then after the padded-length fix 9% low to 8% above on 6 CPU cases, median 3.3%); **accuracy on GPUs, Macs and larger models unvalidated**. |
| Reference PEFT backend + interface | Embed vLLM now | vLLM needs a GPU/Linux; the interface lets it plug in. | Interface exercised by a fake, a real PEFT backend, and HTTP backends against a fake server (never real vLLM/llama.cpp). |
| Kafka optional | Keep mandatory | Most users have one machine. | Kafka code path untouched and untested here. |
| Python 3.11+ only | Support 3.10 | `kafka-python 2.0.2` breaks on 3.12+; modern deps. | Suite passes on 3.13. |
| Regex PII with Luhn | Presidio/NER | No heavy model dependency. | Tests on constructed cases; **misses names/addresses by design.** |

---

## 8. Validation record

| Evidence | Result |
|---|---|
| Full test suite (`pytest tests`) | CI on `main`, 2026-12-24, Python 3.11 to 3.13: Linux 1,395 passed, 19 skipped; Windows 1,328 passed, 86 skipped; macOS 1,327 passed, 87 skipped. Earlier totals in §8.1 are history |
| Fabrication lint (`tools/lint_fabrication.py`) | Clean after two reviewed allowlist entries (best-effort span locator; best-effort unwrap of a PEFT model) |
| Golden chat templates on real tokenizers | 5 families pass; 2 real bugs fixed |
| Catalog vs Hub `config.json` | 9 of 10 verified 2026-12-02; Llama-3.1-8B UNVERIFIED (gated) |
| Real adapter served through the PEFT backend | distilgpt2 + random LoRA: integrity, compatibility, isolation, LRU, streaming pass |
| Real re-score of run10 checkpoints | Ran; gate failed (§1.4), then the cause (v1 right-truncation of long prompts) was found and replayed to exactly 0.8265 |
| Live label-flip gate-safety run | Ran on CPU: poisoned candidate refused, promoted pointer unchanged (§4.14; easy task) |
| Padded-length memory model vs probe | 6 CPU cases: median error 31.9% → 3.3% (§4.6; not independent) |
| Merged export | Real distilgpt2 LoRA: merged-model logits within 1e-3 of the adapter model |
| Registry / cycle / probe over HTTP | Real 2-step probe and a real cycle ran as service jobs (`tests/test_service_jobs.py`) |
| UI | Static checks (no inline script, no innerHTML) and one browser smoke test; no automated browser test suite |
| T4 benchmarks | 4 tasks x 3 seeds and 12 ablations (`reports/RESULTS.md`) |
| T4 promotion-gate study | 3 runs; margin 0.03 confirmed on a second seed (`reports/STUDIES.md`, §4.16) |
| T4 training-speed study | 2 runs: without autocast 10% slower on Qwen2.5-0.5B; with autocast (now the default) on par on both models (§4.16) |
| Run-all run on an L4 (2026-12-24) | 9 of 10 steps ended; two left out of the record as wrong; the rest in §0.1. Measurement audit and the alarms that now stop such runs: `ImplementationPlan/11_Measurement_Guards.md` |
| Quickstart (`infinitune quickstart`) | Ran end-to-end on this machine in a scratch folder (not committed) |

### 8.1 Test totals

Final full run on the committed branch (Python 3.13, CPU, 2026-12-03, `pytest tests -q -rs`, after the cycle, CLI lifecycle, UI, feedback, memory-model, remote-backend, BERTScore, gate-simulation and v1 evaluator truncation-fix and sacreBLEU/bert-score cross-check work): **693 passed, 2 skipped, 0 failed** in 799 s (MEASURED); fabrication lint clean. The 2 skips are the gated Llama-3.1-8B catalog check (`GatedRepoError`, so UNVERIFIED) and an optional comparison against the `river` package (not installed). Earlier in the work, failures (an old test pinned `kafka-python==2.0.2`; lint findings; a recursion bug in `make_run_splits`; two UI rendering bugs; wrong BLEU/chrF edge cases) were found and fixed, then re-run. A passing suite shows the code does what the tests check; most model-facing tests use distilgpt2 on CPU and small invented data. **Correction (2026-12-10):** earlier versions of this document said the CI workflow had never run. That was wrong: GitHub Actions has run `.github/workflows/ci.yml` on every push, and every run on `main` since at least 2026-12-09 **failed**, on two tests: `test_metrics_extra::test_schema_valid_rate_and_broken_schema` (the `jsonschema` package was not installed in CI; now a dev dependency, and the test skips without it while a new test checks the `not_run` result) and, on macOS only, `test_cycle::test_a_failed_training_run_never_reaches_the_gate` (a run with learning rate 1e9 did not fail on Apple MPS; the executor now fails a run whose loss explodes or whose weights or dev loss become non-finite). See the PR for the CI result after those fixes.

Run on 2026-12-10 (Python 3.13, CPU, after the load-test, capacity, TensorRT-LLM/Triton and media-ingest work; Hugging Face Hub blocked by the container's network policy): **695 passed, 52 skipped, 4 failed** (MEASURED). The 4 failures (`test_cli_lifecycle` x2, `test_service_jobs` x2) need to download distilgpt2 from the Hub and failed the same way before any change; the skips are tests that need the Hub or optional packages. Fabrication lint clean.

---

## 9. Security model

- Service: loopback only; token via header/Bearer/HttpOnly SameSite=Strict cookie; `Host` and `Origin` checks; request-body caps; strict CSP; no tracebacks; run-id path-traversal guard; secrets scrubbed from manifests, events, configs.
- Serving: optional bearer key (constant-time compare), `max_tokens` cap, queue limit, non-loopback needs a key.
- Adapters: verified digest, base-model and template-hash checks, pickle flagged; Hub push is dry-run unless `confirm=True`.
- Templates render in a Jinja **sandbox**.
- Not done: authentication beyond a single shared token, rate limiting per client, signed adapters (digest only, not a signature), audit logging.

---

## 10. How to use it today

```powershell
.venv\Scripts\python.exe -m infinitune.cli doctor
.venv\Scripts\python.exe -m infinitune.cli quickstart
.venv\Scripts\python.exe -m infinitune.cli data inspect path\to\data.csv
.venv\Scripts\python.exe -m infinitune.cli check path\to\config.yaml --data path\to\data.csv
.venv\Scripts\python.exe -m infinitune.cli ui --results reports
.venv\Scripts\python.exe -m infinitune.cli results build reports --out infinitune_results.html
.venv\Scripts\python.exe -m infinitune.cli serve distilgpt2 -a prod=path\to\bundle
.venv\Scripts\python.exe -m infinitune.cli train path\to\config.yaml
.venv\Scripts\python.exe -m infinitune.cli cycle path\to\config.yaml --eval path\to\trusted.jsonl
.venv\Scripts\python.exe -m infinitune.cli registry show
.venv\Scripts\python.exe -m infinitune.cli export v1 --out path\to\out --merged
.venv\Scripts\python.exe -m infinitune.cli probe path\to\config.yaml
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe tools\lint_fabrication.py
```

(Use `python -m infinitune.cli` — there is no installed `infinitune` entry point until the package is `pip install`ed.)

---

## 11. Known limitations that are design choices, not bugs

- Decoder-only text models; LoRA adapters (QLoRA/nf4 training is written but has not run on a GPU, §4.16); no MoE, no encoder-decoder, no vision/audio models (audio and video can only be turned into training text, §4.2).
- Single user, single machine. No multi-tenant auth, no cluster scheduling.
- Hyperparameter defaults are starting points.
- PII detection is pattern-based.
- Memory/time estimates are static until calibrated.

---

## 12. NOT RUN / NOT IMPLEMENTED (complete list)

**Never run on real hardware or services**
- Apple-silicon/MPS/MLX runs, and any GPU other than Colab T4 and L4.
- A valid fixed-QPS load test and capacity calibration on any GPU (`bench loadtest`). One PEFT half ran on 2026-12-24 with too few requests to count; the vLLM half and serving under adapter swaps have never finished. No serving QPS or QPS-per-GPU figure exists.
- Capacity estimator accuracy on real hardware (tested against the simulator only).
- TensorRT-LLM (`trtllm-serve`) and Triton (fake servers only; needs a Docker-capable NVIDIA machine).
- Whisper transcription in `data ingest-media` (FFmpeg extraction ran on a generated clip; transcription used a stub).
- The v2 `infinitune serve` path fed from Kafka (the Kafka runs use the v1 producer, trainer and inference server with the gate inside); all SDE-1…6 suites.
- The 7B preset (1.5B LoRA and 3B QLoRA have one seed each, 2026-12-24); a full response-only vs full-logits training comparison on a GPU.
- The v1-era `benchmarks/` ablation, drift (ADWIN) and prequential-streaming suites (the code is real; no run was made). The benchmark-preset ablations are a different thing and have run (§4.16).
- Hub push (dry-run only; never executed).
- Real vLLM and llama.cpp servers (backends tested against a fake HTTP server only); real llama.cpp GGUF conversion (stub converters only).
- The gate-cycle study has been run on the T4 and confirmed on a second seed (§4.16), on one model and dataset only; the training-speed study has two T4 runs on two small models; the serving and load-test studies have run on CPU with tiny models and fake engines only, and their T4 numbers do not exist yet.
- The optional Claude judge of test 10 (the open-weight judge ran); code execution for pass@k; any shipped anchor set (the metrics aggregate caller-supplied results).
- Of tests 6 to 10 (§4.18): the Mac and Windows fit-checker runs (test 7, the GPU half ran) and serving while adapters swap (test 9). Test 8 (anchor-only damage) stopped at step 1: NOT POSSIBLE ON THIS DATA by its rule, so its GPU experiment is not built.

- Of tests 1 to 5 (§4.18): the gate operating curve on Yelp and unseen IMDb rows (test 4), and the E2E paper reproduction on the original data (test 3).

**Not implemented**
- Classification-*head* objective (classification is done as constrained label generation); GRPO / online RL; base-model migration.
- Trainer backends (MLX, Unsloth); MLX↔PEFT converter; MLX conversion/serving.
- Kafka feedback ingestion; experiment-tracker exporters; scheduled retraining. (Kafka offsets in checkpoints were implemented on 2026-12-17, §4.18.)
- UI: Data-studio editor, remote/Colab UI.

**Not verified**
- Llama-3.1-8B catalog entry (gated, UNVERIFIED).
- Memory-estimate accuracy beyond 6 CPU fp32 cases on one machine (and those were used to diagnose the fix); data-format detection precision on real data; MinHash recall on real corpora; micro-batching speed-up.
- Gate behaviour beyond one model and dataset (DistilGPT-2 on IMDb, §4.16), on new test rows, or for metrics other than accuracy.
- PII detection recall (regex only); BLEU/chrF on non-English text or non-default tokenisers.
- Template golden tests cover 5 families; Gemma not tested.

---

## 13. Suggested next steps (in order)

0. Run the run-all notebook (`ImplementationPlan/10_Run_All.md`): gate operating curve, E2E reproduction on the original data, load test with PEFT and vLLM. Read the samples in the returned zip before quoting anything. Only numbers listed in §0.1 or `reports/` belong on a resume, with model, dataset, n, interval, baseline and hardware.
1. Compare continual updating with the cheap alternatives on the same stream and save per-category scores: the frozen model with recent examples in its prompt or a topic-mix correction, a full yearly retrain, a rolling TF-IDF classifier, and continual updating with replay. Without this, the lead over a frozen model does not show that updating is the best way to stay current. Rules to be written and fixed before the run.
2. Redesign the gate ("refuse only when shown worse", a larger fresh set, subtle damage) and pre-register it: the current one refuses most equal-quality updates.
3. A sudden-change scenario, where the minutes between data and a served update matter; until then "real-time" is not supported.
4. Serving at 7B with vLLM adapter swaps under load and with processes killed mid-swap; then a second GPU type for the capacity estimate.
5. A forgetting suite, a second dataset and more seeds for the larger models.
6. Fix the memory estimator for the fp16 under-estimate and re-test on configurations not used for the fix.
7. Stand up `trtllm-serve` or Triton on a Docker-capable NVIDIA machine; ship an anchor set.
