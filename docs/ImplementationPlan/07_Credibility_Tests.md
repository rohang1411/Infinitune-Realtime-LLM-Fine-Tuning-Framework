# Credibility tests: what was built, the rules written before any run, how to run each one

Status on 2026-12-15 (tests 6 to 10 added 2026-12-17, same status): **all tests are built and pass their unit tests on tiny models. Two CPU parts ran on real data on 2026-12-23 (the IMDb half of test 2a and step 1 of test 8) and test 7 ran on the Windows laptop's CPU on 2026-12-31 (results below). Tests run on Colab since are reported in `Infinitune_Project_Context_v2.md`.** Every
result file records `status: ok | error | not_run`; a test that did not run says NOT RUN, never a number.

Why these tests: `docs/` and the dashboard already show what the system does; a reviewer's first questions are (1) is the headline gain against a weak baseline, (2) is the evaluation
code right, (3) does the framework reproduce a number someone else published, (4) where exactly does the gate flip, and (5) does continual updating beat the cheap alternatives on an
ordinary stream. These six runs answer them. The ranking and the reasoning are in the Claude Doc "Infinitune: current results and pending tests".

All commands run from the repo root; in Colab use the notebook's `CAMPAIGNS` list (names in the first column). Every run writes `<test>/…_result.json` and `report.md`; `infinitune bench ingest <folder or zip>` adds them to `reports/STUDIES.md` and the dashboard reads them.

| Colab name | Test | Hardware | Time (estimate, not measured) |
|---|---|---|---|
| `cred-baselines` | 2a TF-IDF + logistic regression on IMDb and HuffPost | CPU | minutes |
| `cred-gsm8k` | 2b GSM8K scorer against lm-eval-harness | GPU | about 30 min |
| `gate-stream-clean` | 1 frozen / yearly / continual / gated on a clean HuffPost stream | GPU (L4 suggested) | 2.5 to 3 h, ceiling 3.5 h |
| `gate-stream-clean-kafka` | 5 adapter propagation over 20+ promotions | GPU | about 1 h |
| `cred-e2e-repro` | 3 the LoRA paper's E2E number | GPU | 2 to 3 h per seed |
| `cred-gate-curve` | 4 gate operating curve, IMDb and Yelp | GPU | about 80 min per dataset |

Adding these up is about **9 to 10 GPU hours**, more than the "about 6 to 8" first quoted; the tests are independent, so run them one at a time in the order of the table and stop when
you have what you need. Only `gate-stream-clean` has an automatic ceiling (3.5 h, checked after the first seed); the others are one run each.

## Test 1: continual learning on a clean stream (`gate-stream-clean`)

Pre-registration: `PREREG-clean-stream.md` (hashed into `prereg.json` when the run starts). HuffPost 2012-2017, Qwen2.5-0.5B, **no injected damage**, new seeds 51, 52, 53, one training run per
seed with five policies over the same candidates: A_no_gate (continual), D_fresh_only and C_two_set (gated, margins inherited), S_frozen (one update at the start of 2014, then never), Y_yearly
(one update per stream year). Y is a scheduled push of the continual adapter, **not** a from-scratch yearly retrain.
Rules: K1 (primary) A beats S by at least 10 points in every seed with an interval above 0; K2 D within 2 points of A in every seed; K3 A beats Y by at least 2 points in at least 2 of 3 seeds.
Code: `infinitune/streaming/experiment.py` (`design: clean`), `controller.py` (`schedule` policy), `infinitune/credibility/clean_stream.py` (analysis). Send back `gate_stream_clean_results.zip`.

## Test 5: propagation latency (`gate-stream-clean-kafka`, after test 1 in the same session or with its progress zip in /content)

The same seed 51 through a real Kafka broker with A_no_gate publishing, so one run produces 20+ promotions (the earlier Kafka run produced one). `infinitune/credibility/propagation.py` times each
promotion: publish start to assembled, assembled to applied, end to end, and the first answer that names the new version; and compares answer latency during swaps with steady state.
Rules: at least 20 promotions; p95 end to end at most 15 s; no failed client request; the live run's own delivery checks V0 to V7 all pass. The one earlier measurement was 10.4 s end to end
(Qwen2.5-0.5B, L4); the limit is a threshold for this adapter size on one machine with a local broker, not a claim about other sizes or networks.
Also run offline on any finished live folder: `python -m infinitune.credibility.propagation --live <run>/live --out <dir>`.

## Test 3: reproduce the LoRA paper's E2E result (`cred-e2e-repro`)

Preset `e2e-lora-paper`: GPT-2 Medium, r=4, alpha 32, lr 2e-4, 5 epochs over all 42,061 training pairs (13,144 steps of 16), beam search 10, length penalty 0.8, no-repeat-ngram 4, scored on
the 630 unique test meaning representations with all their references (original E2E challenge files, fixed commit, checked by hash). Paper: BLEU 70.4, ROUGE-L 71.8 (Hu et al. 2021, Table 3).
Rules: BLEU within 2.0 points of 70.4 = REPRODUCED; within 5.0 = CLOSE; otherwise NOT REPRODUCED, reported with the gap. Nothing is tuned to reach the number.
Deviations that stay (listed in every report): batch 16 not 8, fused `c_attn` adapted instead of Wq and Wv, no label smoothing or weight decay, 2% of training pairs held out as a dev set,
sacreBLEU instead of the official toolkit, project ROUGE-L, no NIST/METEOR/CIDEr.
**Correction (2026-12-24):** the first GPU run (BLEU 40.2, "NOT REPRODUCED") trained and scored on `GEM/e2e_nlg`, the cleaned corpus (33,525 training pairs, other test inputs, about 2.5 references each),
not on the data of the paper (42,061 pairs, 630 inputs, about 7.4 references each). BLEU is not comparable across the two (Dušek et al. 2019, arXiv 1911.03905), so that result says nothing about the reproduction.
The data was corrected after seeing that number; recipe, decoding and rules are unchanged, and the new result counts whatever it is. 
**Scorer change (2026-12-24, after the invalid run and before the run on the right data):** the verdict now uses BLEU with upper and lower case ignored, as the official scorer does. Compared with that scorer on eight systems of the 2017 challenge it is equal
within 0.02 points (TGen baseline 65.93; published 65.93); the earlier case-sensitive number was 1 to 4 points too low (TGen 62.1). The change can only raise our score, so the case-sensitive number is printed beside it. The limits of 2 and 5 points are the same.
More deviations now listed in the report: the last checkpoint of one seed is scored (paper: best epoch of each run on validation, mean of 3 seeds), warm-up 657 steps instead of 500, up to 80 new tokens instead of 64, length penalty 0.8 as in the authors' README (the paper's table says 0.9).
Run one seed first; `E2E_REPRO_SEEDS = [42, 43, 44]` for the spread.

## Test 4: gate operating curve (`cred-gate-curve`)

`infinitune/credibility/gate_curve.py`: margin 0.03, damage 0, 2, 5, 10, 15, 25, 40% of labels flipped, 10 cycles per level, 2,000 trusted rows (1,000 until 2026-12-24) drawn with a new seed with every earlier trusted
review removed (IMDb), and Yelp polarity as a second dataset. Rules: R1 clean promote rate at least 0.80 on both datasets; R2 no promotion at 25% or 40%; R3 the promote rate never rises by more
than 0.20 between consecutive levels; R4 the 50% crossing exists and lies between 2% and 25%. New preset `yelp-distilgpt2` (not part of any benchmark campaign).
**Changed on 2026-12-24, before any result existed:** 2,000 trusted rows instead of 1,000. In the earlier studies an undamaged update scored 0.9 points lower than the first model on average. With 1,000 rows the gate would refuse such an update often enough that R1
fails by chance in about one of five studies (simulated from the saved scores); with 2,000 rows that is below 1%. Margin, damage levels, cycles and rules are unchanged. The study now also stops if the first model is not a working sentiment model. All cycles of a dataset share one
first model and one set of trusted rows, so the intervals in the report are narrower than the truth.

## Test 2: baselines and scorer calibration (`cred-baselines`, `cred-gsm8k`)

2a `infinitune/credibility/baselines.py`: TF-IDF logistic regression (regularisation chosen by cross-validation on training rows only) on the same IMDb rows as the DistilGPT-2 run, and per-year on
HuffPost trained on 2012 and on 2016 (needs the prepared data: run after `gate-stream` or drop its progress zip in /content). It compares with the ledger's tuned runs by Newcombe interval.
Nothing is a pass/fail: the point is that "+39 points over prompting" is shown next to a bag-of-words floor.

**Result, IMDb half (MEASURED 2026-12-23, CPU; `reports/studies/`, kind `baselines`).** Same 1,000 reviews as the tuned runs (rows taken from the recorded predictions, fingerprint equal to the ledger's).

| system | accuracy on the 1,000 reviews | accuracy on all 25,000 test reviews |
|---|---|---|
| DistilGPT-2 + LoRA, seeds 42 / 43 / 44 | 0.919 / 0.918 / 0.916 | not run |
| TF-IDF + logistic regression, 16,000 random training rows, three draws | 0.913 / 0.909 / 0.911 | 0.900 / 0.901 / 0.901 |
| TF-IDF + logistic regression, all 25,000 training rows | 0.921 [0.903, 0.936] | 0.906 [0.902, 0.910] |

Tuned minus baseline is +0.3 to +1.0 points against the 16,000-row fits and -0.2 to -0.5 against the 25,000-row fit. Every interval includes zero. Paired by review for seeds 43 and 44 (seed 42 kept no
predictions), exact McNemar p is 0.42 to 0.83. So on IMDb the fine-tuned model is **not measurably better than a bag of words**. Limits: the reviews came from fast.ai's copy of the original archive, which does not
have the Hub's row order, so the 16,000 rows are random draws and not the rows the tuned runs used; `cred-baselines` in Colab repeats it with those exact rows. The HuffPost half is not run: it needs the prepared
training stream, which the results zips do not contain.
2b `infinitune/credibility/gsm8k_calibration.py`: 4-shot Qwen2.5-0.5B outputs on all 1,319 test problems scored with the project's extractor, the harness's strict and flexible rules and an oracle,
plus `lm_eval` itself. Rule: the project scorer within 3 points of the harness's flexible-extract number. The ledger's 0.340 against the Qwen report's 41.6 is the reason.

## Tests 6 to 10 (added 2026-12-17; built and unit-tested, NOT RUN on a GPU or real data)

| Colab name / runner | Test | Hardware | Time (estimate, not measured) |
|---|---|---|---|
| `scale` | 6 Qwen2.5-1.5B LoRA and Qwen2.5-3B QLoRA on GSM8K | L4 suggested | about 45 + 55 min (guesses) |
| `cred-fit-accuracy`; `scripts/mac/run_mac_checks.sh`; `scripts/windows/run_laptop_checks.ps1` | 7 fit-checker accuracy on held-out configs, and the Mac runs | Colab GPU, M4 Mac, Windows CPU | about 20 min each |
| `cred-anchor-check` (step 1, CPU) | 8 damage only the anchor can see | CPU | minutes |
| `loadtest` (now ends with a swap phase) | 9 serving under load while adapters are loaded and unloaded | GPU with vLLM | adds about 2 min to `loadtest` |
| `cred-alpaca-judge` | 10 Alpaca answers judged pairwise | GPU (answers and the open-weight judge) | about 40 min |

**Test 6, larger models** (`infinitune/bench/campaigns.py`, campaign `scale`). The existing presets `gsm8k-qwen1.5b` (LoRA, fp16) and `gsm8k-qwen3b-qlora` (nf4) through the normal benchmark
runner: same scorer, same 300 test problems, 4-shot base baseline. Nothing is a pass/fail; it answers "does it run and what does it cost at 1.5B and 3B", and whether the GSM8K gain over
prompting grows with size. Run after `cred-gsm8k`, so the scorer is calibrated first.

**Test 7, fit checker and Apple silicon** (`infinitune/credibility/fit_accuracy.py`). 4 calibration configs fit one correction factor; 6 held-out configs are then predicted and probed
(a few real training steps each); one config is built to exceed memory. Rules: F1 median relative error of the calibrated estimate on the held-out configs at most 15%; F2 no config the
checker called "runs" ran out of memory; F3 at least 5 of 6 held-out configs finished. The probe measures the training device (CUDA peak allocated, MPS driver memory sampled every 50 ms,
process RSS on CPU). On a Mac, `run_mac_checks.sh` also trains `imdb-distilgpt2` on MPS (compare with the T4's 0.919; the same seed, different hardware, so expect small differences) and
runs the TF-IDF baseline. Send back `mac_results_*.zip` / `laptop_results_*.zip`.

**Result, Windows laptop CPU (MEASURED 2026-12-31; `reports/studies/`, kind `fit_accuracy`): F1 FAILED.** The median relative error of the calibrated estimate on the six held-out
configs was 27.6% (limit 15%), and calibration made it worse than no calibration (20.5%). F2 held (nothing judged "runs" ran out of memory) and F3 held (6 of 6 finished). The one
correction factor (1.25) was fitted on distilgpt2 and gpt2 only: it then pushed the two Qwen2.5-0.5B estimates from within 3% to 27-29% high, while the two large-batch GPT-2 configs
stayed 29-30% low. The estimator should not be claimed as accurate to 15% on CPU. One device, one run.

**Test 8, anchor-only damage** (`infinitune/streaming/injections.py` kind `anchor_era_rotate`, `prep.py --plan anchor_only`). The first two experiments injected damage that the fresh
window also saw, so they could not show what the anchor adds. This damage replaces two windows of the 2014-2017 stream with OLD-era (before 2014) rows of the category most over-represented
in the old era, all with one wrong label. Before any GPU time, `prep --plan anchor_only` writes `anchor_visibility` into `prep_manifest.json`: the share of the anchor, fresh and monitor sets
whose true label is that category. Rule written now: build and run the experiment only if the anchor share is at least 3 times the fresh share and at least 0.10; otherwise the design
cannot separate the two sets on HuffPost and the test is reported as NOT POSSIBLE ON THIS DATA. The experiment runner (arms A, C, D on the anchor_only streams, new seeds) is not built.
Step 1: `cred-anchor-check` in Colab, or `python -m infinitune.credibility.anchor_check --out DIR [--raw News_Category_Dataset_v3.json]`; it writes `anchor_check_result.json` with POSSIBLE or NOT POSSIBLE ON THIS DATA.

**Result (MEASURED 2026-12-23, from the held-out sets saved by the earlier runs, file hashes checked; `reports/studies/`, kind `anchor_check`): NOT POSSIBLE ON THIS DATA.** The rule picks TRAVEL: 0.413 of the
anchor, 0.169 of the fresh pool, ratio 2.4, below the required 3. The GPU experiment is not built.
The rule has a flaw that I noticed only after seeing this number: it compares the anchor with the whole fresh POOL (2012 to 2017, old era included), while the gate scores only the newest rows of that pool. At the
four damaged checks TRAVEL is 8.4%, 8.5%, 3.1% and 2.8% of that window, 4.9 to 15 times less than in the anchor. The verdict is not changed after the fact. A corrected test would need a new rule written down
first, and new seeds; no model has been trained on this design, so that is still possible. It would show protection of old knowledge only: TRAVEL is 2.5% to 4.2% of the headlines in the next six months.

**Load test, changed on 2026-12-24 before its vLLM half has ever run:** each level now measures about 100 requests (the first PEFT run judged 0.25 req/s by 9 requests), the sweep starts at 1 req/s and goes lower only if that fails, and an engine whose single request on an idle server
is slower than the limit is reported as "not possible at this limit". The PEFT engine answers streamed requests one at a time, so PEFT against vLLM shows sequential against batched serving; its token rate counted pieces of the stream (106 of 128 tokens), so 10.9 tokens/s was about 17% too low.

**Test 9, serving while adapters swap** (`infinitune/serve/swap_load.py`, swap phase of `bench loadtest`). After the QPS sweep, the vLLM backend keeps a steady load at half the highest
QPS that met the SLO while a new runtime LoRA adapter is loaded every 10 s and the oldest unloaded (120 s). Rules: S1 no failed request; S2 p95 latency during swap windows at most 1.10
times the steady p95; S3 every load and unload succeeded and at least 5 swaps happened; S4 no answer came from an adapter already unloaded. Checked against a fake vLLM app only.

**Test 10, Alpaca answer quality** (`infinitune/credibility/alpaca_judge.py`). The Alpaca result is a held-out loss, which shows the model learnt the dataset's wording, not that its answers
are better. Stage `generate` (GPU) reuses or runs `alpaca-qwen0.5b` and writes greedy answers (up to 256 new tokens) from the tuned model and from the base model with the adapter off, for the
first 200 of the preset's 300 held-out prompts. Stage `judge` asks the judge twice per prompt, once in each order; only a verdict that survives the swap counts as a win. Judge, decided before any run: the open-weight `microsoft/phi-4` (14B, MIT licence, not gated), 4-bit on the Colab GPU, greedy decoding, no API key; it is a different model family from the Qwen models being compared. Optional second judge, reported separately: Claude Opus 5.5 (`claude-opus-5-5`, official `anthropic` SDK, server-side refusal fallback on), which needs Console API credentials (a claude.ai Pro plan does not include them). Rules: J1 TUNED BETTER if the 95% Wilson interval of the tuned share of decisive pairs is above 0.5, BASE BETTER if below, otherwise NO CLEAR DIFFERENCE; J2 the verdict may be quoted only if at least 70% of prompts get the same verdict in both orders. A judge that cannot load or be reached gives NOT RUN. Re-judge saved answers: `python -m infinitune.credibility.alpaca_judge judge --generations generations.jsonl --out alpaca_judge [--backend hf|anthropic]`.

## What each result may and may not be used to claim

- Test 1 K1 holding supports "on a clean drifting stream, updating continually beat a frozen model by X points (three seeds)". It does not support "beat retraining" (Y is not a retrain).
- Test 5 passing supports "adapters reached the server within Y s at p95 over N promotions, on one GPU with a local broker".
- Test 3 REPRODUCED supports "the training and decoding path reproduces the paper's BLEU within 2 points with these deviations"; CLOSE and NOT REPRODUCED are reported as they are.
- Test 4 shows where the gate flips on two sentiment datasets with label-flip damage; it says nothing about other damage types.
- Test 2a supports "the fine-tuned model matches a TF-IDF classifier on IMDb" and removes any claim that it beats one.
- Test 2 shows the floor and the scorer's agreement; it supports or removes a claim, it is not a result of its own.
- Test 6 supports "trained and evaluated at 1.5B (LoRA) and 3B (QLoRA) on one GPU" with the measured memory and time; not a scaling law.
- Test 7 F1-F3 holding supports "the fit checker's calibrated estimate was within 15% (median) on held-out configs on this device"; one device per run.
- Test 8 can only be claimed if the visibility rule passes AND the experiment is built and run; until then say nothing about anchor-only damage.
- Test 9 supports "adapter swaps under load did not fail requests and raised p95 by at most X%" on one GPU with vLLM.
- Test 10 TUNED BETTER with J2 met supports "an open-weight judge model (phi-4) preferred the tuned 0.5B model's answers in X% of decisive pairs (n, interval)"; one judge, one seed.

## Checks done without a GPU (2026-12-15)

Unit tests on tiny hermetic models: `tests/test_credibility_*.py` (baselines, gsm8k, gate curve, clean stream, propagation, e2e), and the existing colab/notebook tests updated for the new campaigns.
The clean-stream design and the propagation analysis also ran end to end on the toy world through a real KRaft broker (`scripts/gate_stream_kafka_smoke.py --design clean`); toy numbers are not findings.
