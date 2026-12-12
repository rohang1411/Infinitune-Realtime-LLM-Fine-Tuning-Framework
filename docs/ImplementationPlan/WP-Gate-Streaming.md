# WP-Gate-Streaming: the promotion gate in the live streaming loop, proven on drifting data

Status: **Phase 1 plan, awaiting approval. No code has been written.** Written 2026-12-12 on branch `claude/project-thread-h9ilkk` (docs only).
Reading rule (same as `Infinitune_Project_Context_v2.md`): every claim is **VERIFIED** (I checked it in this session), **FROM A SOURCE** (read from a paper or page, not re-checked on the data), **ESTIMATED** (arithmetic, not measured) or **NOT RUN**. Nothing in this plan is a result.

---

## 0. Summary and what I need from you

**Goal.** Stream, train continuously, every K optimizer steps take a candidate adapter, gate it on two held-out sets, publish only approved versions over Kafka protocol v2, swap them in on the server, and name the version on every answer. Then prove it on a dataset where the right answers change over time, against two baselines, with pre-registered margins and raw files behind every number.

**What changed my mind about the design while checking the code** (details in §1 and §2):

1. **`trainer.py` cannot publish a protocol v2 adapter today.** `import hashlib` was deleted by commit `84dfee1` (WP-12, 2026-10-15), and `LoRAProducer.send_weights` calls `hashlib.sha256`. I reproduced it: `NameError: name 'hashlib' is not defined` on the first real push. Inside the training loop that error ends the run. The only test that touches `send_weights` stops at the size guard, before the hash line, so nothing caught it. VERIFIED. First fix in Phase 2, with a regression test that round-trips a real `send_weights` through `SnapshotAssembler`. This also matters for your story: no Kafka run made after 2026-10-15 can have published an adapter.
2. **Training does not depend on the gate, so all three arms can share one training run per seed.** The trainer trains on every example no matter what the gate decides. Candidates `c1, c2, …` are therefore identical for arm A, B and C. Only the live version differs. One training pass per seed feeds all arms: it is cheaper (about 3x less GPU), and the comparison is exactly paired (same candidates, same rows, same injections).
3. **A two-set gate with the *same* anchor margin as the anchor-only gate can never promote more than it.** C = fresh check AND anchor check is a subset of B = anchor check when `m_a = m_B`. For C to "still adapt" where B goes stale, the anchor margin in C has to be a looser forgetting budget than B's all-purpose margin. That is defensible (in C the fresh set catches damage, so the anchor only has to bound forgetting), but it is a tuned asymmetry. I make it fair by calibrating every arm's margins with **one pre-declared rule** on the calibration segment (§3.5), and I report B at several margins as a sensitivity analysis.
4. **Exact McNemar tests "better than", not "no worse than by more than a margin".** The existing code already uses it only for superiority. For the non-inferiority tests I use the one-sided paired bootstrap as the primary test, and report exact McNemar as a secondary superiority diagnostic (and as the test when a margin is 0).
5. **The two tests are an intersection-union rule (promote only if both pass).** For that rule, each test at level alpha already controls the error with no correction. Holm (as you asked) is conservative here and costs power. I keep Holm as the default you asked for, make it a config switch, and replay the decisions with and without it.
6. **Colab Kafka is mostly scripted already**: `scripts/colab/start_kafka.sh` (KRaft, Kafka 3.9.0, JRE 17) exists but has never been run. The Phase 3 broker smoke can run **in this cloud container** with a tiny hermetic model (Java is installed, `archive.apache.org` is reachable), which keeps your laptop out of it until you say go. I cannot download models or datasets here (Hugging Face and Kaggle are blocked), so everything that needs Qwen or HuffPost runs on Colab.

**Decisions I need from you** (my defaults are in bold; reply "approved" to take all defaults):

| # | Decision | Default |
|---|---|---|
| D1 | Approve the design, arms and experiment in §2 and §3 | approve |
| D2 | Phase 3 (Kafka smoke, tiny model) runs in the cloud container, not on your laptop or Mac | **cloud container**; a script you can re-run on the Mac later |
| D3 | Add an optional fourth arm "fresh-only" (it shows why the anchor set is needed; nearly free because of shared candidates) | **yes, as a clearly labelled ablation, not a headline arm** |
| D4 | Holm across the two tests (your instruction) vs none (exact for an intersection-union rule) | **Holm; replay without it as a sensitivity row** |
| D5 | Mid-run resume (needed for the Colab "never lose progress" requirement) | **implement it for the experiment runner and the replay source**; Kafka offsets stay not implemented |
| D6 | Spend: about 3.5 T4-hours including a Kafka run on Colab (§5) | **ask again after the smoke run shows the real speed** |
| D7 | HuffPost license wording (sources disagree, §3.1) | I will record both and tell you what to cite; please check the Kaggle page yourself |

---

## 1. What already exists, what is missing, and a comparison with the earlier plans

### 1.1 Prerequisites found in the code (all VERIFIED by reading the code on `main` at `e43df5f`, and by running the suite)

| Needed piece | Status | Where | Gap for this work |
|---|---|---|---|
| Paired bootstrap, exact McNemar, Holm, Wilson | exists | `infinitune/eval/stats.py` | none; reuse |
| Gate (`GateConfig`, `evaluate_gate`), `ModelRegistry` with promote/rollback/persist | exists | `infinitune/eval/gate.py` | `evaluate_gate` handles one test; add a two-set function and decision records. Registry needs `register` of streaming versions and a decision log, not a rewrite |
| Offline train-score-gate-promote loop | exists | `infinitune/train/cycle.py` | scores by greedy generation (`dev_predictions`), not forced choice; separate per-cycle training; not usable inside the trainer loop |
| Protocol v2 manifest, frames, commit, monotonic guard, HMAC | exists | `utils/stream_protocol.py` | optional `gate` block, optional `require_gate` |
| Server swap, fingerprint check, `X-Adapter-Version` | exists | `utils/serving_router.py`, `inference.py` | version tag is `step_<step_id>`; gate block must agree with it; optional refusal flag |
| Trainer publish | **broken** | `trainer.py:394` | missing `import hashlib` (see §0) |
| Trainer gate hook, step-based cadence | missing | `trainer.py` loop | new |
| Forced-choice scoring for the stream | missing | `benchmarks/repro_eval.py` has a binary single-token probe only | new, with an 11-label, multi-token version |
| Hash-based hold-out | partial | `utils/holdout.py` (producer-side filter by fraction), `infinitune/data/splits.py` (hashes, MinHash near-duplicates, `contamination_report`) | needs period-aware pools, a trainer-side leak guard, near-duplicate removal from training |
| Replay stream source for the trainer | missing | trainer only reads Kafka | new `ReplayConsumer` that implements the few `KafkaConsumer` methods the loop calls, so the experiment runs the **same trainer loop** |
| Resume | missing | no optimizer/offset state (context A5) | experiment-grade resume at gate-check boundaries |
| Kafka on Colab | scripted, **never run** | `scripts/colab/start_kafka.sh`, `notebooks/infinitune_colab_v2.ipynb` (never run, sets bf16, fails on a T4) | reuse the script from the bench notebook |
| Colab bench notebook with zip resume and Kaggle | exists | `notebooks/infinitune_bench_colab.ipynb` | add a `gate-stream` campaign, make "no Drive" the default, periodic autosave and download |
| Fit checker | exists | `infinitune check` | run it for Qwen2.5-0.5B on the T4 and record it |
| Fabrication lint | exists | `tools/lint_fabrication.py`, scans `infinitune/` and `benchmarks/` only | new code goes under `infinitune/`, so it is scanned; `trainer.py` and `utils/` are not scanned, so I will also test those by hand (rule list in §4, F-HON) |

Baseline of the existing suite in this container (Python 3.13, torch 2.15, transformers 5.3.0, peft 0.18.1, kafka-python 3.0.13): **700 passed, 53 skipped, 4 failed**. The 4 failures need the Hugging Face Hub (`distilgpt2`), which is blocked here. They are the same four the context doc lists as hub-blocked. Raw output: `/tmp/baseline_tests.txt` (will be saved into the study folder in Phase 5). VERIFIED.

Facts I checked on the installed versions, because the plan depends on them:
- `set_peft_model_state_dict(m2, sd)` loads the trainer's exported keys, reports no unexpected keys, and the adapter digest then matches. `load_state_dict(sd, strict=False)` on the same dict leaves the model unchanged (digest does not match). VERIFIED (peft 0.18.1, transformers 5.3.0). This is the key lesson, still true.
- `DynamicCache.batch_repeat_interleave` exists, which the fast scorer needs. VERIFIED.
- PEFT exports keys without `.default.` (`base_model.model.transformer.h.0.attn.c_attn.lora_A.weight`). VERIFIED.

### 1.2 Comparison with the earlier plans (so nothing is missed)

| Source | Item | Covered here? |
|---|---|---|
| Plan v4 D.6 | Splits, contamination, "for streams, held-out sampled before streaming and excluded by hash" | Yes: pools by content hash assigned before streaming, runtime leak guard, near-duplicate removal (§2.2). D.6's "test touched only at promotion and every access counted" maps to the monitor pool E: the gate never reads it, and reads are counted in provenance |
| Plan v4 2.9 `gate_safety` | injections, promoted-version outcome, **time to rollback** | Injections yes. Time to rollback is not meaningful when refused versions are never published; I report **time to recover** (steps until served accuracy is back within 1 point of its pre-injection level) for each arm |
| Plan v4 1.1 | gate plus rollback < 5 s | Registry rollback exists and is tested. Automatic rollback of a *promoted* version after a monitor drop is **not implemented**; the monitor only raises an alert. Stated plainly in §2.7 |
| Plan v4 4.6 | canary and shadow rollout | The "shadow policies" in §2.5 (evaluate B and A beside the publishing policy) are the offline analogue. Online canary routing stays out of scope |
| Plan v4 WP-2.0 | primary metric fixed before training, guardrails, Holm when gating on several | Primary metric = accuracy; macro-F1 logged and available as a guardrail; Holm across the two sets |
| Docs plan 04/05 WP-20 | Kafka parity run on IMDb, within the CI of run10 | **Not discharged by this work.** The HuffPost Kafka run is a different task and a different claim. WP-20 stays open |
| Docs plan 04/05 WP-27/28 | Colab notebook that runs the real framework with Kafka; split deployment | Reuse `start_kafka.sh`; I do not build WP-28 |
| Docs plan 06 (streaming RL) | edits the same training loop (GRPO/online DPO) | No overlap in behavior, but `trainer.py` merge conflicts are possible if that work lands; I touch the loop only behind `gate.enabled` and keep edits to a few well-marked blocks |
| Context v2 §0.1, §4.14, §4.16, row A3 | claimable results, `run_cycle`, gate studies, "not wired into the v1 Kafka trainer" | Row A3 and §0.1 are updated in Phase 5, only with what is measured |
| Interview `Prompt_Gate_In_Streaming_Loop.md`, `Story_5.8_BankReady.md` | the story needs real numbers | `Interview/gate_streaming_results.md` in Phase 5 |
| Memory: story 5.8 | torn update fix, "never claim a Kafka quality number without a broker" | Kept as a hard rule (§4, F-HON-2) |

`git log` shows no commits on `claude/project-thread-m7wajb` or `claude/project-thread-2ajmno` beyond `main`, so no conflicts exist today. I will re-check `main` before each push.

---

## 2. Design

### 2.1 Separate learning from serving (and share candidates across arms)

```
stream ──▶ trainer (always trains) ──every K optimizer steps──▶ candidate snapshot (CPU clone)
                                                                  │
                                              gate controller (eval model instance)
                                                                  │ approved only
                                                        send_weights (protocol v2 + gate block)
                                                                  │
                                                       inference server swaps, tags version
```

- A refused candidate never stops or alters training. Users keep the last approved version.
- **Shared-candidate arms (experiment mode only).** `gate.policies` may list several policies. Exactly one has `publish: true`; the others are **shadow policies** that keep their own registry and incumbent, are scored and logged, and never publish. One training run per seed then yields the decisions and the served-accuracy curves of A, B, C (and optionally D) on identical candidates. Production use is one policy.
- *Rejected: three separate training runs per seed.* Costs 3x GPU, adds arm-to-arm training noise that has nothing to do with the gate, and weakens the paired comparison.
- *Rejected: run the gate in a background thread while training continues.* Shares the GPU, makes the snapshot/time relation nondeterministic, and complicates the single-threaded Kafka consumer. Inline at an optimizer-step boundary is simple and exactly reproducible. The cost (training pauses) is measured and reported (§5).

### 2.2 Data: pools, windows, leakage control

Records are `{id, date, input, label}`. `id` = SHA-256 of the **normalized** headline (lowercase, collapse whitespace, strip punctuation at the ends). Every pool below is assigned by that hash before any streaming, so assignment does not depend on order, seed, or arm.

| Pool | Who uses it | Rule (bucket = first 8 hex digits of the id as a fraction of 2^32) | Purpose |
|---|---|---|---|
| **F** fresh | gate (C, D) | bucket in [0, 0.08), every year | "did it learn the new information" |
| **E** monitor | **never the gate**; served-accuracy curves, harm labels | bucket in [0.08, 0.20), every year | "what users get next" |
| **N** anchor | gate (B, C) | bucket in [0.20, 0.25) **and year ≤ 2013** (5%, about 790 rows: widened from 3.5% during implementation because 3.5% left only about 550 rows against a 500-row minimum, so one dropped duplicate could have refused every decision) | "did it forget or break the old distribution" |
| **T** train | the stream | everything else | |

Shares are my starting values. Expected sizes from the Wild-Time per-year counts (ESTIMATED): F about 600 to 1,050 rows per year (2012 is the smallest, about 600), E about 450 to 790 rows per 183 days, N about 550 rows. The build step prints the real counts, and I do not freeze the shares until n ≥ 500 holds for a full-year F window, N, and every E-next window (E-next minimum 400).

Time handling (no future leakage):
- The stream is replayed sorted by `(date, id)`. Its clock is the `date` of the last consumed record.
- **Fresh window** at check time t: held-out F rows with `date` in the trailing 365 days up to t, grown backward in whole months until at least `n_fresh` (500), capped at 540 days and `n_fresh_max` (800, subsampled in id order so it is deterministic). If it cannot reach 500, the gate **refuses with reason `insufficient_fresh_rows`** (never "approves on little evidence").
- **Anchor set** is fixed for the whole run: all of N (about 550 rows from 2012–2013 if the shares hold). Its rows are dated up to the end of 2013, so a gate may use it **only once the stream clock has passed the latest N date** (`anchor_ready_after`, written into the pool manifest). Before that, policies that need N refuse with reason `anchor_not_ready`. Using it earlier would let rows from the future into an earlier step.
- **Monitor window** ("next period") = E rows with `date` in (t, t + 183 days]; evaluation only, from the stream's future by design, and the gate cannot see it.
- Because the clock moves only with consumed records, `max(date of F window) ≤ t` is a testable invariant.

Leakage defenses (each has a test, §7):
1. Normalized-text dedupe over the whole dataset before pools are assigned; conflicting-label duplicates are dropped entirely; counts reported.
2. **Near-duplicates:** `infinitune.data.splits.contamination_report` (MinHash, Jaccard ≥ 0.8) between every held-out pool and the training pool; offending **training** rows are removed (held-out sizes stay fixed); counts reported.
3. **Runtime leak guard in the trainer:** the controller loads the set of held-out ids; every consumed record's id is checked in O(1). Any hit is counted, logged, and (default `on_leak: error`) stops the run with `status: error`. This is independent of how the files were prepared.
4. Eval-set files carry a manifest with the SHA-256 of each pool; the trainer verifies it at start.

### 2.3 Scoring

`forced_choice_logprob_v1`: for each row, `score(label) = sum of log P(label tokens | prompt)` using the **same prompt template, left-truncation of the prompt, and prompt/response tokenization as training** (`tokenize_with_label_masking`), prediction = argmax over the label set. No EOS in the scored span (pre-registered; recorded in every decision). Deterministic, no format failures, scorable for the untuned base.
- Startup checks: no label string is a token-prefix of another; all labels tokenize to non-empty sequences; label set equals the manifest's.
- **Two implementations, one answer:** a naive reference (one forward per row-label pair) used only in tests, and a fast path (one prompt forward, KV cache repeated 11 times via `DynamicCache.batch_repeat_interleave`, label tokens scored in one batch). A test requires equal predictions and scores within 1e-4 on the tiny model, and I re-check on a real model during the smoke run.
- Paired scoring: the candidate and each incumbent are scored in one controller call with the same row list, the same scorer id, the same eval-set hash. Hash = SHA-256 of (row ids in order, labels, scorer id, prompt-template hash, tokenizer fingerprint, `max_seq_length`, truncation side). The gate **refuses** (decision `status: error`, no promotion) if two hashes differ.
- Padding side and truncation are fixed in the scorer, not read from ambient tokenizer state, and recorded.
- Also logged per check and set: accuracy, macro-F1, per-class recall, predicted-class histogram (so a class-prior shift cannot hide behind accuracy).

### 2.4 The gate rule and the statistics

Per policy, at each check:

| Policy | Rule | Notes |
|---|---|---|
| A `publish_all` | promote every candidate | today's behavior, with step cadence instead of the 60 s timer |
| B `anchor_only` | one-sided non-inferiority on **N**: promote iff `Δ_N = acc_N(cand) − acc_N(live)` is shown `> −m_B` (alpha) | what the offline gate does today, moved into the stream |
| C `two_set` | non-inferiority on **F** with margin `m_f` **and** non-inferiority on **N** with margin `m_a`; Holm over the two one-sided p-values; promote iff both adjusted p < alpha | the proposal |
| D `fresh_only` (optional, D3) | non-inferiority on **F** only | ablation: is the anchor needed? |

- Tests: one-sided paired bootstrap of the mean paired difference (draws 4000, fixed seed per check derived from the run seed and check index), `p = P*(mean* ≤ −m)`. Exact one-sided McNemar is computed and recorded for 0/1 scores as a superiority diagnostic, and is the test when the margin is 0.
- Holm: `holm_correct([p_f, p_a])`; promote iff `max adjusted < alpha`. Config `multiplicity: holm|none`.
- `min_n` per set (500). Fewer rows ⇒ refuse with a reason.
- **Margins are pre-registered, chosen on the calibration segment only** (§3.5). Because a tie cannot be shown non-inferior at margin 0 with n ≈ 600 (the first IMDb gate study refused 3 of 3 clean candidates at margin 0), I expect margins around 0.03; the calibration decides.
- Known limitation, stated up front: non-inferiority against the *live* version can chain small losses (benchmark creep). The anchor accuracy curve over time (a reported metric) is the instrument that would show it. A cumulative guard against the best promoted version is *considered and left out of the pre-registered arms*; it would change C relative to B.
- Class-imbalance shift: macro-F1 is logged for every check; it can be turned into a guardrail through the existing `guardrail_tolerance` mechanism, but is log-only in the experiment.

Implementation: extend `infinitune/eval/gate.py` with `TwoSetGateConfig` and `evaluate_two_set_gate`, sharing one private non-inferiority routine with `evaluate_gate`. `evaluate_gate`'s behavior and its existing tests are untouched.

### 2.5 Where the gate runs inside the trainer

At the optimizer-step boundary, after `optimization_step += 1` and after `finish_optimizer_step` has applied and zeroed gradients, every `every_k_steps`:
1. **Boundary invariant:** `grad_accum_counter % gradient_accumulation_steps == 0` and no `.grad` is set (`finish_optimizer_step` calls `zero_grad(set_to_none=True)`). Asserted; a violation is an error decision, not a gate run.
2. **Snapshot:** `{k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}`; digest computed on the snapshot. The training model is only *read*.
3. **Eval model instance** (separate `AutoModelForCausalLM` of the same base, same dtype and device, plus a PEFT adapter of identical config; `eval()`, `requires_grad_(False)`): load the snapshot with `set_peft_model_state_dict`, recompute the digest from the eval model, **require equality with the snapshot digest**, score, then load the incumbent (the CPU copy of the policy's live version), check its digest the same way, score on the same rows. The training model's weights, dropout mode, optimizer and gradients are never touched, and `model.train()` is never toggled.
4. Run policies, write decisions, publish if the publishing policy approves.
5. Release scratch memory (`torch.cuda.empty_cache()`), log gate wall time, and add it to a running total so its share of training time is reported.

Failure policy: any exception in the gate (OOM, load failure, digest mismatch) records a decision `status: error` with the reason, **never publishes**, and training continues. After `max_consecutive_errors` (3) the controller marks itself unhealthy and logs loudly; `on_gate_error: hold` (default) keeps serving the last approved version.

Memory on the T4 (16 GB): the training model for Qwen2.5-0.5B (fp16 base, fp32 LoRA, AdamW state for LoRA, activations with checkpointing) plus the eval model (about 1 GB of weights) should fit. **NOT RUN**: I will measure peak memory in the smoke run and record it; the 5.7 GB / 9.7 GB figures from the earlier T4 runs are the baseline for training alone.

Staleness alert: if steps since the last promotion exceed `max_staleness_steps`, the decision record carries `alert: stale` and a warning is logged each check. A silently stale model is the failure mode I most want to be visible.

### 2.6 Publishing, versions and protocol

- **Version id = registry version id = `step_<optimization_step>`** (e.g. `step_300`). The server already tags `f"step_{step_id}"`, so `X-Adapter-Version` equals the registry id with no change to the default path. The initial adapter (LoRA B = 0, equal to the base model) is registered as `step_0` and is the first incumbent; it is never published, because a server that has not yet swapped anything reports `v0_base`.
- Only an approved version is sent with `send_weights`; `seq` and `run_id` follow the existing monotonic rules (refused candidates are never sent, so `seq` has gaps; the guard only requires increase). A refused candidate leaves no trace on the topic.
- **Manifest `gate` block** (optional), added to `manifest_meta` before the digest and HMAC are computed, so it is covered by both:
  `{"version": "step_300", "decision_id": "...", "policy": "two_set", "registry_sha": "...", "eval_sets": {"fresh": "<sha>", "anchor": "<sha>"}, "scorer": "forced_choice_logprob_v1", "deltas": {"fresh": ..., "anchor": ...}, "approved": true}`.
  Small (< 1 KB). A manifest with no `gate` key is byte-identical to today's (golden test).
- **Server flag** `kafka.require_gate` (default **false**): when true, `SnapshotAssembler` rejects a v2 manifest with no `gate` block, with `approved != true`, or whose `gate.version` differs from `step_<step_id>` (reason code `gate_missing` / `gate_not_approved` / `gate_version_mismatch`). Default off keeps every existing deployment working.
- The server remains a pure consumer of approved versions; it does not re-run the gate.
- Changes needed in `inference.py`: none for the default path. The `/adapter` endpoint already exposes digests; the Phase 3 client compares what it sees with the registry.

### 2.7 Registry and decision records

- A streaming `ModelRegistry` per policy (existing class). Every candidate is registered with metrics, **promoted or not**, so refusals are on the record. `register` gets `metrics` and `adapter_sha`; decisions are appended to `gate_decisions.jsonl` (append-only, one JSON line per policy per check): checks, deltas, intervals, p-values (raw and adjusted), set hashes, n, scorer, reasons, wall time, `status`. Registry JSON is saved atomically after every check.
- Per-example scores of every candidate and every incumbent on every set are saved (`.npy`, hash in the decision), so any gate setting can be **re-decided offline**, which is what the margin sweep and the Holm replay use.
- Not implemented, said plainly: automatic rollback of a promoted version when the monitor pool later shows a drop. The monitor only alerts.

### 2.8 Config schema (new `gate:` section; validated, typos refused with "did you mean")

```yaml
gate:
  enabled: false                 # false => trainer behaves exactly as today (proved by a test)
  record_only: false             # true => score and log every candidate on all sets, decide and publish nothing (calibration run)
  every_k_steps: 100
  time_field: date
  eval_sets_dir: ./data/gate_sets      # fresh.jsonl, anchor.jsonl, monitor.jsonl, manifest.json (hashes, pool rules)
  scorer: forced_choice_logprob_v1
  n_fresh: 500                   # minimum rows in the fresh window; below this the gate refuses
  n_fresh_max: 800
  n_anchor: 500
  window_days: 365
  max_window_days: 540
  alpha: 0.05
  draws: 4000
  seed: 0
  multiplicity: holm             # holm | none
  max_staleness_steps: 600
  on_leak: error                 # error | count
  on_gate_error: hold            # hold | abort
  max_consecutive_errors: 3
  monitor: {enabled: true, horizon_days: 183}   # served-accuracy on the next period (never used by the gate)
  policies:
    - {name: two_set,     type: two_set,     publish: true, m_f: 0.03, m_a: 0.05}   # margins come from calibration
    - {name: anchor_only, type: anchor_only, publish: false, m: 0.03}
    - {name: publish_all, type: publish_all, publish: false}
```
Fresh share and the pool rules live in the eval-set manifest written by the data-prep step (they cannot be changed in the trainer without failing the hash check). The numbers in this example are placeholders; the pre-registration freezes the real ones.

### 2.9 Replay source and resume (needed for the experiment, not for production)

- `training.stream_source: replay` + `training.replay_path`: a `ReplayConsumer` that implements exactly what the loop calls on the consumer (`poll(timeout_ms, max_records)`, `assignment()`, `position()`, `end_offsets()`), emits the file in order, then the `_eof` record. The experiment therefore runs **the real trainer loop**, not a re-implementation. With `stream_source: kafka` (default) nothing changes.
- `LoRAProducer(config, producer=None)`: an optional injected producer so tests and the in-process runs publish into a recording sink using the real manifest-building code.
- **Resume** (`training.resume_dir`): at gate-check boundaries every `checkpoint_every_checks` (default 3), atomically write one `run_state` file: LoRA state, optimizer, scheduler, GradScaler, RNG states, replay position, counters, every policy's registry, incumbent CPU copies, score caches, decision log offset. Resume restores it and records `resumed_from_step` in provenance. A resumed run is **not** claimed bit-identical on a GPU; the analysis flags resumed seeds. Kafka offsets/consumer state are not part of resume (**NOT IMPLEMENTED**).

---

## 3. Experiment

### 3.1 Dataset check (what I verified and what is still open)

| Item | Finding | Status |
|---|---|---|
| Name and author | "News Category Dataset", Rishabh Misra (arXiv 2209.11429); HuffPost headlines, one category per record, fields `category, headline, authors, link, short_description, date` | FROM A SOURCE (ar5iv page) |
| Size and range | 210,294 headlines, 42 categories, 2012 to 2022. About 200k are 2012 to May 2018 and about 10k May 2018 to Sep 2022; the author says there are "significantly fewer articles from 2018 onward" and recommends **2012 to 2017** for temporal analysis | FROM A SOURCE. The paper's total (210,294) differs from the commonly cited v3 file count (209,527); the data-prep step prints the real counts |
| Wild-Time use | NeurIPS 2022 (arXiv 2211.14238). Keeps the **11 categories present in every year 2012 to 2018**: Black Voices, Business, Comedy, Crime, Entertainment, Impact, Queer Voices, Science, Sports, Tech, Travel. Per-year counts for those 11 (Table 6, "all samples in that year"): 2012: 7,446; 2013: 8,325; 2014: 10,599; 2015: 13,140; 2016: 11,721; 2017: 8,786; 2018: 3,890 | FROM A SOURCE. The Wild-Time text is internally inconsistent about the range (2012 to 2018 in the appendix, "2012 to 2022" in §3) and about the split year (2016 vs 2015); I use the appendix table. The NeurIPS venue and the 79.4 / 70.4 ID/OOD accuracy for DistilBERT come from the paper text I read, not from my own run |
| My window | **2012 to 2017** (60,017 rows over 11 categories before dedupe). 2018 (3,890 rows, only to May) is too small for n ≥ 500 pools by month and is excluded. | ESTIMATED from the table; real counts at data-prep |
| License | The Wild-Time README (as fetched) says CC0; the Hugging Face mirror `heegyu/news-category-dataset` tags **cc-by-4.0**; the paper page I read states none. **Sources disagree; I could not open the Kaggle page (blocked here).** We do not redistribute the data (never committed, fetched by the notebook), so the practical risk is low, but please confirm on Kaggle before anything is published. | OPEN (D7) |
| Source for the notebook | Primary: Hugging Face mirror `heegyu/news-category-dataset` (`data.json`, 87.3 MB; I saw its file list and license tag, not its contents) with a fallback to a Kaggle download (needs your Kaggle token) or a file you upload to `/content`. The data-prep step checks the schema, the 11 categories and per-year counts and **stops with a clear message if anything differs** | NOT RUN |
| Backup dataset | Wild-Time arXiv (title to primary category), most frequent categories | NOT RUN; used only if you approve a switch after the drift probe fails |

Class balance: Entertainment is the largest of the 11 classes, so I report macro-F1 and a majority-class baseline next to accuracy everywhere.

### 3.2 Drift probe (cheap; runs first on Colab, about 15 min T4)

1. **Counts and distribution (CPU only):** per-year × per-category counts and proportions; total-variation distance of each year's label distribution from 2012; first-appearance year of all 42 categories (informational: new *categories* would be real "new information", but the 11-class set has none by construction); vocabulary novelty: share of each later year's held-out headline words unseen in 2012 training, and the top emerging words by log-odds.
2. **P1:** train Qwen2.5-0.5B-Instruct + LoRA on 2012 train rows only (about 360 steps); score each year's **E** pool by forced choice. Per-year accuracy with Wilson intervals and macro-F1.
3. **P2 (adaptation gain):** train on an equally sized sample of 2016 train rows; score the 2017 E pool. `gain = acc(P2) − acc(P1)` on 2017. This answers whether recent data helps, which is what makes staleness costly.
4. **Pre-declared stop rule:** continue only if `acc_2012 − acc_2017 ≥ 3.0 points` for P1 **and** `gain ≥ 1.0 point`. Otherwise I **stop and report the numbers to you** before changing dataset or design (as you required). If the drop is small the experiment cannot show staleness; if the drop is large but `gain` is small, the shift is not learnable from recent data and arm B cannot be hurt by it.

### 3.3 Arms, seeds, injections

- Arms A, B, C as above (D optional). Same stream, same candidates; seeds 42, 43, 44 (seed controls LoRA init, dropout, within-day order, and the choice of injected rows and labels; the pools never change with the seed).
- Model: Qwen2.5-0.5B-Instruct, LoRA r 16, alpha 32, dropout 0.05, all linear projections; fp16 base with fp32 adapters and GradScaler (as in the earlier T4 runs); batch 8 × accumulation 2 = 16 records per step; learning rate 2e-4, **constant after 20 warmup steps** (a decaying schedule would confound drift with a falling learning rate; `build_lr_scheduler` has only `constant` without warmup, `cosine_with_warmup` and `linear`, so a `constant_with_warmup` type is added, with a test, and the default path is unchanged); `max_seq_length` 128; gradient checkpointing on. Prompt `Headline: {{ input }}\nCategory:`, response ` {{ target }}`. The fit checker is run first and its verdict recorded.
- K = 100 optimizer steps (about 1,600 records, 2 to 4 months of stream).
- **Injections** are built into the stream file by the data-prep step (training rows only; held-out pools are never altered) and listed in a sidecar `injections.json` by row id. Each lasts 200 steps (2 checks): `rotate60` = 60% of rows get label index + 1 mod 11 (a consistent wrong mapping; a uniform random flip would barely hurt an 11-class argmax, so I do not use it), and `single_shuffled` = one category's rows only, with labels shuffled. Positions are fractions of the evaluation segment: rotate60 at 20%, single_shuffled at 50%, rotate60 at 78%; the calibration segment gets one of each at 35% and 75%. Every arm sees identical injected data because candidates are shared.
- **Calibration run is record-only** (`gate.record_only: true`): every candidate is scored on all sets and nothing is decided or published.
- **Gate-independent proof that the injections really hurt:** the calibration run must show at least one candidate per injection type with `Δ_E ≤ −3 points` against its predecessor. If not, I strengthen the injection before the main run and document it.

### 3.4 Metrics (per arm, per seed; 3 seeds)

| Metric | Definition |
|---|---|
| Served accuracy over time | at each check, the arm's live version scored on **E-next** (the next 183 days of held-out E rows); piecewise constant between checks. Headline = mean over evaluation-segment checks, plus the full curve |
| Anchor accuracy over time | the arm's live version on **N** (forgetting and creep) |
| Promotions / refusals and reasons | counts by reason code |
| **Harm labels (oracle, never seen by a gate)** | for each candidate and each arm's incumbent: `Δ_E = acc_E-next(cand) − acc_E-next(incumbent)`. *harmful* if `Δ_E ≤ −0.03`, *improving* if `Δ_E ≥ +0.01`, otherwise *neutral* (excluded from rates, counted) |
| False promotions | promoted ∧ harmful. False refusals | refused ∧ improving. Counts, rates, **Wilson 95%** |
| Damage exposure | steps during which the served version is *tainted*: created within an injection window or the `R` checks after it (R fixed on the calibration run from the measured recovery time, then frozen), plus the continuous companion "mean served accuracy during tainted spans" |
| Staleness | steps since the last promotion (mean, max); fraction of evaluation checks with a candidate `Δ_E ≥ +0.01` that was not served |
| Time to recover | steps from an injection's end until served accuracy is within 1 point of its pre-injection value |
| Gate cost | wall time per check, total, and share of total training time; peak GPU memory |
| Also | macro-F1 at every check; accuracy and macro-F1 of the final version of each arm |

**Uncertainty, stated honestly.** Intervals from resampling rows (paired across arms, same rows) cover **test-sample noise only**. Training variance is shown by the three seeds (reported individually). With three seeds I do not claim a seed-level confidence interval; I report the three values and their range.

### 3.5 Pre-registration (`reports/studies/<id>/PREREGISTRATION.md`, written and committed **before** the main run; hash recorded in every result)

Contents: hypotheses; the fixed numbers (n per pool, window, K, alpha, draws, margins, seeds, injections, R); arms; metrics and the single pre-declared primary endpoint; analysis code version; failure criteria.

**Margin calibration rule (the same for every arm).** On the calibration segment (2012 to 2013, seed 0, which is not a reporting seed), the run records every candidate's per-example scores. From them I form candidate pairs `(c_t, c_{t−j})`, `j = 1, 2, 3`, standing for "incumbent that is j checks old". For each margin in {0.01, 0.02, 0.03, 0.04, 0.05} I re-decide each pair under the arm's rule and choose the **smallest** margin such that (i) **no** pair with `Δ_E ≤ −0.03` is promoted, and (ii) at least 70% of pairs with `Δ_E ≥ +0.01` are promoted. B has one margin `m_B`; C has `(m_f, m_a)` chosen on the grid with the same two conditions. If no margin satisfies both, the arm gets the margin that satisfies (i) and the failure to meet (ii) is reported as a finding, not tuned away. About 8 candidates × 3 lags is a small sample; I state that limitation next to the margins.

**Hypotheses and what counts as failure** (primary endpoint: mean served accuracy over the evaluation segment, paired by check, per seed):
- **H1** A serves damaged versions. Fails if A's damage exposure is 0, or A's mean served accuracy during tainted spans is not at least 3 points below C's in every seed.
- **H2** B goes stale as the data drifts: B refuses more *improving* candidates than C, and C's mean served accuracy beats B's by ≥ 1 point in at least 2 of 3 seeds. **Fails otherwise**; then the honest statement is that the second set did not add value on this data.
- **H3** C blocks damage and still adapts: C's false promotions are not more than B's, and C's mean served accuracy outside tainted spans is within 1 point of A's. Fails if C promotes a harmful candidate more often than B, or trails A by more than 1 point outside injections.
- Secondary: the margin sensitivity of B (0.01 to 0.05) and the Holm/none replay of C, from the saved per-example scores.
- Negative or mixed results are reported with the same prominence.

### 3.6 Kafka run on Colab (arm C through a real broker)

Feasible: `start_kafka.sh` (KRaft, one node) plus `producer.py` reading the prepared file through the existing `dataset: json` path, `trainer.py` with `gate` enabled and `publish: true` on `two_set`, and `inference.py` with `require_gate: true`, all on the one T4 VM. A client script calls `/generate` every 2 s and logs `X-Adapter-Version` with a timestamp; at the end a checker confirms every version seen is `v0_base` or an approved registry id, and that the served adapter digest (`/adapter`) equals the registry digest. I only call numbers from this run "through Kafka"; the in-process runs are labelled in-process; the Kafka run's decisions are compared with the in-process run of the same seed as an equivalence check (same candidate scores within GPU nondeterminism, same decisions or the differences listed). If your budget or the T4 memory cannot take it (§5), the quality experiment stays in-process and only the Phase 3 smoke carries the Kafka claim.

---

## 4. Failure modes: mitigation and test for each

| ID | Failure | Mitigation | Test (file::name) |
|---|---|---|---|
| L1 | A held-out or near-duplicate row is trained on | normalized-hash dedupe, MinHash removal from train, runtime id guard, pool manifest hashes | `test_stream_gate_data::test_pools_disjoint`, `::test_near_duplicates_removed_from_train`, `::test_runtime_leak_guard_stops_run` |
| L2 | Future data in an earlier step | clock = last consumed date; fresh window selected by date ≤ clock; anchor unusable until the clock passes its latest date; monitor rows strictly later | `::test_fresh_window_never_exceeds_clock`, `::test_anchor_not_used_before_ready`, `::test_stream_sorted_by_date` |
| U1 | Candidate and incumbent scored on different rows or scorers | one controller call, one row list, one hash; gate refuses on any mismatch | `test_gate_two_set::test_hash_mismatch_refuses`, `test_stream_scoring::test_same_rows_same_hash` |
| U2 | Eval model left in train mode (dropout) | `eval()` + `requires_grad_(False)` + assertion before every scoring call; test runs scoring twice and requires identical scores | `test_stream_scoring::test_eval_model_is_deterministic_and_eval_mode` |
| U3 | Different padding/truncation between runs | fixed in the scorer, recorded in the set hash, tested with long inputs | `::test_left_truncation_keeps_cue` |
| S1 | Gate inside gradient accumulation | boundary assertion; check scheduled only after an applied optimizer step | `test_stream_gate_trainer::test_gate_runs_only_at_step_boundary` |
| S2 | Touching the training model, optimizer or RNG | snapshot is a CPU clone; training weights/optimizer/RNG compared before and after a gate check | `::test_gate_does_not_change_training_state` |
| W1 | Wrong adapter loaded (key format) | `set_peft_model_state_dict` only; digest equality required; unit test shows `load_state_dict(strict=False)` would silently fail | `test_stream_scoring::test_eval_model_loads_exactly_the_candidate` |
| T1 | n too small, so the model goes stale silently | min_n refusal with reason; staleness alert; reported staleness | `test_gate_two_set::test_too_few_rows_refuses`, `::test_stale_alert_fires` |
| T2 | Margins picked after seeing results | frozen in the pre-registration with a hash; the analysis refuses to run if the margins in the config differ from the registered ones | `test_stream_analysis::test_prereg_hash_enforced` |
| T3 | No multiplicity correction for two tests | Holm default; replay without it as sensitivity | `test_gate_two_set::test_holm_adjusts_both_pvalues` |
| T4 | Class-prior shift hides behind accuracy | macro-F1, per-class recall and predicted histogram per check | `test_stream_scoring::test_macro_f1_and_histogram_logged` |
| P1 | A refused version is sent anyway | publish path takes only an approved decision object; mocked producer asserts zero `send` calls on refusal | `test_stream_gate_trainer::test_refused_candidate_is_never_sent` |
| P2 | `gate` block breaks canonical JSON, checksum or HMAC | block added before digest and HMAC; golden digest for the gate-less manifest unchanged; tamper tests | `test_stream_protocol_v2::test_gate_block_is_canonical_and_covered_by_digest`, `::test_gate_block_hmac`, `::test_manifest_without_gate_unchanged` |
| P3 | `seq` regression | existing monotonic guard; test with gaps from refusals | `::test_seq_gaps_are_accepted_regressions_rejected` |
| P4 | Server runs a version the registry did not approve | optional `require_gate`; Phase 3 client check; digest equality | `test_inference_consumer::test_require_gate_rejects_ungated`, `tests/phase3_kafka_smoke` |
| P5 | **`hashlib` NameError in `send_weights`** | restore the import; round-trip test through `SnapshotAssembler` | `test_stream_protocol_v2::test_send_weights_roundtrip_through_assembler` (fails on `main` today) |
| R1 | Gate takes longer than the push interval or `max_poll_interval_ms` | step cadence (no timer); config validation `max_seconds < 0.5 × max_poll_interval`; measured wall time | `test_stream_gate_trainer::test_gate_time_recorded`, config validation test |
| R2 | OOM with two models on the T4 | measured in the smoke run; OOM caught → error decision, no publish | `::test_oom_in_gate_is_an_error_decision` (simulated) |
| R3 | Kafka consumer stalls during the gate | measured: no rebalance, no lost records in the Phase 3 and Colab Kafka runs | Phase 3 log check |
| X1 | Seeds, versions, data fingerprints not recorded; GPU nondeterminism | provenance block (seed, library versions, GPU, CUDA, data hashes, pool hashes, config hash, code sha, resumed flag) in every output; candidates shared across arms to remove arm-to-arm noise | `test_stream_analysis::test_provenance_complete` |
| H1 | A metric written on an exception | `status: error` with the reason, no number; lint stays green; new modules live in `infinitune/` so the lint scans them; a test scans `trainer.py` and `utils/` for the same patterns | `test_lint_fabrication` (existing), `test_stream_analysis::test_error_writes_no_metric` |
| H2 | A non-Kafka quality number called "via Kafka" | every result file carries `transport: in_process|kafka`; the report generator prints it beside each number and refuses the phrase "via Kafka" for in-process runs | `test_stream_analysis::test_transport_label_enforced` |

---

## 5. Compute estimate (T4-hours; ESTIMATED, to be replaced by the smoke-run measurement)

Assumptions: about 47k training rows ⇒ about 2,950 steps of 16 records per seed (3 to 3.5 evaluation years ⇒ about 22 checks in the evaluation segment, about 8 in calibration); about 0.35 s per step (short sequences, checkpointing on); fast scorer about 63 tokens per scored row; about 3,900 row-scorings per check (candidate on F and N, C's incumbent on F, three arms on E-next, N cached).

| Step | Estimate |
|---|---|
| Fit check, data prep, smoke + memory measurement | 0.3 |
| Drift probe (2 short trainings + scoring) | 0.25 |
| Calibration run (2012 to 2013, seed 0) | 0.3 |
| Main: 3 seeds × (about 17 min training + about 15 min gate) | 1.6 |
| Margin sensitivity and Holm replay (from saved scores; CPU) | 0 |
| **Subtotal, in-process** | **about 2.5** |
| Kafka run on Colab (seed 42, arm C, real broker + server + client) | about 0.7 |
| Reserve | 0.3 |
| **Total** | **about 3.5, under your 4 hour line** |

I will report the smoke-run speed before the main run and ask again if the projection exceeds 4 hours. Free-tier session limits may split this over several sessions; the notebook resumes (§6).

---

## 6. Colab notebook plan (`notebooks/infinitune_bench_colab.ipynb`, new campaign `gate-stream`)

Requirements from you: no Google Drive, autonomous, progress saved automatically at regular intervals, downloads offered, no loss on a long run, no multiple accounts.

1. **No Drive by default.** `USE_DRIVE = False` (Drive stays available as an opt-in for the existing campaigns). Nothing in the new campaign touches Drive. A test pins this.
2. **Autosave on a timer, not only at the end.** The run is a subprocess; the notebook cell loops while it runs and every `AUTOSAVE_MINUTES` (default 10): (a) writes `progress_latest.zip` to `/content` (and `/kaggle/working` on Kaggle) containing all logs, `gate_decisions.jsonl`, per-check score arrays, injections sidecar, and the **latest `run_state`** only (overwritten, so size stays near one checkpoint, estimated about 100 MB); (b) every `DOWNLOAD_MINUTES` (default 30) calls `google.colab.files.download` on it so a copy lands in your browser's Downloads folder (Chrome may ask once to allow multiple downloads; if the browser blocks it, the zip is still in the Files panel and the cell prints how to save it). Download from inside the running cell is the only way I know to get a file to your machine without Drive; I cannot test it from here, so the first smoke run is also the test of this.
3. **Resume anywhere.** Drop the latest `progress_latest.zip` (or an earlier results zip) into `/content`; the first cell restores the finished seeds and the latest `run_state`, and the runner continues from the last gate check. Finished seeds are skipped.
4. **Step list for you** (I will write the exact cells and the click-by-click version in Phase 2; outline):
   1. Runtime → Change runtime type → T4 GPU.
   2. Set `CAMPAIGNS = ["gate-stream-probe"]`, Run all (about 20 min). Download `drift_probe.zip`; send me the printed table.
   3. After I confirm the probe passed: `["gate-stream-calibrate"]` (about 20 min), then I freeze the pre-registration and commit it.
   4. `["gate-stream-main"]` (about 2 h; may need a second session; just Run all again with the latest zip uploaded).
   5. Optionally `["gate-stream-kafka"]` (about 45 min), which starts the broker with `scripts/colab/start_kafka.sh`.
   6. Download the final zip and place it in `reports/raw/`; `bench ingest` files it.
5. **Pins** stay as in the notebook: transformers 5.3.0, peft 0.18.1, datasets 4.8.2. I will also record the GPU, driver, CUDA and the `pip freeze` hash.
6. **Free-tier hygiene:** one account, one session at a time; `BUDGET_MINUTES` stops starting new units near the limit; I do not plan any multi-account use.

---

## 7. Test plan

**Unit tests (written first; each fails before the code exists):**
- `tests/test_gate_two_set.py`: promote; refuse on fresh; refuse on anchor; refuse on hash mismatch; refuse on too few rows; Holm adjusts both p-values; margins; McNemar recorded; `status: error` on bad input; B/D policies; decision record is JSON-serializable and complete; existing `evaluate_gate` results unchanged (golden).
- `tests/test_stream_gate_data.py`: pools disjoint, no overlap between train and any held-out id, normalized duplicates and conflicting duplicates dropped, near-duplicates removed from train, stream sorted by date, fresh window never later than the clock and never smaller than `n_fresh` (else refuse), anchor fixed, early-only and refused before `anchor_ready_after`, monitor strictly in the future, injections only touch training rows and match the sidecar, runtime leak guard.
- `tests/test_stream_scoring.py`: fast scorer equals the naive scorer; label-prefix check; eval model in `eval()` mode and deterministic; loads exactly the candidate (digest), and the `strict=False` pitfall is demonstrated; left truncation keeps the cue; macro-F1 and histogram.
- `tests/test_stream_protocol_v2.py` (additions): gate block canonical and covered by digest and HMAC; tampering detected; gate-less manifest byte-identical to the golden; `require_gate` accept/reject cases; `seq` gaps; **`send_weights` round trip** (the missing-import regression).
- `tests/test_inference_consumer.py` (additions): `require_gate` on a stream of one approved and one ungated version.
- `tests/test_stream_resume.py`: state saved at a boundary, resumed run continues from the same step with the same registry, caches and RNG (on CPU, tiny model: identical subsequent scores).
- `tests/test_stream_analysis.py`: pre-registration hash enforced, transport label enforced, error writes no metric, provenance complete, Wilson intervals, harm-label rules, margin-calibration rule on synthetic fixtures with known answers.
- `tests/test_training_core.py` (addition): `constant_with_warmup` scheduler; existing scheduler types unchanged.
- `tests/test_colab_notebook.py` (updated): campaign names, `USE_DRIVE` default false, autosave and download code present, no Drive mount in the new campaign path.

**Integration tests (tiny hermetic GPT-2, CPU, replay source, recording producer):**
- `tests/test_stream_gate_trainer.py`: a stream with a clean window then a damaged window then a clean window: damaged candidate refused, clean ones promoted, refused version never sent (mock producer call log), published versions equal the registry's promoted history, `seq` increasing with gaps, gate only at step boundaries, training state unchanged by a check, OOM simulated → error decision and no publish, staleness alert, gate time recorded.
- **Gate disabled = unchanged:** the same tiny stream is trained with no `gate` key and with `gate.enabled: false`; the per-step losses, final adapter digest and the sequence of producer calls must be identical. A second test pins that the 60-second timer push still happens with the gate off.

**Phase 3, Kafka smoke (cloud container, real KRaft broker, tiny model, real `producer.py`, `trainer.py`, `inference.py`, a client sending requests throughout):** every `X-Adapter-Version` seen is `v0_base` (the base model before the first promotion) or an id approved in the registry; a refused (damaged) version never appears on the topic or in a response; adapter digest from `/adapter` equals the registry digest; no consumer rebalance during gates. Raw logs saved. Also runnable on the Mac with one script, if you want that later.

**Whole suite:** must stay at 700+ passed with the same 4 hub-blocked failures (they pass on a machine with Hub access). New tests added to CI. `test_lint_fabrication` stays green.

---

## 8. Phases and order of work

1. **Phase 1 (this document).** Self-review below, then your approval.
2. **Phase 2 (test first, on `claude/project-thread-h9ilkk`, PR to `main`, never a push to `main`):**
   a. `hashlib` fix and round-trip test (small, separate commit).
   b. Two-set gate and decision records.
   c. Pools, windows, leak guard, injections, data-prep CLI (`infinitune bench gate-stream-prep`).
   d. Scorers and the eval model.
   e. Controller, trainer hook, replay source, recording producer, resume.
   f. Manifest `gate` block and `require_gate`.
   g. Notebook campaigns and autosave.
   h. Analysis and report generator (figure and table).
3. **Phase 3:** Kafka smoke in the cloud container.
4. **Phase 4:** you run the probe on Colab; stop-and-report rule; calibration; pre-registration committed; main run; optional Kafka run.
5. **Phase 5:** `reports/studies/<id>/`, results doc, context v2 §0.1 and row A3, `Interview/gate_streaming_results.md`.

---

## 9. Self-review: what a senior reviewer at a frontier lab would object to, and what I changed

1. *"Your arms aren't comparable: C's anchor margin is looser than B's."* Added the single calibration rule applied to every arm, the B margin sweep, and an explicit note that without it C ⊆ B (§0 item 3, §3.5).
2. *"Three separate training runs per seed add noise unrelated to the gate."* Shared candidates (§2.1).
3. *"The harm label uses data the gate could see."* Harm and served accuracy use the E pool, which no gate reads; fresh (F) and E are disjoint hash buckets, so selection on F cannot inflate the E curves.
4. *"Damage in an 11-class task from 50% random flips is negligible."* True for uniform flips (the true class stays the plurality). Injections use a consistent wrong mapping and a single-category shuffle, and the calibration run must *measure* the damage (§3.3).
5. *"Non-inferiority at margin 0 never promotes a tie."* Known from the IMDb study; margins come from calibration and the min_n/power note is explicit. I also give the expected margin range and the reason.
6. *"Exact McNemar is not a non-inferiority test."* Correct; relegated to a superiority diagnostic (§2.4).
7. *"Holm for a both-must-pass rule is conservative."* Kept because you asked, switchable, replayed (D4).
8. *"Non-inferiority to the live model lets quality creep down."* Stated as a limitation, measured by the anchor curve, and the cumulative guard is deliberately not in the pre-registered arms (§2.4).
9. *"Three seeds can't give a confidence interval."* I don't claim one; intervals are row-level and labelled as such; the seed values are shown (§3.4).
10. *"A tiny calibration sample picks the margins."* Said so; lags 1 to 3 triple the pairs; if the rule can't be met the failure is reported (§3.5).
11. *"The Kafka claim."* Only the run that actually used the broker is labelled Kafka; a test enforces the label (H2).
12. *"Resume might hide non-determinism."* Resumed seeds are flagged and not claimed bit-identical (§2.9).
13. *"Cost of the gate on the live path."* Measured per check and as a share of training time; inline-gate stall is the price of exactness, and it is reported, not hidden (§2.1).
14. *"What if the first promotion can't happen for a long time?"* There are two cold-start delays and both are real: F reaches 500 rows only after about 10 months of 2012, and N is usable only after 2013 ends. So B and C serve the base model until the first check of 2014, while A serves candidates from the start. The evaluation segment starts at 2014 for that reason, the calibration segment runs in **record-only mode** (every candidate is scored on all sets and nothing is decided or published), and the margin rule uses candidate-to-candidate pairs, which do not depend on the cold start. The first promotion for B and C is then expected at the first 2014 check; if it does not happen, that is reported.
15. *"The drift might be too mild."* The probe has a pre-declared stop rule before any gate work is run on the data (§3.2).
16. *Also open and unchanged:* the dataset license wording (D7), and that the 0.5B model's absolute accuracy is not the point; the comparison between arms is.

---

## 10. Implementation deviations (as built, 2026-12-12)

Where the code differs from the plan above, and why. Nothing here changes a hypothesis, an arm, the dataset or the pre-registered rules.

1. **Anchor pool 5% (was 3.5%)** of the hash space, restricted to rows dated 2013 or earlier. At 3.5% the anchor could fall below the 500-row minimum; `prep` now refuses to continue below `min_anchor_rows` / `min_fresh_rows` (600) instead of running an under-powered gate.
2. **Calibration windows at 22% and 58%** of the 2012-2013 stream (plan said 35% and 75%): with the real stream length (about 790 steps) the later window did not fit. `default_schedule` clamps every window so it ends before the stream does.
3. **`single_shuffled` damages one of the three most frequent categories** (chosen by the seed), not an arbitrary one, so the injection can reach the pre-declared minus 3 points.
4. **The scorer also scores the end-of-sequence token after the label** (`ScorerSpec.score_eos`, default on), exactly as training teaches it. This removes the ambiguity when one label's tokens are a prefix of another's. The preflight on the real model checks that the label tokens the trainer learns equal the ones the scorer compares.
5. **`producer.py` now carries `id` and `date`** (`dataset.passthrough_columns`). It used to drop every column except input and target, so a live Kafka run could not have given the gate a date. Date objects produced by the Hugging Face JSON loader are written back as ISO dates.
6. **Category rule:** Wild-Time's rule (present in every year 2012 to 2018) must give 11 categories; if it does not, a loud recorded fallback (top 11 present in every year 2012 to 2017) is used; fewer than 11 stops with "not decided here".
7. **"Tainted" spans are measured in records consumed, not steps**, because fp16 overflow skips shift steps.
8. **Kafka run:** arm C publishes and A, B and D are shadow policies over the same candidates. Kafka offsets are not resumable: a failed Kafka run starts again from the beginning and the failed attempt is kept as `seed_<n>.failed_<time>`. In-process runs resume from a progress zip (verified on CPU: decisions and digests identical to an uninterrupted run).
9. **`scripts/colab/start_kafka.sh` is not used** by the live stage. `infinitune/streaming/kafka_live.py` downloads Kafka 3.9.0 itself (SHA-512 checked against Apache's file, safe extraction), writes its own single-node KRaft config on 127.0.0.1 and reuses a broker already listening on the port. The notebook installs Java with apt when it is missing. The script is untouched.
10. **Added safeguards:** a `preflight` stage on the real model before the probe (tokenization, train/score label agreement, six real trainer steps, adapter load by digest, fast and naive scorers agree); a GPU-hours ceiling that stops with exit code 6 and asks if the speed measured in calibration predicts more than 4 hours (including one Kafka run); log truncation that tolerates a half-written last line in a progress copy; the raw-file fetch checks row count and columns.
11. **Notebook:** `notebooks/infinitune_bench_colab.ipynb` gained the campaigns `gate-stream` and `gate-stream-kafka`, a `REPO_BRANCH` setting (set it to `main` after the merge), `USE_DRIVE = False` by default, and a progress zip written every 10 minutes and offered for download every 30. The benchmark preflight and smoke cells are skipped when only gate-stream campaigns are selected.

### Phase 3 result (MEASURED on a toy model, see `reports/studies/gate-stream-huffpost-v1/kafka_smoke/`)

Real KRaft broker, real `producer.py`, `trainer.py`, `inference.py`, a client asking every 0.5 s: 10 of 10 verification checks passed (every served version was the base or an approved one; no refused version on the topic or in an answer; topic contents equal the approved list in order; server digest equals the registry digest; header and body agree; no rejected frame; one partition assignment and no rebalance; all 9,440 training records arrived). The same seed run in-process gave identical decisions (120 of 120) and bit-identical candidate adapters (124 of 124, CPU). The run was repeated three times on the way (two earlier code states and the final commit) with the same outcome. Swap prepare time was about 3 ms on a 2-layer model; this says nothing about the real model.
