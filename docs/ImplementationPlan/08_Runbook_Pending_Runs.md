# Runbook: every run still pending, in order (updated 2026-12-23)

Everything below is built and unit-tested. **None of it has run on a GPU or on the real data.** (Two CPU items were done on 2026-12-23 without you and are no longer listed: the IMDb bag-of-words baseline and the test 8 check; results in `07_Credibility_Tests.md`.) Only you can do these steps: they need your GitHub approval, your Colab session or your own machines.
Send back each zip named in the last column; I ingest it (`infinitune bench ingest <zip>`), then the docs and the dashboard get MEASURED numbers, failed hypotheses included.

## Step 0: merges (done)

PRs #22, #23 and #24 were merged on 2026-12-17; `main` has everything. Leave `REPO_BRANCH = "main"` in the settings cell. If a newer PR from this thread is open, merge it first (it changes the Alpaca judge, lets row 2 score the HuffPost baseline, and holds the two new results).

## Easiest: everything in one notebook

Open `notebooks/infinitune_run_all_colab.ipynb` in Colab, choose an L4 GPU, `Runtime -> Run all`. It runs all seven rows of the table below by itself, saves progress to your Downloads folder, and can be paused and continued on any machine (`10_Run_All.md`). Send back the newest `infinitune_progress_*.zip`.

The table below is the manual way, one session per row, and stays valid.

## Colab: one session per row (notebook `notebooks/infinitune_bench_colab.ipynb`)

For every row: open the notebook in Colab, `Runtime -> Change runtime type` (GPU in the second column), edit **only** `CAMPAIGNS` in the first code cell (`# ---- settings`), then `Runtime -> Run all`.
Keep the tab open. Long gate-stream runs download `progress_*.zip` every 10 minutes; after a disconnect, drop the newest one into the Files panel (`/content`) and Run all again.

| # | `CAMPAIGNS = ...` | GPU | Time (estimate, not measured) | Send back |
|---|---|---|---|---|
| 1 | `["cred-gsm8k", "cred-fit-accuracy"]` | T4 or L4 | about 50 min | `infinitune_credibility_results.zip` |
| 2 | `["gate-stream-clean", "gate-stream-clean-kafka", "cred-baselines"]` | L4 | 3.5 to 4.5 h (clean part stops itself above 3.5 h) | `gate_stream_clean_results.zip` and `infinitune_credibility_results.zip` |
| 3 | `["cred-e2e-repro"]` | L4 | 2 to 3 h | `infinitune_credibility_results.zip` |
| 4 | `["cred-gate-curve"]` | T4 or L4 | about 2.7 h | `infinitune_credibility_results.zip` |
| 5 | `["scale"]` | L4 | about 1.7 h (guess) | `infinitune_bench_results.zip` |
| 6 | `["cred-alpaca-judge"]` | T4 or L4 | about 40 min, no API key needed | `infinitune_credibility_results.zip` |
| 7 | `["loadtest"]` (alone, fresh session) | T4 or L4 | 40 to 60 min | `infinitune_bench_results.zip` |

Notes per row:
- Row 2: `cred-baselines` (CPU, minutes) is there because it needs the HuffPost training stream that this session prepares; the earlier zips do not contain it. It also repeats IMDb with the exact training rows of the tuned runs.
- Row 2 is the most important run (continual vs frozen vs yearly, and propagation latency over 20+ promotions). Seeds 51 to 53 are pre-registered.
- Row 6: the judge is the open-weight `microsoft/phi-4`, loaded in 4-bit on the same Colab GPU; no API key and no cost. (Only if you ever have Anthropic Console API credentials, add `ANTHROPIC_API_KEY` to Colab secrets and Claude judges the same answers as a second result. A claude.ai Pro plan does not include API access.)
- Row 7 ends with the adapter-swap phase (test 9). It needs vLLM to install on the session's GPU.
- Total: about 12 to 14 GPU hours. Every row is independent; stop whenever you have what you need. Row 2 first if you only do one.

## Your own machines (no Colab credits)

| Machine | Command, from the repo root | Time | Send back |
|---|---|---|---|
| MacBook (M4, 24 GB) | `bash scripts/mac/run_mac_checks.sh` (add `GATE_CURVE=1` in front for test 4 on the Mac, several more hours) | 1 to 1.5 h | `mac_results_*.zip` |
| Windows laptop (CPU only) | `powershell -ExecutionPolicy Bypass -File scripts\windows\run_laptop_checks.ps1` | 30 to 45 min | `laptop_results_*.zip` |

The Mac script runs the fit-checker accuracy test on MPS (test 7), trains `imdb-distilgpt2` on MPS (compare with the T4's 0.919) and the TF-IDF baseline. The Windows script runs the baseline and the fit-checker test on CPU.

## Test 8

Closed for now: the check says NOT POSSIBLE ON THIS DATA by the rule written in advance, so there is no GPU run. The rule turned out to be stricter than the gate really is; `07_Credibility_Tests.md` explains what a corrected test would need.

## Also open with you

- HuffPost licence: the Wild-Time README says CC0, the Hugging Face mirror says CC BY 4.0. Please check the Kaggle page before any public write-up.
