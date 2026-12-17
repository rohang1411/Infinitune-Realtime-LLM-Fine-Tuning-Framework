# Runbook: every run still pending, in order (2026-12-17)

Everything below is built and unit-tested. **None of it has run on a GPU or on the real data.** Only you can do these steps: they need your GitHub approval, your Colab session or your own machines.
Send back each zip named in the last column; I ingest it (`infinitune bench ingest <zip>`), then the docs and the dashboard get MEASURED numbers, failed hypotheses included.

## Step 0: merge the open pull requests (GitHub, 5 minutes)

1. Merge **PR #22** (confirmation-run results, seed 45).
2. Merge **PR #23** (the six credibility tests).
3. Merge **the PR for branch `claude/project-thread-pl8qfv`** (tests 6 to 10, Kafka resume, `/generate` stream status). It contains #22 and #23, so after those two merges it shows only its own commits.

They merge in that order without conflicts (checked 2026-12-17). If you want to start Colab before merging, set `REPO_BRANCH = "claude/project-thread-pl8qfv"` in the settings cell; after the merges, leave it at `"main"`.

## Colab: one session per row (notebook `notebooks/infinitune_bench_colab.ipynb`)

For every row: open the notebook in Colab, `Runtime -> Change runtime type` (GPU in the second column), edit **only** `CAMPAIGNS` in the first code cell (`# ---- settings`), then `Runtime -> Run all`.
Keep the tab open. Long gate-stream runs download `progress_*.zip` every 10 minutes; after a disconnect, drop the newest one into the Files panel (`/content`) and Run all again.

| # | `CAMPAIGNS = ...` | GPU | Time (estimate, not measured) | Send back |
|---|---|---|---|---|
| 1 | `["cred-baselines", "cred-gsm8k", "cred-fit-accuracy"]` | T4 or L4 | about 1 h | `infinitune_credibility_results.zip` |
| 2 | `["gate-stream-clean", "gate-stream-clean-kafka"]` | L4 | 3.5 to 4.5 h (clean part stops itself above 3.5 h) | `gate_stream_clean_results.zip` |
| 3 | `["cred-e2e-repro"]` | L4 | 2 to 3 h | `infinitune_credibility_results.zip` |
| 4 | `["cred-gate-curve"]` | T4 or L4 | about 2.7 h | `infinitune_credibility_results.zip` |
| 5 | `["scale"]` | L4 | about 1.7 h (guess) | `infinitune_bench_results.zip` |
| 6 | `["cred-alpaca-judge"]` | T4 or L4 | about 15 min + roughly 4 USD of API use | `infinitune_credibility_results.zip` |
| 7 | `["loadtest"]` (alone, fresh session) | T4 or L4 | 40 to 60 min | `infinitune_bench_results.zip` |

Notes per row:
- Row 1: `cred-baselines` also scores HuffPost only if `/content/gate_stream_work/data` exists (drop an earlier gate-stream progress zip in `/content` first); without it only IMDb runs, and the result says so.
- Row 2 is the most important run (continual vs frozen vs yearly, and propagation latency over 20+ promotions). Seeds 51 to 53 are pre-registered.
- Row 6, the judge: before Run all, click the key icon on Colab's left bar, add a secret named `ANTHROPIC_API_KEY` with your Anthropic API key and switch on notebook access. Without it the cell only writes the answers; then judge them on your laptop: `ant auth login` (or set `ANTHROPIC_API_KEY`), then `python -m infinitune.credibility.alpaca_judge judge --generations generations.jsonl --out alpaca_judge`.
- Row 7 ends with the adapter-swap phase (test 9). It needs vLLM to install on the session's GPU.
- Total: about 12 to 14 GPU hours. Every row is independent; stop whenever you have what you need. Row 2 first if you only do one.

## Your own machines (no Colab credits)

| Machine | Command, from the repo root | Time | Send back |
|---|---|---|---|
| MacBook (M4, 24 GB) | `bash scripts/mac/run_mac_checks.sh` (add `GATE_CURVE=1` in front for test 4 on the Mac, several more hours) | 1 to 1.5 h | `mac_results_*.zip` |
| Windows laptop (CPU only) | `powershell -ExecutionPolicy Bypass -File scripts\windows\run_laptop_checks.ps1` | 30 to 45 min | `laptop_results_*.zip` |

The Mac script runs the fit-checker accuracy test on MPS (test 7), trains `imdb-distilgpt2` on MPS (compare with the T4's 0.919) and the TF-IDF baseline. The Windows script runs the baseline and the fit-checker test on CPU.

## Test 8 check (CPU, minutes; decides whether test 8 is worth building further)

With the HuffPost file (`News_Category_Dataset_v3.json` from Kaggle):
`python -m infinitune.streaming.prep --raw News_Category_Dataset_v3.json --out /tmp/anchor_only --plan anchor_only`
It prints which category the damage targets and the share of the anchor and fresh sets it can reach. Rule: continue only if the anchor share is at least 3 times the fresh share and at least 0.10. Send me the printed line or `/tmp/anchor_only/prep_manifest.json`.

## Also open with you

- HuffPost licence: the Wild-Time README says CC0, the Hugging Face mirror says CC BY 4.0. Please check the Kaggle page before any public write-up.
