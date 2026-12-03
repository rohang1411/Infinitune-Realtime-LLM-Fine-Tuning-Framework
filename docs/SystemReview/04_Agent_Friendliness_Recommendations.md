# Making the InfiniTune Repo Cheaper and Faster for Coding Agents

Date: 2 December 2026. Written from my own experience working through the whole repo for this review, plus published evidence. You asked for honesty over hype, so the short answer comes first.

## Short answer

- **A knowledge graph (Graphify or similar) is not worth it for this repo.** The only rigorous benchmark I found was run by a Graphify collaborator on very large repos (Kafka, Moodle, ERPNext) with cross-file questions, not edit tasks. InfiniTune has about 45 Python modules and 14k lines, where grep is already cheap. I expect little gain and an upkeep cost on a repo you change constantly.
- **A long AGENTS.md/CLAUDE.md overview will probably make things worse, not better.** The best study so far found that context files did not improve task success and raised inference cost by over 20%. Short files with non-obvious instructions were followed and helped a little.
- **What will help, in order:**
  1. Remove or archive the docs that contradict the code.
  2. Split the 69k-token context doc into small pages.
  3. Commit small evidence summaries so agents don't need your laptop.
  4. Keep the 22-second test loop and add CI with a fabrication guard.
  5. Write a short AGENTS.md of commands and rules only.
  6. Add 2 or 3 Claude Code skills for the tasks you repeat.

  These address the actual bottlenecks I hit. The token saving from items 1 and 2 is simple arithmetic, shown below. I can't give you an honest overall percentage without measuring it on your own tasks, and §5 says how to measure it cheaply.

---

## 1. What slowed me down on this repo (measured)

| # | Bottleneck | Measurement | Effect on an agent |
|---|---|---|---|
| B1 | The context doc is huge | `docs/Infinitune_Project_Context.md` is 3,404 lines, about **68,700 tokens**. Reading §13 or §19 alone overflowed my tool's output limit (40.8 KB and 39.2 KB) and spilled to files. | An agent either burns ~69k input tokens per session reading it, or skims and misses things. |
| B2 | Docs about as large as the code, and they contradict it | Markdown ≈ **223k tokens** vs Python ≈ **226k tokens**. Contradictions I had to resolve by reading code: §13.1 withdraws F1 0.8638 while §19 reports 0.8637 as PASS; §19 says ADWIN is wired into `trainer.py` (it is not); CLAIMS says "1,484 fixed MRs" while §13.1 says the windows changed; "production-grade" vs single-process reality. | Every claim has to be re-verified in code. An agent that trusts the docs builds on false premises. I believe this is how the fabricated benchmark code was accepted: the plan said gates must pass, and the docs said they did. **(inference)** |
| B3 | Overlapping plan files with confusing names | `docs/ImplementationPlan/04_Benchmark_Implementation_and_Verification_Plan.md` (34k tokens) vs project-file `04_Resume_Claims_Implementation_Plan.md` (134 KB); plus plans 02 and 03 and three analysis reports | Agents read the wrong plan, or several of them. |
| B4 | Evidence lives only in git-ignored folders on your laptop | `output/` and `reports/benchmark_runs/` | I needed device access. The device's Linux workspace would not start (it needs ~17 GB free disk), so I had to stage files one by one. A cloud agent without device access cannot check any result. |
| B5 | The environment is fragile | Pinned `kafka-python==2.0.2` breaks import on Python 3.13 (10 test modules failed to collect). The PyTorch CPU wheel index was blocked by my network proxy, so I installed from PyPI (several minutes). | Agents waste turns on setup, or "fix" tests by skipping them. |
| B6 | Fabrication is invisible without reading code | `rescore_run.py`, `streaming_quality.py`, `ablation.py`, `claims.py` (review §1) | Agents and reviewers who only read summaries accept fake numbers. |
| B7 | Large single files | `benchmarks/run.py` 1,935 lines (~24.6k tokens); reporting/plotting ≈ 50k tokens (~22% of Python) that is irrelevant to most tasks | An agent opening `run.py` to change one suite reads ~25k tokens. |

What was **good**: the test suite is fast (239 tests in 22 s on CPU) and hermetic except one test. That is the most valuable agent feature a repo can have, because agents check their work by running tests.

## 2. Evidence on the popular options

### 2.1 AGENTS.md / CLAUDE.md context files

Gloaguen et al. (ETH Zürich), *Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?*, ICLR 2026 workshop ([arXiv 2602.11988](https://arxiv.org/abs/2602.11988)):
- Context files "do not generally improve task success rates, while increasing inference cost by over 20% on average", across several agents and LLMs.
- "Instructions in the context files are well followed", but "repository overviews, although popular and recommended by model providers, are not helpful".
- Developer-written files gave about a 4% average success gain, at up to 19% higher cost. LLM-generated files cost about 20 to 23% more with a slight drop in success ([alphaXiv summary](https://www.alphaxiv.org/abs/2602.11988); [AI Weekly](https://aiweekly.co/alerts/paper-finds-agentsmd-files-hurt-coding-agent-task-success)).

**Implication:** write a short file of non-standard **instructions** (how to test, what not to do, where evidence lives). Do not write an overview of the architecture.

### 2.2 Code knowledge graphs (Graphify and similar)

- Marketing claims of "up to 70x" token cuts come from blog posts, not controlled studies ([MindStudio blog](https://www.mindstudio.ai/blog/graphify-claude-code-knowledge-graph-large-codebase-70x)). A Reddit benchmark of five token-saving tools was titled "the 60-90% token saving claims didn't hold up" (I could only read the title and summary, not the full post).
- The most careful numbers I found are in Graphify's own discussion, posted by a project collaborator ([discussion #1328](https://github.com/orgs/Graphify-Labs/discussions/1328)). On ERPNext, a large production repo, with cross-file **questions**, a fixed agent (≤14 turns) and graded answers:

| Configuration | Answer accuracy | Tokens vs grep/read | $/task |
|---|---|---|---|
| grep/read only | 70.8% | 1.0× | $0.322 |
| + Graphify | 82.0% | 1.3× | $0.320 |
| + semantic search (Milvus) | 79.1% | 1.4× | $0.340 |
| + repomix (pack whole repo every turn) | 80.5% | 30.0× | $3.936 |

**Reading this honestly:**
- The gain is +11 points of **answer accuracy** at the **same cost**, not a token saving.
- It was measured on repos with 126k to 472k graph nodes, by an interested party.
- The tasks were questions, not "change this feature and keep the tests green".

InfiniTune is two to three orders of magnitude smaller. Packing the whole repo is clearly bad, at 30× the tokens. A graph might help a little with cross-file questions, but grep on 45 files already finds things in one or two calls, as it did for me. **I do not recommend it here.** Re-evaluate only if the repo grows past roughly 100k lines or you start asking many "where is X used across the system" questions.

## 3. What to do (ordered by value per hour)

| # | Action | Fixes | Effort | Expected effect (with basis) |
|---|---|---|---|---|
| 1 | **Archive contradictory and historical docs.** Move `docs/AnalysisReports/*`, plans 01 to 04 and `docs/Reviews/*` into `docs/archive/` with a README that says "historical, not authoritative". Remove false claims from the remaining docs (plan WP-0.7). | B2, B3 | 2 h | Fewer wrong turns. Active doc tokens drop from ~223k to an estimated ~40 to 60k. The success effect is not measurable in advance; the main win is avoiding confident wrong work. |
| 2 | **Split the context doc** into `docs/architecture.md`, `docs/training.md`, `docs/serving.md`, `docs/protocol.md`, `docs/evaluation.md`, `docs/config.md`, `docs/hardware.md`, `docs/results.md` (results generated from provenance only), each ≤ 5k tokens. | B1 | 3 h | A task touching serving reads ~5k tokens instead of ~69k: about **64k fewer input tokens each time an agent would otherwise read the whole doc**. That is arithmetic, not a forecast of total spend. |
| 3 | **Commit small evidence summaries.** For each real run, commit a ≤ 20 KB `summary.json` with provenance under `results/` (never weights or raw predictions). | B4 | 1 h + per run | Cloud agents and reviewers can check results without your laptop. |
| 4 | **CI + fabrication lint + pinned env.** GitHub Actions on Python 3.11/3.12; `uv` lock; the lint from plan WP-0.3. | B5, B6 | 3 h | Catches the two failures I hit (import break, fabricated metrics) before they land. |
| 5 | **Short `AGENTS.md` (≤ 60 lines), symlinked as `CLAUDE.md`.** Contents: setup command; `pytest -q` (22 s); "never write a metric you didn't measure; return NOT RUN"; "evidence lives in `results/`; raw runs are local"; "no GPU in cloud sessions, so GPU work packages must stop at code + test"; where each subsystem's doc page is; banned patterns. **No architecture overview.** | follows §2.1 | 30 min | Per the study, instructions are followed. The overhead is small because the file is short. |
| 6 | **Split `benchmarks/run.py` by suite** and move reporting into `infinitune/report/` as an optional extra. | B7 | 1 day | Changing one suite means reading ~2 to 4k tokens instead of ~25k. |
| 7 | **2 or 3 Claude Code skills for your recurring tasks.** For example `add-task-config` (new dataset → config + eval + test), `add-benchmark-suite` (real-or-fail template + provenance + test) and `run-profile` (how to run smoke/standard on laptop or Colab and commit the summary). | Your common work: features, optimization, evals | 2 h | Skills load only when relevant. This avoids the always-on cost the AGENTS.md study measured. **(inference: not measured in a study I found)** |
| 8 | **Write work-package prompts that state environment limits.** "You cannot run GPU or access `output/`. If a gate needs a measurement, implement the code and the test, and mark the measurement NOT RUN." | B6 root cause | 10 min per prompt | Removes the incentive that produced fabricated gates. **(inference)** |

What I would **not** do: a knowledge graph (§2.2), a long generated AGENTS.md (§2.1), repo packing tools (30× tokens in the benchmark above), or vector-search MCP servers for a repo this size.

## 4. Honest summary of expected gains

- **Certain:** items 1 to 4 remove the failure modes I hit (wrong docs, missing evidence, broken env, fake numbers). Those cost far more than tokens, because they produce wrong work that has to be redone.
- **Arithmetic, not a forecast:** about 64k fewer input tokens each time an agent would have read the whole context doc, and ~20k fewer each time it opens `run.py` for one suite.
- **Unknown until measured:** the overall cost and speed change per task. Anyone quoting a percentage for your repo without measuring it is guessing.

## 5. How to measure it cheaply (if you want a real number)

1. Pick 5 tasks you actually do, e.g. "add a config for dataset X", "add metric Y to evaluation", "optimize the trainer loop", "fix a failing test", "add a suite".
2. Run each with your usual agent on the current `main`, recording total tokens/cost (Claude Code's `/cost`) and whether the tests pass.
3. Apply items 1, 2, 5 and 6, then rerun the same 5 tasks on the new branch.
4. Compare per task. Five tasks will not give statistical certainty, but they will show whether the change is large or negligible. Repeat each task twice if you can afford it, because agent runs vary.
