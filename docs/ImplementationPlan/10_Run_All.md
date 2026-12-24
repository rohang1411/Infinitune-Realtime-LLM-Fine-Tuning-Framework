# One notebook that runs every planned test (2026-12-23)

`notebooks/infinitune_run_all_colab.ipynb` runs the ten planned Colab tests one after another without anyone watching. Code: `infinitune/runall/`. The tests, their rules and their settings are unchanged: this only starts them, saves their progress, and explains what went wrong. **First Colab run (L4, 2026-12-24):** its small checks passed for six of eight steps and found two defects before any long run was spent on them (last section). No result in this repository came from it yet.

## What it does

1. **Setup.** Refuses to start without a GPU or on one below 20 GB, installs the pinned packages, and checks out the code version an earlier run used (a continued run never changes code by itself, except one saved by code from before the corrections of 2026-12-24, which gets the newest code). To pick up a fix, set `USE_LATEST_CODE = True`: finished steps keep their results, only the small checks that failed or had a missing part are repeated, and a step that finished with a part missing runs again for that part.
2. **Small checks**, about 40 minutes: a tiny version of eight steps, on the real models and data. `clean_stream` checks itself on the real model before its first long run, and `baselines` takes minutes on the CPU. A step whose check fails is left out, and the others run.
3. **The steps**, most important first: `clean_stream`, `clean_kafka`, `baselines`, `gsm8k`, `loadtest`, `gate_curve`, `e2e_repro`, `scale`, `fit_accuracy`, `alpaca_judge`. About 12 to 14 GPU hours together (planning estimate). `loadtest` was last until 2026-12-24; it now comes before the two long tests still open, so that an alarm in one of them does not also cost the load test.
4. **A second chance** at the end for steps that failed for a reason that may have passed, such as a download server that was down.

A step is `DONE` only when its result file says `ok`. An exit code alone is never trusted, and a part that did not run is listed by name. `SUMMARY.md` repeats what the result files say and has a "Needs a look" list (values that are not finite, fewer seeds or problems than planned, a tuned model that scores exactly like the untuned one, and so on).

## Pause, resume, and what can be lost

- The stop button is a pause. `Run all` continues. On a new machine, the newest `infinitune_progress_*.zip` in `/content` is enough; a damaged zip is reported and the one before it is used.
- Progress is saved every 5 minutes and sent to the browser about every 10 minutes (less often when the zip is above 60 MB), and after every step.
- **Repeated after a pause on the same machine:** at most about 4 minutes of training, one batch of answers, or one gate check. **After losing the machine:** the time since the last download. `clean_kafka` is a live run and starts again from its beginning.
- The browser tab must stay open for the downloads. The alternative is `SAVE_TO_DRIVE = True`.
- `google.colab.files.download` sends files over a channel that Colab's kernel answers only between cells, so during one long cell nothing would arrive (read in Colab's published source, not tested in Colab). The runner sends the file in acknowledged pieces over the channel that works during a cell. It knows that the browser received every byte; it cannot see whether browser settings blocked the final save.

## Alarms, and the one stop for reading (2026-12-24)

- **An alarm stops the whole run**, in a small check or in a long step, and nothing after it is started. It means that a number cannot be trusted (`11_Measurement_Guards.md`). It is not retried. The message says what was measured and how to go on.
- **A stop for reading, off by default since 2026-12-24** (Rohan asked for a run that needs one click). With `STOP_TO_READ = True` the run stops once after the small checks, prints real outputs of the untuned models with their scores and waits for the printed code in `SAMPLES_READ`. When it is off, the same outputs are printed and kept in `samples/`, and `SUMMARY.md` says that nobody read them; read them before a number is quoted. The alarms do not depend on it.
- **Finished steps of older code are checked again from their saved outputs.** If they set off an alarm, the headline is replaced by NOT VALID. This happens to `scale`. Nothing is run again for it.
- **A step is rehearsed again when the code changed** since its check had a problem, also when the step itself has already run (`loadtest`).

- **`E2E_SEEDS = [42, 43, 44]`** (default) trains the LoRA paper reproduction three times, as the paper did. Fixed on 2026-12-24, before the first result on the right data.
- **`ONLY`** is set to the three tests that are still open, in a fresh run. No progress zip is needed. `[]` runs all ten.
- **`DISCONNECT_WHEN_DONE = True`** (default) gives the GPU back at the end or after an alarm, but only when the browser or Drive has confirmed the zip made after the last step.
- **vLLM is pinned to 0.35.0**, the version that installed, started and loaded our adapter on the L4.

## Failures it recognises

| cause | what happens |
|---|---|
| network, download server down | waits 1, 2, 5, 10, 20 minutes between tries, then once more after all other steps |
| no output and no CPU or GPU work for 20 minutes | the step is stopped and continued from its last save |
| GPU out of memory, native crash, port in use, Kafka start | one more try, then the next step |
| machine out of RAM | one more try, then the next step |
| disk full | clears its own download caches, one more try |
| GPU disappeared | saves everything and stops with what to do |
| bug, missing file, no access to a model, NaN loss | no pointless retry; the reason and the log line are shown, the other steps go on |
| predicted time above the ceiling written down before the run (`clean_stream`, 3.5 h) | stops, as pre-registered; never raised automatically |
| another GPU type while a step is half done | stops before spending anything, unless `ALLOW_GPU_CHANGE = True` |

## How it was tested, and what is left to the GPU

Tested here (Linux, CPU, tiny models built on the spot):

- `tests/test_resume_equivalence.py`: a benchmark run and a gate study are killed with SIGKILL at random moments, moved through a progress zip, and compared with untouched runs. Adapter weights, answers, scores and gate decisions are identical. This found and fixed real defects, among them a run that could never finish once it had been stopped during scoring.
- `tests/test_runall.py`: pause, a dead notebook, a damaged newest zip, a new machine, hangs, leftover processes, retries, session limits, transfers to the browser cut off half-way.
- `tests/test_runall_steps.py`: every command line against the real command-line tools, and how every result file is judged.
- `tests/test_runall_notebook.py`: the notebook's own cells against a stand-in repository.
- The Kafka check ran against a real local broker. The real commands of the other steps were started here and stopped where expected, at the first Hugging Face download, which this environment blocks.

Not tested, because it needs Colab: fp16 training and its loss scaling across a resume on a GPU, 4-bit models, the vLLM install, the real browser transfer, and the time estimates. The small checks exercise fp16 training, the 4-bit models, the vLLM install and the browser transfer before any long run; they do not exercise a resume on a GPU, and the times stay estimates. On a GPU a resumed run is not promised to be bit-identical, because some GPU kernels are not deterministic.

## First run on a GPU: what the small checks found (2026-12-24, L4)

Six steps passed their check, `clean_stream` passed its own preflight and speed probe, and progress files reached the browser while a cell was running. Two checks found defects, both fixed since:

- `gate_curve`: IMDb worked, Yelp could not be downloaded. The dataset is `fancyzhx/yelp_polarity` on the Hub; the code asked for `Yelp/yelp_polarity`, which does not exist. The step was left out of that run.
- `loadtest`: the PEFT half worked, the vLLM half stopped at the first adapter load. vLLM answers that request with a plain sentence and our client expected JSON. The fake servers in the tests had answered with JSON, so the tests agreed with the mistake; they now answer as vLLM 0.35's source does, and `tests/test_loadtest_vllm.py` runs the whole path with real processes.

The PEFT half also showed a time to first token above 3 s at 0.25 req/s with very short answers. A fresh process answers its first request slowly, and at that rate one slow request decides the p95 of the first level, which ends the sweep. That this was the cause is likely but not measured. Each server now answers 3 warm-up requests first; they are not counted, and how long each took is stored with the result (`warm_up_request_s`). Rates, durations and limits are unchanged.

## A result that had to be replaced (`e2e_repro`, 2026-12-24)

The first `e2e_repro` result compared a score on the cleaned E2E corpus with the paper's score on the original one (see test 3 in `07_Credibility_Tests.md`). A step now carries a revision number. When a continued run
finds a result of an older revision, it moves the folder to `steps/<step>.rev1` with a `NOT_VALID.txt` that says why, repeats the small check and runs the step again; `SUMMARY.md` says so. Other finished steps
are not touched. The revision is only raised for a defect in the test itself, never because of an unwelcome number.

`gsm8k` was stopped once by the 90-minute silence limit although it was working: the evaluation harness printed nothing for that long. It continued from its saved answers. The limit for this step is now 3 hours.

## Reading the results

Read `SUMMARY.md` in the newest zip first: one line per step, then "Needs a look". The zip can also be opened as it is on the results page (`infinitune ui --results <zip>`, or drop it on Data, Files):

- `gate_curve` becomes the headline of "Blocking bad updates", judged by its four rules. The earlier one-dataset studies stay in the details.
- `e2e_repro` gets its own card, "Reproducing a published result". The "Restaurant descriptions" card is a different experiment (cleaned copy of the data) and does not change.
- `loadtest` gets its own card, "Serving many requests at once": requests per second within the 2-second limit, and the swap rules.

A card appears only for a finished full-size result. A small check never changes a card. To keep a run, ingest it (`infinitune bench ingest <zip> --label "..."`) and update the documented numbers from what it says.
