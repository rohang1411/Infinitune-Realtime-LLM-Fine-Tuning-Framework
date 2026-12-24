# One notebook that runs every planned test (2026-12-23)

`notebooks/infinitune_run_all_colab.ipynb` runs the ten planned Colab tests one after another without anyone watching. Code: `infinitune/runall/`. The tests, their rules and their settings are unchanged: this only starts them, saves their progress, and explains what went wrong. **It has not run on a GPU yet**, and no result in this repository came from it.

## What it does

1. **Setup.** Refuses to start without a GPU or on one below 20 GB, installs the pinned packages, and checks out the code version an earlier run used (a continued run never changes code by itself).
2. **Small checks**, about 40 minutes: a tiny version of eight steps, on the real models and data. `clean_stream` checks itself on the real model before its first long run, and `baselines` takes minutes on the CPU. A step whose check fails is left out, and the others run.
3. **The steps**, most important first: `clean_stream`, `clean_kafka`, `baselines`, `gsm8k`, `gate_curve`, `e2e_repro`, `scale`, `fit_accuracy`, `alpaca_judge`, `loadtest`. About 12 to 14 GPU hours together (planning estimate).
4. **A second chance** at the end for steps that failed for a reason that may have passed, such as a download server that was down.

A step is `DONE` only when its result file says `ok`. An exit code alone is never trusted, and a part that did not run is listed by name. `SUMMARY.md` repeats what the result files say and has a "Needs a look" list (values that are not finite, fewer seeds or problems than planned, a tuned model that scores exactly like the untuned one, and so on).

## Pause, resume, and what can be lost

- The stop button is a pause. `Run all` continues. On a new machine, the newest `infinitune_progress_*.zip` in `/content` is enough; a damaged zip is reported and the one before it is used.
- Progress is saved every 5 minutes and sent to the browser about every 10 minutes (less often when the zip is above 60 MB), and after every step.
- **Repeated after a pause on the same machine:** at most about 4 minutes of training, one batch of answers, or one gate check. **After losing the machine:** the time since the last download. `clean_kafka` is a live run and starts again from its beginning.
- The browser tab must stay open for the downloads. The alternative is `SAVE_TO_DRIVE = True`.
- `google.colab.files.download` sends files over a channel that Colab's kernel answers only between cells, so during one long cell nothing would arrive (read in Colab's published source, not tested in Colab). The runner sends the file in acknowledged pieces over the channel that works during a cell. It knows that the browser received every byte; it cannot see whether browser settings blocked the final save.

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
