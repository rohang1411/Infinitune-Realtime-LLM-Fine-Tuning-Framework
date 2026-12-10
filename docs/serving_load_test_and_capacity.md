# Serving: load test, capacity planning, engine backends and media ingest

Status as of 2026-12-10 (code on `main` after this change). **No number in this document is a measurement of a GPU.** Everything below was
run on a CPU against the SIMULATED engine or fake servers, which tests the code paths only. The first real numbers will come from the Colab
`loadtest` campaign (section 5).

| piece | code | state |
|---|---|---|
| Fixed-QPS open-loop load generator, SLO search | `infinitune/serve/loadtest.py`, `infinitune loadtest URL` | TESTED on CPU against the simulated engine over real HTTP; NOT RUN on a GPU |
| Load-test study (PEFT vs vLLM, via the API and direct) | `infinitune/bench/load_study.py`, `infinitune bench loadtest`, notebook `loadtest` | TESTED on CPU with the simulated engine and a failing fake engine; PEFT and vLLM sweeps NOT RUN |
| Serving capacity estimator + calibration | `infinitune/serve/capacity.py`, `infinitune capacity MODEL --gpu t4` | arithmetic and calibration TESTED (synthetic sweeps, simulated engine); accuracy on real hardware NOT MEASURED |
| Simulated continuous-batching engine | `infinitune/serve/sim_backend.py`, `infinitune serve X --backend simulated` | a test fixture; runs no model |
| Direct dispatch + 429 admission control for continuous-batching engines | `infinitune/serve/dispatch.py`, `api.py` | TESTED |
| trtllm-serve and Triton + TensorRT-LLM backends | `infinitune/serve/trt_backends.py`, `configs/serving/tensorrt_llm/` | TESTED against fake servers only; NOT RUN against real servers |
| FFmpeg + Whisper video/audio to training rows | `infinitune/data/media.py`, `infinitune data ingest-media` | FFmpeg path TESTED on generated clips; Whisper transcription NOT RUN (fake transcriber in tests) |

## 1. The load test

`infinitune loadtest URL` (or `run_level` / `sweep` in `infinitune.serve.loadtest`) sends requests to any OpenAI-compatible server on a fixed
schedule: Poisson arrivals (or evenly spaced with `--arrival uniform`) at each offered rate in `--levels`. It is **open loop**: a request is
sent at its scheduled time whether or not earlier ones have finished, so a slow server builds a queue the way a real user population does.
A closed-loop tester (N clients that each wait for an answer) slows down with the server and hides that queue ("coordinated omission").

Per level it reports:

- offered and achieved requests/s (achieved = successful completions inside a window as long as the measurement window but shifted later by the median latency, divided by its length; without the shift, requests still in flight when the window closes would be missed and a server that keeps up would look about latency / window slower),
- end-to-end latency p50/p95/p99 and mean, **measured from the scheduled send time** (time spent waiting because the client fell behind counts),
- time to first token p50/p95/p99 (streaming requests; the first SSE chunk that carries text),
- generated tokens/s and mean output tokens (`usage` when the server reports it, else the number of text chunks),
- counts and shares of `rejected` (HTTP 429), `http_error`, `conn_error` and `timeout`,
- the client's own send lag (p50/p99). If the p99 lag is above `max_lag_ms` (50 ms) and nothing else failed, the level is **inconclusive**
  (the load generator, not the server, was the bottleneck) instead of passing.

A level **passes** the SLO when p95 latency <= `--slo-p95-ms`, failures of all kinds <= `--max-error-rate` (default 1%), optional p95 TTFT
<= `--slo-ttft-p95-ms`, and achieved >= 95% of the offered rate. `sweep` runs the levels in ascending order, stops at the first failing one,
then bisects (`refine_steps`, default 2) between the last pass and the first fail. The highest passing rate is the **maximum sustainable
rate at the SLO**; divided by `--gpus` it is the per-GPU figure. If every level passed, the result says `saturated: false` and the figure is
only a lower bound.

Requests use `temperature 0` and, by default, `ignore_eos: true` so every engine produces exactly `max_tokens` tokens and engines are compared
on the same work. vLLM and llama.cpp honour `ignore_eos`; the InfiniTune API now accepts it and passes it to every backend (PEFT uses
`min_new_tokens`; Triton's ensemble uses `min_length`).

Percentiles are nearest-rank (the smallest value with at least q of the sample at or below it), here and in the API's `/metrics`.

### Any other server

```bash
python -m infinitune.cli loadtest http://127.0.0.1:8000 --model v1 --levels 0.5,1,2,4,8,16 --duration 30 --max-tokens 128 \
    --slo-p95-ms 2000 --gpus 1 --out sweep.json        # also writes sweep.md
```

## 2. API changes that the load test depends on

- **Direct dispatch for continuous-batching engines.** The micro-batcher runs one `generate_batch` at a time and waits for the slowest request
  of the batch before taking the next. In front of vLLM, llama.cpp or TensorRT-LLM (which schedule a new request at their next decode step)
  that was head-of-line blocking that capped throughput through the API at `max_batch` requests in flight. Backends that declare
  `continuous_batching = True` now get `DirectDispatcher`: each request goes to the engine at once, at most `--max-inflight` (default 256)
  are in flight, and past that the API answers **429** (the same back-pressure contract as before). The PEFT reference engine keeps the
  micro-batcher. This was found by reading the code; its throughput effect on a real vLLM server is NOT MEASURED.
- **Streams are admission-controlled too.** Before, a streaming request bypassed the batcher and its queue limit, so streams could never be
  refused. They now take a slot from the same limit and get 429 past it.
- **PEFT engine TTFT fixed.** `GenResult.ttft_seconds` from the PEFT engine was the batch's mean time per token, not the time to the first
  token, and `/metrics` reported it as TTFT. It is now taken from a stopping criterion that fires when `generate` produces its first token.
  No recorded result used the old value.
- `/metrics` adds `infinitune_rejected_total` (429s) and p99; `/healthz` shows the dispatcher mode and in-flight counts.
- `infinitune serve` gains `--max-inflight`, `--dtype`, `--max-seq-length`, and `--backend trtllm | triton | simulated`.

## 3. Capacity estimator

`infinitune capacity MODEL --gpu t4 --prompt-tokens 256 --output-tokens 128 --slo-p95-ms 2000` prints an ESTIMATE (never a measurement):

1. **Memory.** usable = GPU memory x `--gpu-mem-util` (0.9). Minus weights (parameters x bytes: fp16 2, int8 1, int4 0.5), LoRA adapters kept
   resident (`--max-loras` x LoRA parameters at `--lora-rank` x 2 bytes) and a fixed 1 GB reserve (CUDA context, activations, sampler; an
   assumption). The rest is KV cache: `2 x layers x kv_heads x head_dim x 2 bytes` per token (12 KiB for Qwen2.5-0.5B), in 16-token blocks.
   KV cache / (bytes per token x (prompt + output) tokens) = sequences that fit; the engine's `--max-num-seqs` also caps it.
2. **Time per decode step** at b sequences: read the weights once plus each sequence's KV cache at 70% of datasheet bandwidth, plus
   `2 x params` FLOPs per sequence at 50% of datasheet fp16 TFLOPS (added, which is conservative). **Prefill** of a prompt: `2 x params x
   prompt` FLOPs at the same efficiency. With continuous batching and no chunked prefill, other requests' prefills stall the decode, so a
   request occupies the engine for about `output x step(b) + b x prefill`.
3. **Rate.** Little's law: b sequences in flight serve `b / engine_time(b)` requests/s. p95 latency is taken as `tail_factor` (1.25) x mean.
   The largest b that meets the SLO and the memory and engine limits gives the rate at the SLO, capped at 90% of the saturation rate
   (queues grow without bound at 100%). The output names what limits it: memory, the engine limit, the latency SLO or throughput headroom.

The efficiency factors, the reserve and the tail factor are assumptions. **Calibration** fixes them from a load test:
`infinitune capacity MODEL --gpu t4 --calibrate-from sweep.json --save-calibration cal.json` fits, on the passing levels below the measured
maximum (light load), one scale on the engine time, a fixed cost per decode step and the latency outside the engine (HTTP and API), by
non-negative least squares on mean latency and time to first token, with concurrency from Little's law; the p95/mean ratio becomes the tail
factor. It then predicts the maximum rate at the SLO and compares it with the measured one. Because the fit uses only levels below the
measured maximum, that comparison is out of sample (`independent: true`); with fewer than two such levels every passing level is used and the
check is marked not independent. If the overhead terms absorb all of the latency (light-load levels where latency hardly changes with load, or a coarse timer), the overheads cannot be identified and only the engine scale is fitted; the calibration's `fit.fitted` field says which. Use `--calibration cal.json` afterwards to plan other workloads on the same engine and GPU.

What the tests show (CPU, not hardware): on synthetic sweeps generated from a system 1.5x slower than the nominal model with 20 ms of API
overhead, calibration recovers 1.5x and 20 ms and predicts the maximum rate within 5% (uncalibrated it is off by more than 20%). Against the
simulated engine over real HTTP, the calibrated prediction was within about 10-20% of the sweep's maximum in development runs (the
simulator's sleep overshoot and per-chunk HTTP cost are not in its own cost model); that is a check of the plumbing, not of accuracy on a GPU.

## 4. Engine backends

`infinitune serve BASE --backend B --server-url URL -a v1=<bundle>`:

| backend | engine | adapter handling | state |
|---|---|---|---|
| `peft` | in-process HF transformers + PEFT | verified bundle loaded into the process, LRU | TESTED (distilgpt2) |
| `vllm` | vLLM OpenAI server | `POST /v1/load_lora_adapter` | fake server only; real run queued on Colab |
| `llama.cpp` | llama-server | GGUF adapters loaded at start-up, switched by scale | fake server only |
| `trtllm` | `trtllm-serve` | `lora_request {lora_name, lora_int_id, lora_path}` per request | fake server only, NOT RUN |
| `triton` | Triton + TensorRT-LLM (generate extension) | adapters pre-converted into `lora_prefetch_dir/<task id>`; `lora_task_id` per request | fake server only, NOT RUN |
| `simulated` | none (cost model) | accepts any name | test fixture |

Setting up TensorRT-LLM or Triton: `configs/serving/tensorrt_llm/README.md`. Neither runs on a free Colab VM (no Docker); plan a rented GPU box.

## 5. Running the load test on Colab (one step)

Open `notebooks/infinitune_bench_colab.ipynb`, set `CAMPAIGNS = ["loadtest"]` (optionally `LOADTEST_SLO_P95_MS`), then Runtime -> Run all on
a T4. It installs vLLM in its own virtual environment (or reuses the one the `serving` campaign made), reuses the adapter the serving study
trained if one is on disk (else trains one, 60 steps of Alpaca on Qwen2.5-0.5B), and runs, for each engine, levels 0.25 to 64 req/s at 30 s
each until the SLO fails, then bisects. For vLLM it measures both through `infinitune serve --backend vllm` and directly against vLLM.
Planning estimate: 40-60 min including the vLLM install (never run). Results: `bench/loadtest/loadtest_result.json` and `report.md`, copied
to Drive, zipped by the last cell, and added to `reports/STUDIES.md` by `infinitune bench ingest <zip>`.

On a laptop or any CUDA box: `python -m infinitune.cli bench loadtest --engines peft,vllm --vllm-python <venv>/bin/python`.
Smoke check on a CPU (no GPU, no model): `python -m infinitune.cli bench loadtest --engines simulated --quick`.

How to read the result honestly: one model (Qwen2.5-0.5B), one adapter, one GPU type, one prompt mix, fixed-length 128-token outputs,
30-second levels. The figure is "the highest offered rate at which p95 latency stayed under X ms with under 1% errors" for that setup only.

## 6. Video and audio to training data

```bash
pip install faster-whisper          # or rely on transformers + torch (openai/whisper-*); both download a model on first use
python -m infinitune.cli data ingest-media talks/ --out data/talks.jsonl --mode cpt --model small --redact-pii
```

FFmpeg probes each file, extracts 16 kHz mono audio, Whisper transcribes it, and segments that Whisper itself flags as unreliable (no-speech
probability > 0.6, average log-probability < -1.0, zlib compression ratio > 2.4, i.e. the repetition loop) are dropped and counted by reason.
Kept segments are joined into windows of at most `--window-s` (60) seconds: `cpt` writes `{"text"}` rows (continued pre-training), `continuation`
writes `{"prompt": window i, "completion": window i+1}` rows. Every row carries the source file's SHA-256 and its start/end seconds;
`<out>.manifest.json` records the FFmpeg version, the transcriber, per-file results and the drop counts. Files without an audio stream are
skipped and reported. Word accuracy of the transcription is NOT MEASURED here (no Whisper model was run).
