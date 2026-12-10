# TensorRT-LLM and Triton backends: how to stand a server up

**Status: NOT RUN.** `infinitune/serve/trt_backends.py` has been tested only against fake HTTP servers that implement the documented
request shapes (`tests/test_trt_backends.py`). No TensorRT-LLM or Triton server has been started for this project, so no number in this
repository comes from either. Field names follow the documentation cited below and may need adjusting for a given release.

Where this can run: an NVIDIA GPU machine with Docker (Triton's TensorRT-LLM container) or a pip install of `tensorrt_llm`. A free Colab VM
has no Docker, so plan on a rented GPU box (any Ampere or newer card; Turing T4 support depends on the TensorRT-LLM release).

## Option A: `trtllm-serve` (simplest; OpenAI-compatible)

1. `pip install tensorrt_llm` on a CUDA machine (see the TensorRT-LLM install guide for the matching CUDA/PyTorch versions).
2. `trtllm-serve Qwen/Qwen2.5-0.5B --port 8001 --config configs/serving/tensorrt_llm/trtllm_serve_lora.yaml`
3. `python -m infinitune.cli serve Qwen/Qwen2.5-0.5B --backend trtllm --server-url http://127.0.0.1:8001 -a v1=<exported bundle>`
4. Load test it (any OpenAI-compatible server works): `python -m infinitune.cli loadtest http://127.0.0.1:8000 --model v1 --slo-p95-ms 2000 --out trtllm_sweep.json`
   (through the InfiniTune API on port 8000), or point it at port 8001 to load-test trtllm-serve directly.

Per request the backend sends `lora_request: {"lora_name": <version>, "lora_int_id": <stable id>, "lora_path": <bundle folder>}`
(TensorRT-LLM LoRA docs: requests with the same `lora_int_id` count as one adapter).

## Option B: Triton Inference Server + TensorRT-LLM backend

1. Container: `nvcr.io/nvidia/tritonserver:<release>-trtllm-python-py3` (Triton "Deploying an LLM" guide).
2. Build or point to an engine and a model repository (`inflight_batcher_llm` ensemble, or the LLM-API model in
   `TensorRT-LLM/triton_backend/all_models/llmapi/`).
3. LoRA (ensemble model only): convert each exported adapter with TensorRT-LLM's `hf_lora_convert.py -i <bundle> -o <lora_prefetch_dir>/<task id> --storage-type float16`
   and start the server with `lora_prefetch_dir` set. The task id for a version is `infinitune.serve.trt_backends.stable_lora_id("<version>")`;
   `apply_adapter` refuses with the exact command when the converted files are missing.
4. `python -m infinitune.cli serve Qwen/Qwen2.5-0.5B --backend triton --server-url http://127.0.0.1:8000 --server-model ensemble -a v1=<bundle>`

Request dialects (`TritonTrtllmBackend(dialect=...)`):

| dialect | fields sent | output read |
|---|---|---|
| `ensemble` (default) | `text_input`, `max_tokens`, `temperature`, `top_p`, `stop_words`, `min_length` (ignore_eos), `lora_task_id` | `text_output` |
| `llmapi` | `text_input`, `sampling_param_max_tokens`, `sampling_param_temperature`, `sampling_param_top_p`, `sampling_param_exclude_input_from_output`, `streaming` | `text_output` |

Known gaps: Triton's generate route reports no token usage, so `completion_tokens` from this backend is a word count; chat messages are
flattened to text without a chat template (send prompts already templated).

Sources: TensorRT-LLM LoRA feature guide (https://nvidia.github.io/TensorRT-LLM/features/lora.html); Triton "Running LoRA inference with inflight
batching" (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/lora.html); Triton "Deploying an
LLM with Triton and TRT-LLM" (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/llm.html).
