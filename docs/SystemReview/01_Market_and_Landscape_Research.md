# InfiniTune: Market and Landscape Research

Date: 2 December 2026. Repo state reviewed: `main` at `1b93551`.

How to read this: every number below has a source link or a pointer to a file in the repo or on Rohan's laptop. Where I give an opinion, I say so. Star counts were read from the GitHub API on 2 December 2026, so they are a snapshot of how much attention each project gets, not proof of production use.

---

## 1. What InfiniTune is, in one paragraph

InfiniTune is a single-machine pipeline with four processes. `producer.py` replays a Hugging Face dataset into a Kafka topic. `trainer.py` reads that topic and trains a LoRA adapter one micro-batch at a time. Every `weight_push_interval` seconds it publishes the whole adapter to a second Kafka topic, using a hashed and optionally HMAC-signed frame protocol. `inference.py` is a Flask server that listens on that topic and copies new adapter tensors into the live PEFT model under a read/write lock. `evaluate.py` scores saved checkpoints offline. Around this core sits a large benchmark harness (`benchmarks/`, ~110k tokens of code) and a claims ledger (`reports/claims/CLAIMS.md`).

The idea behind it is sound and still current: **a model that keeps learning from a stream of new data, while the copy serving users picks up each improvement without a restart.** The question for this report is who else does this, how well, and where InfiniTune can still matter.

---

## 2. The intuition, and the use cases that actually fit

### 2.1 Why the idea is right

Three facts make "train continuously, serve the newest adapter" attractive:

1. **LoRA adapters are small.** A rank-16 adapter on DistilGPT-2's `c_attn` and `c_proj` is a few MB. Hugging Face's survey of 16 RL libraries puts a rank-32 adapter for a 7B model at about 50 MB, small enough that "adapter-only weight sync" is far cheaper than moving all the weights ([HF blog, "Keep the Tokens Flowing"](https://huggingface.co/blog/async-rl-training-landscape)).
2. **LoRA forgets less.** On code and maths, LoRA learns less than full fine-tuning, but it "better maintains the base model's performance on tasks outside the target domain" and "mitigates forgetting more than common regularization techniques such as weight decay and dropout" ([Biderman et al., TMLR 2024](https://arxiv.org/abs/2405.09673)). That is exactly the property you want when you train forever on a stream.
3. **LoRA matches full fine-tuning for RL, even at rank 1.** Thinking Machines found LoRA "fully matches the learning performance of FullFT when running policy gradient algorithms for reinforcement learning, even with ranks as low as 1" ([LoRA Without Regret, 2025](https://thinkingmachines.ai/blog/lora/)). The online-learning use case is moving toward learning from feedback (RL), and LoRA is enough capacity for that.

### 2.2 The strongest real-world proof that the pattern works

- **Cursor Tab** retrains its completion model with online RL from user accept/reject signals and rolls out new models "frequently throughout the day". The new model makes 21% fewer suggestions with a 28% higher accept rate ([Cursor blog](https://cursor.com/blog/tab-rl)). Secondary write-ups cite a 1.5 to 2 hour loop and over 400 million requests a day ([pmcademy case study](https://www.pmcademy.com/product-case-studies/cursor-tab-online-rl); [C# Corner](https://www.c-sharpcorner.com/news/cursor-improves-tab-suggestions-with-reinforcement-learning)). I treat those two numbers as unverified because they are not on Cursor's own page excerpt.
- **ByteDance Monolith** (2022) trains recommendation models in real time from Kafka streams and syncs parameters to serving. It is the closest prior art for "Kafka to trainer to serving", but it is for embedding tables, not LLMs (arXiv 2209.07663).

Both examples learn from **user feedback**, not from replaying a static dataset. This is the main gap in InfiniTune's framing (see §5).

### 2.3 Use cases ranked by how well InfiniTune fits today

| Use case | Real demand? | Fits InfiniTune today? | What is missing |
|---|---|---|---|
| Learning from production feedback (thumbs, accepts, corrections) | High (Cursor, ART, Tinker users) | No | Feedback ingestion, preference/RL objectives (DPO, GRPO), reward logging |
| Per-tenant or per-user personalization adapters | High (multi-LoRA serving is a whole product category) | No | Multi-adapter serving; today one adapter is live per process |
| Domain drift tracking (support tickets, moderation, fraud text) | Medium | Partly | Real drift data, gated promotion, rollback |
| Teaching and research on online/continual learning dynamics | Medium (NeurIPS 2026 TTCL workshop exists) | Yes, best fit today | Honest, reproducible evals (see review) |
| "Train on IMDb then serve IMDb" demos | Low | Yes | Not a real need: a TF-IDF model beats it (see review §4) |

The NeurIPS 2026 workshop "Towards Test-Time Continual Learning Agents" shows research interest in the topic ([workshop site](https://ttcl-agents.github.io/)).

---

## 3. The landscape: who does each part of what InfiniTune does

### 3.1 Adoption snapshot (GitHub API, 2 Dec 2026)

| Project | What it is | Stars | Notes |
|---|---|---:|---|
| llama.cpp | CPU/GPU/Metal inference, GGUF | 137,031 | Hot-swaps LoRA scales through `/lora-adapters` |
| vLLM | GPU serving engine | 98,045 | Runtime LoRA load/unload, in-place reload, RL weight transfer |
| Unsloth | Fast LoRA/QLoRA training + local UI | 80,646 | The de facto consumer fine-tuning tool |
| LLaMA-Factory | Config-driven fine-tuning of 100+ models | 76,357 | YAML-first, like InfiniTune |
| SGLang | GPU serving engine | 39,302 | Multi-LoRA, RL integration |
| verl | RL post-training framework | 24,436 | Uses vLLM/SGLang for rollouts with weight sync |
| PEFT | LoRA library InfiniTune uses | 21,942 | |
| OpenPipe ART | "On-the-job" RL training for agents, LoRA + vLLM | 10,905 | Closest in spirit to "learn while serving" |
| mlx-lm | Apple Silicon inference and LoRA training | 7,816 | Relevant for Rohan's M4 Macs |
| LoRAX (Predibase) | Multi-LoRA server | 3,831 | **Archived**: the category folded into vLLM/SGLang |

Sources: GitHub API via the github-com data provider. Repos: [vllm-project/vllm](https://github.com/vllm-project/vllm), [unslothai/unsloth](https://github.com/unslothai/unsloth), [hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory), [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [sgl-project/sglang](https://github.com/sgl-project/sglang), [verl-project/verl](https://github.com/verl-project/verl), [huggingface/peft](https://github.com/huggingface/peft), [OpenPipe/ART](https://github.com/openpipe/art), [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm), [predibase/lorax](https://github.com/predibase/lorax).

### 3.2 Hot-swapping adapters into a live server is now a built-in feature

This is the most important finding for positioning. InfiniTune's core serving trick, applying a new adapter without restarting, is now built into the main engines:

- **vLLM** exposes `POST /v1/load_lora_adapter` and `/v1/unload_lora_adapter` when `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, plus **in-place reloading** (`"load_inplace": true`) that swaps a named adapter's weights for a new version ([vLLM LoRA docs](https://docs.vllm.ai/en/latest/features/lora/)). vLLM still describes runtime updating as a development-mode feature, and multi-replica adapter distribution is an open RFC ([vLLM #12174](https://github.com/vllm-project/vllm/issues/12174)).
- **vLLM weight transfer** syncs a trainer's weights into a running engine over NCCL, IPC or HTTP-only paths. It was built for RLHF/GRPO loops ([vLLM weight transfer docs](https://docs.vllm.ai/en/stable/training/weight_transfer/)). In-memory LoRA loading from tensors (no file) is a draft PR that RL frameworks are asking for ([vLLM #68777](https://github.com/vllm-project/vllm/issues/68777)).
- **llama.cpp's server** hot-swaps adapters globally through `/lora-adapters`. Per-request adapters are a feature request ([llama.cpp #10377](https://github.com/ggml-org/llama.cpp/issues/10377); [discussion #8849](https://github.com/ggml-org/llama.cpp/discussions/8849)).
- **LoRAX** loaded adapters "just-in-time without blocking concurrent requests" ([LoRAX README](https://github.com/predibase/lorax)), and is now archived.
- **S-LoRA** (research, 2023) serves thousands of adapters on one GPU with unified paging and custom kernels ([arXiv 2311.03285](https://arxiv.org/abs/2311.03285)).

What these engines have that InfiniTune does not: **continuous batching** (many requests share one forward pass), paged KV cache, multi-adapter batching (different requests use different adapters in the same batch), streaming tokens, and an OpenAI-compatible API. InfiniTune runs one `model.generate()` per request per thread on a single PEFT model, behind Flask's development server (`inference.py:236`, `utils/serving_router.py:160-200`).

### 3.3 "Learn while serving" is now an RL-framework feature

The Hugging Face survey of 16 open RL libraries found Ray in 8 of 16, NCCL broadcast as the default weight-transfer method, and **"LoRA training is sparsely supported"** ([HF blog](https://huggingface.co/blog/async-rl-training-landscape)). It also documents the swap policies these systems use:

- *Atomic swap, no interruption*: each forward pass sees all old or all new weights; generation pauses for about one forward-pass gap (PipelineRL).
- *Drain then sync*: hold new requests, let in-flight sequences finish, then broadcast (PRIME-RL, AReaL, verl fully-async).

InfiniTune's read/write lock is the second policy. So the idea is validated, but the field has moved to RL objectives, Ray/NCCL transport and vLLM/SGLang engines. InfiniTune uses SFT objectives, Kafka transport and HF `generate`.

### 3.4 Managed fine-tuning APIs

- **Tinker** (Thinking Machines, launched October 2025) is an API for LoRA fine-tuning of open-weight models that handles scheduling, GPU allocation and checkpoints. It started LoRA-only and has since begun beta full fine-tuning ([announcement](https://thinkingmachines.ai/news/announcing-tinker/); [InfoQ](https://www.infoq.com/news/2025/10/thinking-machines-tinker/); [One Year of Tinker](https://thinkingmachines.ai/news/one-year-of-tinker/)). Its docs ship helpers that compute the LoRA learning-rate multiplier and the parameter count per model ([Tinker LoRA primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/)). That kind of "the tool picks sane hyperparameters for you" is what InfiniTune's configs lack.

### 3.5 Consumer hardware

- **Apple Silicon:** `mlx_lm.lora` does LoRA/QLoRA training natively, with `--mask-prompt` for response-only loss ([mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)). One hands-on test on an M4 with 24 GB reported 37 tokens/s generation on a 4-bit 4B model, and 42 to 57 tokens/s LoRA training on a 0.8B 4-bit model under background load ([computingforgeeks, Nov 2026](https://computingforgeeks.com/mlx-lm-apple-silicon/)). Another source puts M4 Max 7B training at 600 to 900 tokens/s and calls Apple Silicon "roughly 2–5x slower per token processed than an NVIDIA A100" ([jaredwatkins.com](https://www.jaredwatkins.com/research/local-llm-finetuning/compute-options/apple-silicon/)). Both are single-author blogs, so treat them as ranges, not benchmarks.
- **CPU laptops:** llama.cpp (GGUF, quantized) is the standard way to serve on CPU. Training on CPU is only practical for small models (≤0.5B) or very small ranks.

### 3.6 Inference engineering: what is "in demand" in late 2026

These are the features engineers now expect in a serving stack. Each item names the project that ships it.

| Feature | What it buys | Where it ships |
|---|---|---|
| Continuous batching + paged KV cache | Many concurrent requests in one forward pass | vLLM, SGLang |
| Multi-LoRA batching | Different adapters in one batch | vLLM, SGLang, S-LoRA |
| LoRA-aware and KV-cache-aware routing | Send requests to the replica that already holds the adapter/cache | llm-d 0.5 ([release blog](https://llm-d.ai/blog/llm-d-v0.5-sustaining-performance-at-scale)) |
| Prefill/decode disaggregation | Separate pools for prompt processing and token generation | llm-d, NVIDIA Dynamo ([llm-d guide](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation)) |
| Quantized serving (GGUF, AWQ, 4-bit MLX) | Fit bigger models on laptops | llama.cpp, mlx-lm, vLLM |
| Streaming tokens, TTFT / ITL metrics | User-perceived latency | All engines |
| Weight transfer from trainer to engine | RL loops | vLLM weight transfer, verl, prime-rl |

Disaggregation and cluster routing matter at data-centre scale. For InfiniTune's audience they are optional extras, not first priorities.

---

## 4. Where InfiniTune can still be different

With serving and RL taken by large projects, InfiniTune should not try to beat vLLM at serving or verl at RL. Its defensible niche, in my judgment, is the **glue and the guard rails** around continual adaptation, which the big projects leave to the user:

1. **A safe promotion pipeline for continually trained adapters.** Train from a stream, evaluate every candidate on fixed held-out sets with confidence intervals, promote only if it beats the live adapter with no regression on a forgetting set, and roll back automatically. None of vLLM, llama.cpp, Unsloth or LLaMA-Factory ships this. InfiniTune already has the parts: protocol v2 integrity, monotonic versions, `/adapter` digest, `evaluate.py --watch`.
2. **Backend-agnostic hot-swap.** Publish a signed adapter once, and apply it to vLLM (`load_inplace`), llama.cpp (GGUF adapter + `/lora-adapters`), mlx-lm, or the built-in PEFT server. That covers a GPU server, an M4 Mac and a CPU laptop with one control plane.
3. **Hardware-adaptive defaults.** Pick model size, precision, rank, batch and engine from the detected machine, the way Tinker's helpers pick learning rates.
4. **Honest continual-learning evaluation.** Fixed held-outs, forgetting matrices, matched baselines and drift detection on real model outputs. This is the area where the current repo is weakest (see the review), so fixing it is also the differentiator.

---

## 5. Gaps between InfiniTune's framing and the market

| InfiniTune framing | Evidence from the market | Implication |
|---|---|---|
| Kafka is the backbone | RL frameworks use Ray + NCCL; vLLM uses HTTP/NCCL/IPC; LoRA adapters are a few MB | Kafka is fine for the **data** stream (it is the standard event log). For **weights**, a file/object-store pointer plus `load_inplace` is simpler and is what engines accept. Keep Kafka optional. |
| Producer replays a dataset | Real deployments learn from feedback events | Add a feedback event schema (prompt, response, signal, adapter version) and preference/RL objectives |
| One live adapter per server | Multi-LoRA serving is the norm; LoRAX folded into vLLM | Serve many adapters; route by tenant |
| Flask + HF `generate` | Continuous batching engines are standard | Make the engine pluggable; keep PEFT only as the CPU/teaching fallback |
| DistilGPT-2 / GPT-2 Medium demos | Current small models (Qwen 2.5/3 family, 0.5B to 3B) are instruction-tuned with chat templates | Use chat templates; default to a current small instruct model |

---

## 6. Sources

- Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024: https://arxiv.org/abs/2405.09673
- Schulman and Thinking Machines, "LoRA Without Regret", 2025: https://thinkingmachines.ai/blog/lora/ ; TRL summary: https://huggingface.co/docs/trl/en/lora_without_regret
- Tinker: https://thinkingmachines.ai/news/announcing-tinker/ , https://tinker-docs.thinkingmachines.ai/tinker/ , https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/ , https://thinkingmachines.ai/news/one-year-of-tinker/ , https://www.infoq.com/news/2025/10/thinking-machines-tinker/
- Cursor Tab online RL: https://cursor.com/blog/tab-rl ; https://www.pmcademy.com/product-case-studies/cursor-tab-online-rl
- vLLM LoRA: https://docs.vllm.ai/en/latest/features/lora/ ; RFC: https://github.com/vllm-project/vllm/issues/12174
- vLLM training/weight transfer: https://docs.vllm.ai/en/latest/training/ , https://docs.vllm.ai/en/stable/training/weight_transfer/ , https://github.com/vllm-project/vllm/issues/68777
- Hugging Face, "Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries": https://huggingface.co/blog/async-rl-training-landscape
- S-LoRA: https://arxiv.org/abs/2311.03285 ; https://lmsys.org/blog/2023-11-15-slora
- LoRAX: https://github.com/predibase/lorax
- llama.cpp LoRA: https://github.com/ggml-org/llama.cpp/discussions/8849 , https://github.com/ggml-org/llama.cpp/issues/10377 , https://www.simplified.guide/llama-cpp/server-set-lora-adapter
- OpenPipe ART: https://github.com/openpipe/art , https://art.openpipe.ai/
- llm-d: https://llm-d.ai/blog/llm-d-v0.5-sustaining-performance-at-scale , https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation
- mlx-lm: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md ; https://computingforgeeks.com/mlx-lm-apple-silicon/ ; https://www.jaredwatkins.com/research/local-llm-finetuning/compute-options/apple-silicon/
- NeurIPS 2026 TTCL workshop: https://ttcl-agents.github.io/
- IMDb dataset page (baselines): https://ai.stanford.edu/~amaas/data/sentiment/
- ByteDance Monolith: arXiv 2209.07663

**Limits of this research.** I could not read Twitter/X or LinkedIn threads directly, so community sentiment is taken from blogs, GitHub discussions and Reddit summaries returned by search. Star counts measure attention, not production use. No download counts were available for all projects on the same basis, so I did not compare downloads.
