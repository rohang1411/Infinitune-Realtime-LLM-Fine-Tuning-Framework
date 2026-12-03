# Memory and speed model for the fit checker (reference)

Collected 2026-12-03. This is the math behind `infinitune doctor --config` (plan WP-3.2). Prototype: `fit_estimator_prototype.py` in this folder. **Static estimates are a screen, not a verdict:** the verdict comes from a 2-step probe run (WP-3.3), and every run records predicted vs measured peak memory so the coefficients calibrate per machine.

## 1. Sources
- EleutherAI, *Transformer Math 101* (https://blog.eleuther.ai/transformer-math/): C ≈ 6PD; inference memory ≈ 1.2 × weights; AdamW 12 B/param (fp32 copy + m + v), 8-bit AdamW 6 B/param; gradients 2 to 4 B/param; activations `sbhL(10 + 24/t + 5as/(ht))` bytes without recomputation, `2·sbhL` with full recomputation (from Korthikanti et al., arXiv 2205.05198). Realistic A100 throughput ≈ 120 to 180 TFLOP/s for well-tuned large-scale training.
- QLoRA (Dettmers et al., arXiv 2305.14314): NF4 with double quantization ≈ 4.127 bits/param.
- LLaMA-Factory README hardware table (7B: LoRA 16-bit 16 GB, QLoRA 8-bit 10 GB, 4-bit 6 GB, 2-bit 4 GB; rule of thumb LoRA ≈ 2x GB, QLoRA-4 ≈ x/2 GB for x billion params).
- Unsloth requirements page (QLoRA / LoRA-16: 3B 3.5/8 GB, 7B 5/19 GB, 8B 6/22 GB, 14B 8.5/33 GB, 70B 41/164 GB; "absolute minimum", with Unsloth's own kernels): https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements

## 2. Training memory (LoRA / QLoRA, HF + PEFT execution)

`peak ≈ 1.10 × (W + S + A + G_logits) + overhead`

| Term | Formula | Notes |
|---|---|---|
| W, frozen base weights | `P × bytes(dtype)`; NF4: `P_nonemb × 0.516 + P_emb × 2` | bitsandbytes leaves embeddings and lm_head in 16-bit. For Qwen2.5-0.5B that is 136M of 494M params, so 4-bit saves less on small models than "÷4" suggests. |
| S, LoRA state | `N_lora × 16 B` (fp32 param, grad, Adam m, v) | `N_lora = L × Σ r(d_in + d_out)` over targeted linears. Small: 8B model, r=16, all-linear ≈ 42M params ≈ 0.7 GB. |
| A, activations | No checkpointing: `L × s·b·β(5h + 2·kv + 4i)` (gated MLP) ; with checkpointing: `L·s·b·h·β + one layer` | β = 2 bytes (bf16/fp16) or 4 (fp32). `lora_dropout > 0` adds a copy of each adapted module's input (Unsloth defaults dropout to 0 for this reason). Coefficients are my derivation from per-op saved tensors; calibrate. |
| G_logits | `T_logit × b × V × (β + 4 + 4)` | model-dtype logits + fp32 upcast in the loss + its gradient. `T_logit = s` by default; = response length if lm_head is applied only to positions with labels (see §4). |
| overhead | CUDA 0.3 to 0.8 GB (measured by doctor); CPU/MPS ~0.3 GB | plus 10% allocator fragmentation |

Usable memory: CUDA `free VRAM`; MPS `torch.mps.recommended_max_memory()` (often ~2/3 of RAM on 24 GB Macs, an assumption until measured); CPU `available RAM − 3 GB OS reserve`.

Verdict thresholds (static screen): ≤ 75% of usable → **Runs**; 75 to 95% → **Tight** (runs, may slow or OOM on long examples); > 95% → **Won't fit as configured**. The probe run replaces these with measured peaks.

## 3. Worked numbers (prototype output, not measured)

Llama-3.1-8B, seq 2048, micro-batch 1, r=16 all-linear, checkpointing, dropout 0: bf16 ≈ 22.8 GB, NF4 ≈ 11.5 GB. Unsloth's minimums for 8B are 22 GB / 6 GB; LLaMA-Factory's 7B figures are 16 / 6 GB. So this HF+PEFT estimate matches the 16-bit tables and is about 2x the 4-bit tables, mostly from the 2.6 GB logits term and stock kernels. That is consistent with the fused-kernel savings Unsloth claims, but it is not a validation. Calibration in WP-3.3 decides.

Run10-style IMDb config (seq 512, micro-batch 4, r=16, response = 2 tokens):

| Model | Setting | Est. peak | Of which logits | With response-only lm_head |
|---|---|---|---|---|
| distilgpt2 | fp32, no ckpt | 3.3 GB | 1.2 GB | 2.0 GB |
| Qwen2.5-0.5B | fp32, no ckpt (CPU laptop) | 14.5 GB | 3.7 GB | 10.4 GB |
| Qwen2.5-0.5B | bf16, ckpt | 5.5 GB | 3.1 GB | 2.1 GB |
| Qwen2.5-1.5B | bf16, ckpt | 8.2 GB | 3.1 GB | 4.8 GB |
| Qwen2.5-3B | bf16, ckpt | 12.0 GB | 3.1 GB | 8.6 GB |
| Qwen2.5-3B | NF4, ckpt (T4) | 7.5 GB | 3.1 GB | 4.1 GB |

Reading: on Rohan's 16 GB Windows laptop, Qwen2.5-0.5B in fp32 without checkpointing **won't fit as configured** (14.5 GB vs ~13 GB usable after a 3 GB OS reserve); with checkpointing, or response-only logits, it **Runs**. That is exactly the kind of recommendation the advisor should print, with the fix ranked.

## 4. Two optimizations this analysis surfaced (estimates; measure before claiming)
1. **Response-only lm_head.** For classification and short-answer tasks the response is 1 to 10 tokens of a 512-token sequence. Applying lm_head and the loss only to labeled positions removes almost all of the logits memory (3.1 GB → ~0 for Qwen-class vocabularies) and the lm_head FLOPs on prompt tokens. Mathematically identical loss. Implementation: run the base model to hidden states, gather positions where `labels != -100`, then lm_head + CE.
2. **Chunked / fused linear cross-entropy** for long responses (Liger-Kernel style) when response-only is not enough (chat SFT with long answers).

## 5. Speed model
- LoRA training FLOPs per token ≈ `2P` forward + `2P` backward (input grads through frozen weights) + `2P` recompute if checkpointing ≈ `4P` to `6P`, plus attention `≈ 6·L·s·h` per token. LoRA weight grads are negligible.
- `tokens/s ≈ MFU × peak_FLOPs / FLOPs_per_token`. MFU is unknown per machine: doctor measures matmul throughput, and the probe measures real step time. Planning defaults (assumptions, replaced on first run): GPU 0.25 to 0.40, Apple MPS 0.15 to 0.30, CPU 0.3 to 0.6 of the measured matmul rate.
- Decode (serving) is memory-bandwidth-bound: `tokens/s per stream ≈ 0.6 × bandwidth / weight_bytes`. Example: M4 (120 GB/s) with a 1 GB bf16 0.5B model → about 70 tok/s per stream upper estimate; T4 (320 GB/s) with 3B NF4 (~2 GB) → ~95 tok/s. KV cache per token = `2 × L × kv_heads × head_dim × β`.
- ETA = probe step time × steps + eval time (planner) + checkpoint I/O. Shown as a range.

## 6. Disk and download
- Download ≈ safetensors size from the Hub API (no weights fetched). Checkpoints: adapter size × retained count; full checkpoint (optimizer + adapter) ≈ 3 × adapter size.
- Gated models: check token and license acceptance via the Hub API before download; fail early with the license URL.

## 7. Static verdicts for Rohan's machines (prototype, seq 512, micro-batch 4, r=16 all-linear; not measured)

Usable memory assumed: Windows laptop 13.0 GB (16 GB − 3 GB OS reserve), M4 24 GB 16.1 GB (0.67 × 24, to be replaced by `torch.mps.recommended_max_memory()`), Colab T4 15 GB.

| Machine | Model | Setting | Est. peak | Static verdict |
|---|---|---|---|---|
| Laptop | Qwen2.5-0.5B | fp32, no ckpt | 14.2 GB | Won't fit (109%) |
| Laptop | Qwen2.5-0.5B | fp32, response-only logits | 10.1 GB | Tight (78%) |
| Laptop | Qwen2.5-0.5B | fp32, ckpt + response-only | 3.1 GB | Runs (24%) |
| Laptop | Qwen2.5-1.5B | fp32, ckpt + response-only | 8.4 GB | Runs on memory; **compute is the bottleneck** (see below) |
| Laptop | Qwen2.5-3B | fp32, ckpt + response-only | 15.8 GB | Won't fit |
| M4 24 GB | Qwen2.5-3B | bf16, ckpt | 11.7 GB | Runs (73%), near the Tight line |
| M4 24 GB | Qwen2.5-7B | bf16, ckpt + response-only | 18.8 GB | Won't fit; 4-bit (MLX) ≈ 8.2 GB Runs |
| T4 | Qwen2.5-7B | NF4, ckpt | 11.9 GB | Tight; with response-only 8.5 GB Runs |
| T4 | Llama-3.1-8B | NF4, ckpt + response-only | 8.7 GB | Runs (gated model: token + license first) |

Memory fitting is not the whole verdict. Illustration of the time check (assumption: 0.3 TFLOP/s effective on a laptop CPU; the doctor measures the real figure): Qwen2.5-1.5B LoRA ≈ 6 × 1.5e9 FLOPs/token → ~33 tokens/s → one run10-sized step (16 × 512 tokens) ≈ 4 minutes → 1,563 steps ≈ 100 hours. That is "Runs but struggles", and the advisor would recommend the 0.5B model, a shorter max_seq_length, fewer steps (run10 plateaued by step ~600), or Colab. Response-only lm_head also removes roughly a quarter of forward compute for Qwen2.5-0.5B, because its 136M-parameter lm_head is ~27% of the model's matmul work per token.
