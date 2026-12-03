# InfiniTune V4: Streaming Reinforcement Learning Master Implementation Plan
## End-to-End Systems Engineering, Algorithmic Hardening, and Failure-Mode Mitigation

> **Document ID:** IP-V4-06  
> **Version:** 1.0  
> **Status:** Approved for Implementation  
> **Target System:** InfiniTune Realtime LLM Fine-Tuning Framework  
> **Author:** Senior AI Research & Systems Engineer (Frontier AI Laboratory)  
> **Date:** October 2026  
> **Dependencies:** InfiniTune Core v2/v3, Apache Kafka 3.3+, PyTorch 2.4+, PEFT, Transformers

---

## 0. Zero-Breakage Guarantee & Master Engineering Constraints

### 0.1 The Cardinal Rule: Non-Destructive Extensibility
This framework represents extensive engineering refinement. **Nothing in this plan is permitted to break existing functionality.**
- **Existing Configs Run Unaltered:** All existing SFT configs (`imdb_quantitative.yaml`, `gsm8k_quantitative.yaml`, `alpaca_qualitative.yaml`, `e2e_qualitative.yaml`) must execute with zero changes to their inputs, execution paths, checkpoints, or quantitative evaluation outputs.
- **Strict Opt-In Semantics:** All Reinforcement Learning features are governed by the configuration block `reinforcement_learning: { enabled: true, ... }`. When this key is absent or `false`, `trainer.py` and `inference.py` execute 100% legacy SFT code paths.
- **Log and Metric Schema Compatibility:** New RL metrics (`rl_reward_mean`, `rl_reward_std`, `rl_kl_div`, `rl_advantage_mean`, `rl_loss`) are dynamically appended to `MetricsLogger.COLUMNS` only when RL mode is active. Downstream analysis scripts (`plot_metrics.py`, `report_html.py`) will not encounter missing or corrupted column errors.
- **Hardware Portability:** Code must execute safely without modifications across Apple Silicon (MPS `fp32` / `bf16`), consumer NVIDIA GPUs (CUDA `fp16`/`bf16`), and Google Colab environments (T4 / A10G with 4-bit QLoRA).

---

## 1. Architectural Specification & High-Level System Design

InfiniTune V4 expands the streaming fine-tuning loop into a dual-mode system:
1. **Feed-Forward Streaming RL (Mode A):** The Producer streams prompts or preference pairs; the Trainer generates rollouts, verifies rewards, executes policy gradients, and publishes LoRA weights to Kafka.
2. **Closed-Loop Interactive Flywheel (Mode B):** The Inference Server serves user traffic, logs interaction trajectories to a Kafka feedback topic, an automated verifier or human supervisor scores them, and the Trainer consumes them to update the active model with zero downtime.

### 1.1 Complete End-to-End Architecture

```mermaid
flowchart TB
    subgraph INGESTION["1. Streaming Data Ingestion (Kafka)"]
        direction TB
        P_PRMP["producer.py\n(Prompt Stream)"] -->|topic: training-prompts| K_PRMP["Kafka Broker\ntopic: training-prompts"]
        P_PREF["producer.py\n(Preference Pairs)"] -->|topic: training-preferences| K_PREF["Kafka Broker\ntopic: training-preferences"]
    end

    subgraph SERVING_FLYWHEEL["2. Live Serving & Telemetry (Zero-Downtime)"]
        direction TB
        USR["Client / User"] -->|POST /generate| INF["inference.py\nDoubleBuffered Router"]
        INF -->|200 Response| USR
        INF -->|Emit (x, y, id)| K_TEL["topic: inference-feedback"]
        VER_EXT["Automated Verifier / Human Supervisor"] -->|Attach Reward (r)| K_TEL
    end

    subgraph TRAINER_CORE["3. Streaming RL Trainer (trainer.py)"]
        direction TB
        PREFETCH["Background Kafka Prefetcher\n(Thread-Safe Buffer)"]
        K_PRMP --> PREFETCH
        K_PREF --> PREFETCH
        K_TEL --> PREFETCH

        subgraph ALGO_ENGINE["Algorithmic Engines"]
            direction LR
            GRPO_ENG["GRPO Rollout & Policy Engine\n- Critic-Free Normalization\n- Token KL Anchor\n- Length Penalties"]
            DPO_ENG["Streaming Online DPO Engine\n- Zero-VRAM Ref Log-Probs\n- Token Label Masking"]
        end

        PREFETCH --> ALGO_ENGINE
        ALGO_ENGINE --> STALENESS["Staleness & Drift Guard\n(Reject if Δstep > τ_max)"]
        STALENESS --> OPTIM["AdamW Optimizer\n(Trainable LoRA Tensors)"]
        OPTIM --> CKPT["Checkpoint Manager\n(Save adapters & drift state)"]
    end

    subgraph SYNC["4. Dynamic Synchronization & Hot-Swap"]
        direction TB
        OPTIM -->|Push Updated LoRA| K_LORA["topic: lora-weights"]
        K_LORA -->|Hot-Swap under Lock| INF
    end

    style INGESTION fill:#111827,stroke:#374151,color:#f9fafb
    style SERVING_FLYWHEEL fill:#064e3b,stroke:#059669,color:#f9fafb
    style TRAINER_CORE fill:#1e1b4b,stroke:#4338ca,color:#f9fafb
    style SYNC fill:#312e81,stroke:#6366f1,color:#f9fafb
```

---

## 2. Kafka Data Contracts & Message Schemas (Protocol v3)

To maintain backward compatibility while supporting polymorphic RL streams, the messaging contract in `utils/stream_protocol.py` is upgraded to Protocol Version 3.0.

### 2.1 Schema 1: Standard SFT Record (Legacy Backward-Compatible)
```json
{
  "protocol_version": "3.0",
  "record_type": "sft",
  "timestamp": 1729000000.123,
  "payload": {
    "text": "Instruction: Summarize\nInput: ...\nOutput: ...",
    "prompt": "Instruction: Summarize\nInput: ...",
    "target": "Output: ..."
  }
}
```

### 2.2 Schema 2: GRPO Streaming Prompt Record
Used for automated reasoning, math verification, code test-cases, and agentic tool use.
```json
{
  "protocol_version": "3.0",
  "record_type": "grpo_query",
  "timestamp": 1729000000.123,
  "payload": {
    "query_id": "gsm8k-sample-4091",
    "prompt": "Question: Natalia sold clips to 48 of her friends... Answer:",
    "ground_truth": "72",
    "verifier_type": "math_exact_match",
    "verifier_metadata": {
      "target_regex": "#### (\\-?[0-9\\.,]+)",
      "max_length": 512,
      "length_penalty_coef": 0.001
    }
  }
}
```

### 2.3 Schema 3: Online DPO Streaming Preference Record
Used for human preference feeds, A/B test interaction logs, or ranking corrections.
```json
{
  "protocol_version": "3.0",
  "record_type": "preference_pair",
  "timestamp": 1729000000.123,
  "payload": {
    "pair_id": "alpaca-eval-8102",
    "prompt": "Draft an empathetic response to an angry customer whose flight was cancelled.",
    "chosen": "I sincerely apologize for the frustration caused by your cancelled flight...",
    "rejected": "Flights get cancelled due to weather. Contact support if you want a refund.",
    "policy_version_id": "run-20261029-step-120"
  }
}
```

### 2.4 Schema 4: Serving Telemetry & Feedback Record
Published by `inference.py` and verifiers in Mode B.
```json
{
  "protocol_version": "3.0",
  "record_type": "serving_feedback",
  "timestamp": 1729000000.123,
  "payload": {
    "request_id": "req-99f8d1-12",
    "adapter_version": "step-450",
    "prompt": "Write a python function to check if a graph is bipartite.",
    "completion": "def is_bipartite(graph):\n    ...",
    "reward": 1.0,
    "feedback_source": "unit_test_sandbox"
  }
}
```

---

## 3. Algorithmic Modules Implementation Specifications

### 3.1 Module 1: `utils/streaming_rl_loss.py`
This module contains the mathematical core for GRPO and Online DPO losses, token-level KL penalties, and advantage calculations.

#### Functions to Implement:
1. `compute_log_probs(model, input_ids, attention_mask, target_mask) -> torch.Tensor`:
   Computes token-level log-probabilities $\log \pi(y_t \mid x, y_{<t})$ strictly on response tokens, masking out prompt tokens and padding.
2. `compute_grpo_loss(policy_log_probs, old_log_probs, ref_log_probs, advantages, mask, clip_eps=0.2, beta=0.04) -> Tuple[torch.Tensor, Dict[str, float]]`:
   - Computes probability ratio: $r_t = \exp(\text{policy\_log\_probs} - \text{old\_log\_probs})$.
   - Computes clipped surrogate objective:
     $$\mathcal{L}_{\text{clip}} = \min(r_t A, \text{clip}(r_t, 1-\epsilon, 1+\epsilon) A)$$
   - Computes exact per-token KL divergence against the reference policy:
     $$D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \quad \text{(Schulman unbiased estimator)}$$
   - Computes total loss normalized by valid completion tokens:
     $$\mathcal{L}_{\text{total}} = -\frac{1}{\sum M_t} \sum_{t} \left[ \mathcal{L}_{\text{clip}, t} - \beta \cdot D_{\text{KL}, t} \right]$$
3. `compute_online_dpo_loss(policy_chosen_log_probs, policy_rejected_log_probs, ref_chosen_log_probs, ref_rejected_log_probs, beta=0.1) -> Tuple[torch.Tensor, Dict[str, float]]`:
   - Computes log ratios:
     $$\hat{r}_{\theta}(x, y_w) = \beta \cdot (\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x))$$
     $$\hat{r}_{\theta}(x, y_l) = \beta \cdot (\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x))$$
   - Computes DPO loss:
     $$\mathcal{L}_{\text{DPO}} = -\log \sigma(\hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l))$$
   - Tracks metrics: `implicit_reward_margin`, `chosen_log_probs`, `rejected_log_probs`, `accuracy`.

### 3.2 Module 2: `utils/reward_verifiers.py`
Provides deterministic, fast reward scoring functions without neural reward model VRAM overhead.

#### Verifier Classes:
1. `MathExactMatchVerifier`:
   - Extracts mathematical predictions using regex (handling `\boxed{...}`, `#### [0-9]+`, or floating point equivalence).
   - Compares with ground truth. Returns $+1.0$ for exact match, $-1.0$ for incorrect, $-1.5$ for missing reasoning format.
2. `CodeExecutionVerifier`:
   - Executes generated code within a lightweight subprocess sandbox with timeout (e.g., 2.0s).
   - Validates return codes against test assertions. Pass $= +1.0$, Timeout/Syntax Error $= -1.0$.
3. `JSONSchemaVerifier`:
   - Evaluates whether the generated string parses into valid JSON conforming to a target schema.
   - Rewards structural fidelity and penalizes markdown codeblock wrapping errors.
4. `LengthPenaltyWrapper`:
   - Decorates any verifier: applies a linear penalty $\lambda \cdot \max(0, \text{tokens} - L_{\text{max}})$ to eradicate verbosity hacking.

### 3.3 Module 3: `utils/kafka_prefetcher.py`
A robust multi-threaded consumer preventing Kafka heartbeat starvation during long generation rollouts.

```python
class BackgroundKafkaPrefetcher:
    """
    Spawns an independent daemon thread that continuously executes KafkaConsumer.poll().
    Buffers records in a thread-safe queue.Queue(maxsize=N).
    Ensures Kafka broker heartbeats are sent every 5-10s regardless of how long
    model.generate() takes on the GPU.
    """
    def __init__(self, consumer_config: dict, topic: str, max_buffer_size: int = 16):
        ...
    def get_batch(self, batch_size: int, timeout_s: float = 1.0) -> List[dict]:
        ...
    def commit_offsets(self):
        ...
    def close(self):
        ...
```

---

## 4. Comprehensive Failure Mode Analysis & Upfront Mitigations Matrix

The table below catalogs every critical engineering issue that can occur in streaming RL and specifies the exact structural solution engineered into this plan:

| # | Failure Mode / Issue | Root Cause | Impact | Upfront Engineering Solution (Planned & Fixed) |
|---|---|---|---|---|
| **F-01** | **CUDA OOM on GRPO Multi-Rollout** | Generating $G=4$ completions and running backpropagation on all completions simultaneously overfills GPU activation memory. | Process crash / Fatal OOM. | **Micro-Batched Forward/Backward Passes:** Generate rollouts in `torch.inference_mode()`. Run policy and reference forward/backward sequentially over 1 completion at a time, accumulating gradients (`loss / G`) into LoRA parameters. |
| **F-02** | **Kafka Consumer Heartbeat Timeout** | Autoregressive generation takes 10–30s per batch, exceeding Kafka heartbeat intervals and triggering broker eviction. | `CommitFailedError`, continuous consumer group rebalances, stalled pipeline. | **`BackgroundKafkaPrefetcher`:** Dedicated background thread polls Kafka and sends heartbeats continuously; trainer pulls from a bounded Python queue. |
| **F-03** | **Off-Policy Staleness Explosion** | Long queues mean rollouts generated at step $s$ are consumed at step $s + 50$; importance ratio $\pi_\theta / \pi_{\text{old}} \to \infty$. | Gradient explosion, parameter divergence, `NaN` losses. | **Metadata Version Stamping & Staleness Gate:** Every record stamps `train_step`. If $(s_{\text{current}} - s_{\text{record}}) > \tau_{\max}$ (default: 10), reject record. Enforce bounded importance weight clamping $[0.2, 5.0]$. |
| **F-04** | **Zero-Variance Advantage Division by Zero** | All $G$ completions for a prompt are all wrong ($r=[0,0,0,0]$) or all right ($r=[1,1,1,1]$); $\text{std}(r) = 0$. | $\text{DivisionByZero} \to \text{NaN}$ in advantage; destroys LoRA weights instantly. | **Safe Normalization Guard:** If $\text{std}(r) < 1e-6$, explicitly set advantage $A_i = 0.0$ for all completions. The policy gradient step gracefully evaluates to zero. |
| **F-05** | **Reward Hacking via Length Explosion** | Policy learns that adding verbose reasoning tokens increases the probability of hitting a keyword or reward pattern. | Generations bloat to maximum context length; serving latency spikes $5\times$. | **Length-Penalized Reward Wrappers & Token-Normalized Loss:** Penalize responses exceeding target length; divide cumulative loss by sequence length $|o_i|$. |
| **F-06** | **Reference Model VRAM Bloat** | Loading a duplicate base model to compute reference log-probs doubles VRAM requirements. | Cannot run on consumer GPUs or Colab. | **Zero-VRAM PEFT Disable Context:** Compute $\pi_{\text{ref}}$ on the *exact same model* using `with torch.no_grad(): with model.disable_adapter():`. 0.0 MB extra weight memory. |
| **F-07** | **Serving Lock Contention during Hot-Swap** | Rapid adapter updates from RL training block live user requests in `inference.py`. | Spikes in P99 latency; potential request drops. | **Double-Buffered Atomic Pointer Swap:** Active requests hold a read-lock reference. New weights write to standby buffer. The pointer swap is instantaneous ($<1\text{ms}$). |
| **F-08** | **Catastrophic Forgetting of Prior Skills** | Intensive streaming RL on one domain degrades general reasoning and language fluency. | Backward transfer $\ll 0$; regression on held-out tasks. | **Dual-Defense Continual Engine:** Adaptive KL penalty threshold ($\beta$ increases if KL explodes) $+$ Reservoir Sampling Replay Buffer mixing $20\%$ baseline prompts. |
| **F-09** | **Cold-Start Policy Collapse on Sparse Rewards** | In early steps, complex queries get zero rewards across all rollouts, learning nothing or destabilizing. | Policy collapses to repetitive gibberish. | **Hybrid Warm-Up Mode:** Configurable warm-up steps where SFT demonstrations are mixed with RL exploration, establishing a baseline policy prior to pure RL. |

---

## 5. File-by-File Implementation Blueprint

### 5.1 New Files to Create

```
InfiniTune/
├── utils/
│   ├── streaming_rl_loss.py      # Core GRPO & Online DPO loss implementations
│   ├── reward_verifiers.py       # Deterministic & sandbox reward scoring functions
│   ├── kafka_prefetcher.py       # Asynchronous heartbeat-safe Kafka prefetcher
│   └── staleness_guard.py        # Importance sampling truncation & staleness tracker
│
├── configs/
│   ├── gsm8k_grpo.yaml           # End-to-end streaming GRPO reasoning config
│   └── alpaca_online_dpo.yaml    # End-to-end streaming Online DPO preference config
│
└── tests/
    ├── test_streaming_rl_loss.py # Unit tests for GRPO/DPO loss, KL calculations, gradients
    ├── test_reward_verifiers.py  # Unit tests for verifiers and length penalty logic
    └── test_kafka_prefetcher.py  # Concurrency and heartbeat stability test
```

### 5.2 Existing Files to Modify (Additive & Opt-In)

1. `utils/stream_protocol.py`:
   - Extend `SUPPORTED_RECORD_TYPES` to include `["sft", "grpo_query", "preference_pair", "serving_feedback"]`.
   - Update `decode_training_record()` to validate and route polymorphic payloads.
2. `trainer.py`:
   - In `train_model()`: Read `config['reinforcement_learning']`.
   - If enabled: Initialize `BackgroundKafkaPrefetcher`, instantiate `reward_verifiers`, allocate old/ref log-prob buffers.
   - Insert the RL training step branch:
     - Branch A: `_step_grpo(batch)`: Generate $G$ rollouts, evaluate verifier rewards, compute normalized advantages, compute micro-batched policy gradient, backpropagate.
     - Branch B: `_step_online_dpo(batch)`: Compute chosen and rejected log-probs with adapter enabled and disabled, backpropagate DPO loss.
   - Append RL metrics to `MetricsLogger` (`rl_reward_mean`, `rl_kl_div`, etc.).
3. `inference.py`:
   - Add telemetry publisher: When `config['inference'].get('enable_feedback_stream', False)` is true, publish generated completions to Kafka topic `inference-feedback`.
   - Maintain seamless hot-swap via existing `DoubleBufferedAdapterRouter`.
4. `producer.py`:
   - Add streaming modes for RL datasets: streaming prompts for GRPO (`--mode grpo`) and preference pairs for DPO (`--mode dpo`).
5. `evaluate.py`:
   - Add decoupled evaluation metrics for RL: `pass@1`, `pass@k`, `win_rate_vs_base`, and formatting compliance.

---

## 6. Detailed Step-by-Step Implementation Phases

```mermaid
flowchart LR
    P1["Phase 1:\nLoss & Verifier\nEngines"] --> P2["Phase 2:\nProtocol & Ingestion\nEngine"]
    P2 --> P3["Phase 3:\nTrainer RL Loop\n(GRPO & DPO)"]
    P3 --> P4["Phase 4:\nServing Flywheel\n& Telemetry"]
    P4 --> P5["Phase 5:\nContinual Guard\n& Benchmarking"]

    style P1 fill:#1e3a8a,stroke:#3b82f6,color:#fff
    style P2 fill:#1e3a8a,stroke:#3b82f6,color:#fff
    style P3 fill:#1e3a8a,stroke:#3b82f6,color:#fff
    style P4 fill:#1e3a8a,stroke:#3b82f6,color:#fff
    style P5 fill:#047857,stroke:#10b981,color:#fff
```

### Phase 1: Mathematical Foundations & Verifiers (Days 1–3)
- **Objective:** Build and unit-test the mathematical engines independently from Kafka and GPU.
- **Tasks:**
  1. Author `utils/streaming_rl_loss.py`. Implement GRPO loss, Schulman token KL divergence, Online DPO loss, and advantage normalization.
  2. Author `utils/reward_verifiers.py`. Implement `MathExactMatchVerifier`, `JSONSchemaVerifier`, and `LengthPenaltyWrapper`.
  3. Write exhaustive unit tests in `tests/test_streaming_rl_loss.py` covering:
     - Numerical stability when advantages have zero variance.
     - Gradient correctness (checking that backprop on policy LoRA produces non-zero, finite gradients).
     - Exact token masking (prompt tokens must receive zero gradient).

### Phase 2: Ingestion & Messaging Protocol Upgrade (Days 4–5)
- **Objective:** Enable polymorphic data streaming over Kafka without breaking legacy SFT records.
- **Tasks:**
  1. Upgrade `utils/stream_protocol.py` to Protocol v3.0.
  2. Implement `utils/kafka_prefetcher.py`. Add thread-safe bounded prefetch queue and asynchronous heartbeat keep-alive.
  3. Update `producer.py` to stream GSM8K reasoning prompts (`grpo_query`) and UltraFeedback / Anthropic HH preference pairs (`preference_pair`).
  4. Validate message throughput and serialization overhead over local Kafka KRaft broker.

### Phase 3: Trainer RL Engine Integration (Days 6–10)
- **Objective:** Integrate GRPO and Online DPO into `trainer.py` under the `reinforcement_learning` configuration gate.
- **Tasks:**
  1. Add configuration schema parsing for `reinforcement_learning`:
     ```yaml
     reinforcement_learning:
       enabled: true
       algorithm: "grpo" # or "online_dpo"
       group_size: 4
       beta_kl: 0.04
       clip_eps: 0.2
       max_staleness: 10
       verifier: "math_exact_match"
     ```
  2. Implement the micro-batched rollout execution loop in `trainer.py`.
  3. Implement the zero-VRAM reference pass using `model.disable_adapter()`.
  4. Integrate `staleness_guard.py` to verify that consuming delayed records from Kafka does not destabilize optimization.
  5. Test single-GPU memory profiles on Apple Silicon MPS and CUDA environments. Verify that peak memory remains under 11 GB for a 3B model.

### Phase 4: Serving Engine Closed-Loop Flywheel (Days 11–13)
- **Objective:** Turn `inference.py` into a live telemetry publisher and verify zero-downtime weight hot-swapping during active RL updates.
- **Tasks:**
  1. In `inference.py`, add asynchronous emission of `(prompt, completion, adapter_version)` to Kafka topic `inference-feedback`.
  2. Verify that adapter hot-swapping during high-concurrency requests executes with zero thread deadlocks and zero memory leaks.
  3. Create an automated end-to-end integration test where synthetic requests hit `inference.py`, feedback is emitted to Kafka, `trainer.py` updates the adapter, and the new adapter is verified in serving.

### Phase 5: Continual Learning Hardening & Decoupled Benchmarking (Days 14–16)
- **Objective:** Prevent catastrophic forgetting, implement drift rollback, and measure performance gains against baseline models.
- **Tasks:**
  1. Interleave `utils/replay_buffer.py` reservoir samples into the streaming prompt batch ($20\%$ replay ratio).
  2. Implement dynamic KL monitoring: if running KL divergence exceeds threshold $D_{\text{threshold}}$, trigger an automatic step back or increase $\beta$.
  3. Extend `evaluate.py` to report `pass@1`, `pass@4`, and `reward_mean` across saved checkpoints.
  4. Execute a full multi-stage benchmark comparing:
     - Run A: Baseline Base Model (zero-shot).
     - Run B: Streaming SFT (standard InfiniTune).
     - Run C: Streaming GRPO (InfiniTune V4).
     - Verify reasoning accuracy gains on GSM8K and record backward transfer metrics.

---

## 7. Configuration Reference (Exemplar YAMLs)

### 7.1 Exemplar: Streaming GRPO Reasoning (`configs/gsm8k_grpo.yaml`)

```yaml
project:
  name: "gsm8k_streaming_grpo_v4"
  output_dir: "./output/gsm8k_grpo"

model:
  name: "Qwen/Qwen2.5-3B-Instruct"
  task_type: "CAUSAL_LM"
  precision: "bf16" # or fp32 for Apple Silicon
  max_seq_length: 512

lora:
  r: 16
  alpha: 32
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
  dropout: 0.05
  bias: "none"

kafka:
  bootstrap_servers: "localhost:9092"
  training_topic: "gsm8k-grpo-prompts"
  lora_updates_topic: "lora-weights-grpo"
  consumer_group_trainer: "infinitune-grpo-trainer"
  enable_lora_streaming: true
  max_poll_interval_ms: 1800000

reinforcement_learning:
  enabled: true
  algorithm: "grpo"
  group_size: 4
  clip_eps: 0.2
  beta_kl: 0.04
  max_staleness_steps: 10
  verifier:
    type: "math_exact_match"
    target_regex: "#### (\\-?[0-9\\.,]+)"
    correct_reward: 1.0
    incorrect_reward: -1.0
    format_penalty: -0.5
    length_penalty_coef: 0.0005
    target_length: 256
  continual:
    replay_ratio: 0.2
    max_kl_threshold: 0.5

training:
  batch_size: 1 # 1 prompt -> group_size rollouts
  gradient_accumulation_steps: 4
  learning_rate: 1.0e-5
  max_steps: 500
  weight_push_interval: 60
  gradient_checkpointing: true
  save_checkpoints:
    enabled: true
    save_every_steps: 50
    save_final: true

evaluation:
  decoupled: false
  eval_every_steps: 50
  benchmark_suite: "reasoning_pass_at_k"
```

---

## 8. Verification Strategy & Regression Test Matrix

To guarantee strict zero-breakage and mathematical correctness, every milestone is verified against the following matrix:

| Test ID | Test Description | Target Module | Pass Criteria | Command / Execution |
|---|---|---|---|---|
| **V-01** | Zero-Breakage SFT Smoke Test | `trainer.py`, `configs/imdb_quantitative.yaml` | Legacy SFT runs to completion; identical metrics and loss curve. | `pytest tests/test_sft_regression.py` |
| **V-02** | Zero-Variance Advantage Safety | `utils/streaming_rl_loss.py` | Given $r=[0,0,0,0]$, advantage evaluates to $[0,0,0,0]$; loss is finite; no `NaN`. | `pytest tests/test_streaming_rl_loss.py::test_zero_variance_advantage` |
| **V-03** | Zero-VRAM Ref Model Parity | `trainer.py` / `streaming_rl_loss.py` | Log-probs from `disable_adapter()` match log-probs from an independent base model within $10^{-5}$ tolerance. | `pytest tests/test_streaming_rl_loss.py::test_ref_log_prob_parity` |
| **V-04** | Heartbeat Concurrency Test | `utils/kafka_prefetcher.py` | Prefetcher maintains active heartbeat during a synthetic 30-second sleep on the main thread without rebalancing. | `pytest tests/test_kafka_prefetcher.py::test_long_generation_heartbeat` |
| **V-05** | Memory Overhead Profile | GPU / MPS Execution | GRPO ($G=4$) with BF16 LoRA on 3B base model runs with peak VRAM $<11.0\text{ GB}$. | `python scripts/profile_rl_memory.py --config configs/gsm8k_grpo.yaml` |
| **V-06** | Closed-Loop Hot-Swap Under Load | `inference.py` $+$ `DoubleBufferedAdapterRouter` | Inference server serves 20 QPS while receiving 5 consecutive LoRA weight updates; 0 dropped requests. | `python benchmarks/load_test_serving.py --qps 20 --duration 60` |

---

## 9. Operational Runbook: Executing InfiniTune V4 Streaming RL

### 9.1 Terminal Execution Workflow (3-Terminal Setup)

#### Terminal 1: Start Apache Kafka (KRaft Mode)
```bash
# macOS / Linux
$KAFKA_HOME/bin/kafka-server-start.sh $KAFKA_HOME/config/kraft/server.properties

# Windows PowerShell
.\bin\windows\kafka-server-start.bat .\config\kraft\server.properties
```

#### Terminal 2: Start the Live Inference Engine (Zero-Downtime Serving)
```bash
python inference.py \
  --config configs/gsm8k_grpo.yaml \
  --listen-updates \
  --port 5000 \
  --device cuda
```

#### Terminal 3: Start the Streaming RL Trainer (Learner)
```bash
python trainer.py \
  --config configs/gsm8k_grpo.yaml \
  --device cuda
```

#### Terminal 4: Start the Streaming Prompt Producer
```bash
python producer.py \
  --config configs/gsm8k_grpo.yaml \
  --rate 2
```

### 9.2 Verification of Closed-Loop Hot-Swap
Watch the serving terminal logs. Every 60 seconds (or configured push interval), the following log entries verify successful execution:
```
[2026-10-29 04:15:22][TRAINER] Step 50: GRPO Loss: 0.0412, Mean Reward: 0.750, KL: 0.0182, Advantage Std: 0.812
[2026-10-29 04:15:23][TRAINER] Serialized LoRA adapter snapshot step_000050 (18.4 MB) -> Kafka 'lora-weights-grpo'
[2026-10-29 04:15:24][INFERENCE] Received complete adapter snapshot step_000050. Applying to standby router...
[2026-10-29 04:15:24][INFERENCE] Hot-swap successful! Serving traffic with Adapter Step 50 (Zero Downtime).
```

---

## 10. Summary and Sign-Off

This master plan provides an airtight, production-hardened engineering path to integrating Reinforcement Learning into InfiniTune. By resolving all nine identified failure modes in the architectural design phase, leveraging Group Relative Policy Optimization (GRPO) to eliminate the Critic network, and utilizing PEFT zero-VRAM reference switching, InfiniTune becomes a state-of-the-art, resource-efficient continual alignment system.

*Approved for Implementation,*  
**Senior AI Research & Systems Engineer**  
*Frontier AI Laboratory*