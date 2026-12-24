<div align="center">

# InfiniTune
### Streaming LoRA fine-tuning with a promotion gate, and honest measurements of when it helps

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Kafka](https://img.shields.io/badge/Apache_Kafka-231F20?style=flat&logo=apache-kafka&logoColor=white)](https://kafka.apache.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Models-FFD21E)](https://huggingface.co/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://makeapullrequest.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

---

A trainer learns from a Kafka stream, a promotion gate decides whether each new LoRA adapter is good enough, and the inference server swaps it in without restarting. Around that sit a data layer that checks what you feed it, a memory "fit check" before a download, task-aware evaluation, a registry with rollback, and an OpenAI-compatible server.

## What has been measured

Every number below is computed from the result files in [`reports/`](reports/). Small models, one GPU at a time (Colab T4 and L4). "Runs" means training seeds; intervals cover sampling of the test items only.

| Question | Answer | Numbers |
|---|---|---|
| Does fine-tuning beat prompting on review sentiment (IMDb, DistilGPT-2)? | Yes, but so does a word-count classifier | 91.8% against 53.1% with four examples; TF-IDF + logistic regression 91.1% |
| Restaurant descriptions (E2E, GPT-2 medium)? | Yes, on word overlap | ROUGE-L 0.516 against 0.356, all 3 runs |
| Grade-school maths (GSM8K, Qwen2.5-0.5B to 3B)? | No | 36.4% against 34.3% at 0.5B (within chance); worse at 1.5B and 3B |
| Instruction following (Alpaca, Qwen2.5-0.5B)? | No | lower loss, but a judge model preferred the untuned answer 80 times to 54 |
| Does continual updating beat never updating on a changing news stream? | Yes, by less than predicted | 75.4% against 67.9% (3 runs); the target was 10 points; with topics weighted equally the lead is 3 to 4 points |
| Does the gate keep damaged updates out? | On IMDb, yes | 0 of 15 heavily damaged updates promoted, 4 of 5 clean ones |
| Does the gate help on a drifting stream with damage? | No: the planned design lost | it refused most good updates; all pre-registered predictions failed |
| Do adapters reach the server safely over Kafka? | Yes, on one machine | 30 swaps, p50 10.2 s, p95 10.4 s, 2,390 answers, none failed |
| Training speed against the Hugging Face Trainer? | About the same | 104% to 107% of its tokens per second |
| Can the memory estimate be trusted on a GPU? | Not yet | median error 26% on settings it was not fitted to; sometimes too low |

Not yet measured: serving throughput (PEFT or vLLM), the gate on a second dataset, and the E2E paper reproduction. What may and may not be claimed is written out in [the project context](docs/Infinitune_Project_Context_v2.md#01-results-so-far-and-what-can-be-claimed-as-of-2026-12-24).

## See the results

```bash
pip install -e .
infinitune ui --results reports          # then open the printed "Results dashboard" link
infinitune results build reports --out infinitune_results.html   # one file that works offline
```

The dashboard has a two-minute view and a detailed one with every configuration, the saved answers and how each test was measured. [How to add a test](docs/Dashboard_How_To_Add_A_Test.md).

## Quick start

Python 3.11 or newer. Training needs PyTorch.

```bash
pip install -e ".[train,serve,kafka,dev]"
infinitune doctor                        # what this machine can do
infinitune quickstart                    # writes a tiny example and runs the fit check on it
infinitune check my_config.yaml --data my_data.csv
infinitune cycle my_config.yaml --eval trusted.jsonl      # train, score, gate, promote
infinitune serve distilgpt2 -a prod=path/to/adapter_bundle
infinitune bench run imdb-distilgpt2 --quick              # a smoke check, not a result
```

To reproduce the GPU results, open the [run-all notebook in Colab](https://colab.research.google.com/github/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework/blob/main/notebooks/infinitune_run_all_colab.ipynb) and choose Run all ([what it runs](docs/ImplementationPlan/10_Run_All.md)).

## Layout

| Path | What is in it |
|---|---|
| `producer.py`, `trainer.py`, `inference.py`, `evaluate.py`, `utils/` | the streaming path: Kafka, training, live adapter swaps |
| `infinitune/` | CLI and local web app, data layer, fit check, evaluation, gate, registry, serving, benchmarks, results dashboard |
| `infinitune/credibility/`, `infinitune/streaming/` | the pre-registered experiments and their analysis |
| `configs/` | configs for the streaming path |
| `benchmarks/`, `run_evaluation.sh` / `.ps1` | the earlier local evaluation suite ([how to run it](docs/Infinitune_Project_Context.md#132-evaluation-dashboard-and-command-line-runner)) |
| `reports/` | every saved result, with the original zips |
| `docs/` | [context and claims](docs/Infinitune_Project_Context_v2.md), [plans and runbooks](docs/ImplementationPlan/), [per-config guides](docs/README.md) |

---

# The streaming path

Three processes talk over Kafka:

| Service | Script | Role |
|---|---|---|
| **Producer** | `producer.py` | Streams training samples from a HuggingFace dataset to a Kafka topic |
| **Trainer** | `trainer.py` | Consumes data, fine-tunes with LoRA, saves checkpoints, gates and publishes adapter weights |
| **Inference server** | `inference.py` | Loads the base model, serves a REST API, and applies complete adapter snapshots under a write lock |

```mermaid
flowchart LR
    subgraph INPUT["Data Ingestion"]
        direction TB
        P["producer.py\nProducer"]
    end

    subgraph KAFKA1["Kafka Broker · localhost:9092"]
        direction TB
        T1["topic: training-data"]
    end

    subgraph TRAIN["Trainer"]
        direction TB
        TR["trainer.py\nLoRA + AdamW"]
        QE["Inline Quantitative Eval"]
        QL["Inline Qualitative Eval"]
        CM["Checkpoint Manager"]
        SF["Stream Filter"]
        TR --> QE
        TR --> QL
        TR --> CM
        TR --> SF
    end

    subgraph KAFKA2["Kafka Broker · localhost:9092"]
        direction TB
        T2["topic: lora-weights"]
    end

    subgraph SERVE["Inference"]
        direction TB
        INF["inference.py\nREST API · :5000/generate"]
    end

    subgraph PERSIST["Persistence"]
        direction TB
        CK["output/checkpoints/\nLoRA adapter weights"]
        EV["evaluate.py\nStandalone · No Kafka"]
        CK --> EV
    end

    P -->|"1  stream samples"| T1
    T1 -->|"2  consume batches"| TR
    CM -->|"3  save adapters"| CK
    TR -->|"4  push LoRA weights"| T2
    T2 -->|"5  hot-swap"| INF

    style INPUT fill:#0d1b2a,stroke:#1e3a5f,color:#93c5fd
    style KAFKA1 fill:#1c1200,stroke:#3d2e00,color:#fcd34d
    style TRAIN  fill:#0a1f0a,stroke:#1a3a1a,color:#6ee7b7
    style KAFKA2 fill:#1c1200,stroke:#3d2e00,color:#fcd34d
    style SERVE  fill:#0a1f0a,stroke:#1a3a1a,color:#6ee7b7
    style PERSIST fill:#160d2a,stroke:#2e1a4a,color:#c4b5fd
```

### Data Flow

| Step | Service | What happens |
|:---:|---|---|
| **1** | Producer | Reads a HuggingFace dataset, applies filtering and prompt templating, publishes samples to `training-data` topic |
| **2** | Trainer | Consumes batches from Kafka, runs forward + backward passes with LoRA, evaluates inline |
| **3** | Checkpoint Manager | Serialises LoRA adapter weights to disk every N steps and at training end |
| **4** | Trainer | Publishes updated adapter weights to `lora-weights` Kafka topic |
| **5** | Inference Server | Reads complete adapter snapshots from Kafka and applies them under a write lock; requests can wait during an update |

---

## Kafka Setup

### macOS (KRaft mode — No Zookeeper)

```bash
# Install
brew install kafka

# Add to PATH (add to ~/.zshrc)
export PATH="/opt/homebrew/opt/kafka/bin:$PATH"
source ~/.zshrc

# Format storage (one-time only)
KAFKA_CLUSTER_ID="$(kafka-storage random-uuid)"
kafka-storage format -t $KAFKA_CLUSTER_ID -c /opt/homebrew/etc/kafka/server.properties

# Start / stop
brew services start kafka
brew services stop kafka

# Verify
kafka-topics --bootstrap-server localhost:9092 --list
```

> If you see `"Log directory is already formatted"` during the format step, skip it — storage is already initialised.

---

### Windows (KRaft mode — No Zookeeper)

**1.** Download and install **JDK 11+** from [adoptium.net](https://adoptium.net/). Set `JAVA_HOME`.

**2.** Download the latest Kafka binary from [kafka.apache.org/downloads](https://kafka.apache.org/downloads) and extract to `C:\kafka`.

**3.** Format storage (one-time):
```bat
cd C:\kafka
.\bin\windows\kafka-storage.bat random-uuid
```
Copy the UUID output, then:
```bat
.\bin\windows\kafka-storage.bat format -t <YOUR_UUID> -c .\config\server.properties
```

**4.** Start Kafka:
```bat
.\bin\windows\kafka-server-start.bat .\config\server.properties
```

**5.** Verify:
```bat
.\bin\windows\kafka-topics.bat --bootstrap-server localhost:9092 --list
```

---

### Windows (Legacy — with Zookeeper)

> Use only for Kafka < 3.3.

```bat
# Terminal 1
.\bin\windows\zookeeper-server-start.bat .\config\zookeeper.properties

# Terminal 2
.\bin\windows\kafka-server-start.bat .\config\server.properties
```

---

## Running InfiniTune

Open **3 terminals** in the project root and start them in this order.

**Terminal 1 — Inference Server** *(start first — listens for weight updates)*
```bash
python inference.py --config configs/imdb_quantitative.yaml
```

**Terminal 2 — Trainer** *(waits for data from Kafka)*
```bash
python trainer.py --config configs/imdb_quantitative.yaml
```

> Wait until the trainer logs `>>> Start the producer now (if not already running). <<<`

**Terminal 3 — Producer** *(streams training data)*
```bash
python producer.py --config configs/imdb_quantitative.yaml
```

**Test the API:**
```bash
curl -s -X POST http://localhost:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Review: This movie was absolutely incredible.\nSentiment:"}' \
  | python3 -m json.tool
```

Replace `imdb_quantitative.yaml` with any config from the table below.

---

## Available Configs

| Config | Task | Model | Eval Type | Guide |
|---|---|---|---|---|
| `imdb_quantitative.yaml` | Sentiment classification | `distilgpt2` | Accuracy · F1 · MCC | [Guide](docs/imdb_quantitative_guide.md) |
| `gsm8k_quantitative.yaml` | Math reasoning | `Qwen/Qwen2.5-3B` | Exact Match | [Guide](docs/gsm8k_quantitative_guide.md) |
| `alpaca_qualitative.yaml` | Instruction following | `Qwen/Qwen2.5-1.5B` | Semantic Similarity | [Guide](docs/alpaca_qualitative_guide.md) |
| `imdb_qualitative.yaml` | Domain review generation | `Qwen/Qwen2.5-1.5B` | Keyword Density + TTR | [Guide](docs/imdb_qualitative_guide.md) |
| `gsm8k_qualitative.yaml` | Math + CoT structure | `Qwen/Qwen2.5-3B` | Exact Match + CoT Anchors | [Guide](docs/gsm8k_qualitative_guide.md) |
| `e2e_qualitative.yaml` | Structured NLG | `gpt2-medium` | Slot Coverage + Consistency | [Guide](docs/e2e_qualitative_guide.md) |

> Each guide contains step-by-step run instructions, metric definitions, learning curve interpretation, decoupled eval commands, and troubleshooting notes. Read the relevant guide before running a config for the first time.

---

## Checkpoint Saving

During training, **only the LoRA adapter weights** are saved (~5–20 MB per checkpoint, not the full model).

**Each checkpoint contains:**

| File | Contents |
|---|---|
| `adapter_model.safetensors` | LoRA adapter weights |
| `adapter_config.json` | PEFT adapter configuration |
| `checkpoint_meta.json` | Step, timestamp, model name, dataset, loss |

**Directory layout:**
```
output/<project>/checkpoints/<model>__<dataset>/
    step_000100/
    step_000200/
    ...
    final/          # always saved at training end
```

> Step directories are **never overwritten**. The `final/` checkpoint always reflects the latest run endpoint.

**Config:**
```yaml
training:
  save_checkpoints:
    enabled: true
    save_every_steps: 100
    save_final: true
```

---

## Evaluation Modes

InfiniTune has two independent evaluation modes:

### Inline Evaluation (during training)

Runs automatically inside `trainer.py` at configurable step intervals. Writes results to `metrics.csv` and generates versioned plot and dashboard bundles at training end.

```yaml
evaluation:
  enabled: true
  decoupled: false   # false = inline | true = skip inline for maximum speed
```

### Decoupled Evaluation (after training)

Run `evaluate.py` against any saved checkpoint. No Kafka required. Evaluates the full pool for definitive scores.

```bash
# Evaluate final checkpoint
python evaluate.py --config configs/imdb_quantitative.yaml

# Evaluate a specific step
python evaluate.py --config configs/imdb_quantitative.yaml --step 500

# Evaluate ALL checkpoints and produce combined CSV + plots
python evaluate.py --config configs/imdb_quantitative.yaml --all-checkpoints

# List available checkpoints
python evaluate.py --config configs/imdb_quantitative.yaml --list
```

Results saved to: `output/<project>/eval_results/<model>__<dataset>/<checkpoint>/eval_<timestamp>_<uid>/`

> See the per-config guide in [`docs/`](docs/README.md) for exact commands and expected output for each configuration.

**PowerShell helpers — regenerate artifacts from the latest run:**

```powershell
# Latest inline training run
$Config  = "configs/imdb_quantitative.yaml"
$LogRoot = "output/imdb/logs/infinitune-imdb-sentiment"
$Run = Get-ChildItem $LogRoot -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$Csv = Join-Path $Run.FullName "metrics_clean.csv"
if (-not (Test-Path $Csv)) { $Csv = Join-Path $Run.FullName "metrics.csv" }
python utils/plot_metrics.py $Csv --config $Config

# Latest single-checkpoint decoupled eval
$Config   = "configs/imdb_quantitative.yaml"
$EvalRoot = "output/imdb/eval_results/distilgpt2__imdb"
$EvalRun = Get-ChildItem $EvalRoot -Directory -Recurse | Where-Object { $_.Name -like "eval_*" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$Csv = Join-Path $EvalRun.FullName "plots\eval_metrics.csv"
python utils/plot_metrics.py $Csv --config $Config

# Latest all-checkpoints comparison
$Config   = "configs/imdb_quantitative.yaml"
$EvalRoot = "output/imdb/eval_results/distilgpt2__imdb\all_checkpoints"
$EvalRun = Get-ChildItem $EvalRoot -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$Csv = Join-Path $EvalRun.FullName "all_checkpoints_results.csv"
python utils/plot_metrics.py $Csv --config $Config
```

---

## Output Directory Structure

```
output/<project>/
│
├── checkpoints/<model>__<dataset>/
│   ├── step_000100/
│   │   ├── adapter_model.safetensors
│   │   ├── adapter_config.json
│   │   └── checkpoint_meta.json
│   └── final/
│
├── logs/<project-name>/<timestamp>_<uuid>/
│   ├── metrics.csv
│   ├── metrics_clean.csv
│   ├── run_params.json
│   └── evaluation_artifacts/
│       ├── index.json
│       └── artifact_<timestamp>_<uid>/
│           ├── manifest.json
│           ├── generation_log.json
│           ├── metrics/
│           ├── dashboards/
│           │   ├── dashboard_dark.png
│           │   └── dashboard_light.png
│           ├── insights/
│           ├── plots/
│           └── report.html
│
└── eval_results/<model>__<dataset>/<checkpoint>/eval_<timestamp>_<uid>/
    ├── eval_results.json
    ├── eval_config.json
    └── evaluation_artifacts/
        ├── index.json
        └── artifact_<timestamp>_<uid>/
            ├── manifest.json
            ├── metrics/
            ├── dashboards/
            ├── insights/
            ├── plots/
            └── report.html
```

**No-overwrite guarantees:**
- Training logs use a unique `<timestamp>_<uuid>` directory per run
- Step checkpoints are never overwritten
- Each `evaluate.py` invocation creates a new timestamped directory
