"""Typed configuration v2 (WP-1.4).

v2 is a strict superset of the v1 YAML the trainer already reads, so a v1 file migrates by adding
``schema_version: 2`` (``migrate.py`` lists every change it makes). Each field can carry metadata used by the UI
and the CLI (``infinitune config explain``):

* ``live``        may change during a run (recorded as a config revision event)
* ``advanced``    hidden behind the advanced drawer
* ``unit``        display unit
* ``help``        one sentence shown as help text everywhere (docs and UI come from the same string)
* ``recommended`` the default the project suggests, when it differs from the schema default

Unknown keys are errors with a "did you mean" suggestion; free-form blocks that the legacy evaluators parse
themselves (filtering rules, e2e options) are typed as open mappings so existing configs keep working.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 2


def F(default: Any = ..., *, help: str = "", live: bool = False, advanced: bool = False, unit: Optional[str] = None,
      recommended: Any = None, **kw: Any):
    extra = {"live": live, "advanced": advanced, "help": help}
    if unit:
        extra["unit"] = unit
    if recommended is not None:
        extra["recommended"] = recommended
    return Field(default, description=help, json_schema_extra=extra, **kw)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, populate_by_name=True)


class _Open(BaseModel):
    """Blocks whose inner keys are interpreted by legacy evaluators; typed core, tolerant of the rest."""
    model_config = ConfigDict(extra="allow", validate_assignment=True)


class Project(_Strict):
    name: str = F("infinitune-run", help="Human-readable run family name; also the default tracking name.")
    output_dir: str = F("./output/run", help="Where checkpoints, metrics and reports are written.")
    checkpoint_dir: Optional[str] = F(None, help="Override for the checkpoint directory (e.g. a synced Drive folder).", advanced=True)


class Model(_Strict):
    name: str = F(..., help="Hugging Face model id or a local path.")
    task_type: Literal["CAUSAL_LM"] = F("CAUSAL_LM", help="Only causal language models are supported in v1.", advanced=True)
    precision: Literal["fp32", "bf16", "fp16", "nf4", "int8", "auto"] = F("fp32", help="Weight/compute precision; 'auto' picks the best the device supports.")
    max_seq_length: int = F(512, ge=8, le=1_000_000, unit="tokens", help="Longest example in tokens. Longer examples are truncated from the left of the prompt.")
    device: Optional[Literal["cpu", "cuda", "mps", "xpu", "auto"]] = F(None, help="Force a device; unset means auto-detect.", advanced=True)
    revision: Optional[str] = F(None, help="Pin the model to a revision (commit sha) for reproducibility.", advanced=True)
    trust_remote_code: bool = F(False, help="Allow the model repo to run its own code. Off unless the model is on the allowlist.", advanced=True)


class Lora(_Strict):
    r: int = F(16, ge=1, le=1024, help="LoRA rank. 16 to 32 is a good default for most tasks.", recommended=16)
    alpha: int = F(32, ge=1, help="LoRA scaling; alpha/r is the effective scale.")
    dropout: float = F(0.05, ge=0.0, lt=1.0, help="Dropout on LoRA inputs. Non-zero copies activations (more memory).")
    bias: Literal["none", "all", "lora_only"] = F("none", help="Which biases to train.", advanced=True)
    target_modules: Union[List[str], Literal["all-linear"]] = F("all-linear", help="Modules to adapt. 'all-linear' targets every linear layer (recommended).")

    @field_validator("target_modules")
    @classmethod
    def _non_empty(cls, v):
        if isinstance(v, list) and not v:
            raise ValueError("target_modules must not be empty; use 'all-linear' to adapt every linear layer")
        return v


class Dataset(_Strict):
    name: str = F(..., help="Hub dataset id, a local path, or 'parquet'/'json' with data_files.")
    config_name: Optional[str] = F(None, help="Hub dataset configuration.")
    split: str = F("train", help="Training split name.")
    eval_split: Optional[str] = F(None, help="Evaluation split name; when unset a held-out slice is cut from training data.")
    data_files: Optional[Dict[str, str]] = F(None, help="Explicit files per split.", advanced=True)
    column_mapping: Optional[Dict[str, Any]] = F(None, help="Maps raw columns to canonical fields (input_col, target_col).")
    label_map: Optional[Dict[Union[int, str], str]] = F(None, help="Raw label value to the word the model should say.")
    shuffle: bool = F(True, help="Shuffle before streaming/training. Critical for label-sorted data such as IMDb.")
    shuffle_seed: Optional[int] = F(42, help="Seed for the shuffle; null for non-deterministic.")
    holdout: Optional[Dict[str, Any]] = F(None, help="Held-out sampling settings for streaming runs.", advanced=True)


class Preprocessing(_Strict):
    prompt_template: str = F("{{ input }}\nLabel:", help="Jinja template for the prompt. Variables: input, label/target.")
    response_template: str = F(" {{ target }}", help="Jinja template for the response the model is trained to produce.")
    hash_column: Optional[str] = F("input", help="Canonical field hashed for dedup and splits.", advanced=True)


class Data(_Open):
    ingestion: Optional[Any] = None
    preprocessing: Optional[Any] = None
    filtering: Optional[Dict[str, Any]] = F(None, help="Quality filters (universal and domain-specific).", advanced=True)


class Kafka(_Strict):
    bootstrap_servers: List[str] = F(["localhost:9092"], help="Kafka/Redpanda brokers. Not needed for the zero-infrastructure transport.")
    training_topic: str = "training-data"
    lora_updates_topic: str = "lora-updates"
    integrity: Literal["sha256", "hmac", "none"] = F("sha256", help="Integrity check on adapter payloads. 'hmac' also authenticates.")
    enable_lora_streaming: bool = F(False, help="Broadcast adapter weights to the inference service.")
    producer_send_interval: float = F(0.1, ge=0, unit="s", help="Delay between produced records.", live=True)
    consumer_group_trainer: str = "trainer-group"
    consumer_group_inference: str = "inference-api-group"
    client: Optional[Dict[str, Any]] = F(None, help="Extra kafka-python client settings (SASL/SSL).", advanced=True)


class LRScheduler(_Strict):
    type: Literal["cosine_with_warmup", "linear", "constant"] = "cosine_with_warmup"
    warmup_steps: int = F(50, ge=0, help="Linear warm-up steps from 0 to the base LR.")
    min_lr_ratio: float = F(0.01, ge=0.0, le=1.0, help="Floor LR as a fraction of the base LR.")
    T_max: Optional[int] = F(None, ge=1, help="Cosine period; should equal max_steps for a full decay.")


class SaveCheckpoints(_Strict):
    enabled: bool = True
    save_every_steps: int = F(50, ge=1, unit="steps", help="Checkpoint cadence.", live=True)
    save_final: bool = True


class Training(_Strict):
    test_mode: bool = F(True, help="Train the whole dataset once and stop all services at the end.")
    batch_size: int = F(4, ge=1, help="Micro-batch size per optimizer micro-step.")
    gradient_accumulation_steps: int = F(4, ge=1, help="Micro-batches per optimizer step; effective batch = batch_size x this.")
    gradient_checkpointing: bool = F(False, help="Trade compute (about 20-35% slower) for much lower activation memory.")
    learning_rate: float = F(1e-4, gt=0, help="Peak learning rate (LoRA tolerates about 10x the full fine-tuning LR).")
    max_steps: int = F(1000, ge=1, unit="steps", help="Optimizer steps.")
    logging_steps: int = F(1, ge=1, live=True, help="Metric logging cadence.")
    autocast: bool = F(True, help="Run the forward pass under torch autocast on CUDA when precision is fp16 or bf16 (as the Hugging Face Trainer does).", advanced=True)
    weight_push_interval: float = F(60, ge=0, unit="s", live=True, help="Seconds between adapter pushes to the inference service.")
    bf16: Optional[bool] = F(None, help="Accepted for old configs; the executor does not read it (precision comes from model.precision).", advanced=True)
    fp16: Optional[bool] = F(None, help="Accepted for old configs; the executor does not read it (precision comes from model.precision).", advanced=True)
    lr_scheduler: LRScheduler = Field(default_factory=LRScheduler)
    save_checkpoints: SaveCheckpoints = Field(default_factory=SaveCheckpoints)

    @model_validator(mode="after")
    def _both_precisions(self):
        if self.bf16 and self.fp16:
            raise ValueError("training.bf16 and training.fp16 cannot both be true")
        return self


class Inference(_Strict):
    host: str = "localhost"
    port: int = F(5000, ge=1, le=65535)
    max_new_tokens: int = F(64, ge=1, le=100_000, live=True, help="Generation length cap. Keep tiny for classification.")
    do_sample: bool = False
    temperature: float = F(0.7, ge=0.0, le=5.0)
    top_p: float = F(0.9, gt=0.0, le=1.0)


class EvalMetrics(_Open):
    compute_loss: bool = True
    compute_accuracy: bool = True
    compute_exact_match: bool = True
    compute_f1: bool = True
    compute_mcc: bool = True
    compute_kappa: bool = True


class Evaluation(_Strict):
    mode: Literal["auto", "custom", "off"] = F("auto", help="auto: recommended metrics at a planned cadence; custom: choose; off: no scheduled evals (auto-promotion becomes impossible).")
    enabled: bool = True
    decoupled: bool = F(True, help="Run evals in a separate process instead of inline during training.")
    strategy: Literal["class_match", "regex_extract", "perplexity", "forced_choice", "auto"] = "class_match"
    eval_interval: int = F(100, ge=1, unit="steps", live=True, help="Evaluate every N optimizer steps.")
    eval_pool_size: int = F(4000, ge=1, unit="rows", help="Rows in the evaluation pool.")
    eval_batch_size: Union[int, Literal["full_pool"]] = "full_pool"
    verbose: bool = False
    answer_regex: Optional[str] = None
    answer_normalizer: Optional[str] = None
    other_label: str = "other"
    plotting: Optional[Dict[str, Any]] = None
    metrics: EvalMetrics = Field(default_factory=EvalMetrics)


class TestingStrategy(_Open):
    enabled: bool = False
    method: str = ""
    __test__ = False


class Objective(_Strict):
    type: Literal["sft", "cpt", "classification", "dpo", "kto", "orpo"] = F("sft", help="Training objective.")
    response_only_logits: Literal["auto", "on", "off"] = F("auto", help="Apply the LM head only at labeled positions (identical loss, much less memory). 'auto' enables it for short responses.")
    label_masking: bool = F(True, help="Compute loss on the response only.")
    truncation_side: Literal["left_prompt", "right"] = F("left_prompt", help="left_prompt keeps the response; right cuts the end.", advanced=True)


class Splits(_Strict):
    seed: int = 42
    dev_frac: float = F(0.05, ge=0.0, le=0.3, help="Dev share (canaries, checkpoint selection, gate).")
    test_frac: float = F(0.05, ge=0.0, le=0.3, help="Test share, read only at the end; every read is counted.")
    min_eval: int = F(200, ge=1, help="Minimum rows per eval split.")
    max_eval: int = F(5000, ge=1, help="Maximum rows per eval split.")
    max_bad_row_rate: float = F(0.02, ge=0.0, le=1.0, help="Stop and ask when more than this share of rows fail validation.")


class Fit(_Strict):
    budget_hours: float = F(8.0, gt=0, unit="h", help="ETA above this makes the verdict Tight.")
    os_reserve_gb: float = F(3.0, ge=0, unit="GB", help="Memory kept for the OS on CPU/Mac.", advanced=True)
    mode: Literal["advise", "block"] = F("advise", help="advise: show the verdict; block: refuse to start on Won't run.")


class Privacy(_Strict):
    redact: bool = F(False, help="Redact emails, phones, cards, keys, SSNs before anything is persisted.")
    retention_days: Optional[int] = F(None, ge=1, help="Delete raw feedback events older than this.")


class ConfigV2(_Strict):
    schema_version: Literal[2] = SCHEMA_VERSION
    project: Project = Field(default_factory=Project)
    model: Model
    lora: Lora = Field(default_factory=Lora)
    dataset: Dataset
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    data: Data = Field(default_factory=Data)
    kafka: Kafka = Field(default_factory=Kafka)
    training: Training = Field(default_factory=Training)
    inference: Inference = Field(default_factory=Inference)
    evaluation: Evaluation = Field(default_factory=Evaluation)
    testing_strategy: Optional[TestingStrategy] = None
    objective: Objective = Field(default_factory=Objective)
    splits: Splits = Field(default_factory=Splits)
    fit: Fit = Field(default_factory=Fit)
    privacy: Privacy = Field(default_factory=Privacy)

    def warnings(self) -> List[str]:
        w: List[str] = []
        t = self.training
        if t.lr_scheduler.T_max and t.lr_scheduler.T_max != t.max_steps and t.lr_scheduler.type == "cosine_with_warmup":
            w.append(f"lr_scheduler.T_max={t.lr_scheduler.T_max} differs from max_steps={t.max_steps}: the LR will not finish decaying")
        if t.lr_scheduler.warmup_steps >= t.max_steps:
            w.append("warmup_steps is not smaller than max_steps: training never leaves warm-up")
        if self.lora.alpha < self.lora.r / 2:
            w.append("lora.alpha is far below r: the adapter scale is below 0.5")
        if self.lora.dropout > 0 and self.training.gradient_checkpointing is False and self.model.max_seq_length >= 1024:
            w.append("lora.dropout > 0 copies activations; at long sequence lengths set dropout 0 to save memory")
        if self.model.precision == "nf4" and (self.model.device in ("mps",)):
            w.append("nf4 needs bitsandbytes, which does not support MPS; use the MLX backend or bf16")
        if self.evaluation.mode == "off":
            w.append("evaluation.mode is off: auto-promotion is disabled; promote manually")
        if self.training.save_checkpoints.enabled and self.training.save_checkpoints.save_every_steps > self.training.max_steps:
            w.append("save_every_steps exceeds max_steps: only the final checkpoint will be written")
        return w


def json_schema() -> Dict[str, Any]:
    """JSON Schema for the UI's generated forms (field metadata lives under each property's extras)."""
    return ConfigV2.model_json_schema()


def field_meta(path: str) -> Dict[str, Any]:
    """Metadata for a dotted field path such as ``training.learning_rate``."""
    model: Any = ConfigV2
    meta: Dict[str, Any] = {}
    for part in path.split("."):
        fields = getattr(model, "model_fields", None)
        if not fields or part not in fields:
            raise KeyError(path)
        info = fields[part]
        meta = dict(info.json_schema_extra or {})
        meta["description"] = info.description or meta.get("help", "")
        model = info.annotation
        args = getattr(model, "__args__", None)
        if args:
            model = next((a for a in args if hasattr(a, "model_fields")), model)
    return meta
