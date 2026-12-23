import time
import re
import json
import hashlib
import sys
import uuid
import argparse
import torch
import math
import yaml
import os
import csv
from typing import Optional, Dict, Any, List, Tuple
from jinja2 import Template
from kafka import KafkaProducer, KafkaConsumer
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    GenerationConfig
)
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from utils.eval_metrics_train import Evaluator
from utils.eval_qualitative import QualitativeEvaluator
from utils.checkpoint_manager import CheckpointManager
from utils.precision_manager import PrecisionManager
from utils.stream_protocol import canonical_json, manifest_digest, compute_manifest_hmac
from utils.kafka_config import build_client_kwargs, redact_client_kwargs

def _ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def _log(msg):
    print(f"[{_ts()}][TRAINER] {msg}", flush=True)

def load_config(config_path, overlay_path=None):
    """Load configuration from a YAML file, optionally applying a deep-merged overlay."""
    from utils.config_overlay import load_config_with_overlay
    return load_config_with_overlay(config_path, overlay_path)


def _apply_label_map_if_configured(target_value, label_map):
    """Normalize raw dataset labels to configured textual labels when possible."""
    if label_map is None:
        return target_value
    if target_value in label_map:
        return label_map[target_value]
    target_str = str(target_value)
    if target_str in label_map:
        return label_map[target_str]
    return target_value


def decode_training_record(raw: bytes):
    """Return (record_dict, None) or (None, reason). Never raises."""
    try:
        if raw is None:
            return None, "empty"
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not isinstance(raw, (bytes, bytearray)):
            return None, "not_utf8"
        if not raw.strip():
            return None, "empty"
        try:
            text = raw.decode("utf-8")
        except Exception:
            return None, "not_utf8"
        try:
            data = json.loads(text)
        except Exception:
            return None, "not_json"
        if not isinstance(data, dict):
            return None, "not_object"
        return data, None
    except Exception:
        return None, "not_utf8"


class MetricsLogger:
    """
    CSV logger for training/eval metrics + optional plotting.

    The CSV is opened, written, and closed on every call to log() so the
    file is never held locked (Windows blocks readers on open handles).
    Plotting reads from the CSV on disk, so plots can be generated even
    after a crash / Ctrl-C as long as the CSV was flushed.
    """

    COLUMNS = [
        "step",
        "loss",
        "lr",
        "eval_loss",
        "perplexity",
        "accuracy",
        "aauc",
        # Backward/forward-compatible aliases:
        # - utils/eval_metrics_train.py returns `average_accuracy` (normalized AUC)
        # - utils/plot_metrics.py expects `average_accuracy` for the chart
        # - older code used `aauc`
        "average_accuracy",
        "f1",
        "mcc",
        "kappa",
        "exact_match",
        "qafacteval",
        "qual_qafacteval_style",
        "answer_overlap_f1",
        "forgetting_max",
        "update_latency_s",
        # utils/eval_metrics_train.py returns `eval_cycle_time_s`
        # utils/plot_metrics.py expects `eval_cycle_time_s`
        "eval_cycle_time_s",
        "backward_transfer",
        "grad_norm",
        "tokens_per_sec",
        "step_time_s",
        "records_used_total",
        # ── Qualitative metrics — universal ──────────────────────────────────
        "qual_semantic_similarity",
        "qual_keyword_density",
        "qual_type_token_ratio",
        "qual_hapax_ratio",
        "qual_cot_anchor_count_mean",
        "qual_cot_step_length_mean",
        "qual_cot_coverage_rate",
        "qual_mean_response_length",
        "qual_repetition_rate",
        "qual_non_empty_rate",
        # ── E2E NLG — slot coverage summary ──────────────────────────────────
        "qual_slot_coverage_mean",
        "qual_consistency_score_mean",
        "qual_perfect_coverage_rate",
        "qual_slot_familyFriendly_inversion_rate",
        # ── E2E NLG — pinned anchor metrics ──────────────────────────────────
        "qual_pinned_slot_coverage_mean",
        "qual_pinned_perfect_coverage_rate",
        "qual_pinned_consistency_score",
        # ── Extended Classification & Calibration metrics ─────────────────────
        "other_rate",
        "f1_macro",
        "f1_with_other",
        "ece",
    ]

    def __init__(self, output_dir: str, run_name: str):
        ts = time.strftime("%Y%m%d-%H%M%S")
        # Append a short random suffix so rapid restarts never collide on the
        # same second, which would cause the new run to silently append to the
        # old metrics.csv instead of starting a fresh file.
        suffix = uuid.uuid4().hex[:4]
        safe_run = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in run_name)
        run_dir_name = f"{ts}_{suffix}"
        self.dir = os.path.join(output_dir, "logs", safe_run, run_dir_name)
        os.makedirs(self.dir, exist_ok=True)

        self.metrics_path = os.path.join(self.dir, "metrics.csv")
        self.params_path = os.path.join(self.dir, "run_params.json")
        self._header_written = False

    def write_params(self, params: dict):
        current = {}
        if os.path.exists(self.params_path):
            try:
                with open(self.params_path, "r", encoding="utf-8") as f:
                    current = json.load(f)
            except Exception:
                current = {}
        current.update(params)
        with open(self.params_path, "w", encoding="utf-8") as f:
            json.dump(current, f, indent=2, sort_keys=True)

    def log(self, row: dict):
        # Dynamic columns: anything in row not in COLUMNS is appended.
        # This handles per-slot columns like qual_slot_food_coverage which
        # are dataset-specific and not known at class definition time.
        extra_keys = [k for k in row if k not in self.COLUMNS]
        fieldnames = self.COLUMNS + extra_keys

        mode = "a" if self._header_written else "w"
        with open(self.metrics_path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
                self._fieldnames = fieldnames  # cache for later reads
            out = {k: row.get(k, "") for k in fieldnames}
            writer.writerow(out)

        # If new extra keys arrived on a subsequent log() call, we need to
        # re-write the header. Instead of rewriting the whole file (expensive),
        # we mark the flag so the DictWriter picks up the expanded set next time.
        if extra_keys and not hasattr(self, '_fieldnames'):
            self._fieldnames = fieldnames

    def _read_csv(self):
        rows = []
        if not os.path.exists(self.metrics_path):
            return rows
        with open(self.metrics_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        return rows

    def finalize_csv(self):
        """Write metrics_clean.csv with only columns that have at least one
        non-empty value. The original metrics.csv is preserved unchanged."""
        rows = self._read_csv()
        if not rows:
            return
        all_keys = list(rows[0].keys())
        populated = [
            k for k in all_keys
            if any(r.get(k, "") not in ("", None) for r in rows)
        ]
        clean_path = os.path.join(self.dir, "metrics_clean.csv")
        with open(clean_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=populated, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in populated})
        _log(f"Clean metrics CSV (populated columns only) saved to: {clean_path}")

    def save_verbose_samples(self, step: int, samples: list, source: str = "quantitative"):
        """Append verbose evaluation samples as a Markdown table to verbose_samples.md.

        Parameters
        ----------
        step    : Optimization step at which eval ran.
        samples : List of dicts with keys: sample_idx, input, target,
                  prediction, correct (bool or None).
        source  : 'quantitative' or 'qualitative' — used as the section heading.
        """
        if not samples:
            return
        path = os.path.join(self.dir, "verbose_samples.md")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n## {source.title()} Eval @ Step {step}\n\n")
            f.write("| # | Input (truncated) | Target | Prediction | Match |\n")
            f.write("|---|---|---|---|---|\n")
            for s in samples:
                correct = s.get("correct")
                if correct is True:
                    mark = "\u2713"
                elif correct is False:
                    mark = "\u2717"
                else:
                    mark = "—"  # no comparison available (perplexity path)
                inp  = str(s.get("input",      "")).replace("|", "\u00a6")
                tgt  = str(s.get("target",     "")).replace("|", "\u00a6")
                pred = str(s.get("prediction", "")).replace("|", "\u00a6")
                f.write(f"| {s.get('sample_idx', '')} | {inp} | {tgt} | {pred} | {mark} |\n")
            f.write("\n---\n")

    def generate_plots(self, config: dict = None):
        """Generate the evaluation artifact bundle for this training run.

        Delegates to `utils.evaluation_artifacts.generate_evaluation_artifacts()`
        so plots, dashboards, insights, and `report.html` are produced through
        the shared non-overwriting bundle pipeline.

        Parameters
        ----------
        config : Full YAML config dict used to drive usecase-aware KPIs,
                 insights, and dashboard/report metadata.
        """
        if not os.path.exists(self.metrics_path):
            _log("Plotting skipped (no metrics CSV found).")
            return

        # Use metrics_clean.csv if present (fewer empty columns = cleaner plots)
        clean_path = os.path.join(self.dir, "metrics_clean.csv")
        csv_to_plot = clean_path if os.path.exists(clean_path) else self.metrics_path

        try:
            from utils.evaluation_artifacts import generate_evaluation_artifacts

            manifest = generate_evaluation_artifacts(
                metrics_csv_path=csv_to_plot,
                run_root=self.dir,
                config=config,
                context="inline_training",
            )
            bundle = manifest.get("artifact_bundle")
            if bundle:
                _log(f"Evaluation artifacts generated in: {bundle}")
        except Exception as exc:
            _log(f"Plotting failed: {exc}")
            import traceback; traceback.print_exc()


# --------------------------------------------------
# LoRAProducer: sends adapter weights via Kafka
# --------------------------------------------------
class LoRAProducer:
    def __init__(self, config, run_id=None, producer=None):
        kafka_cfg = config['kafka']
        self.topic = kafka_cfg['lora_updates_topic']
        self.integrity = kafka_cfg.get('integrity', 'sha256')
        producer_kwargs = build_client_kwargs(kafka_cfg, "producer")
        self.max_request_size = int(producer_kwargs.get("max_request_size", 1048576))
        self.run_id = run_id or "run_" + time.strftime("%Y%m%d-%H%M%S")
        self.hmac_key = os.environ.get("INFINITUNE_ADAPTER_HMAC_KEY")
        if self.integrity == "hmac" and not self.hmac_key:
            raise ValueError("HMAC integrity mode requested but INFINITUNE_ADAPTER_HMAC_KEY is missing")
        # ``producer`` lets a test or an offline replay supply anything with send()/flush(); frames are identical to a broker run.
        self.producer = producer if producer is not None else KafkaProducer(
            value_serializer=lambda v: self.serialize_payload(v),
            key_serializer=lambda k: k if isinstance(k, bytes) else (k.encode("utf-8") if k is not None else None),
            **producer_kwargs,
        )

    def serialize_payload(self, value):
        """Serializes tensor, dictionary metadata, or bytes safely using safetensors / JSON."""
        if isinstance(value, bytes):
            return value
        if isinstance(value, dict):
            return json.dumps(value).encode("utf-8")
        if isinstance(value, torch.Tensor):
            from safetensors.torch import save
            return save({"weight": value.contiguous().cpu()})
        raise TypeError(f"Unsupported Kafka adapter payload type: {type(value).__name__}")

    def serialize_tensor(self, tensor):
        return self.serialize_payload(tensor)

    def send_weights(self, adapter_weights, step_id=None, run_id=None, seq=None, gate=None):
        """
        Sends adapter weights with versioning, step_id, and commit markers to prevent torn updates.
        Supports Protocol v2 (per-tensor SHA-256, manifest digest, HMAC, size guard).

        ``gate`` is the promotion gate's approval record. It goes into the manifest BEFORE the digest and the HMAC are computed,
        so it cannot be altered or detached without breaking verification. Without it the manifest is byte-identical to before.
        """
        num_tensors = len(adapter_weights)
        step_tag = str(step_id) if step_id is not None else str(int(time.time()))
        active_run_id = run_id or self.run_id
        active_seq = seq if seq is not None else (int(step_id) if isinstance(step_id, int) or (isinstance(step_id, str) and step_id.isdigit()) else 0)

        t_publish_start = time.time()
        _log(f"Sending weights update... step={step_tag}, tensors={num_tensors}, topic='{self.topic}', run_id='{active_run_id}', seq={active_seq}")

        if self.integrity == "none_v1_compat":
            if gate is not None:
                raise ValueError("a gate approval cannot be carried by the v1-compat protocol; use protocol v2 (kafka.integrity: sha256 or hmac)")
            manifest_meta = {
                "step_id": step_tag,
                "num_tensors": num_tensors,
                "tensor_names": list(adapter_weights.keys()),
                "timestamp": t_publish_start,
            }
            self.producer.send(
                topic=self.topic,
                partition=0,
                key=f"__manifest__:{step_tag}".encode("utf-8"),
                value=manifest_meta
            )
            for name, param in adapter_weights.items():
                self.producer.send(
                    topic=self.topic,
                    partition=0,
                    key=f"{step_tag}:{name}".encode("utf-8"),
                    value=param
                )
            commit_meta = {
                "step_id": step_tag,
                "status": "committed",
                "timestamp": time.time(),
            }
            self.producer.send(
                topic=self.topic,
                partition=0,
                key=f"__commit__:{step_tag}".encode("utf-8"),
                value=commit_meta
            )
            self.producer.flush()
            t_flushed = time.time()
            _log(
                f"Published adapter step={step_tag} seq={active_seq} run_id={active_run_id} "
                f"t_publish_start={t_publish_start:.6f} t_flushed={t_flushed:.6f} publish_s={t_flushed - t_publish_start:.6f}"
            )
            return

        # Protocol v2:
        # Pre-serialize each tensor and check size guard before sending ANY frame
        sorted_names = sorted(adapter_weights.keys())
        serialized_frames = {}
        tensors_meta = {}
        for name in sorted_names:
            param = adapter_weights[name]
            frame_bytes = self.serialize_payload(param)
            if len(frame_bytes) > self.max_request_size:
                raise ValueError(
                    f"Adapter tensor {name} is {len(frame_bytes)} bytes; "
                    f"raise kafka.max_request_size and broker/topic max.message.bytes"
                )
            sha256_hex = hashlib.sha256(frame_bytes).hexdigest()
            tensors_meta[name] = {
                "sha256": sha256_hex,
                "nbytes": len(frame_bytes),
                "dtype": str(param.dtype).replace("torch.", ""),
                "shape": list(param.shape),
            }
            serialized_frames[name] = frame_bytes

        manifest_meta = {
            "protocol_version": 2,
            "run_id": active_run_id,
            "step_id": step_tag,
            "seq": active_seq,
            "created_at": t_publish_start,
            "num_tensors": len(sorted_names),
            "tensor_names": sorted_names,
            "tensors": tensors_meta,
            "integrity": self.integrity if self.integrity in ("sha256", "hmac") else "sha256",
            "hmac_sha256": None,
        }
        if gate is not None:
            manifest_meta["gate"] = gate
        if self.integrity == "hmac":
            manifest_meta["hmac_sha256"] = compute_manifest_hmac(manifest_meta, self.hmac_key)

        m_digest = manifest_digest(manifest_meta)
        manifest_bytes = canonical_json(manifest_meta)

        commit_meta = {
            "step_id": step_tag,
            "status": "committed",
            "manifest_sha256": m_digest,
            "timestamp": time.time(),
        }
        commit_bytes = canonical_json(commit_meta)

        # 1. Send manifest
        self.producer.send(
            topic=self.topic,
            partition=0,
            key=f"__manifest__:{step_tag}".encode("utf-8"),
            value=manifest_bytes,
        )

        # 2. Send each pre-serialized tensor frame
        for name in sorted_names:
            self.producer.send(
                topic=self.topic,
                partition=0,
                key=f"{step_tag}:{name}".encode("utf-8"),
                value=serialized_frames[name],
            )

        # 3. Send commit marker
        self.producer.send(
            topic=self.topic,
            partition=0,
            key=f"__commit__:{step_tag}".encode("utf-8"),
            value=commit_bytes,
        )
        self.producer.flush()
        t_flushed = time.time()
        _log(
            f"Published adapter step={step_tag} seq={active_seq} run_id={active_run_id} "
            f"t_publish_start={t_publish_start:.6f} t_flushed={t_flushed:.6f} publish_s={t_flushed - t_publish_start:.6f}"
        )

    def send_done_signal(self):
        """Send a sentinel message so the inference server knows training is over
        and can stop listening for LoRA updates."""
        _log(f"Sending training-done signal to inference on topic '{self.topic}'...")
        self.producer.send(
            topic=self.topic,
            partition=0,
            key="__done__".encode("utf-8"),
            value={"status": "done"},
        )
        self.producer.flush()

# --------------------------------------------------
# Tokenization helper: prompt/response aware
# --------------------------------------------------
def tokenize_with_label_masking(
    tokenizer,
    prompt_text,
    response_text,
    max_seq_length,
    label_masking: bool = True,
    truncation_side: str = "left_prompt",
):
    """
    Tokenize prompt and response separately.
    When truncation_side == "left_prompt" (default):
      Truncate the PROMPT (not the response) from the left so the label always fits within max_seq_length.
    When truncation_side == "right":
      Concatenate prompt + response first, then truncate from the right to max_seq_length.

    When label_masking is True (default):
      Labels have -100 on prompt tokens, and actual token IDs for response tokens.
    When label_masking is False:
      Labels match input_ids exactly (prompt tokens are also trained on).

    An EOS token is appended to the response so the model learns to stop
    generating after the answer.  If the response must be truncated, the
    last token is always replaced with EOS to preserve the stopping signal.
    """
    eos_id = tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    response_ids = tokenizer.encode(response_text, add_special_tokens=False)

    if truncation_side == "right":
        if eos_id is not None:
            full_ids = prompt_ids + response_ids + [eos_id]
        else:
            full_ids = prompt_ids + response_ids
        
        full_ids = full_ids[:max_seq_length]
        p_len = min(len(prompt_ids), len(full_ids))
        input_ids = full_ids
        if label_masking:
            labels = [-100] * p_len + input_ids[p_len:]
        else:
            labels = list(input_ids)
        prompt_len = p_len
    else:
        # Default: left_prompt truncation prioritizing response tokens
        effective_response_len = len(response_ids)
        if eos_id is not None:
            effective_response_len += 1

        if effective_response_len > max_seq_length:
            prompt_ids = []
            if eos_id is not None:
                response_ids = response_ids[:max_seq_length - 1] + [eos_id]
            else:
                response_ids = response_ids[:max_seq_length]
        else:
            max_prompt_len = max_seq_length - effective_response_len
            if len(prompt_ids) > max_prompt_len:
                if bos_id is not None and len(prompt_ids) > 0 and prompt_ids[0] == bos_id and max_prompt_len > 0:
                    prompt_ids = [bos_id] + prompt_ids[-(max_prompt_len - 1):]
                else:
                    prompt_ids = prompt_ids[-max_prompt_len:]
                    
            if eos_id is not None:
                response_ids = response_ids + [eos_id]

        input_ids = prompt_ids + response_ids
        if label_masking:
            labels = [-100] * len(prompt_ids) + response_ids
        else:
            labels = list(input_ids)
        prompt_len = len(prompt_ids)

    attention_mask = [1] * len(input_ids)

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'prompt_len': prompt_len,
    }


def pad_batch(samples, pad_token_id, device):
    """Pad a list of tokenized dicts into a batch tensor dict."""
    max_len = max(len(s['input_ids']) for s in samples)
    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []

    for s in samples:
        pad_len = max_len - len(s['input_ids'])
        padded_input_ids.append(s['input_ids'] + [pad_token_id] * pad_len)
        padded_attention_mask.append(s['attention_mask'] + [0] * pad_len)
        padded_labels.append(s['labels'] + [-100] * pad_len)

    return {
        'input_ids': torch.tensor(padded_input_ids, dtype=torch.long).to(device),
        'attention_mask': torch.tensor(padded_attention_mask, dtype=torch.long).to(device),
        'labels': torch.tensor(padded_labels, dtype=torch.long).to(device),
    }


class OptimizerStepResult(tuple):
    """Result of finish_optimizer_step maintaining backwards compatibility as a 2-tuple (did_step, pre_clip_norm)."""
    def __new__(cls, did_step: bool, pre_clip_norm: float, post_clip_norm: Optional[float] = None):
        return super().__new__(cls, (did_step, pre_clip_norm))

    def __init__(self, did_step: bool, pre_clip_norm: float, post_clip_norm: Optional[float] = None):
        self.did_step = did_step
        self.pre_clip_norm = pre_clip_norm
        self.post_clip_norm = post_clip_norm


def finish_optimizer_step(
    model,
    optimizer,
    scheduler,
    precision_mgr=None,
    gradient_rescale: float = 1.0,
    max_grad_norm: Optional[float] = 1.0,
):
    """Apply accumulated gradients with correct AMP unscale/overflow semantics.

    Returns OptimizerStepResult(did_step, pre_clip_norm, post_clip_norm). A skipped FP16 update must not advance
    the learning-rate scheduler or the reported optimizer-step counter.
    """
    scaler = precision_mgr.scaler if precision_mgr is not None else None
    if scaler is not None:
        scaler.unscale_(optimizer)
        scale_before = scaler.get_scale()
    if gradient_rescale != 1.0:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(gradient_rescale)

    params_with_grad = [p for p in model.parameters() if p.grad is not None]
    if not params_with_grad:
        pre_norm = 0.0
        post_norm = 0.0
    else:
        if max_grad_norm is not None and float(max_grad_norm) > 0:
            pre_norm = float(torch.nn.utils.clip_grad_norm_(params_with_grad, float(max_grad_norm)))
            post_norm = float(torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2))
        else:
            pre_norm = float(torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2))
            post_norm = pre_norm

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
        did_step = scaler.get_scale() >= scale_before
    else:
        optimizer.step()
        did_step = True
    if did_step and scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return OptimizerStepResult(did_step, pre_norm, post_norm)




# --------------------------------------------------
# Adaptive LR Scheduler
# --------------------------------------------------
def build_lr_scheduler(optimizer, config):
    """Build a LambdaLR scheduler from config.

    Supported types:
      - cosine_with_warmup : linear warmup then cosine decay to min_lr_ratio
      - linear             : linear warmup then linear decay to min_lr_ratio
      - constant           : no scheduling (lambda = 1)
    """
    sched_cfg = config.get('training', {}).get('lr_scheduler', {})
    sched_type = sched_cfg.get('type', 'constant')

    if sched_type == 'constant' or not sched_cfg:
        _log("LR scheduler: constant (no scheduling).")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)

    warmup_steps = sched_cfg.get('warmup_steps', 0)
    min_lr_ratio = sched_cfg.get('min_lr_ratio', 0.0)
    T_max = sched_cfg.get('T_max', 1000)

    if sched_type == 'constant_with_warmup':
        # Linear warmup to the base learning rate, then flat. A stream has no known end, so no decay horizon is needed.
        def lr_lambda(current_step):
            return min(1.0, (current_step + 1) / max(warmup_steps, 1)) if warmup_steps > 0 else 1.0

        _log(f"LR scheduler: constant_with_warmup (warmup={warmup_steps})")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if sched_type == 'cosine_with_warmup':
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                # Linear warmup: 0 → 1
                return max(current_step / max(warmup_steps, 1), 0.0)
            # Cosine decay: 1 → min_lr_ratio
            progress = (current_step - warmup_steps) / max(T_max - warmup_steps, 1)
            progress = min(progress, 1.0)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        _log(f"LR scheduler: cosine_with_warmup (warmup={warmup_steps}, T_max={T_max}, min_lr_ratio={min_lr_ratio})")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    elif sched_type == 'linear':
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return max(current_step / max(warmup_steps, 1), 0.0)
            progress = (current_step - warmup_steps) / max(T_max - warmup_steps, 1)
            progress = min(progress, 1.0)
            return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)

        _log(f"LR scheduler: linear (warmup={warmup_steps}, T_max={T_max}, min_lr_ratio={min_lr_ratio})")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    else:
        _log(f"LR scheduler: unknown type '{sched_type}', falling back to constant.")
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)


# --------------------------------------------------
# Manual training loop function
# --------------------------------------------------
def consumer_offsets(consumer) -> dict:
    """Next offset to read for every assigned partition, keyed "topic:partition" (what a run state stores so a restart reads each record once)."""
    return {f"{tp.topic}:{tp.partition}": int(consumer.position(tp)) for tp in consumer.assignment()}


def seek_to_saved_offsets(consumer, saved: dict, *, wait_s: float = 60.0, log=None) -> dict:
    """Resume a Kafka consumer at the offsets a run state recorded.

    Waits for the group assignment (a ``poll`` is needed for that; anything it returns is discarded, because the seek below
    rewinds), then seeks every saved partition. A partition that the run state does not know (it did not exist, or was not
    assigned, when the state was saved) starts from its beginning. Refuses to resume when a saved partition is not assigned to
    this consumer (another member of the group owns it) or when the broker has already deleted records the run never read
    (retention): either would silently skip data. Returns {"topic:partition": offset} as sought.
    """
    log = log or _log
    deadline = time.time() + wait_s
    assigned = set(consumer.assignment())
    while not assigned and time.time() < deadline:
        consumer.poll(timeout_ms=200, max_records=1)
        assigned = set(consumer.assignment())
    if not assigned:
        raise RuntimeError(f"resume: no Kafka partition was assigned within {wait_s:.0f}s, so the saved offsets cannot be applied")
    by_key = {f"{tp.topic}:{tp.partition}": tp for tp in assigned}
    missing = sorted(set(saved) - set(by_key))
    if missing:
        raise RuntimeError(f"resume: saved partitions {missing} are not assigned to this consumer (assigned: {sorted(by_key)}); "
                           "run one trainer per consumer group when resuming")
    try:
        first = consumer.beginning_offsets(list(assigned))
    except Exception:                                        # noqa: BLE001 - a consumer without the call (tests): the retention check is skipped
        first = {}
    out = {}
    for key, tp in sorted(by_key.items()):
        if key in saved:
            off = int(saved[key])
            if tp in first and off < int(first[tp]):
                raise RuntimeError(f"resume: {key} must restart at offset {off} but the broker now starts at {first[tp]} "
                                   "(records were deleted by retention); resuming would skip them")
            consumer.seek(tp, off)
        else:
            consumer.seek_to_beginning(tp)
            off = int(consumer.position(tp))
            log(f"resume: {key} is not in the run state; reading it from the beginning")
        out[key] = off
    log(f"resume: consumer positioned at {out}")
    return out


def train_model(config, config_path: str = "(unknown)", cli_device: Optional[str] = None, consumer=None, lora_producer=None):
    """Train from a stream. ``consumer`` / ``lora_producer`` may be supplied (tests, offline replay); otherwise they are built from
    the config exactly as before. With ``training.stream_source: replay`` the stream comes from ``training.replay_path`` instead of Kafka."""
    _log("Starting preparation for training")

    model_cfg = config['model']
    lora_cfg = config['lora']
    training_cfg = config['training']
    kafka_cfg = config['kafka']
    preproc_cfg = config['preprocessing']

    test_mode = training_cfg.get('test_mode', False)
    if test_mode:
        _log("*** TEST MODE enabled: will train on entire dataset, stop all services on EOF. ***")

    _log(f"Config summary: model='{model_cfg.get('name')}', task_type='{model_cfg.get('task_type', 'CAUSAL_LM')}', precision='{model_cfg.get('precision', 'fp16')}'")
    _log(f"Kafka: bootstrap_servers={kafka_cfg.get('bootstrap_servers')}, training_topic='{kafka_cfg.get('training_topic')}', lora_updates_topic='{kafka_cfg.get('lora_updates_topic')}'")
    _log(f"Training: batch_size={training_cfg.get('batch_size', 4)}, grad_accum={training_cfg.get('gradient_accumulation_steps', 2)}, lr={training_cfg.get('learning_rate', 2e-4)}, max_steps={training_cfg.get('max_steps', 1000)}")

    # Metrics logging (CSV + params JSON + optional plots at end)
    run_name = config.get("project", {}).get("name", "run")
    output_dir = config.get("project", {}).get("output_dir", "./output")
    metrics_logger = MetricsLogger(output_dir=output_dir, run_name=run_name)
    metrics_logger.write_params(
        {
            "project": config.get("project", {}),
            "model": config.get("model", {}),
            "lora": config.get("lora", {}),
            "dataset": config.get("dataset", {}),
            "kafka": config.get("kafka", {}),
            "training": config.get("training", {}),
            "inference": config.get("inference", {}),
            "evaluation": config.get("evaluation", {}),
        }
    )

    # Build LoRA config from YAML
    lora_config = LoraConfig(
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['alpha'],
        target_modules=lora_cfg['target_modules'],
        lora_dropout=lora_cfg.get('dropout', 0.05),
        bias=lora_cfg.get('bias', 'none'),
        task_type=model_cfg.get('task_type', 'CAUSAL_LM'),
    )

    # Unified device resolution
    from utils.device import resolve_device
    device_str = resolve_device(config, cli_device=cli_device)
    device = torch.device(device_str)
    _log(f"Selected device: {device}")

    model_name = model_cfg['name']
    prec = model_cfg.get('precision', 'fp32')
    allow_half_on_mps = model_cfg.get('allow_half_on_mps', False)

    precision_mgr = PrecisionManager(
        precision=prec,
        device=str(device),
        enable_compile=training_cfg.get('enable_compile', False),
        compile_mode=training_cfg.get('compile_mode', 'max-autotune'),
        allow_half_on_mps=allow_half_on_mps,
    )
    dtype = precision_mgr.torch_dtype
    _log(f"PrecisionManager active: precision={precision_mgr.active_precision}, dtype={dtype}, compile={precision_mgr.enable_compile}")

    model_revision = model_cfg.get('revision') or (
        os.environ.get('INFINITUNE_MODEL_REVISION')
        if os.environ.get('INFINITUNE_MODEL_NAME') == model_name else None)
    _log(f"Loading base model: {model_name} revision={model_revision or 'default'} with dtype {dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        revision=model_revision,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    # Ensure there is a pad token
    tokenizer.pad_token = tokenizer.eos_token

    _log("Loaded model; applying PEFT and LoRA adapter configuration...")

    # Optional reproducibility: with training.seed the adapter init and dropout are repeatable. Absent, behaviour is unchanged.
    if training_cfg.get('seed') is not None:
        import random as _random
        import numpy as _np
        _seed = int(training_cfg['seed'])
        _random.seed(_seed); _np.random.seed(_seed); torch.manual_seed(_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_seed)
        _log(f"training.seed={_seed}: Python, NumPy and torch generators seeded")

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    
    # Enable gradient checkpointing — trades ~30% extra compute for ~60% less
    # activation memory.  Critical on memory-constrained GPUs (Colab T4/A10G).
    if training_cfg.get('gradient_checkpointing', True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        _log("Gradient checkpointing enabled (use_reentrant=False).")
    else:
        _log("Gradient checkpointing disabled.")

    model = precision_mgr.compile_model_if_enabled(model)
    # Set the model to training mode.
    model.train()
    
    # Gate runs can resume: read the saved run state first, because the consumer must start at its recorded offset.
    gate_cfg_raw = config.get("gate") or {}
    resume_state = None
    gate_run_state_path = None
    if gate_cfg_raw.get("enabled"):
        from infinitune.streaming import hook as _gate_hook
        gate_run_state_path = os.path.join(gate_cfg_raw.get("out_dir") or os.path.join(output_dir, "gate"), _gate_hook.RUN_STATE)
        if gate_cfg_raw.get("resume"):
            resume_state = _gate_hook.load_run_state(gate_run_state_path)
            if resume_state is not None:
                _log(f"Resuming from {gate_run_state_path} at optimization step {resume_state['counters']['optimization_step']}")
            else:
                _log("gate.resume is set but no run_state.pt exists: starting from the beginning.")
    # Runs without the gate can be made crash-safe too: training.run_state.enabled writes the same resume file (adapter, optimizer,
    # scheduler, RNG, counters and the consumer's offsets) every run_state.every_steps optimizer steps; training.resume reads it.
    run_state_cfg = training_cfg.get("run_state") or {}
    plain_run_state_path = None
    run_state_every = 0
    if not gate_cfg_raw.get("enabled") and run_state_cfg.get("enabled"):
        from infinitune.streaming import hook as _gate_hook
        plain_run_state_path = run_state_cfg.get("path") or os.path.join(output_dir, "run_state", _gate_hook.RUN_STATE)
        run_state_every = max(1, int(run_state_cfg.get("every_steps", 50)))
        if training_cfg.get("resume"):
            resume_state = _gate_hook.load_run_state(plain_run_state_path)
            if resume_state is not None:
                _log(f"Resuming from {plain_run_state_path} at optimization step {resume_state['counters']['optimization_step']}")
            else:
                _log("training.resume is set but no run state exists yet: starting from the beginning.")

    # The record source: Kafka (default), a replay file, or an injected consumer.
    stream_source = training_cfg.get('stream_source', 'kafka')
    if stream_source not in ('kafka', 'replay'):
        raise ValueError(f"training.stream_source must be 'kafka' or 'replay', got {stream_source!r}")
    if consumer is None and stream_source == 'replay':
        from infinitune.streaming.replay import ReplayConsumer
        replay_path = training_cfg.get('replay_path')
        if not replay_path:
            raise ValueError("training.stream_source: replay needs training.replay_path")
        consumer = ReplayConsumer(replay_path, start_offset=int(resume_state['counters']['consumer_offset']) if resume_state else 0)
        _log(f"Replay source: {replay_path} ({len(consumer)} messages, starting at offset {consumer.position()})")
    external_consumer = consumer is not None

    # Set up Kafka consumer to stream training data.
    poll_timeout_ms = int(kafka_cfg.get('poll_timeout_ms', 1000))
    consumer_group = kafka_cfg.get('consumer_group_trainer', 'trainer-group')
    # In test_mode, use a unique consumer group per run so there are no stale
    # committed offsets from previous runs. Combined with auto_offset_reset='earliest'
    # this ensures ALL messages in the topic are consumed regardless of producer
    # start order (fixes the seek_to_end() data-loss bug).
    if test_mode:
        unique_suffix = uuid.uuid4().hex[:8]
        consumer_group = f"{consumer_group}-{unique_suffix}"
        _log(f"Test mode: unique consumer group '{consumer_group}' (no stale offset risk)")
    if not external_consumer:
        _log(f"Connecting Kafka consumer: topic='{kafka_cfg['training_topic']}', consumer_group='{consumer_group}', poll_timeout_ms={poll_timeout_ms}")
        consumer_kwargs = build_client_kwargs(kafka_cfg, "consumer")
        consumer = KafkaConsumer(
            kafka_cfg['training_topic'],
            group_id=consumer_group,
            auto_offset_reset="earliest",
            # max_poll_interval_ms: how long poll() can be absent before the broker
            # evicts this consumer from the group. Training pauses during eval
            # (especially qualitative eval with consistency_runs), so we set this
            # generously. Default is 300,000 ms (5 min) which is too short.
            max_poll_interval_ms=int(kafka_cfg.get('max_poll_interval_ms', 1800000)),   # 30 min
            session_timeout_ms=int(kafka_cfg.get('session_timeout_ms', 30000)),          # 30 sec
            heartbeat_interval_ms=int(kafka_cfg.get('heartbeat_interval_ms', 10000)),    # 10 sec
            **consumer_kwargs,
        )

        # Force partition assignment and log it (otherwise first poll() does it silently)
        _log("Waiting for Kafka partition assignment...")
        consumer.poll(timeout_ms=0)  # triggers group join / rebalance
    if resume_state is not None and stream_source == 'kafka' and resume_state['counters'].get('consumer_offsets') is not None:
        seek_to_saved_offsets(consumer, resume_state['counters']['consumer_offsets'], wait_s=float(kafka_cfg.get('resume_assignment_wait_s', 60)))
    elif resume_state is not None and stream_source == 'kafka':
        raise RuntimeError("resume: the run state has no Kafka offsets (it was written by a replay run or an older version); refusing to guess where to restart")
    assigned = consumer.assignment()
    _log(f"Partition assignment: {assigned if assigned else '(none yet — will assign on next poll)'}")

    if test_mode:
        # Consuming earliest offsets with a unique group — no seek needed.
        # The producer can start before or after the trainer; all data is consumed.
        for tp in assigned:
            pos = consumer.position(tp) if assigned else 0
            _log(f"  {tp}: starting at position={pos}")
        _log("Test mode: consuming from earliest offset. Producer can start in any order.")
        _log(">>> Start the producer now (if not already running). <<<")
    else:
        for tp in assigned:
            pos = consumer.position(tp)
            _log(f"  {tp}: current_position={pos}")
    
    # Training hyperparameters
    training_args = TrainingArguments(
        output_dir=config['project'].get('output_dir', './output'),
        per_device_train_batch_size=training_cfg.get('batch_size', 4),
        gradient_accumulation_steps=training_cfg.get('gradient_accumulation_steps', 2),
        learning_rate=float(training_cfg.get('learning_rate', 2e-4)),
        logging_steps=training_cfg.get('logging_steps', 1),
        max_steps=training_cfg.get('max_steps', 1000),
        fp16=(model_cfg.get('precision', 'fp16') == 'fp16' and torch.cuda.is_available())
    )
    _log(f"TrainingArguments: per_device_train_batch_size={training_args.per_device_train_batch_size}, grad_accum={training_args.gradient_accumulation_steps}, fp16={training_args.fp16}")
    
    # Create an optimizer — only pass trainable (LoRA) parameters.
    # Passing all params works but wastes time iterating 1.5B frozen params
    # during every step/zero_grad call.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    _log(f"Optimizer will track {len(trainable_params)} trainable parameter tensors.")
    optimizer = torch.optim.AdamW(trainable_params, lr=training_args.learning_rate)

    # Create LR scheduler
    scheduler = build_lr_scheduler(optimizer, config)
    
    # Instantiate our Kafka producer for LoRA updates.
    if lora_producer is None:
        lora_producer = LoRAProducer(config) if kafka_cfg.get('enable_lora_streaming', True) else None

    # Dead-letter producer if dead_letter_topic is configured
    dead_letter_topic = kafka_cfg.get("dead_letter_topic")
    dead_letter_producer = None
    if dead_letter_topic:
        dead_letter_producer = KafkaProducer(
            **build_client_kwargs(kafka_cfg, "producer"),
        )
        _log(f"Dead-letter queue enabled: forwarding malformed records to '{dead_letter_topic}'")

    malformed_records = {
        "empty": 0,
        "not_utf8": 0,
        "not_json": 0,
        "not_object": 0,
    }
    malformed_records_logged = 0
    max_malformed_to_log = 20

    # Compile Jinja2 templates for text formatting
    prompt_template = Template(preproc_cfg['prompt_template'])
    response_template = Template(preproc_cfg.get('response_template', ' {{ target }}'))
    _log("Jinja2 templates compiled (prompt_template + response_template).")

    is_decoupled = config.get("evaluation", {}).get("decoupled", False)
    if is_decoupled:
        _log("Decoupled evaluation flag is TRUE. All inline evaluation during training will be skipped.")

    # Initialize quantitative evaluator
    evaluator = Evaluator(config, tokenizer, device, tokenize_with_label_masking, pad_batch)
    if is_decoupled:
        evaluator.enabled = False

    # Initialize qualitative evaluator (no-op if testing_strategy block absent or disabled)
    qual_evaluator = QualitativeEvaluator(config, tokenizer, device)
    if is_decoupled:
        qual_evaluator.enabled = False

    # Initialize CheckpointManager — saves LoRA adapters every N steps.
    # Enabled by default (save_checkpoints.enabled: true); disable explicitly
    # in config if not needed.  Checkpoints are always useful for decoupled
    # evaluation via evaluate.py, regardless of inline eval settings.
    ckpt_cfg = training_cfg.get("save_checkpoints", {})
    ckpt_manager = None
    save_every_steps = 100
    save_final_ckpt  = True
    if ckpt_cfg.get("enabled", True):
        ckpt_manager      = CheckpointManager(config, config_path=config_path)
        save_every_steps  = int(ckpt_cfg.get("save_every_steps", 100))
        save_final_ckpt   = bool(ckpt_cfg.get("save_final", True))
        _log(
            f"Checkpoint saving enabled: every {save_every_steps} steps, "
            f"save_final={save_final_ckpt}, root={ckpt_manager.checkpoint_root}"
        )
        if lora_producer is not None:
            lora_producer.run_id = ckpt_manager.run_dir
    else:
        _log("Checkpoint saving disabled (save_checkpoints.enabled: false).")
    
    # Promotion gate (optional). Disabled or absent: gate_ctl is None and nothing below changes behaviour.
    gate_ctl = None
    if gate_cfg_raw.get("enabled"):
        gate_ctl = _gate_hook.build_gate(
            config, tokenizer=tokenizer, device=device, lora_config=lora_config, model_name=model_name, log=_log,
            load_base=lambda: AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto", revision=model_revision))
    last_gate_step = 0

    # Set up timing for sending weights
    last_send_time = time.time()
    weight_push_interval = training_cfg.get('weight_push_interval', 60)
    
    # Counters for gradient accumulation and optimization steps
    optimization_step = 0
    grad_accum_counter = 0
    accumulated_loss = 0.0
    step_start = time.time()

    max_seq_length = model_cfg.get('max_seq_length', 512)
    label_masking = training_cfg.get('label_masking', True)
    truncation_side = training_cfg.get('truncation_side', 'left_prompt')
    max_grad_norm = training_cfg.get('max_grad_norm', 1.0)
    # How often the loop runs gc.collect() and empties the accelerator's allocator cache. 1 (default) is the long-standing behaviour: every optimizer step.
    # A larger value only changes WHEN memory is returned, never what is computed (the streaming experiment's speed probe measures the saving).
    cleanup_every_steps = max(1, int(training_cfg.get('cleanup_every_steps', 1)))
    
    total_messages_seen = 0
    last_data_time = time.time()
    last_heartbeat_time = time.time()
    heartbeat_every_s = 5.0
    _log("Starting manual training loop...")
    _log(f"Training settings: label_masking={label_masking}, truncation_side='{truncation_side}', max_grad_norm={max_grad_norm}")

    eof_received = False
    stop_requested = False
    consecutive_empty_polls_after_eof = 0
    # Keep the conservative production default, but allow a closed benchmark
    # stream to stop promptly once its EOF offset is fully consumed.
    max_consecutive_empty_polls = int(training_cfg.get('eof_empty_polls', 100))
    if max_consecutive_empty_polls < 1:
        raise ValueError("training.eof_empty_polls must be positive")

    # In test_mode we train on the ENTIRE dataset (stop on EOF, not max_steps).
    # max_steps still serves as a safety cap in normal mode.
    effective_max_steps = sys.maxsize if test_mode else training_args.max_steps
    if test_mode:
        _log(f"Test mode: will train until all data is consumed (max_steps ignored, EOF is the stop signal).")
    else:
        _log(f"Normal mode: will train up to {training_args.max_steps} steps.")

    if gate_ctl is not None:
        if resume_state is not None:
            _c = _gate_hook.restore_into(resume_state, model=model, optimizer=optimizer, scheduler=scheduler, scaler=precision_mgr.scaler, gate=gate_ctl)
            optimization_step, total_messages_seen = int(_c["optimization_step"]), int(_c["total_messages_seen"])
            grad_accum_counter, last_gate_step = int(_c["grad_accum_counter"]), optimization_step
            _tp = next(iter(consumer.assignment()))
            if consumer.position(_tp) >= consumer.end_offsets([_tp]).get(_tp, 0):
                eof_received = True          # the saved boundary was at the very end: nothing is left, and the marker was already seen
            _log(f"Resumed: optimization_step={optimization_step}, records seen={total_messages_seen}, consumer offset={consumer.position(_tp)}. "
                 "GPU kernels are not bit-deterministic, so the continuation can differ from an uninterrupted run in the last digits.")
        else:
            gate_ctl.start(_gate_hook.S.snapshot_adapter(model), step=0)
    elif resume_state is not None:
        _c = _gate_hook.restore_into(resume_state, model=model, optimizer=optimizer, scheduler=scheduler, scaler=precision_mgr.scaler, gate=None)
        optimization_step, total_messages_seen = int(_c["optimization_step"]), int(_c["total_messages_seen"])
        grad_accum_counter = int(_c["grad_accum_counter"])
        _parts = list(consumer.assignment())
        try:
            _ends = consumer.end_offsets(_parts)
            if _parts and all(consumer.position(tp) >= _ends.get(tp, 0) for tp in _parts):
                eof_received = True      # the saved boundary was at the very end of a replay file: nothing is left
        except Exception:                # noqa: BLE001 - only an early-exit shortcut; the loop's own EOF handling still applies
            pass
        _log(f"Resumed: optimization_step={optimization_step}, records seen={total_messages_seen}, offsets={consumer_offsets(consumer)}")

    def _save_plain_run_state(step):
        _gate_hook.save_run_state(
            plain_run_state_path, model_state=_gate_hook.S.snapshot_adapter(model), optimizer=optimizer, scheduler=scheduler,
            scaler=precision_mgr.scaler, gate=None,
            counters={"optimization_step": step, "total_messages_seen": total_messages_seen, "grad_accum_counter": grad_accum_counter,
                      "consumer_offset": int(consumer.position(next(iter(consumer.assignment())))) if consumer.assignment() else 0,
                      "consumer_offsets": consumer_offsets(consumer)})

    def _run_gate(step, final=False):
        """Gate check at an optimizer-step boundary: score the candidate on a separate model, publish only an approved version."""
        nonlocal last_gate_step
        state = _gate_hook.S.snapshot_adapter(model)
        outcome = gate_ctl.check(step, state)
        last_gate_step = step
        verdicts = {name: d.get("status") for name, d in outcome.decisions.items()}
        _log(f"[GATE] step {step}: {verdicts} served={outcome.served} wall={outcome.wall_s:.1f}s" + (f" ERROR={outcome.error}" if outcome.error else ""))
        if outcome.publish is not None:
            if lora_producer is None:
                _log(f"[GATE] {outcome.publish.version} approved but LoRA streaming is off: nothing published.")
            else:
                lora_producer.send_weights(outcome.publish.state, step_id=step, run_id=getattr(lora_producer, "run_id", None), seq=step,
                                           gate=outcome.publish.gate_block)
        if gate_ctl.s.save_run_state and not final and gate_run_state_path:
            _tp = next(iter(consumer.assignment()))
            _gate_hook.save_run_state(
                gate_run_state_path, model_state=state, optimizer=optimizer, scheduler=scheduler, scaler=precision_mgr.scaler, gate=gate_ctl,
                counters={"optimization_step": step, "total_messages_seen": total_messages_seen, "grad_accum_counter": grad_accum_counter,
                          "consumer_offset": int(consumer.position(_tp)), "consumer_offsets": consumer_offsets(consumer)})
        return outcome

    def _log_eval(step):
        """Run quantitative evaluation and write its metrics to the CSV.
        Returns the quantitative metrics dict (may be empty)."""
        eval_metrics = evaluator.evaluate(model, step) or {}
        if eval_metrics:
            metrics_logger.log(
                {
                    "step": step,
                    "eval_loss": eval_metrics.get("eval_loss"),
                    "perplexity": eval_metrics.get("perplexity"),
                    "accuracy": eval_metrics.get("accuracy"),
                    # Prefer the evaluator's native names, but fill aliases
                    # so plotting stays consistent across all call sites.
                    "aauc": eval_metrics.get("aauc", None)
                    or eval_metrics.get("average_accuracy"),
                    "average_accuracy": eval_metrics.get("average_accuracy", None)
                    or eval_metrics.get("aauc"),
                    "backward_transfer": eval_metrics.get("backward_transfer"),
                    "f1": eval_metrics.get("f1"),
                    "mcc": eval_metrics.get("mcc"),
                    "kappa": eval_metrics.get("kappa"),
                    "exact_match": eval_metrics.get("exact_match"),
                    "answer_overlap_f1": eval_metrics.get("answer_overlap_f1"),
                    "forgetting_max": eval_metrics.get("forgetting_max"),
                    "update_latency_s": eval_metrics.get("update_latency_s", None)
                    or eval_metrics.get("eval_cycle_time_s"),
                    "eval_cycle_time_s": eval_metrics.get("eval_cycle_time_s", None)
                    or eval_metrics.get("update_latency_s"),
                    "records_used_total": total_messages_seen,
                }
            )
            # Persist verbose samples to Markdown if present
            verbose = eval_metrics.get("_verbose_samples")
            if verbose:
                metrics_logger.save_verbose_samples(step, verbose, source="quantitative")
        return eval_metrics

    def _log_qual_eval(step):
        """Run qualitative evaluation and write its metrics to the CSV.
        Independent from _log_eval — qualitative eval has its own interval
        and runs even when quantitative eval is disabled.
        Returns the qualitative metrics dict (may be empty)."""
        qual_metrics = qual_evaluator.run(model, step) or {}
        if qual_metrics:
            metrics_logger.log(
                {
                    "step": step,
                    "records_used_total": total_messages_seen,
                    **qual_metrics,
                }
            )
        return qual_metrics

    _log(f"Metrics will be saved to: {metrics_logger.metrics_path}")
    _log(f"  (To regenerate plots later: python utils/plot_metrics.py \"{metrics_logger.metrics_path}\")")

    interrupted = False
    loop_error = None

    try:
        while optimization_step < effective_max_steps and not stop_requested:
            batch_samples = []
            # Assemble a mini-batch of raw examples.
            while len(batch_samples) < training_args.per_device_train_batch_size:
                # Kafka's poll can return far more records than one micro-batch.
                # Breaking the loop at batch_size after an unrestricted poll
                # advances offsets past discarded records. Bound each poll to
                # exactly the remaining batch capacity so no records are lost.
                messages = consumer.poll(
                    timeout_ms=poll_timeout_ms,
                    max_records=training_args.per_device_train_batch_size - len(batch_samples),
                )
                if not messages:
                    # After EOF is received, use Kafka offset metadata to verify
                    # the topic is truly drained before starting the countdown.
                    # This prevents false-positive termination from transient empty
                    # polls caused by consumer group rebalancing or fetch timing.
                    if eof_received:
                        all_caught_up = False
                        try:
                            end_offsets = consumer.end_offsets(list(consumer.assignment()))
                            all_caught_up = all(
                                consumer.position(tp) >= end_offsets.get(tp, 0)
                                for tp in consumer.assignment()
                            )
                        except Exception:
                            pass  # be conservative: don't count if check fails

                        if all_caught_up:
                            consecutive_empty_polls_after_eof += 1
                            if consecutive_empty_polls_after_eof >= max_consecutive_empty_polls:
                                _log(
                                    f"End-of-stream reached: all offsets consumed, "
                                    f"{consecutive_empty_polls_after_eof} consecutive empty polls. "
                                    f"Exiting training loop. (total_messages_seen={total_messages_seen})"
                                )
                                stop_requested = True
                                break
                        # else: offsets show more data exists — keep polling, don't count
                    
                    # Heartbeat so it never looks "stuck" while waiting for producer data.
                    now = time.time()
                    if now - last_heartbeat_time >= heartbeat_every_s:
                        _log(
                            f"Waiting for Kafka data... batch_progress={len(batch_samples)}/{training_args.per_device_train_batch_size}, "
                            f"total_messages_seen={total_messages_seen}, idle_for={now - last_data_time:.1f}s"
                            + (f", consecutive_empty_polls_after_eof={consecutive_empty_polls_after_eof}/{max_consecutive_empty_polls}" if eof_received else "")
                        )
                        last_heartbeat_time = now
                    time.sleep(0.1)
                    continue

                # Reset counter whenever we get data after EOF
                if eof_received:
                    consecutive_empty_polls_after_eof = 0

                for tp, records in messages.items():
                    for message in records:
                        if message is None:
                            continue
                        raw_val = message.value
                        sample_data, decode_reason = decode_training_record(raw_val)
                        if decode_reason is not None:
                            malformed_records[decode_reason] = malformed_records.get(decode_reason, 0) + 1
                            if malformed_records_logged < max_malformed_to_log:
                                _log(f"Malformed record dropped: reason='{decode_reason}' (occurrence {malformed_records_logged + 1})")
                                malformed_records_logged += 1
                            if dead_letter_producer and dead_letter_topic:
                                try:
                                    dead_letter_producer.send(
                                        dead_letter_topic,
                                        value=raw_val if raw_val is not None else b"",
                                        headers=[("reason", decode_reason.encode("utf-8"))],
                                    )
                                except Exception as d_exc:
                                    _log(f"Warning: dead letter send failed: {d_exc}")
                            continue

                        # Skip internal control messages from the producer
                        if isinstance(sample_data, dict) and ("_eof" in sample_data or "_verify" in sample_data):
                            if sample_data.get("_eof"):
                                eof_received = True
                                consecutive_empty_polls_after_eof = 0  # Reset on EOF marker
                                _log("Received end-of-stream marker from producer.")
                            continue

                        if gate_ctl is not None:
                            gate_ctl.observe(sample_data)

                        if "target" in sample_data:
                            sample_data["target"] = _apply_label_map_if_configured(
                                sample_data.get("target"),
                                config.get("dataset", {}).get("label_map"),
                            )

                        prompt_text = prompt_template.render(**sample_data)
                        response_text = response_template.render(**sample_data)

                        # Tokenize with prompt/response separation, truncate prompt (not response),
                        # and mask prompt tokens in labels.
                        tok = tokenize_with_label_masking(
                            tokenizer,
                            prompt_text,
                            response_text,
                            max_seq_length,
                            label_masking=label_masking,
                            truncation_side=truncation_side,
                        )
                        if all(lbl == -100 for lbl in tok['labels']):
                            continue
                        batch_samples.append(tok)
                        total_messages_seen += 1
                        last_data_time = time.time()

                        if len(batch_samples) >= training_args.per_device_train_batch_size:
                            break
                    if len(batch_samples) >= training_args.per_device_train_batch_size:
                        break

            # If we broke out with no samples at all, nothing left to train on.
            if not batch_samples:
                break

            # Pad batch and create tensors
            batch = pad_batch(batch_samples, tokenizer.pad_token_id, device)

            # Count response tokens in the batch for throughput calculation
            batch_response_tokens = sum(
                sum(1 for lbl in s['labels'] if lbl != -100)
                for s in batch_samples
            )

            # Forward pass with precision autocasting
            with precision_mgr.autocast_context():
                outputs = model(**batch)
                loss = outputs.loss
            accumulated_loss += loss.item()
            # Scale loss for gradient accumulation before backward
            scaled_loss = loss / training_args.gradient_accumulation_steps
            if precision_mgr.scaler is not None:
                precision_mgr.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            grad_accum_counter += 1

            # CRITICAL MEMORY OPTIMIZATION:
            # Delete massive computational graph references immediately!
            # Since this is a real-time framework, consumer.poll() could block for seconds.
            # If we don't delete these, the Mac hoards the entire graph in Unified Memory while idling.
            del outputs
            del loss
            del scaled_loss
            del batch
            del batch_samples

            # Accumulate response‑token count across micro-batches
            accumulated_response_tokens = getattr(train_model, '_acc_tokens', 0) + batch_response_tokens
            train_model._acc_tokens = accumulated_response_tokens

            # Once enough mini-batches are accumulated, update the optimizer.
            if grad_accum_counter % training_args.gradient_accumulation_steps == 0:
                did_step, avg_grad_norm = finish_optimizer_step(
                    model, optimizer, scheduler, precision_mgr,
                    max_grad_norm=max_grad_norm)
                if not did_step:
                    _log("FP16 gradient overflow: optimizer update skipped; loss scale reduced.")
                    train_model._acc_tokens = 0
                    accumulated_loss = 0.0
                    step_start = time.time()
                    continue
                optimization_step += 1

                # Periodic checkpoint save
                if ckpt_manager and optimization_step % save_every_steps == 0:
                    ckpt_manager.save(
                        model, tokenizer, optimization_step,
                        loss=accumulated_loss / training_args.gradient_accumulation_steps,
                    )

                avg_step_loss = accumulated_loss / training_args.gradient_accumulation_steps
                current_lr = scheduler.get_last_lr()[0]

                if optimization_step % training_args.logging_steps == 0:
                    elapsed = time.time() - step_start
                    tokens_per_sec = train_model._acc_tokens / max(elapsed, 1e-6)
                    _log(
                        f"Step {optimization_step}: loss = {avg_step_loss:.4f}, lr = {current_lr:.2e}, "
                        f"grad_norm = {avg_grad_norm:.4f}, tok/s = {tokens_per_sec:.1f} "
                        f"(step_time={elapsed:.2f}s, records_used_total={total_messages_seen})"
                    )
                    metrics_logger.log(
                        {
                            "step": optimization_step,
                            "loss": avg_step_loss,
                            "lr": current_lr,
                            "grad_norm": avg_grad_norm,
                            "tokens_per_sec": tokens_per_sec,
                            "step_time_s": elapsed,
                            "records_used_total": total_messages_seen,
                        }
                    )

                # Reset per-step accumulators
                train_model._acc_tokens = 0

                # Reset accumulators for the next optimization step
                accumulated_loss = 0.0
                step_start = time.time()

                # Promotion gate: only at an optimizer-step boundary (gradients are zeroed), never inside accumulation.
                if gate_ctl is not None and gate_ctl.due(optimization_step):
                    _run_gate(optimization_step)
                    step_start = time.time()
                # Crash-safe resume point for runs without the gate (every record before the saved offsets is inside a finished step).
                if plain_run_state_path and optimization_step % run_state_every == 0:
                    _save_plain_run_state(optimization_step)

                # Periodic quantitative evaluation
                if evaluator.enabled and optimization_step % evaluator.eval_interval == 0:
                    _log_eval(optimization_step)

                # Periodic qualitative evaluation (independent cadence)
                if qual_evaluator.enabled and optimization_step % qual_evaluator.eval_interval == 0:
                    _log_qual_eval(optimization_step)

                # Aggressive garbage collection (every step by default; training.cleanup_every_steps changes only how often)
                # to prevent VRAM fragmentation from accumulating across optimization steps.
                if optimization_step % cleanup_every_steps == 0:
                    import gc
                    gc.collect()
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Every weight_push_interval seconds, send the current LoRA adapter weights.
            # With the gate on, publishing is decided by the gate at step boundaries; the unconditional timer push is off.
            if gate_ctl is None and time.time() - last_send_time >= weight_push_interval:
                if lora_producer is not None:
                    _log(f"{weight_push_interval}s elapsed at optimization step {optimization_step}. Sending adapter weights...")
                    lora_producer.send_weights(
                        get_peft_model_state_dict(model),
                        step_id=optimization_step,
                        run_id=getattr(lora_producer, "run_id", None),
                        seq=optimization_step,
                    )
                last_send_time = time.time()

    except KeyboardInterrupt:
        interrupted = True
        _log("KeyboardInterrupt received — skipping final eval, proceeding to save metrics and plots.")
    except Exception as e:
        _log(f"Training loop error: {e}")
        import traceback
        traceback.print_exc()
        loop_error = e

    # =====================================================================
    #  CLEANUP — guaranteed to run via finally-like structure.
    #  Everything here is wrapped in its own try/except so one failure
    #  (e.g. a second Ctrl-C during eval) can never prevent plots from
    #  being generated.
    # =====================================================================

    # 0. Flush any pending partial gradient accumulation so the last few
    #    micro-batches at EOF don't silently lose their gradient signal.
    if not interrupted and loop_error is None and grad_accum_counter % training_args.gradient_accumulation_steps != 0:
        try:
            pending = grad_accum_counter % training_args.gradient_accumulation_steps
            did_step, _ = finish_optimizer_step(
                model, optimizer, scheduler, precision_mgr,
                gradient_rescale=training_args.gradient_accumulation_steps / pending,
                max_grad_norm=max_grad_norm)
            if did_step:
                optimization_step += 1
                _log(f"Flushed partial gradient accumulation at step {optimization_step} "
                     f"({pending} pending micro-batches).")
        except Exception as e:
            _log(f"Warning: Partial gradient flush failed: {e}")

    # 1. Save final checkpoint to disk (always, regardless of inline eval settings).
    if ckpt_manager and save_final_ckpt:
        try:
            ckpt_manager.save(model, tokenizer, "final", force=True)
        except Exception as e:
            _log(f"Warning: Failed to save final checkpoint: {e}")

    # 2. Send final LoRA weights + done signal to inference server via Kafka (if enabled).
    try:
        if lora_producer is not None and loop_error is None:
            if gate_ctl is not None:
                if optimization_step > last_gate_step and not interrupted:
                    _log("Training complete. Final gate check on the last candidate.")
                    _run_gate(optimization_step, final=True)
                else:
                    _log("Training complete. The last candidate was already checked (or the run was interrupted): no further push.")
            else:
                _log("Training complete. Sending final adapter weights.")
                lora_producer.send_weights(
                    get_peft_model_state_dict(model),
                    step_id=optimization_step,
                    run_id=getattr(lora_producer, "run_id", None),
                    seq=optimization_step,
                )
            lora_producer.send_done_signal()
        else:
            _log("Training complete. LoRA streaming disabled, skipping final Kafka push.")
    except Exception as e:
        _log(f"Warning: Failed to send final weights / done signal: {e}")

    # 3. Final evaluation — skip if the user already pressed Ctrl-C (they
    #    want to exit, not wait for a slow model.generate() pass).
    if evaluator.enabled and not interrupted:
        try:
            _log_eval(optimization_step)
        except KeyboardInterrupt:
            _log("Final evaluation interrupted — skipping. Metrics already saved.")
        except Exception as e:
            _log(f"Warning: Final evaluation failed: {e}")

    # 3b. Final qualitative evaluation (independent of quantitative eval)
    if qual_evaluator.enabled and not interrupted:
        try:
            _log_qual_eval(optimization_step)
        except KeyboardInterrupt:
            _log("Final qualitative evaluation interrupted — skipping.")
        except Exception as e:
            _log(f"Warning: Final qualitative evaluation failed: {e}")

    # 4. Always print the CSV location and generate plots.
    try:
        metrics_logger.write_params({"malformed_records": malformed_records})
    except Exception as e:
        _log(f"Warning: Failed to write malformed_records to run_params.json: {e}")

    if dead_letter_producer:
        try:
            dead_letter_producer.flush()
            dead_letter_producer.close()
        except Exception:
            pass

    _log(f"Metrics CSV saved to: {metrics_logger.metrics_path}")
    try:
        metrics_logger.finalize_csv()
    except Exception as e:
        _log(f"Warning: Clean CSV generation failed: {e}")
    try:
        metrics_logger.generate_plots(config=config)
    except Exception as e:
        _log(f"Warning: Plot generation failed: {e}")
    _log(f"To regenerate plots later: python utils/plot_metrics.py \"{metrics_logger.metrics_path}\"")
    if ckpt_manager:
        _log(f"Checkpoints saved to: {ckpt_manager.checkpoint_root} (run: {ckpt_manager._run_dir})")
        _log("To run decoupled evaluation: python evaluate.py --config <config> [--step N | --all-checkpoints]")
    if loop_error is not None:
        raise RuntimeError("Training failed; see original traceback above") from loop_error

# --------------------------------------------------
# Main entry point
# --------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InfiniTune Trainer")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to configuration YAML file")
    parser.add_argument("--config-overlay", type=str, default=None,
                        help="Path to YAML configuration overlay to deep-merge on top of base config")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda", "mps", "xpu"],
                        help="Compute device (auto/cpu/cuda/mps/xpu)")
    args = parser.parse_args()

    config = load_config(args.config, args.config_overlay)
    _log(f"Loaded config: {args.config}" + (f" with overlay: {args.config_overlay}" if args.config_overlay else ""))
    train_model(config, config_path=args.config, cli_device=args.device)
