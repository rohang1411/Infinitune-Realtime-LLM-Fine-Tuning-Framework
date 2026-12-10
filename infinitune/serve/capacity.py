"""Serving capacity planning: how many requests per second one GPU can serve for a model and a workload within a p95 latency SLO, and why.

The model (a planning estimate, never a measurement):

1. Memory. Weights (parameters x bytes per parameter), LoRA adapters kept on the GPU (``max_loras`` of rank ``lora_rank``), and a fixed
   reserve for the CUDA context, activations and the sampler (``reserve_gb``, an assumption) come off ``gpu_mem_gb x gpu_mem_util``. What is
   left holds the KV cache: ``2 x layers x kv_heads x head_dim x kv_bytes`` per token, allocated in blocks of ``block_size`` tokens (paged
   attention). Each running sequence needs ``prompt + output`` tokens of it, so memory caps the number of sequences running at once.
2. Time. A decode step reads every weight once plus each running sequence's KV cache, and does ``2 x params`` FLOPs per sequence. Treated
   additively (memory time + compute time), which is conservative: step(b) = base + per_seq x b. A prefill costs ``2 x params x prompt``
   FLOPs at an assumed prefill efficiency. With continuous batching and no chunked prefill, other sequences' prefills stall decoding, so a
   request's end-to-end time at b running sequences is about ``output x step(b) + b x prefill``.
3. Load. By Little's law the request rate at b sequences in flight is ``b / e2e(b)``. p95 latency is taken as ``tail_factor x e2e(b)``.
   The largest b that meets the SLO (and the memory and engine limits) gives the rate at the SLO; ``max_utilization`` keeps headroom below the
   saturation rate, where queues grow without bound.

``efficiency`` factors (bandwidth and compute actually reached), ``reserve_gb`` and ``tail_factor`` are ASSUMPTIONS until calibrated.
``calibrate`` fits a prefill scale, a step scale and the tail factor from a load-test sweep (``serve/loadtest.py``) by least squares on Little's
law, fitting on the light-load levels and predicting the knee, so the reported error is an out-of-sample check whenever enough levels exist.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GB = 1024 ** 3
BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "half": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5, "nf4": 0.5625}   # nf4: 4 bits + block scales


@dataclass(frozen=True)
class Workload:
    prompt_tokens: int = 256
    output_tokens: int = 128
    slo_p95_ms: float = 2000.0
    slo_ttft_p95_ms: Optional[float] = None


@dataclass(frozen=True)
class CostModel:
    """Engine-level cost: what the estimator needs, whatever it was derived from (hardware specs, a simulated engine, or a calibration)."""
    prefill_s_per_token: float
    step_base_s: float
    step_per_seq_s: float
    max_seqs: int                              # min(memory limit, engine limit) at this workload
    request_overhead_s: float = 0.0            # latency outside the engine (HTTP, API, waiting for the next step boundary): adds latency, not engine load
    source: str = ""
    memory: Optional[Dict[str, Any]] = None    # the memory breakdown when derived from hardware

    def step(self, b: float) -> float:
        return self.step_base_s + self.step_per_seq_s * b

    def engine_time(self, b: float, w: Workload) -> float:
        """Time a request occupies the engine at b sequences in flight: its decode steps plus the prefills that stall them."""
        return w.output_tokens * self.step(b) + (1.0 + max(b - 1.0, 0.0)) * self.prefill_s_per_token * w.prompt_tokens

    def e2e(self, b: float, w: Workload) -> float:
        return self.engine_time(b, w) + self.request_overhead_s

    def qps(self, b: float, w: Workload) -> float:
        return b / self.engine_time(b, w)                      # Little's law over the engine (overhead time is not engine load)

    def ttft(self, b: float, w: Workload) -> float:
        return self.prefill_s_per_token * w.prompt_tokens + self.step(b) + self.request_overhead_s


@dataclass(frozen=True)
class Calibration:
    prefill_scale: float = 1.0
    step_scale: float = 1.0
    tail_factor: float = 1.25                  # p95 / mean latency below saturation (assumption until calibrated)
    overhead_s: Optional[float] = None         # fitted latency outside the engine; None = keep the cost model's own
    step_overhead_s: float = 0.0               # fitted fixed cost per decode step, added to the step's base time
    max_utilization: float = 0.9
    source: str = "default (uncalibrated)"
    fit: Optional[Dict[str, Any]] = None

    def apply(self, m: CostModel) -> CostModel:
        return replace(m, prefill_s_per_token=m.prefill_s_per_token * self.prefill_scale, step_base_s=m.step_base_s * self.step_scale + self.step_overhead_s,
                       step_per_seq_s=m.step_per_seq_s * self.step_scale, source=m.source + f" x calibration ({self.source})",
                       request_overhead_s=m.request_overhead_s if self.overhead_s is None else self.overhead_s)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Calibration":
        return cls(**{k: d[k] for k in ("prefill_scale", "step_scale", "step_overhead_s", "tail_factor", "overhead_s", "max_utilization", "source", "fit") if k in d})

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ----- deriving a cost model -------------------------------------------------------------------------------------------------------------------------------

def kv_bytes_per_token(arch, kv_dtype: str = "fp16") -> float:
    return 2.0 * arch.L * arch.kv_heads * arch.head_dim * BYTES[kv_dtype]


def gpu_spec(gpu: str) -> Dict[str, Any]:
    """A GPU from the hardware catalog by id or name (e.g. ``t4``, ``Tesla T4``, ``a100_80``)."""
    from infinitune.catalog import load_catalog
    low = gpu.lower().replace("nvidia", "").replace("tesla", "").strip()
    for g in load_catalog("hardware_catalog").get("nvidia", []):
        if g["id"] == low.replace(" ", "_") or str(g["name"]).lower().replace("tesla", "").strip() == low:
            return g
    raise KeyError(f"GPU {gpu!r} is not in the hardware catalog (ids: "
                   + ", ".join(g["id"] for g in load_catalog("hardware_catalog").get("nvidia", [])) + ")")


def cost_model_from_hardware(arch, gpu: Dict[str, Any], w: Workload, *, dtype: str = "fp16", kv_dtype: str = "fp16", gpu_mem_util: float = 0.9,
                             reserve_gb: float = 1.0, max_num_seqs: int = 256, max_loras: int = 1, lora_rank: int = 16, block_size: int = 16,
                             bw_efficiency: float = 0.7, compute_efficiency: float = 0.5, step_overhead_s: float = 0.0) -> CostModel:
    """Derive the cost model from a model architecture (``fit.estimator.Arch``) and a catalog GPU entry. Every input is recorded."""
    from infinitune.fit.estimator import lora_params
    if not gpu.get("mem_gb") or not gpu.get("bw_gbs"):
        raise ValueError(f"the catalog has no memory size or bandwidth for {gpu.get('name')}; give them explicitly")
    flops = (gpu.get("tflops_bf16") if dtype == "bf16" else None) or gpu.get("tflops_fp16") or gpu.get("tflops_bf16")
    if not flops:
        raise ValueError(f"the catalog has no fp16/bf16 TFLOPS for {gpu.get('name')}")
    bw = float(gpu["bw_gbs"]) * 1e9 * bw_efficiency
    fl = float(flops) * 1e12 * compute_efficiency
    weights = arch.params * BYTES[dtype]
    lora = lora_params(arch, lora_rank)[0] * 2.0 * max_loras if max_loras else 0.0
    usable = float(gpu["mem_gb"]) * GB * gpu_mem_util
    kv_tok = kv_bytes_per_token(arch, kv_dtype)
    per_seq_tokens = math.ceil((w.prompt_tokens + w.output_tokens) / block_size) * block_size
    kv_budget = usable - weights - lora - reserve_gb * GB
    mem_seqs = int(kv_budget // (kv_tok * per_seq_tokens)) if kv_budget > 0 else 0
    avg_ctx = w.prompt_tokens + w.output_tokens / 2.0
    m = CostModel(prefill_s_per_token=max(2.0 * arch.params / fl, 0.0),
                  step_base_s=weights / bw + step_overhead_s,
                  step_per_seq_s=kv_tok * avg_ctx / bw + 2.0 * arch.params / fl,
                  max_seqs=max(0, min(mem_seqs, max_num_seqs)),
                  source=f"{arch.name} on {gpu.get('name')} (catalog datasheet values; efficiencies bw {bw_efficiency}, compute {compute_efficiency} assumed)",
                  memory={"gpu_mem_gb": gpu["mem_gb"], "usable_gb": round(usable / GB, 3), "weights_gb": round(weights / GB, 3), "lora_gb": round(lora / GB, 4),
                          "reserve_gb": reserve_gb, "kv_cache_gb": round(max(kv_budget, 0) / GB, 3), "kv_bytes_per_token": kv_tok,
                          "tokens_per_sequence": per_seq_tokens, "sequences_by_memory": mem_seqs, "engine_max_num_seqs": max_num_seqs,
                          "fits": kv_budget > kv_tok * per_seq_tokens})
    return m


def cost_model_from_sim(params) -> CostModel:
    """The simulated engine's own cost model (exact by construction: useful to test the estimator's arithmetic and the calibration, not its realism)."""
    return CostModel(prefill_s_per_token=params.prefill_s_per_token, step_base_s=params.decode_base_s, step_per_seq_s=params.decode_per_seq_s,
                     max_seqs=params.max_num_seqs, source="simulated engine parameters")


# ----- prediction ------------------------------------------------------------------------------------------------------------------------------------------

def predict(m: CostModel, w: Workload, cal: Calibration = Calibration()) -> Dict[str, Any]:
    """Rate at the SLO, saturation rate, latency and tokens/s at each concurrency, and what limits the rate."""
    cm = cal.apply(m) if (cal.prefill_scale, cal.step_scale, cal.overhead_s, cal.step_overhead_s) != (1.0, 1.0, None, 0.0) else m
    out: Dict[str, Any] = {"workload": asdict(w), "cost_model": {k: v for k, v in asdict(cm).items() if k != "memory"}, "memory": m.memory,
                           "calibration": cal.to_dict(), "estimate": True}
    if cm.max_seqs < 1:
        out.update({"fits": False, "qps_at_slo": 0.0, "saturation_qps": 0.0, "limited_by": "memory: the weights leave no room for one sequence's KV cache",
                    "curve": []})
        return out
    curve, best = [], None
    for b in range(1, cm.max_seqs + 1):
        e2e = cm.e2e(b, w)
        q = cm.qps(b, w)
        row = {"concurrency": b, "qps": round(q, 4), "e2e_ms": round(e2e * 1000, 2), "p95_ms": round(cal.tail_factor * e2e * 1000, 2),
               "ttft_ms": round(cm.ttft(b, w) * 1000, 2), "tokens_per_second": round(q * w.output_tokens, 1)}
        ok = row["p95_ms"] <= w.slo_p95_ms and (w.slo_ttft_p95_ms is None or cal.tail_factor * row["ttft_ms"] <= w.slo_ttft_p95_ms)
        row["meets_slo"] = ok
        curve.append(row)
        if ok:
            best = row
    sat = curve[-1]["qps"]
    cap = cal.max_utilization * sat
    if best is None:
        q_slo, limit = 0.0, f"latency: even one request takes {curve[0]['p95_ms']:.0f} ms at p95 (SLO {w.slo_p95_ms:.0f} ms)"
    elif best["qps"] > cap:
        q_slo, limit = cap, f"throughput: kept at {cal.max_utilization:.0%} of the saturation rate (queues grow without bound at 100%)"
    elif best["concurrency"] == cm.max_seqs:
        q_slo = best["qps"]
        mem = m.memory or {}
        limit = ("memory: the KV cache holds only %d sequences" % mem["sequences_by_memory"]) if mem and mem.get("sequences_by_memory", 10 ** 9) <= mem.get("engine_max_num_seqs", 0) \
            else f"engine limit: max_num_seqs = {cm.max_seqs}"
    else:
        q_slo, limit = best["qps"], f"latency SLO: more than {best['concurrency']} sequences in flight would exceed p95 {w.slo_p95_ms:.0f} ms"
    out.update({"fits": True, "qps_at_slo": round(q_slo, 4), "concurrency_at_slo": best["concurrency"] if best else 0, "saturation_qps": round(sat, 4),
                "limited_by": limit, "curve": curve if len(curve) <= 64 else curve[:: max(1, len(curve) // 64)] + [curve[-1]]})
    return out


# ----- calibration against a load test ----------------------------------------------------------------------------------------------------------------------

def _observations(sweep: Dict[str, Any]) -> List[Dict[str, float]]:
    """Light-load observations from a load-test sweep: passing levels with their concurrency by Little's law."""
    obs = []
    for r in sweep.get("levels", []):
        lat = (r.get("latency_ms") or {})
        if (r.get("slo") or {}).get("verdict") != "pass" or not lat.get("mean") or not r.get("achieved_qps"):
            continue
        mean_s = lat["mean"] / 1000.0
        obs.append({"qps": r["qps"], "achieved": r["achieved_qps"], "mean_s": mean_s, "p95_s": (lat.get("p95") or 0) / 1000.0,
                    "ttft_s": ((r.get("ttft_ms") or {}).get("p50") or 0) / 1000.0 or None, "b": r["achieved_qps"] * mean_s,
                    "out_tokens": r.get("mean_completion_tokens")})
    return sorted(obs, key=lambda o: o["qps"])


def calibrate(m: CostModel, w: Workload, sweep: Dict[str, Any], *, holdout_fraction: float = 0.95, max_utilization: float = 0.9) -> Tuple[Calibration, Dict[str, Any]]:
    """Fit prefill and step scales and the tail factor on the light-load levels of ``sweep``; check the predicted rate at the SLO against the measured one.

    Levels at or below ``holdout_fraction`` x the highest passing rate are used for the fit when there are at least two of them, so the comparison
    with the measured maximum is out of sample. With fewer, every passing level is used and the check is marked ``independent: False``.
    """
    import numpy as np
    obs = _observations(sweep)
    if not obs:
        raise ValueError("the sweep has no passing level with latency data; nothing to calibrate against")
    best = sweep.get("max_qps_at_slo")
    fit_set = [o for o in obs if best and o["qps"] < best and o["qps"] <= holdout_fraction * best]
    independent = len(fit_set) >= 2
    if not independent:
        fit_set = obs
    out_tok = next((o["out_tokens"] for o in fit_set if o.get("out_tokens")), None) or w.output_tokens
    wl = replace(w, output_tokens=int(round(out_tok)))
    from scipy.optimize import nnls
    # Unknowns (all >= 0): s, one scale on the engine's time (light-load levels cannot tell prefill from decode apart); d, a fixed cost per decode
    # step that the datasheet model leaves out (scheduler, kernel launches); r, latency outside the engine (HTTP, API). A request's latency
    # has ``output`` steps but its first token only one, so streaming levels (with TTFT) separate d from r. Engine concurrency by Little's law
    # uses the latency minus r, so the fit is repeated with the updated r.
    has_ttft = any(o.get("ttft_s") for o in fit_set)
    x = np.array([1.0, 0.0, 0.0])
    for _ in range(10):
        rows, rhs = [], []
        for o in fit_set:
            b = max(o["achieved"] * max(o["mean_s"] - x[2], 1e-6), 1e-3)
            rows.append([m.engine_time(b, wl), wl.output_tokens, 1.0])                                     # mean latency
            rhs.append(o["mean_s"])
            if o.get("ttft_s"):
                rows.append([m.prefill_s_per_token * wl.prompt_tokens + m.step(b), 1.0, 1.0])              # time to first token
                rhs.append(o["ttft_s"])
        A, y = np.array(rows), np.array(rhs)
        cols = [0, 1, 2] if has_ttft and len(rows) >= 3 else [0, 2] if len(rows) >= 2 else [0]
        sol, _ = nnls(A[:, cols] / y[:, None], np.ones_like(y))    # relative least squares: every level counts the same
        x = np.zeros(3)
        x[cols] = sol
    mode = "engine scale, step overhead and request overhead" if cols == [0, 1, 2] else "engine scale and request overhead" if cols == [0, 2] else "engine scale only"
    if x[0] <= 0 and len(cols) > 1:
        # the overhead terms absorbed everything (light-load levels where latency barely changes with load, or a noisy timer): the overheads
        # cannot be told apart from the engine time with these levels, so fit the engine scale alone and say so
        sol, _ = nnls(A[:, [0]] / y[:, None], np.ones_like(y))
        x = np.array([float(sol[0]), 0.0, 0.0])
        mode = "engine scale only (overheads not identifiable from these levels)"
    if x[0] <= 0:
        raise ValueError("calibration failed: the fitted engine scale is zero (latency not explained by the engine model)")
    tails = [o["p95_s"] / o["mean_s"] for o in fit_set if o["p95_s"] and o["mean_s"]]
    tail = float(np.median(tails)) if tails else Calibration().tail_factor
    resid = (A @ x - y) / y
    cal = Calibration(prefill_scale=round(float(x[0]), 4), step_scale=round(float(x[0]), 4), step_overhead_s=round(float(x[1]), 6), tail_factor=round(max(1.0, tail), 4),
                      overhead_s=round(float(x[2]), 5),
                      max_utilization=max_utilization, source=f"load test, {len(fit_set)} levels" + ("" if independent else " (all passing levels)"),
                      fit={"levels_used": [o["qps"] for o in fit_set], "median_abs_rel_residual": round(float(np.median(np.abs(resid))), 4), "output_tokens": wl.output_tokens,
                           "fitted": mode})
    pred = predict(m, wl, cal)
    report = {"independent": independent, "fit_levels": [o["qps"] for o in fit_set], "predicted_qps_at_slo": pred["qps_at_slo"],
              "predicted_saturation_qps": pred["saturation_qps"], "measured_max_qps_at_slo": best, "measured_saturated": sweep.get("saturated"),
              "uncalibrated_qps_at_slo": predict(m, wl)["qps_at_slo"]}
    if best:
        report["relative_error"] = round((pred["qps_at_slo"] - best) / best, 4)
        report["uncalibrated_relative_error"] = round((report["uncalibrated_qps_at_slo"] - best) / best, 4)
    return cal, report


def render_markdown(p: Dict[str, Any], title: str = "Serving capacity estimate") -> str:
    w = p["workload"]
    L = [f"## {title} (ESTIMATE, not a measurement)", "", f"Workload: {w['prompt_tokens']} prompt + {w['output_tokens']} output tokens; SLO p95 <= {w['slo_p95_ms']:.0f} ms. "
         f"Cost model: {p['cost_model']['source']}. Calibration: {p['calibration']['source']}.", ""]
    if p.get("memory"):
        mm = p["memory"]
        L += [f"Memory: {mm['usable_gb']} GB usable of {mm['gpu_mem_gb']} GB; weights {mm['weights_gb']} GB, LoRA {mm['lora_gb']} GB, reserve {mm['reserve_gb']} GB, "
              f"KV cache {mm['kv_cache_gb']} GB = {mm['sequences_by_memory']} sequences of {mm['tokens_per_sequence']} tokens "
              f"({mm['kv_bytes_per_token'] / 1024:.0f} KiB per token).", ""]
    if not p["fits"]:
        return "\n".join(L + [f"Does not fit: {p['limited_by']}."]) + "\n"
    L += [f"Rate at the SLO: **{p['qps_at_slo']:.2f} req/s** at {p['concurrency_at_slo']} sequences in flight (saturation {p['saturation_qps']:.2f} req/s). Limited by {p['limited_by']}.", ""]
    return "\n".join(L) + "\n"
