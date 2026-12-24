"""The planned tests as steps: the command lines of each, how its result file is judged, the small check that runs before any long run, and what in a finished result deserves a second look.

A step is done only when its RESULT FILE says so. An exit code alone is never trusted. Nothing here changes a number.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infinitune.bench.guards import recheck_saved
from infinitune.fsio import read_json

DONE, GAPS, FAILED, BUDGET = "done", "done_with_gaps", "failed", "stopped_at_ceiling"
ALARM = "alarm"                                               # the measurement cannot be trusted (infinitune/bench/guards.py): the whole run stops, nothing is retried


@dataclass
class Ctx:
    root: Path
    repo: Path
    python: str = sys.executable
    env_dir: Path = Path("/content/infinitune_envs")          # virtual environments: not part of the progress, rebuilt on a new machine
    clean_seeds: Tuple[int, ...] = (51, 52, 53)
    clean_max_gpu_hours: float = 3.5                          # the ceiling written down before the run (PREREG-clean-stream.md)
    e2e_seeds: Tuple[int, ...] = (42,)

    def base(self, step_id: str, check: bool = False) -> Path:
        return self.root / ("checks" if check else "steps") / step_id

    @property
    def clean_work(self) -> Path:
        return self.base("clean_stream") / "work"

    def mod(self, module: str, *args: Any) -> List[str]:
        return [self.python, "-m", module, *map(str, args)]


@dataclass
class Phase:
    name: str
    cmd: List[str]
    optional: bool = False                                    # its failure is recorded and the step goes on without it
    timeout_h: Optional[float] = None


@dataclass
class Verdict:
    state: str
    note: str = ""                                            # the reason in the result file's own words
    retry: Optional[bool] = None                              # None: let the diagnosis decide
    explained: bool = False                                   # the note already says what happened; no log diagnosis on top


@dataclass
class Step:
    id: str
    title: str
    est_h: float                                              # planning figure, not a measurement
    timeout_h: float
    phases: Callable[[Ctx, Path, bool], List[Phase]]          # (ctx, folder, is this the small check?)
    judge: Callable[[Ctx, Path, bool, int], Verdict]
    check_min: Optional[float] = None                         # minutes of the small check; None: no check
    gpu: bool = True
    stall_min: float = 90.0
    needs: Callable[[Ctx], Optional[str]] = lambda ctx: None  # a reason why it cannot run now
    resumable: bool = True
    warnings: Callable[[Ctx, Path], List[str]] = lambda ctx, base: []
    headline: Callable[[Ctx, Path], str] = lambda ctx, base: ""
    recheck: Callable[[Ctx, Path], List[str]] = lambda ctx, base: []      # alarms in the saved outputs of a finished step that ran before the alarms existed
    reports: Tuple[str, ...] = ()                             # relative to the step's folder; glob patterns
    revision: int = 1                                         # raised when a defect in the test itself makes older results of this step invalid: they are set aside and it runs again
    revision_why: str = ""


# ------------------------------------------------------------------------------------------------------------------------------------------------ judging result files

def _bad_numbers(x: Any, path: str = "") -> List[str]:
    if isinstance(x, float) and not math.isfinite(x):
        return [path or "?"]
    if isinstance(x, dict):
        return [b for k, v in x.items() for b in _bad_numbers(v, f"{path}.{k}" if path else str(k))]
    if isinstance(x, list):
        return [b for i, v in enumerate(x) for b in _bad_numbers(v, f"{path}[{i}]")]
    return []


def look_twice(d: Optional[Dict[str, Any]], *, small: bool = False) -> List[str]:
    if not d:
        return []
    out = []
    if d.get("quick") and not small:
        out.append("the result is marked as a quick smoke run")
    bad = _bad_numbers({k: v for k, v in d.items() if k not in ("environment", "provenance")})
    if bad:
        out.append(f"{len(bad)} value(s) are not finite numbers, first: {bad[0]}")
    return out


def _file_verdict(path: Path, code: int, *, need: Sequence[str] = (), gaps: Sequence[str] = ()) -> Verdict:
    d = read_json(path)
    if d is None:
        return Verdict(FAILED, "" if code else "the step ended normally but wrote no readable result file")
    if d.get("status") != "ok":
        nr = d.get("not_run") or {}
        why = d.get("error") or d.get("reason") or "; ".join(f"{k}: {v}" for k, v in nr.items()) if isinstance(nr, dict) else nr
        return Verdict(FAILED, f"{why}" if why else f"the result file says '{d.get('status')}'")
    if code not in (0, 1):
        return Verdict(FAILED, "")                            # a finished-looking file next to a crash is not trusted
    missing = [k for k in need if not d.get(k)]
    if missing:
        return Verdict(FAILED, f"the result has no {', '.join(missing)} part")
    nr = d.get("not_run") if isinstance(d.get("not_run"), dict) else {}
    g = [f"{k}: {str(nr[k])[:300]}" for k in gaps if nr.get(k)]
    return Verdict(GAPS, "NOT RUN inside it: " + "; ".join(g)) if g else Verdict(DONE)


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


# ------------------------------------------------------------------------------------------------------------------------------------------------ clean stream and Kafka

def _clean(what: str) -> Callable[[Ctx, Path, bool], List[Phase]]:
    def phases(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
        if check:
            return [Phase("kafka", ctx.mod("infinitune.runall.clean_stream", "kafka-check", "--work", base))]
        return [Phase("run", ctx.mod("infinitune.runall.clean_stream", what, "--work", ctx.clean_work, "--seeds", *ctx.clean_seeds, "--max-gpu-hours", ctx.clean_max_gpu_hours))]
    return phases


def _exit_verdict(code: int) -> Optional[Verdict]:
    return {6: Verdict(BUDGET, "it predicted more GPU time than the ceiling written down before the run, so it stopped; the numbers are in budget_estimate.json", False, True),
            7: Verdict(FAILED, "its own check on the real model failed (see the log), so no long run was started", False, True)}.get(code)


def _judge_clean(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    return _exit_verdict(code) or _file_verdict(ctx.clean_work / "results" / "clean_stream_result.json", code)


def _kafka_dir(ctx: Ctx) -> Path:
    return ctx.clean_work / "kafka" / f"seed_{ctx.clean_seeds[0]}"


def _judge_kafka(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    if check:
        return Verdict(DONE if code == 0 else FAILED)
    if code == 5:                                             # the run finished and a delivery check said no: a finding, not a crash
        v = _file_verdict(_kafka_dir(ctx) / "propagation" / "propagation_result.json", 0)
        return Verdict(DONE, "one or more delivery checks FAILED; that is a finding, see LIVE_REPORT.md", False, True) if v.state == DONE else v
    return _exit_verdict(code) or _file_verdict(_kafka_dir(ctx) / "propagation" / "propagation_result.json", code)


def _warn_clean(ctx: Ctx, base: Path) -> List[str]:
    d = read_json(ctx.clean_work / "results" / "clean_stream_result.json") or {}
    w = look_twice(d)
    if len(d.get("included_seeds") or []) != len(ctx.clean_seeds):
        w.append(f"{len(d.get('included_seeds') or [])} of {len(ctx.clean_seeds)} seeds are in the analysis")
    gpus = {((read_json(p) or {}).get("environment") or {}).get("gpu") for p in ctx.clean_work.glob("runs/seed_*/run_meta.json")}
    return w + ([f"the seeds ran on different GPUs: {sorted(map(str, gpus))}"] if len(gpus) > 1 else [])


def _head_clean(ctx: Ctx, base: Path) -> str:
    h = (read_json(ctx.clean_work / "results" / "clean_stream_result.json") or {}).get("hypotheses") or {}
    word = {True: "holds", False: "does NOT hold"}
    return f"main hypothesis K1 {word.get(h.get('primary_holds'), 'was not decided')}" if h else ""


def _prop(ctx: Ctx) -> Dict[str, Any]:
    return read_json(_kafka_dir(ctx) / "propagation" / "propagation_result.json") or {}


# ------------------------------------------------------------------------------------------------------------------------------------------------ credibility tests

def _baselines(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    return [Phase("run", ctx.mod("infinitune.credibility.baselines", "--out", base, "--huffpost-data", ctx.clean_work / "data", "--ledger", base / "ledger_runs.jsonl"))]


def _harness_python(ctx: Ctx) -> Path:
    return ctx.env_dir / "harness" / "bin" / "python"


def _install(ctx: Ctx, py: Path, package: str, module: str, *, share: bool = False) -> List[str]:
    """Build a virtual environment once. It is a separate one so that the package cannot replace the versions the training code is pinned to.
    Colab's Python can come without ``ensurepip``, and then ``python -m venv`` fails; ``virtualenv`` brings its own pip."""
    venv = py.parent.parent
    opt = "--system-site-packages " if share else ""
    create = (f'{{ "{ctx.python}" -m venv {opt}"{venv}" || {{ rm -rf "{venv}"; "{ctx.python}" -m pip install -q virtualenv && "{ctx.python}" -m virtualenv -q {opt}"{venv}"; }}; }}')
    return ["bash", "-c", f'"{py}" -c "import {module}" 2>/dev/null && exit 0; set -e; rm -rf "{venv}"; mkdir -p "{venv.parent}"; {create}; "{py}" -m pip install -q {package}; "{py}" -c "import {module}"']


def _gsm8k(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    py = _harness_python(ctx)
    run = ctx.mod("infinitune.credibility.gsm8k_calibration", "--out", base) + (["--limit", "8"] if check else [])
    # without the harness the project's own side still runs and the result says the comparison is NOT RUN
    return [Phase("install lm_eval", _install(ctx, py, '"lm_eval[hf]"', "lm_eval", share=True), optional=True, timeout_h=0.6),
            Phase("run", ["bash", "-c", 'if [ -x "$0" ] && "$0" -c "import lm_eval"; then exec "$@" --harness-python "$0"; else exec "$@" --skip-harness; fi', str(py), *run])]


def _gsm8k_file(base: Path) -> Path:
    return base / "gsm8k_calibration_result.json"


def _head_gsm8k(ctx: Ctx, base: Path) -> str:
    c = (read_json(_gsm8k_file(base)) or {}).get("comparison")
    return f"project scorer {_pct(c['project'])}, standard harness {_pct(c['reference'])}: within 3 points {'yes' if c['passes'] else 'NO'}" if c else ""


def _warn_gsm8k(ctx: Ctx, base: Path) -> List[str]:
    d = read_json(_gsm8k_file(base)) or {}
    n, h = d.get("n_problems"), (d.get("harness") or {}).get("n_samples")
    return look_twice(d) + ([f"{n} problems on our side, {h} in the harness"] if h and n != h else []) + ([f"only {n} of 1319 problems"] if n and n != 1319 else [])


def _gate_curve(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    return [Phase("run", ctx.mod("infinitune.credibility.gate_curve", "--out", base) + (["--quick"] if check else []))]


def _judge_gate_curve(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    v = _file_verdict(base / "gate_curve_result.json", code)
    if v.state == FAILED and "the first model was not promoted" in v.note:
        # with 12 training steps the first model often does not beat the untuned one; by then data, training, scoring and the gate have all run
        return Verdict(DONE, "the short first model was not promoted, which is expected here", None, True) if check and v.note.count("the first model was not promoted") == 2 else Verdict(FAILED, v.note, False, True)
    return v


def _head_gate_curve(ctx: Ctx, base: Path) -> str:
    r = (read_json(base / "gate_curve_result.json") or {}).get("rules") or {}
    return ", ".join(f"{k} {'met' if v.get('met') else 'NOT met'}" for k, v in r.items())


def _e2e(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    return [Phase("run", ctx.mod("infinitune.credibility.e2e_repro", "--root", base / "root", "--out", base, "--seeds", *(ctx.e2e_seeds[:1] if check else ctx.e2e_seeds)) + (["--quick"] if check else []))]


def _judge_e2e(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    d = read_json(base / "e2e_repro_result.json") or {}
    bad = [r for r in d.get("runs") or [] if r.get("status") != "ok"]
    if bad:
        return Verdict(FAILED, str((bad[0].get("verdict") or {}).get("reason") or ""))
    return _file_verdict(base / "e2e_repro_result.json", code)


def _fit(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    return [Phase("run", ctx.mod("infinitune.credibility.fit_accuracy", "--out", base) + (["--quick"] if check else ["--include-oom"]))]


def _judge_fit(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    v = _file_verdict(base / "fit_accuracy_result.json", code if code != 2 else 1)
    rows = (read_json(base / "fit_accuracy_result.json") or {}).get("rows") or {}
    why = next((r["reason"] for part in ("held_out", "calibration") for r in rows.get(part, []) if r.get("reason")), "")
    return Verdict(FAILED, f"no memory probe worked: {why}") if v.state == FAILED and why else v


def _warn_fit(ctx: Ctx, base: Path) -> List[str]:
    d = read_json(base / "fit_accuracy_result.json") or {}
    bad = [f"{part}: {r['config']}" for part in ("calibration", "held_out") for r in (d.get("rows") or {}).get(part, []) if r.get("status") != "ok"]
    return look_twice(d) + ([f"{len(bad)} probe(s) did not measure anything: {bad[0]}"] if bad else [])


def _alpaca(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    m = "infinitune.credibility.alpaca_judge"
    return [Phase("answers", ctx.mod(m, "generate", "--root", base / "root", "--out", base, "--n", 8 if check else 200) + (["--quick"] if check else [])),
            Phase("judge", ctx.mod(m, "judge", "--backend", "hf", "--generations", base / "generations.jsonl", "--out", base) + (["--limit", "4"] if check else []))]


def _warn_alpaca(ctx: Ctx, base: Path) -> List[str]:
    d = read_json(base / "alpaca_judge_result.json") or {}
    s = d.get("summary") or {}
    w = look_twice(d)
    if s.get("n_prompts") != 200:
        w.append(f"{s.get('n_prompts')} of 200 prompts judged")
    if s.get("position_consistency") is not None and s["position_consistency"] < 0.7:
        w.append(f"the judge agreed with itself on only {_pct(s['position_consistency'])} of the swapped pairs, below the 70% needed to quote the verdict")
    return w


# ------------------------------------------------------------------------------------------------------------------------------------------------ benchmark runner

SCALE = ("gsm8k-qwen1.5b", "gsm8k-qwen3b-qlora")


def _scale(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    return [Phase("run", ctx.mod("infinitune.cli", "bench", "campaign", "scale", "--root", base) + (["--quick"] if check else []))]


def _scale_file(base: Path, preset: str, check: bool = False) -> Path:
    return base / "bench" / (preset + ("_quick" if check else "")) / "result.json"


def _judge_scale(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    vs = {p: _file_verdict(_scale_file(base, p, check), 0) for p in SCALE}
    bad = {p: v for p, v in vs.items() if v.state != DONE}
    if not bad:
        return Verdict(DONE)
    note = "; ".join(f"{p}: {v.note}" for p, v in bad.items())
    return Verdict(GAPS if len(bad) < len(SCALE) else FAILED, note)


def _bench_warn(d: Optional[Dict[str, Any]]) -> List[str]:
    w = look_twice(d)
    pc = ((d or {}).get("evaluation") or {}).get("paired_comparison") or {}
    if d and pc.get("delta_tuned_minus_base") == 0:
        w.append("the tuned and the untuned model scored exactly the same; the adapter may not have been used")
    return w


def _warn_scale(ctx: Ctx, base: Path) -> List[str]:
    return [f"{p}: {w}" for p in SCALE for w in _bench_warn(read_json(_scale_file(base, p)))]


def _recheck_scale(ctx: Ctx, base: Path) -> List[str]:
    return [f"{p}: {a}" for p in SCALE for a in recheck_saved(_scale_file(base, p))]


def _head_scale(ctx: Ctx, base: Path) -> str:
    out = []
    for p in SCALE:
        ev = (read_json(_scale_file(base, p)) or {}).get("evaluation") or {}
        d = [(ev.get(k) or {}).get("delta_tuned_minus_base") for k in ("paired_comparison_vs_fewshot", "paired_comparison")]
        if any(x is not None for x in d):                     # the prompted model first: it is the fair comparison
            out.append(f"{p} tuned minus " + ", ".join(f"{name} {100 * x:+.1f}" for name, x in zip(("untuned with examples", "untuned without"), d) if x is not None) + " points")
    return "; ".join(out)


VLLM = "vllm==0.35.0"          # the version that installed, started and loaded our adapter on the L4 on 2026-12-24; a newer one may drop the server module we start


def _loadtest(ctx: Ctx, base: Path, check: bool) -> List[Phase]:
    py = ctx.env_dir / "vllm" / "bin" / "python"
    return [Phase("install vLLM", _install(ctx, py, VLLM, "vllm"), optional=True, timeout_h=1.0),
            Phase("run", ctx.mod("infinitune.cli", "bench", "loadtest", "--root", base, "--slo-p95-ms", 2000, "--vllm-python", py) + (["--quick"] if check else []))]


def _loadtest_file(base: Path, check: bool = False) -> Path:
    return base / "bench" / ("loadtest_quick" if check else "loadtest") / "loadtest_result.json"


def _judge_loadtest(ctx: Ctx, base: Path, check: bool, code: int) -> Verdict:
    v = _file_verdict(_loadtest_file(base, check), code)
    if v.state != DONE:
        return v
    d = read_json(_loadtest_file(base, check)) or {}
    bad = [f"{e['engine']}: {e.get('reason')}" for e in d["engines"] if e.get("status") != "ok"]
    bad += [f"adapter swaps on {e['engine']}: {e['swap'].get('reason')}" for e in d["engines"] if e.get("swap") and e["swap"].get("status") != "ok"]
    return Verdict(GAPS, "; ".join(bad)[:1500]) if bad else v


def _head_e2e(ctx: Ctx, base: Path) -> str:
    d = read_json(base / "e2e_repro_result.json") or {}
    scores = [v for v in (((r.get("tuned") or {}).get("bleu_multi_ref")) for r in d.get("runs") or []) if v is not None]
    return f"{d.get('verdict')}: BLEU {sum(scores) / len(scores):.1f} over {len(scores)} run(s), the paper reports 70.4" if scores else str(d.get("verdict") or "")


def _head_loadtest(ctx: Ctx, base: Path) -> str:
    out = []
    for e in (read_json(_loadtest_file(base)) or {}).get("engines") or []:
        for path, sw in (e.get("paths") or {}).items():
            q = sw.get("max_qps_at_slo")
            name = {"peft": "built-in server", "vllm": "vLLM alone" if path == "direct" else "vLLM through InfiniTune"}.get(e.get("engine"), e.get("engine"))
            out.append(f"{name}: " + (f"{q:g} req/s" if q is not None else "no rate met the limit"))
        rules = (((e.get("swap") or {}).get("analysis")) or {}).get("rules")
        if rules:
            out.append(f"swap rules held {sum(1 for v in rules.values() if v.get('met'))} of {len(rules)}")
        if e.get("status") != "ok":
            out.append(f"{e.get('engine')}: did not run")
    return "; ".join(out)


def _reports(*names: str) -> Tuple[str, ...]:
    return names or ("report.md",)


def _credibility(filename: str, **kw: Any) -> Callable[[Ctx, Path, bool, int], Verdict]:
    return lambda ctx, base, check, code: _file_verdict(base / filename, code, **kw)


def _need_clean_data(ctx: Ctx) -> Optional[str]:
    return None if (ctx.clean_work / "data" / "streams" / "train_clean.jsonl").is_file() else "the clean-stream step has not prepared the HuffPost data yet"


def _need_first_seed(ctx: Ctx) -> Optional[str]:
    meta = read_json(ctx.clean_work / "runs" / f"seed_{ctx.clean_seeds[0]}" / "run_meta.json") or {}
    return None if meta.get("status") == "done" and (ctx.clean_work / "prereg.json").is_file() else "it repeats the first seed of the clean-stream step, which has not finished"


def all_steps() -> List[Step]:
    """In order of value, so whatever a shortened session finished is what matters most. ``clean_stream`` prepares the data two others need. ``loadtest`` comes before the two tests that train for
    hours: an alarm ends the whole run, those two are where one is most likely, and this way an alarm there does not cost the load test too."""
    return [
        Step("clean_stream", "Does continual training beat a frozen model on real drifting news? (3 seeds)", 3.0, 7.0, _clean("gate-stream-clean"), _judge_clean, warnings=_warn_clean, headline=_head_clean,
             reports=("work/results/report.md",)),
        Step("clean_kafka", "The same stream through a real Kafka broker: how fast an update reaches answers", 1.0, 3.0, _clean("gate-stream-clean-kafka"), _judge_kafka, check_min=2, needs=_need_first_seed,
             resumable=False, headline=lambda c, b: f"{_prop(c).get('n_promotions')} updates timed, rules {'passed' if _prop(c).get('passed') else 'NOT passed'}" if _prop(c) else "",
             warnings=lambda c, b: look_twice(_prop(c)), reports=("../clean_stream/work/kafka/seed_*/propagation/report.md", "../clean_stream/work/kafka/seed_*/LIVE_REPORT.md")),
        Step("baselines", "Simple TF-IDF classifiers on the same rows (no GPU work)", 0.2, 1.5, _baselines, _credibility("baselines_result.json", need=("imdb", "huffpost")), gpu=False, needs=_need_clean_data,
             reports=_reports()),
        Step("gsm8k", "Our GSM8K scorer against the standard evaluation harness", 1.8, 4.0, _gsm8k, _credibility("gsm8k_calibration_result.json", gaps=("lm_eval",)), check_min=5, stall_min=180, warnings=_warn_gsm8k,
             headline=_head_gsm8k, reports=_reports()),
        Step("loadtest", "Requests per second at a latency limit, PEFT against vLLM, and adapter swaps under load", 1.2, 4.0, _loadtest, _judge_loadtest, check_min=12, headline=_head_loadtest,
             warnings=lambda c, b: look_twice(read_json(_loadtest_file(b))), reports=("bench/loadtest/report.md",)),
        Step("gate_curve", "How much label damage the promotion gate lets through (IMDb and Yelp)", 2.5, 8.0, _gate_curve, _judge_gate_curve, check_min=4,
             warnings=lambda c, b: look_twice(read_json(b / "gate_curve_result.json")), headline=_head_gate_curve, reports=_reports()),
        Step("e2e_repro", "Reproduce the LoRA paper's E2E result (BLEU 70.4)", 2.3, 8.0, _e2e, _judge_e2e, check_min=3, warnings=lambda c, b: look_twice(read_json(b / "e2e_repro_result.json")),
             headline=_head_e2e, reports=_reports(), revision=2,
             revision_why="the first version trained and scored on a cleaned copy of the E2E dataset, not on the original data of the LoRA paper, so its score could not be compared with the paper's"),
        Step("scale", "Larger models on GSM8K: Qwen 1.5B LoRA and 3B 4-bit QLoRA", 1.8, 8.0, _scale, _judge_scale, check_min=6, warnings=_warn_scale, headline=_head_scale, recheck=_recheck_scale,
             reports=tuple(f"bench/{p}/report.md" for p in SCALE)),
        Step("fit_accuracy", "Is the memory estimate right on this GPU?", 0.4, 2.0, _fit, _judge_fit, check_min=2, warnings=_warn_fit,
             headline=lambda c, b: str((read_json(b / "fit_accuracy_result.json") or {}).get("verdict") or ""), reports=_reports()),
        Step("alpaca_judge", "Alpaca answers, tuned against untuned, judged by phi-4 (no API key)", 0.9, 4.0, _alpaca, _credibility("alpaca_judge_result.json"), check_min=8, warnings=_warn_alpaca,
             headline=lambda c, b: str((read_json(b / "alpaca_judge_result.json") or {}).get("verdict") or ""), reports=_reports()),
    ]
