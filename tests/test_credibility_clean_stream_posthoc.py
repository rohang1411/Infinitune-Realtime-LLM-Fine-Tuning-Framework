"""Post-hoc checks of the clean-stream run, on a tiny hand-written run folder where every number can be worked out on paper."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from infinitune.credibility import clean_stream_posthoc as P
from infinitune.streaming import analysis as A

ARMS = ("A_no_gate", "S_frozen", "Y_yearly", "D_fresh_only")
# Six rows of category "big" and two of "small". The continual arm gets every big row right and every small row wrong, the frozen arm the opposite:
# over rows the lead is (6 - 2) / 8 = +0.5, with the two categories weighing the same it is (+1 - 1) / 2 = 0.
IDS = [f"r{i}" for i in range(8)]
CATEGORY = ["big"] * 6 + ["small"] * 2
TRUE = np.arange(8)


def _pred(right):
    return np.where(right, TRUE, -1)


def _work(root, *, seeds=(1,), steps=(100, 200)):
    work = root / "work"
    (work / "data" / "eval_sets").mkdir(parents=True)
    (work / "data" / "eval_sets" / "monitor.jsonl").write_text("".join(json.dumps({"id": i, "target": c}) + "\n" for i, c in zip(IDS, CATEGORY)))
    prereg = A.freeze_prereg(work / "prereg.json", {"seeds": list(seeds)})
    big = np.array([c == "big" for c in CATEGORY])
    for seed in seeds:
        run = work / "runs" / f"seed_{seed}"
        (run / "gate" / "scores").mkdir(parents=True)
        meta = {k: "x" for k in A.REQUIRED_META}
        meta.update(seed=seed, transport=sorted(A.TRANSPORTS)[0], prereg_sha256=prereg["sha256"])
        (run / "run_meta.json").write_text(json.dumps(meta))
        checks, decisions = [], []
        for n, step in enumerate(steps):
            checks.append({"step": step, "clock": f"2014-0{n + 3}-01", "version": f"v{step}", "records_consumed": step})
            arrays = {"ids|monitor": np.array(IDS), "cont|monitor|true": TRUE, "cont|monitor|pred": _pred(big), "froz|monitor|true": TRUE, "froz|monitor|pred": _pred(~big),
                      "cont|anchor|true": TRUE, "cont|anchor|pred": _pred(TRUE < 8 - 2 * n), "froz|anchor|true": TRUE, "froz|anchor|pred": _pred(TRUE < 8)}
            np.savez(run / "gate" / "scores" / f"check_{step:07d}.npz", **arrays)
            for arm in ARMS:
                decisions.append({"step": step, "policy": arm, "version": f"v{step}", "served_after": "froz" if arm == "S_frozen" else "cont", "served_monitor": {"n": 8}})
        (run / "gate" / "checks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in checks))
        (run / "gate" / "gate_decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))
    return work


def test_the_numbers_match_the_hand_count(tmp_path):
    res = P.analyze(_work(tmp_path), draws=500, min_monitor=1)
    assert res["status"] == "ok" and res["post_hoc"] is True and res["excluded_seeds"] == {}
    lead = res["per_seed"]["1"]["pairs"]["A_no_gate-S_frozen"]
    assert lead["checks"] == 2 and lead["as_registered"] == pytest.approx(0.5)
    assert lead["categories_equal"] == {"mean_over_checks": pytest.approx(0.0), "all_rows_pooled": pytest.approx(0.0), "categories": 2}
    r = lead["headlines_resampled"]
    assert (r["headlines"], r["scored_rows"]) == (8, 16)                       # the same eight headlines scored by both checks
    assert r["all_rows"]["lo"] < 0.5 < r["all_rows"]["hi"]
    assert res["per_seed"]["1"]["pairs"]["D_fresh_only-A_no_gate"]["as_registered"] == pytest.approx(0.0)
    assert [p["acc"] for p in res["per_seed"]["1"]["anchor"]["A_no_gate"]] == [pytest.approx(1.0), pytest.approx(0.75)]


def test_a_headline_scored_twice_is_not_counted_as_two_headlines(tmp_path):
    """Two checks over the same rows carry no more information than one, so the interval must not shrink."""
    one = P.analyze(_work(tmp_path / "one", steps=(100,)), draws=4000, min_monitor=1)
    two = P.analyze(_work(tmp_path / "two", steps=(100, 200)), draws=4000, min_monitor=1)
    width = lambda res: (lambda i: i["hi"] - i["lo"])(res["per_seed"]["1"]["pairs"]["A_no_gate-S_frozen"]["headlines_resampled"]["mean_over_checks"])   # noqa: E731
    assert width(two) == pytest.approx(width(one))


def test_a_progress_zip_gives_the_same_numbers_as_the_folder(tmp_path):
    work = _work(tmp_path)
    with zipfile.ZipFile(tmp_path / "progress.zip", "w") as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, "steps/clean_stream/work/" + f.relative_to(work).as_posix())
    assert P.analyze_path(tmp_path / "progress.zip", draws=200, min_monitor=1) == P.analyze(work, draws=200, min_monitor=1)


def test_a_zip_without_the_run_or_with_an_unsafe_name_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as z:
        z.writestr("state.json", "{}")
    with pytest.raises(FileNotFoundError):
        P.analyze_path(tmp_path / "empty.zip")
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("steps/clean_stream/work/../../outside.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        P.analyze_path(tmp_path / "bad.zip")
    assert not (tmp_path.parent / "outside.txt").exists()


def test_a_seed_that_cannot_be_analysed_is_named_not_dropped_silently(tmp_path):
    work = _work(tmp_path, seeds=(1, 2))
    (work / "runs" / "seed_2" / "run_meta.json").unlink()
    res = P.analyze(work, draws=100, min_monitor=1)
    assert list(res["per_seed"]) == ["1"] and res["excluded_seeds"] == {"2": "no run folder"}
