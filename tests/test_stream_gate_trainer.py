"""The promotion gate inside the REAL trainer loop (tiny hermetic GPT-2, replay stream, recording producer; no broker, no network)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import trainer
from infinitune.streaming import pools as P
from infinitune.streaming import scoring as S
import stream_harness as H


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return H.pretrained_model_dir(tmp_path_factory.mktemp("model"))


def _sets():
    return dict(fresh=H.make_rows(80, "2013-03-01", 500, seed=11, prefix=10_000), anchor=H.make_rows(60, "2012-01-01", 300, seed=12, prefix=20_000),
                monitor=H.make_rows(60, "2014-01-15", 250, seed=13, prefix=30_000))


POLICIES = [{"name": "two", "type": "two_set", "publish": True, "m_f": 0.02, "m_a": 0.02},
            {"name": "ungated", "type": "publish_all"}, {"name": "anchor", "type": "anchor_only", "m": 0.02}]


@pytest.fixture(scope="module")
def drift_run(tmp_path_factory, model_dir):
    """150 clean steps, then 60 steps of confidently wrong (rotated) labels; three policies see the same candidates."""
    tmp = tmp_path_factory.mktemp("drift")
    clean = H.make_rows(1200, "2013-01-01", 400, seed=5)
    bad = H.make_rows(480, "2014-02-05", 150, seed=6, prefix=5000, label_fn=lambda i, l: H.LABELS[(H.LABELS.index(l) + 1) % 4])
    gate = H.gate_cfg(tmp, policies=POLICIES, **_sets())
    prod, cfg = H.run_train(tmp, model_dir, clean + bad, gate=gate)
    return prod, cfg, H.read_decisions(cfg)


def test_only_approved_versions_are_published_and_each_names_its_gate_decision(drift_run):
    prod, cfg, dec = drift_run
    two = [d for d in dec if d["policy"] == "two"]
    approved = {d["step"] for d in two if d["promoted"]}
    published = {int(m["step_id"]) for m in H.manifests(prod)}
    assert approved and published == approved                                   # nothing refused ever reached the producer
    for m in H.manifests(prod):
        g = m["gate"]
        assert g["approved"] and g["version"] == f"step_{m['step_id']}" and g["policy"] == "two" and set(g["eval_sets"]) == {"fresh", "anchor"}


def test_damaged_updates_are_refused_by_the_gated_policy_but_served_by_the_ungated_one(drift_run):
    _, _, dec = drift_run
    late = [d for d in dec if d["step"] >= 165]
    assert {d["policy"] for d in late if d["policy"] == "two" and d["promoted"]} == set()          # the gate refuses the damaged candidates
    ung = [d for d in late if d["policy"] == "ungated"]
    assert ung and all(d["promoted"] for d in ung)                                                 # the ungated arm serves every one
    worst = min(d["served_monitor"]["accuracy"] for d in ung if d["served_monitor"])
    safe = [d["served_monitor"]["accuracy"] for d in late if d["policy"] == "two" and d["served_monitor"]]
    assert worst < 0.2 and min(safe) > 0.5


def test_gate_runs_only_at_step_boundaries_and_every_check_is_logged(drift_run):
    _, cfg, dec = drift_run
    steps = sorted({d["step"] for d in dec})
    assert steps[:3] == [15, 30, 45] and all(s % 15 == 0 for s in steps[:-1])
    checks = [json.loads(l) for l in (H.gate_dir(cfg) / "checks.jsonl").read_text().splitlines()]
    assert [c["step"] for c in checks] == steps and all(c["wall_s"] > 0 and c["error"] is None for c in checks)
    assert all((H.gate_dir(cfg) / "scores" / f"check_{s:07d}.npz").is_file() for s in steps)


def test_no_row_from_the_future_was_ever_scored(drift_run):
    _, cfg, dec = drift_run
    sets = _sets()
    dates = {r["id"]: r["date"] for r in sets["fresh"] + sets["anchor"]}
    for d in dec:
        if d["policy"] != "two":
            continue
        npz = np.load(H.gate_dir(cfg) / "scores" / f"check_{d['step']:07d}.npz")
        clock = d["info"]["fresh_window"]["clock"]
        assert all(dates[i] <= clock for i in npz["ids|fresh"]) if "ids|fresh" in npz.files else True


def test_gate_off_is_byte_identical_whether_the_section_is_absent_or_disabled(tmp_path, model_dir):
    rows = H.make_rows(64, "2013-01-01", 200, seed=5)
    a, _ = H.run_train(tmp_path / "a", model_dir, rows)
    b, _ = H.run_train(tmp_path / "b", model_dir, rows, gate={"enabled": False, "policies": [{"name": "x", "type": "two_set"}]})
    assert H.published_digest(a) == H.published_digest(b)
    assert [m["gate"] if "gate" in m else None for m in H.manifests(a)] == [None] * len(H.manifests(a)) == [None] * len(H.manifests(b))


def test_the_gate_does_not_change_what_the_trainer_learns(tmp_path, model_dir):
    """Same seed, same stream: the adapter after the last step is identical with the gate on (shadow of publish_all) and with no gate."""
    rows = H.make_rows(96, "2013-01-01", 300, seed=5)
    plain, _ = H.run_train(tmp_path / "plain", model_dir, rows)
    gate = H.gate_cfg(tmp_path / "g", policies=[{"name": "all", "type": "publish_all", "publish": True}], every_k_steps=4, **_sets())
    gated, _ = H.run_train(tmp_path / "g", model_dir, rows, gate=gate)
    assert H.published_digest(plain) == H.published_digest(gated)


def test_a_gate_failure_is_an_error_decision_training_continues_and_nothing_is_published(tmp_path, model_dir, monkeypatch):
    rows = H.make_rows(96, "2013-01-01", 300, seed=5)
    orig = S.EvalModel.score

    def boom(self, rows, batch_size=32):
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(S.EvalModel, "score", boom)
    gate = H.gate_cfg(tmp_path, policies=[{"name": "two", "type": "two_set", "publish": True}], every_k_steps=4, **_sets())
    prod, cfg = H.run_train(tmp_path, model_dir, rows, gate=gate)
    dec = H.read_decisions(cfg)
    assert len(dec) >= 3 and all(d["status"] == "error" for d in dec)
    assert H.manifests(prod) == []                                          # never publish on a gate error
    assert any(m["key"] == b"__done__" or m["key"] == "__done__" for m in prod.sent)    # the run still finished normally
    monkeypatch.setattr(S.EvalModel, "score", orig)


def test_a_heldout_row_in_the_stream_stops_the_run_and_publishes_nothing(tmp_path, model_dir):
    sets = _sets()
    rows = H.make_rows(64, "2013-01-01", 200, seed=5)
    rows.insert(20, dict(sets["fresh"][0]))                                  # a held-out row leaks into the training stream
    gate = H.gate_cfg(tmp_path, policies=[{"name": "all", "type": "publish_all", "publish": True}], every_k_steps=4, **sets)
    with pytest.raises(RuntimeError, match="Training failed"):
        H.run_train(tmp_path, model_dir, rows, gate=gate)


def test_a_modified_evaluation_file_refuses_to_start(tmp_path, model_dir):
    sets = _sets()
    gate = H.gate_cfg(tmp_path, policies=[{"name": "all", "type": "publish_all", "publish": True}], **sets)
    (tmp_path / "sets" / "anchor.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="manifest hash"):
        H.run_train(tmp_path, model_dir, H.make_rows(16, "2013-01-01", 50, seed=5), gate=gate)


def test_resume_continues_exactly_where_the_saved_boundary_was(tmp_path, model_dir):
    rows = H.make_rows(192, "2013-01-01", 400, seed=5)                         # 24 steps
    stream = H.write_stream(tmp_path / "shared.jsonl", rows)
    pol = [{"name": "all", "type": "publish_all", "publish": True}, {"name": "two", "type": "two_set", "m_f": 0.02, "m_a": 0.02}]
    full_gate = H.gate_cfg(tmp_path / "full", policies=pol, every_k_steps=6, **_sets())
    full, fcfg = H.run_train(tmp_path / "full", model_dir, [], gate=full_gate, resume_stream=stream)
    part_gate = H.gate_cfg(tmp_path / "part", policies=pol, every_k_steps=6, resume=True, **_sets())
    H.run_train(tmp_path / "part", model_dir, [], gate=part_gate, resume_stream=stream, test_mode=False, steps=12)       # stops after step 12
    assert (Path(part_gate["out_dir"]) / "run_state.pt").is_file()
    again, pcfg = H.run_train(tmp_path / "part", model_dir, [], gate=part_gate, resume_stream=stream, test_mode=True)     # resumes at step 12
    f = [(d["step"], d["policy"], d["status"], d["promoted"]) for d in H.read_decisions(fcfg)]
    p = [(d["step"], d["policy"], d["status"], d["promoted"]) for d in H.read_decisions(pcfg)]
    assert f == p                                                                    # same decisions, each step exactly once
    assert H.published_digest(full) == H.published_digest(again)                     # same final adapter
