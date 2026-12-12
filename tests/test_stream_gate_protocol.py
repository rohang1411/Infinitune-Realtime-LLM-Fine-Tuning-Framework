"""The promotion-gate approval inside protocol v2: covered by the manifest digest and HMAC; optionally required by the server."""

import json
from unittest.mock import MagicMock

import pytest
import torch

from trainer import LoRAProducer
from utils.stream_protocol import SnapshotAssembler, classify_rejection_reason

GATE = {"version": "step_10", "decision_id": "two:10", "policy": "two", "approved": True, "scorer": "forced_choice_logprob_v1",
        "registry_sha": "ab" * 32, "eval_sets": {"fresh": "f" * 64, "anchor": "a" * 64}, "deltas": {"fresh": 0.01}, "alpha": 0.05, "margins": {"fresh": 0.02, "anchor": 0.02}}


def _producer(monkeypatch, **kafka):
    mock = MagicMock()
    monkeypatch.setattr("trainer.KafkaProducer", MagicMock(return_value=mock))
    cfg = {"lora_updates_topic": "t", "bootstrap_servers": ["x:9092"], "integrity": "sha256", **kafka}
    return LoRAProducer({"kafka": cfg}), mock


def _frames(mock):
    return [(c.kwargs["key"].decode(), c.kwargs["value"]) for c in mock.send.call_args_list]


def _feed(frames, asm):
    out = []
    for k, v in frames:
        r = asm.add(k, v)
        if r is not None:
            out.append(r)
    return out


def _send(monkeypatch, step=10, gate=GATE, **kafka):
    p, m = _producer(monkeypatch, **kafka)
    p.send_weights({"w": torch.ones(2, 2)}, step_id=step, run_id="r", seq=step, gate=gate)
    return _frames(m)


def test_the_gate_block_travels_in_the_manifest_and_the_receiver_accepts_it(monkeypatch):
    frames = _send(monkeypatch)
    manifest = json.loads(frames[0][1])
    assert manifest["gate"] == GATE
    assert len(_feed(frames, SnapshotAssembler())) == 1
    assert len(_feed(frames, SnapshotAssembler(require_gate=True))) == 1


def test_without_a_gate_the_manifest_has_no_gate_key_and_is_otherwise_unchanged(monkeypatch):
    frames = _send(monkeypatch, gate=None)
    assert "gate" not in json.loads(frames[0][1])
    with pytest.raises(ValueError, match="gate_missing"):
        _feed(frames, SnapshotAssembler(require_gate=True))
    assert len(_feed(frames, SnapshotAssembler())) == 1                         # default server behaviour is unchanged


def test_editing_the_gate_block_after_the_fact_breaks_the_digest(monkeypatch):
    frames = _send(monkeypatch)
    m = json.loads(frames[0][1])
    m["gate"]["deltas"]["fresh"] = 0.5
    frames[0] = (frames[0][0], json.dumps(m, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        _feed(frames, SnapshotAssembler())


def test_stripping_the_gate_block_breaks_the_digest_too(monkeypatch):
    frames = _send(monkeypatch)
    m = json.loads(frames[0][1])
    del m["gate"]
    frames[0] = (frames[0][0], json.dumps(m, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        _feed(frames, SnapshotAssembler())


def test_hmac_covers_the_gate_block(monkeypatch):
    monkeypatch.setenv("INFINITUNE_ADAPTER_HMAC_KEY", "k" * 16)
    frames = _send(monkeypatch, integrity="hmac")
    assert len(_feed(frames, SnapshotAssembler(integrity="hmac", hmac_key="k" * 16, require_gate=True))) == 1
    m = json.loads(frames[0][1])
    m["gate"]["approved"] = True
    m["gate"]["policy"] = "forged"
    frames[0] = (frames[0][0], json.dumps(m, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="HMAC"):
        _feed(frames, SnapshotAssembler(integrity="hmac", hmac_key="k" * 16))


@pytest.mark.parametrize("gate,code", [
    ({**GATE, "approved": False}, "gate_not_approved"),
    ({k: v for k, v in GATE.items() if k != "approved"}, "gate_not_approved"),
    ({**GATE, "version": "step_11"}, "gate_version_mismatch"),
    ({k: v for k, v in GATE.items() if k != "version"}, "gate_version_mismatch"),
])
def test_require_gate_rejects_unapproved_or_mismatched_blocks_with_a_named_reason(monkeypatch, gate, code):
    frames = _send(monkeypatch, gate=gate)
    with pytest.raises(ValueError) as e:
        _feed(frames, SnapshotAssembler(require_gate=True))
    assert classify_rejection_reason(e.value) == code


def test_a_rejected_unapproved_version_is_never_active_and_the_next_approved_one_is_accepted(monkeypatch):
    asm = SnapshotAssembler(require_gate=True)
    bad = _send(monkeypatch, step=10, gate={**GATE, "approved": False})
    with pytest.raises(ValueError):
        _feed(bad, asm)
    assert asm.active is None
    good = _send(monkeypatch, step=20, gate={**GATE, "version": "step_20"})
    assert len(_feed(good, asm)) == 1 and asm.active is not None


def test_a_gate_cannot_ride_the_v1_compat_protocol(monkeypatch):
    p, _ = _producer(monkeypatch, integrity="none_v1_compat")
    with pytest.raises(ValueError, match="protocol v2"):
        p.send_weights({"w": torch.ones(1)}, step_id=1, gate=GATE)


def test_sequence_gaps_from_refused_versions_are_fine(monkeypatch):
    asm = SnapshotAssembler(require_gate=True)
    for step in (15, 60, 135):                                                 # only some steps are ever published
        assert len(_feed(_send(monkeypatch, step=step, gate={**GATE, "version": f"step_{step}"}), asm)) == 1


def test_server_counts_a_gate_rejection_under_its_named_reason(monkeypatch):
    from inference import process_adapter_record
    asm, counters = SnapshotAssembler(require_gate=True), {}
    frames = _send(monkeypatch, gate=None)
    for k, v in frames:
        process_adapter_record(asm, k, v, counters=counters)
    assert counters["rejected_by_reason"].get("gate_missing", 0) >= 1 and asm.active is None
