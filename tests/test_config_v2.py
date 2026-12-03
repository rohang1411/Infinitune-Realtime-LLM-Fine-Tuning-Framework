import glob
import json

import pytest

from infinitune.config import ConfigError, ConfigV2, SCHEMA_VERSION, diff_against, explain, field_meta, json_schema, migrate, resolve, to_legacy_dict

SHIPPED = sorted(glob.glob("configs/*.yaml"))
MIN = {"model": {"name": "distilgpt2"}, "dataset": {"name": "imdb"}}


@pytest.mark.parametrize("path", SHIPPED)
def test_all_shipped_configs_migrate_and_validate(path):
    r = resolve(path)
    assert r.config.schema_version == SCHEMA_VERSION
    assert any("schema_version" in c for c in r.changes)
    # the legacy trainer still sees what it always saw
    legacy = r.legacy()
    assert "objective" not in legacy and legacy["model"]["name"] == r.config.model.name
    assert legacy["training"]["batch_size"] == r.config.training.batch_size


def test_there_are_six_shipped_configs():
    assert len(SHIPPED) == 6


def test_migration_is_idempotent_and_refuses_the_future():
    once, _ = migrate(dict(MIN))
    twice, changes = migrate(once)
    assert once == twice and changes == []
    with pytest.raises(ValueError):
        migrate({"schema_version": 99})
    with pytest.raises(ValueError):
        migrate({"schema_version": "abc"})


def test_evaluation_enabled_false_becomes_mode_off():
    r = resolve(raw={**MIN, "evaluation": {"enabled": False}})
    assert r.config.evaluation.mode == "off" and any("mode" in c for c in r.changes)
    assert r.legacy()["evaluation"]["enabled"] is False and "mode" not in r.legacy()["evaluation"]


def test_typo_fails_with_a_suggestion():
    with pytest.raises(ConfigError) as e:
        resolve(raw={**MIN, "training": {"learnig_rate": 1e-3}})
    assert e.value.issues[0]["path"] == "training.learnig_rate" and e.value.issues[0]["suggestion"] == "learning_rate"
    with pytest.raises(ConfigError) as e:
        resolve(raw={**MIN, "trainin": {}})
    assert e.value.issues[0]["suggestion"] == "training"


@pytest.mark.parametrize("patch,needle", [
    ({"training": {"batch_size": 0}}, "training.batch_size"),
    ({"lora": {"r": 0}}, "lora.r"),
    ({"lora": {"target_modules": []}}, "lora.target_modules"),
    ({"model": {"max_seq_length": 2}}, "model.max_seq_length"),
    ({"training": {"bf16": True, "fp16": True}}, "training"),
    ({"model": {"precision": "fp8"}}, "model.precision"),
    ({"inference": {"port": 70000}}, "inference.port"),
])
def test_invalid_values_name_the_field(patch, needle):
    raw = {**MIN, **patch} if "model" not in patch else {"dataset": MIN["dataset"], **patch, "model": {"name": "x", **patch["model"]}}
    with pytest.raises(ConfigError) as e:
        resolve(raw=raw)
    assert needle in str(e.value)


def test_layers_and_source_tracking(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model: {name: distilgpt2, max_seq_length: 256}\ndataset: {name: imdb}\ntraining: {learning_rate: 1.0e-4}\n", encoding="utf-8")
    r = resolve(f, template={"training": {"batch_size": 8, "learning_rate": 5e-5}},
                overlays=[{"model": {"precision": "bf16"}}], auto_profile={"training": {"gradient_checkpointing": True}},
                overrides=["training.learning_rate=2e-4", "lora.r=32"])
    assert r.config.training.learning_rate == 2e-4 and r.config.lora.r == 32 and r.config.training.batch_size == 8
    s = r.sources
    assert s["training.learning_rate"] == "override" and s["lora.r"] == "override" and s["training.batch_size"] == "template"
    assert s["model.precision"] == "overlay" and s["training.gradient_checkpointing"] == "auto-profile"
    assert s["model.max_seq_length"] == "file" and s["inference.port"] == "defaults"
    rows = {x["path"]: x for x in explain(r, only="training.learning")}
    assert rows["training.learning_rate"]["source"] == "override" and rows["training.learning_rate"]["help"]


def test_overlays_apply_to_shipped_configs():
    r = resolve("configs/imdb_quantitative.yaml", overlays=["configs/overlays/colab_gpu.yaml"])
    assert r.config.model.device == "cuda" and r.config.model.precision == "bf16" and r.sources["model.device"] == "overlay"
    r2 = resolve("configs/imdb_quantitative.yaml", overlays=["configs/overlays/managed_kafka.yaml"])
    assert r2.config.kafka.integrity == "hmac" and r2.config.kafka.client["security_protocol"] == "SASL_SSL"


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        resolve(bad)
    lst = tmp_path / "list.yaml"
    lst.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        resolve(lst)
    with pytest.raises(ConfigError):
        resolve(raw=MIN, overrides=["no_equals_sign"])


def test_warnings_for_inconsistent_settings():
    r = resolve(raw={**MIN, "training": {"max_steps": 100, "lr_scheduler": {"T_max": 500, "warmup_steps": 200}}, "lora": {"r": 64, "alpha": 8},
                     "evaluation": {"mode": "off"}})
    text = " | ".join(r.warnings)
    assert "T_max" in text and "warm-up" in text and "alpha" in text and "auto-promotion" in text


def test_field_metadata_and_json_schema():
    assert field_meta("training.logging_steps")["live"] is True
    assert field_meta("model.precision")["help"]
    assert field_meta("training.lr_scheduler.warmup_steps")["help"]
    with pytest.raises(KeyError):
        field_meta("training.nope")
    props = json_schema()["properties"]
    assert {"model", "training", "objective", "fit", "splits", "privacy", "schema_version"} <= set(props)
    json.dumps(json_schema())


def test_config_hash_ignores_key_order_and_changes_with_values():
    a = resolve(raw=MIN).config_hash
    assert a == resolve(raw={"dataset": MIN["dataset"], "model": MIN["model"]}).config_hash
    assert a != resolve(raw=MIN, overrides=["training.max_steps=5"]).config_hash


def test_diff_against_template():
    r = resolve(raw=MIN, overrides=["training.max_steps=5"])
    base = resolve(raw=MIN).data
    assert diff_against(r, base) == {"training.max_steps": (1000, 5)}
