import pytest

from infinitune.config import resolve
from infinitune.config.recipes import RECIPE_DIR, apply_recipe, default_hparams, describe, list_recipes
from infinitune.fit.check import run_check
from infinitune.fit.doctor import cpu_machine


def test_every_recipe_resolves_into_a_valid_config_and_has_a_description():
    names = list_recipes()
    assert {"classification", "chat_sft", "preference_dpo", "continued_pretraining", "feedback_loop", "extraction_json", "data_to_text"} <= set(names)
    for n in names:
        d = describe(n)
        assert d["description"] and d["needs"].get("canonical")
        res = resolve(raw=apply_recipe(n, model="Qwen/Qwen2.5-0.5B-Instruct", dataset="x.csv"))
        assert res.data["model"]["name"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_user_overrides_beat_the_recipe_and_unknown_recipe_is_a_clear_error():
    cfg = apply_recipe("classification", model="m", dataset="d", overrides={"model": {"max_seq_length": 128}})
    assert resolve(raw=cfg).data["model"]["max_seq_length"] == 128
    with pytest.raises(KeyError, match="available"):
        apply_recipe("nope", model="m", dataset="d")


def test_recipe_objectives_match_their_data_type():
    assert resolve(raw=apply_recipe("preference_dpo", model="m", dataset="d")).data["objective"]["type"] == "dpo"
    assert resolve(raw=apply_recipe("feedback_loop", model="m", dataset="d")).data["objective"]["type"] == "kto"
    assert resolve(raw=apply_recipe("continued_pretraining", model="m", dataset="d")).data["objective"]["type"] == "cpt"


def test_classification_recipe_runs_on_a_16gb_cpu_laptop_by_the_fit_check():
    cfg = apply_recipe("classification", model="Qwen/Qwen2.5-0.5B-Instruct", dataset="d", overrides={"model": {"precision": "fp32"}})
    out = run_check(cfg, profile={"response_tokens_max": 2, "p99_tokens": 400}, machine=cpu_machine(16), allow_network=False)
    assert out["advice"]["verdict"] in ("RUNS", "TIGHT")


def test_default_hparams_scale_with_data_and_carry_their_basis():
    small = default_hparams(params=0.5e9, n_examples=150)
    mid = default_hparams(params=0.5e9, n_examples=5_000)
    big = default_hparams(params=0.5e9, n_examples=200_000)
    assert small["training.max_steps"]["value"] < mid["training.max_steps"]["value"] < big["training.max_steps"]["value"] * 5
    assert "high variance" in small["notes"][0]
    assert all(v["confidence"] == "heuristic" and v["basis"] for k, v in mid.items() if k != "notes")
    assert default_hparams(params=70e9, n_examples=5000)["training.learning_rate"]["value"] < mid["training.learning_rate"]["value"]
    assert default_hparams(params=1e9, n_examples=5000, objective="dpo")["training.learning_rate"]["value"] == 5e-5
    assert mid["training.lr_scheduler.warmup_steps"]["value"] == round(0.05 * mid["training.max_steps"]["value"])
