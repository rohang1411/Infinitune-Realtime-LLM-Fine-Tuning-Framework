"""Checks every model_catalog entry against the model's real config.json on the Hugging Face Hub (plan WP-3.2).

Needs the network; skipped (not failed) when the Hub is unreachable. Gated repos the token cannot open are reported as
UNVERIFIED in the skip reason rather than silently passing: an entry nobody has checked is not a verified entry.
"""

import json

import pytest

from infinitune.catalog import load_catalog
from infinitune.fit.estimator import arch_from_catalog, arch_from_hf_config

hub = pytest.importorskip("huggingface_hub")

FIELDS = ("L", "h", "heads", "kv_heads", "inter", "vocab", "tied")


@pytest.mark.parametrize("name", list(load_catalog("model_catalog")["models"]))
def test_catalog_entry_matches_hub_config(name):
    try:
        path = hub.hf_hub_download(name, "config.json")
    except Exception as exc:                                    # noqa: BLE001 - offline, gated, or removed: say which, do not pass silently
        pytest.skip(f"UNVERIFIED {name}: {type(exc).__name__}")
    real = arch_from_hf_config(json.load(open(path, encoding="utf-8")), name)
    cat = arch_from_catalog(name)
    wrong = {f: (getattr(cat, f), getattr(real, f)) for f in FIELDS if getattr(cat, f) != getattr(real, f)}
    assert not wrong, f"{name}: catalog vs Hub config differ: {wrong}"
    assert abs(real.derived_params() - cat.params) / cat.params < 0.02       # shape-derived count ignores biases and learned positions (gpt2 family)
