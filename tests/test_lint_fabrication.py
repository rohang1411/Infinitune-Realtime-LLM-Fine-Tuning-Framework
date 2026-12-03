"""A deliberately bad file must fail the fabrication lint (WP-0.3 acceptance)."""

import json
from pathlib import Path

from tools.lint_fabrication import scan

ROOT = Path(__file__).resolve().parents[1]


def _tree(tmp_path, body):
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "bad.py").write_text(body, encoding="utf-8")
    return tmp_path


def test_repository_is_clean():
    assert scan(ROOT) == []


def test_each_historical_fabrication_pattern_is_caught(tmp_path):
    bad = '''
import numpy as np
rng = np.random.default_rng(0)
def run():
    try:
        load()
    except Exception:
        pass
    acc = float(rng.normal(0.826, 0.005))
    correct_needed = int(round(0.8265 * 4000))
    label = "Sample evaluation movie review text"
'''
    rules = {f.rule for f in scan(_tree(tmp_path, bad))}
    assert {"F-SILENT-EXCEPT", "F-RANDOM-RESULT", "F-RESULT-CONSTANT", "F-SYNTHETIC-STRING", "F-ACC-TARGET"} <= rules


def test_bootstrap_resampling_is_not_flagged(tmp_path):
    ok = "import numpy as np\nrng = np.random.default_rng(0)\nidx = rng.integers(0, 10, size=10)\n"
    assert scan(_tree(tmp_path, ok)) == []


def test_allowlist_needs_a_reason(tmp_path):
    root = _tree(tmp_path, "try:\n    x()\nexcept Exception:\n    pass\n")
    (root / "tools").mkdir()
    entry = {"rule": "F-SILENT-EXCEPT", "path": "benchmarks/bad.py", "contains": "except Exception:"}
    (root / "tools" / "fabrication_allowlist.json").write_text(json.dumps([entry]), encoding="utf-8")
    assert len(scan(root)) == 1                      # no reason -> still a finding
    entry["reason"] = "optional probe"
    (root / "tools" / "fabrication_allowlist.json").write_text(json.dumps([entry]), encoding="utf-8")
    assert scan(root) == []
