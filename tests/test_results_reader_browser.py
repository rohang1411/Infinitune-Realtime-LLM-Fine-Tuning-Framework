"""The answer reader in a real browser: a saved answer holding markup appears as text, and a closed section draws nothing.

Needs node with Playwright and a Chromium it can launch; skipped where there is none."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.rows import RowStore
from infinitune.results.static_export import write_static

REPO = Path(__file__).resolve().parents[1]
ATTACK = '<img src=x onerror="window.pwned=1">positive'

SCRIPT = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage(), errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('dialog', d => { errors.push('dialog'); d.dismiss(); });
  const url = require('url').pathToFileURL(process.argv[2]).href;
  await page.goto(url + '#/tests/all?mode=advanced');
  await page.waitForSelector('.block');
  const closed = await page.locator('.ex, .cm, .chips').count();
  await page.goto(url + '#/tests/imdb?mode=advanced&group=broken');
  await page.waitForSelector('#sec-answers .ex');
  console.log(JSON.stringify({ closed, errors, text: await page.locator('#sec-answers').innerText(),
    images: await page.locator('img').count(), pwned: await page.evaluate(() => window.pwned || 0) }));
  await browser.close();
})();
"""


def _playwright() -> bool:
    if shutil.which("node") is None:
        return False
    probe = "require('playwright').chromium.launch().then(b => b.close()).catch(() => process.exit(1))"
    try:
        return subprocess.run(["node", "-e", probe], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _playwright(), reason="node with playwright and chromium not available")
def test_markup_in_an_answer_is_shown_as_text(tmp_path):
    shutil.copytree(REPO / "reports" / "ledger", tmp_path / "data" / "ledger")
    for path in (tmp_path / "data").rglob("predictions.jsonl"):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        if "label" not in rows[0]["reference"]:
            continue
        for row in rows:
            row["tuned"]["output_cut"] = ATTACK
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    files: dict = {}
    bundle = build_bundle([str(tmp_path / "data")], row_files=files)
    bundle["rows"] = RowStore(bundle["tests"], files).offline()
    write_static(bundle, tmp_path / "page.html", "results2.html")
    (tmp_path / "run.js").write_text(SCRIPT, encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(tmp_path / "run.js"), str(tmp_path / "page.html")], check=True, capture_output=True, text=True, timeout=120).stdout)

    assert ATTACK in out["text"] and out["images"] == 0 and out["pwned"] == 0 and not out["errors"]
    assert out["closed"] == 0
