"""The stream, safety check, delivery and speed pages show the same figures as the registry facts the old page shows,
leave trial runs out of delivery, and print each registered prediction exactly as written."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.static_export import write_static
from tests.test_results_reader_browser import _playwright

REPO = Path(__file__).resolve().parents[1]
STREAM = REPO / "reports" / "studies" / "gate-stream-huffpost-v1"


@pytest.fixture(scope="module")
def bundle():
    return build_bundle([str(REPO / "reports")])


def registered() -> dict:
    out = {}
    for run in ("main_run", "confirm_v2"):
        data = json.loads((STREAM / run / "results" / "results.json").read_text(encoding="utf-8"))
        for hid, hyp in data["hypotheses"].items():
            if hyp.get("criterion"):
                out[hid] = hyp["criterion"]
    return out


def test_registered_wording_is_unchanged(bundle):
    wording = registered()
    rows = bundle["tables"]["stream_hypotheses"]["rows"]
    assert sorted(wording) == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert {r["id"]: r["criterion"] for r in rows} == wording
    stream = next(t for t in bundle["tests"] if t["id"] == "stream")
    assert sorted(stream["text"]["predictions"]) == sorted(wording)


def test_response_times_cover_every_logged_answer_and_mark_trial_runs(bundle):
    rows = {r["run"]: r for r in bundle["tables"]["live_latency"]["rows"]}
    facts = bundle["facts"]
    real = rows["kafka_run"]
    assert real["n"] == facts["kafka_answers"]["value"] == 2105
    assert real["p50"] <= real["p95"] <= real["p99"] <= max(real["values"])
    assert len(real["values"]) <= real["n"]
    assert rows["kafka_smoke"]["evidence"] == "toy"


PAGES = {"stream": ["decisions", "predictions", "forgetting"], "gate": ["every-decision", "margin", "repeats"],
         "delivery": ["checks", "response"], "speed": ["faster"]}

SCRIPT = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage(), errors = [], out = {};
  page.on('pageerror', e => errors.push(e.message));
  const url = require('url').pathToFileURL(process.argv[2]).href, pages = JSON.parse(process.argv[3]);
  for (const [test, sections] of Object.entries(pages)) {
    await page.goto(url + '#/tests/' + test + '?mode=advanced');
    await page.waitForSelector('#sec-' + sections[0]);
    // charts are drawn after layout, so wait for every visible one before reading its labels
    await page.waitForFunction(() => [...document.querySelectorAll('.plot')].every(p => !p.clientWidth || p.childElementCount));
    out[test] = { all: await page.locator('body').innerText() };
    if (test === 'stream') out[test].bands = await page.locator('#sec-accuracy figure').first().locator('rect.band').count();
    for (const id of sections) out[test][id] = await page.locator('#sec-' + id).innerText();
    if (test === 'stream') out[test].registered = await page.locator('.registered').allTextContents();
  }
  console.log(JSON.stringify({ errors, out }));
  await browser.close();
})();
"""


def kofn(fact: dict) -> str:
    return f"{fact['k']:,} of {fact['n']:,}"


def span(fact: dict) -> str:
    return f"{fact['lo'] * 100:.1f}% to {fact['hi'] * 100:.1f}%"


@pytest.mark.skipif(not _playwright(), reason="node with playwright and chromium not available")
def test_pages_show_the_same_figures_as_the_old_page(bundle, tmp_path):
    target = tmp_path / "next.html"
    write_static(bundle, target)
    result = subprocess.run(["node", "-", str(target), json.dumps(PAGES)], input=SCRIPT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr[-2000:]
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen["errors"] == []
    page, facts = seen["out"], bundle["facts"]

    windows = [r for r in bundle["tables"]["stream_windows"]["rows"] if r["run"] == "main_run" and r["seed"] == 42]
    assert page["stream"]["bands"] == len(windows) == 3       # shading is the injected damage, not the wider rollback spans
    decisions = page["stream"]["decisions"]
    for name in ("stream_harm_gated", "stream_harm_nogate", "stream_good_refused"):
        assert kofn(facts[name]) in decisions, name
    for name in ("stream_served_A", "stream_served_C", "stream_served_D"):
        assert span(facts[name]) in decisions, name
    assert page["stream"]["registered"] == [registered()[k] for k in sorted(registered())]

    for name in ("gate_clean", "gate_flip10"):
        assert kofn(facts[name]) in page["gate"]["repeats"] + page["gate"]["all"], name

    delivery = page["delivery"]["all"]
    assert kofn(facts["kafka_checks"]) in delivery and kofn(facts["kafka_decisions"]) in delivery
    assert f"{int(facts['kafka_answers']['value']):,}" in page["delivery"]["response"]
    toy = next(r for r in bundle["tables"]["live_latency"]["rows"] if r["evidence"] == "toy")
    assert str(toy["n"]) not in delivery            # the trial run on made-up data is not counted

    faster = page["speed"]["faster"]
    for name in ("speed_asrun", "speed_adopted"):
        assert f"{facts[name]['value']:.2f}" in faster, name
    assert f"{facts['speed_gain']['value']:.1f}" in faster
