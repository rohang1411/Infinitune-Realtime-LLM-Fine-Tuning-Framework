"""The results page (/results): policy and token, no inline code or innerHTML, the router, and the one-file export."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.static_export import render_static

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "infinitune" / "service" / "static"
PAGE = "results.html"


def scripts():
    return re.findall(r'<script src="/static/([\w.-]+)"></script>', (STATIC / PAGE).read_text(encoding="utf-8"))


def test_no_inline_code_and_no_innerhtml():
    html = (STATIC / PAGE).read_text(encoding="utf-8")
    assert not re.search(r"<script(?![^>]*\bsrc=)", html) and " style=" not in html and not re.search(r"\son\w+=", html)
    for name in scripts():
        code = (STATIC / name).read_text(encoding="utf-8")
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert bad not in code, (name, bad)


def test_page_is_served_with_the_token_and_the_policy(tmp_path):
    testclient = pytest.importorskip("fastapi.testclient")
    from infinitune.service.app import create_app
    client = testclient.TestClient(create_app(tmp_path, token="t", allowed_hosts=["testserver"], results_dirs=[str(REPO / "reports")]))
    assert client.get("/results?token=wrong").status_code == 401
    res = client.get("/results?token=t", follow_redirects=False)
    assert res.status_code == 303 and res.headers["location"] == "/results"
    old = client.get("/results-next?token=t", follow_redirects=False)        # the address it had while it was built
    assert old.status_code == 303 and old.headers["location"] == "/results?token=t"
    page = client.get("/results")
    assert page.status_code == 200 and page.headers["Content-Security-Policy"].startswith("default-src 'self'")
    for name in scripts() + ["results.css", "inter-latin.woff2", "inter-LICENSE.txt"]:
        assert client.get("/static/" + name).status_code == 200, name


def test_one_file_export_carries_everything(tmp_path):
    html = render_static(build_bundle([str(REPO / "reports" / "ledger")]))
    assert 'src="/static/' not in html and 'href="/static/' not in html
    assert "data:font/woff2;base64," in html and 'url("inter-latin.woff2")' not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_scripts_parse():
    for name in scripts():
        subprocess.run(["node", "--check", str(STATIC / name)], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_addresses_round_trip_and_formatters(tmp_path):
    script = tmp_path / "router_test.js"
    script.write_text(r"""
const assert = require('assert');
require(process.argv[2]);
const I = globalThis.ITR;
for (const hash of ['#/overview', '#/tests/imdb', '#/tests/all?mode=advanced', '#/tests/imdb?mode=advanced&c=default,lora_r%3D64&base=default',
                    '#/tests/gsm8k?row=595&group=fixed&run=abc', '#/next', '#/data?tab=files']) {
  const s = I.parse(hash);
  assert.strictEqual(I.format(s), hash, hash);
  assert.deepStrictEqual(I.parse(I.format(s)), s);
}
assert.deepStrictEqual(I.parse('#/tests/imdb?c=a%2Cb,c').c, ['a,b', 'c']);
assert.strictEqual(I.parse('#/nonsense?mode=x&zzz=1').place, 'overview');
assert.strictEqual(I.parse('#/nonsense?mode=x').mode, 'quick');
for (const old of ['#story', '#runs', '#explore', '#sources']) assert.strictEqual(I.parse(old).place, 'overview', old);   // bookmarks of the old page
assert.strictEqual(I.parse('#/overview', 'advanced').mode, 'advanced');
assert.strictEqual(I.parse('#/overview?mode=quick', 'advanced').mode, 'quick');
assert.strictEqual(I.parse('#/tests').id, 'imdb');
assert.doesNotThrow(() => I.parse('#/tests/%E0%A4?row=%'));
assert.strictEqual(I.fmt(0.9177, 'percent'), '91.8%');
assert.strictEqual(I.fmt(null, 'percent'), 'not measured');
assert.strictEqual(I.fmtDiff(-0.021, 'percent'), '\u22122.1');
assert.strictEqual(I.fmtDiff(-0.0002, 'percent'), '\u22120.02');
assert.strictEqual(I.fmtDiff(0.012, 'dec3'), '+0.012');
""", encoding="utf-8")
    subprocess.run(["node", str(script), str(STATIC / "results-core.js")], check=True)
