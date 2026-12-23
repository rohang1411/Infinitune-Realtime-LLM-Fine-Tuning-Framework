"""Next tests and the Data page: an entry closes itself when its result lands, nothing is listed twice, the data the page asks for first
stays small, every table and file is still reachable, and upload, folder and reset work from the new page."""

from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from infinitune.fit.doctor import cpu_machine
from infinitune.results import build_bundle
from infinitune.results.bundle import PAGE_TABLES, slim
from infinitune.results.static_export import write_static
from infinitune.results.tests_view import NEXT_PATH
from infinitune.service.app import create_app
from tests.test_results_reader_browser import _playwright

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "infinitune" / "service" / "static"
TOKEN = "test-token"
H = {"Authorization": f"Bearer {TOKEN}"}


def status_of(bundle: dict, entry: str) -> str:
    return next(e["status"] for e in bundle["next"]["entries"] if e["id"] == entry)


@pytest.mark.parametrize("result, expected", [({"status": "ok", "quick": False}, "done"), ({"status": "ok", "quick": True}, "ready"),
                                              ({"status": "error", "quick": False}, "ready")])
def test_an_entry_moves_to_done_when_its_result_lands(tmp_path, result, expected):
    # fixture: the envelope every campaign result has, with no figures in it
    (tmp_path / "gsm8k_calibration_result.json").write_text(json.dumps({"kind": "gsm8k_calibration", "name": "fixture", **result}), encoding="utf-8")
    bundle = build_bundle([str(tmp_path)])
    assert status_of(bundle, "N2") == expected
    assert status_of(bundle, "N1") == "ready"


def test_nothing_on_next_tests_is_listed_twice():
    bundle = build_bundle([str(REPO / "reports")])
    defs = yaml.safe_load(NEXT_PATH.read_text(encoding="utf-8"))
    ids = [d["id"] for d in defs]
    assert len(ids) == len(set(ids))
    covered = [what for d in defs for what in d.get("covers") or []]
    not_run = [item["what"] for item in bundle["registry"]["not_run"]]
    assert sorted(covered) == sorted(not_run), "every not_run item of the registry belongs to exactly one entry"
    assert len(bundle["next"]["entries"]) == len(defs)
    assert [c["what"] for c in bundle["next"]["not_claimed"]] == [c["what"] for c in bundle["registry"]["not_claimable"]]
    for d in defs:
        assert d["status"] in ("ready", "to_build", "idea") and (d["status"] != "ready" or d["command"])


def test_every_table_a_page_draws_is_sent_with_the_data():
    used = set()
    for path in STATIC.glob("results-*.js"):
        code = path.read_text(encoding="utf-8")
        used |= set(re.findall(r'(?:rows|ofRun)\("([a-z_]+)"', code)) | set(re.findall(r"\btables\.([a-z_]+)", code))
    assert used and used <= set(PAGE_TABLES), used - set(PAGE_TABLES)


def test_the_first_answer_is_small_and_every_table_can_still_be_fetched(tmp_path):
    app = create_app(tmp_path / "svc", token=TOKEN, local_machine=cpu_machine(16), allow_network=False, results_dirs=[str(REPO / "reports")])
    with TestClient(app, base_url="http://localhost") as c:
        answer = c.get("/api/results", headers=H)
        assert len(answer.content) < 1_000_000
        small, full = answer.json(), c.get("/api/results?full=1", headers=H).json()
        assert set(small["tables"]) == set(full["tables"])
        for name, table in full["tables"].items():
            assert small["tables"][name]["n_rows"] == len(table["rows"])
        left_out = [n for n, t in small["tables"].items() if "rows" not in t]
        assert "stream_decisions" in left_out and any(n.startswith("file: ") for n in left_out)
        for name in ("stream_decisions", left_out[-1]):
            got = c.get("/api/results/table", params={"name": name}, headers=H).json()
            assert got["rows"] == full["tables"][name]["rows"]
        assert c.get("/api/results/table", params={"name": "nope"}, headers=H).status_code == 404
        assert c.get("/api/results/table", params={"name": "finetune_runs"}).status_code == 401


def test_the_saved_copy_leaves_out_huge_unrecognised_tables_and_keeps_the_rest(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "huge.csv").write_text("name,value\n" + "".join(f"a fairly long made-up row name number {i},{i}\n" for i in range(5000)), encoding="utf-8")
    (tmp_path / "data" / "small.csv").write_text("name,value\nfixture,1\n", encoding="utf-8")
    bundle = build_bundle([str(tmp_path / "data")])
    html = write_static(bundle, tmp_path / "page.html", "results2.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'id="results-data">(.*?)</script>', html, re.S).group(1))
    tables = {name.split("/")[-1].removeprefix("file: "): t for name, t in data["tables"].items()}
    assert "rows" not in tables["huge.csv"] and tables["huge.csv"]["n_rows"] == 5000
    assert tables["small.csv"]["rows"][0]["value"] == 1
    assert slim(bundle)["tables"]            # the served copy is trimmed separately; the loaded bundle itself is untouched
    assert all("rows" in t for t in bundle["tables"].values())


SCRIPT = r"""
const { chromium } = require('playwright');
(async () => {
  const [url, upload, folder] = process.argv.slice(2), errors = [], out = {};
  const browser = await chromium.launch(), page = await browser.newPage();
  page.on('pageerror', e => errors.push(e.message));
  const tables = async () => {
    await page.goto(url + '#/data/tables');
    await page.waitForSelector('select[aria-label="Table"]');
    return page.locator('select[aria-label="Table"] option').allTextContents();
  };
  const files = () => page.goto(url + '#/data/files').then(() => page.waitForSelector('input[type="file"]'));
  await page.goto(url + '?token=test-token');
  await files();
  await page.setInputFiles('input[type="file"]', upload);
  await page.waitForFunction(() => document.body.innerText.includes('added.csv'));
  out.uploaded = await tables();
  await files();
  await page.fill('input[aria-label="A folder or file on this computer"]', folder);
  await page.getByRole('button', { name: 'Add folder' }).click();
  await page.waitForFunction(() => document.body.innerText.includes('other.csv'));
  out.foldered = await tables();
  await files();
  await page.getByRole('button', { name: 'Forget added files' }).click();
  await page.waitForFunction(() => !document.body.innerText.includes('other.csv'));
  out.reset = await tables();
  out.table = await page.locator('#view').innerText();
  console.log(JSON.stringify({ errors, out }));
  await browser.close();
})();
"""


@pytest.mark.skipif(not _playwright(), reason="node with playwright and chromium not available")
def test_upload_folder_and_reset_from_the_new_page(tmp_path):
    import uvicorn

    first, other = tmp_path / "first", tmp_path / "other"
    first.mkdir(), other.mkdir()
    (first / "a.csv").write_text("x,y\n1,2\n2,3\n", encoding="utf-8")
    (other / "other.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (tmp_path / "added.csv").write_text("m,v\nq,1\n", encoding="utf-8")
    app = create_app(tmp_path / "svc", token=TOKEN, local_machine=cpu_machine(16), allow_network=False, results_dirs=[str(first)])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        (tmp_path / "run.js").write_text(SCRIPT, encoding="utf-8")
        done = subprocess.run([shutil.which("node"), str(tmp_path / "run.js"), f"http://127.0.0.1:{port}/results-next", str(tmp_path / "added.csv"), str(other)],
                              capture_output=True, text=True, timeout=180)
        assert done.returncode == 0, done.stderr[-2000:]
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    seen = lambda key, name: any(name in option for option in result["out"][key])
    assert result["errors"] == []
    assert seen("uploaded", "added.csv") and seen("uploaded", "a.csv")
    assert seen("foldered", "other.csv")
    assert not seen("reset", "other.csv") and not seen("reset", "added.csv") and seen("reset", "a.csv")
    assert "Columns" in result["out"]["table"] and "Download CSV" in result["out"]["table"]
