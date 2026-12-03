"""Fabrication lint (WP-0.3): fail the build when code can write a number it did not measure.

It scans ``benchmarks/`` and ``infinitune/`` (never ``tests/``) for patterns that previously produced
made-up results. A hit must be fixed or listed in ``tools/fabrication_allowlist.json`` with a reason
that a reviewer can check. Run:  python tools/lint_fabrication.py [--root PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("benchmarks", "infinitune")

RULES = [
    ("F-SILENT-EXCEPT", re.compile(r"except\s+(?:Exception|BaseException)?\s*(?:as\s+\w+)?\s*:\s*\n\s*pass\b"),
     "a broad exception is swallowed; record status=error with the reason instead"),
    ("F-RANDOM-RESULT", re.compile(r"\b(?:rng|np\.random|numpy\.random|random)\.(?:normal|uniform|exponential|gauss|rand|randn|beta|binomial)\s*\("),
     "random draws must not stand in for measurements"),
    ("F-RESULT-CONSTANT", re.compile(r"\b0\.(?:8265|6894|7902|8637|8988)\b|\b3306\b"),
     "a previously reported result is hard-coded"),
    ("F-SYNTHETIC-STRING", re.compile(r"(?i)sample evaluation movie|synthetic predictions|verified consistent predictions|fabricated (?:result|prediction|number|demonstration)"),
     "synthetic evaluation data is named in code"),
    ("F-ACC-TARGET", re.compile(r"\bacc_target\b|\bcorrect_needed\b"),
     "predictions are being built to hit a target accuracy"),
]


@dataclass
class Finding:
    rule: str
    path: str
    line: int
    text: str
    why: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.why}: {self.text.strip()[:100]}"


def _allowed(allow: List[dict], rule: str, rel: str, text: str) -> bool:
    for entry in allow:
        if entry.get("rule") == rule and entry.get("path") == rel and entry.get("contains", "") in text and entry.get("reason"):
            return True
    return False


def scan(root: Path = ROOT) -> List[Finding]:
    allow_path = Path(root) / "tools" / "fabrication_allowlist.json"
    allow = json.loads(allow_path.read_text(encoding="utf-8")) if allow_path.exists() else []
    findings: List[Finding] = []
    for d in SCAN_DIRS:
        base = Path(root) / d
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            src = path.read_text(encoding="utf-8", errors="replace")
            lines = src.splitlines()
            for rule, rx, why in RULES:
                for m in rx.finditer(src):
                    line_no = src.count("\n", 0, m.start()) + 1
                    text = lines[line_no - 1] if line_no - 1 < len(lines) else m.group(0)
                    if _allowed(allow, rule, rel, text) or _allowed(allow, rule, rel, m.group(0)):
                        continue
                    findings.append(Finding(rule, rel, line_no, text, why))
    return findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    findings = scan(args.root)
    for f in findings:
        print(f)
    if findings:
        print(f"\n{len(findings)} fabrication-pattern finding(s). Fix them or justify them in tools/fabrication_allowlist.json.")
        return 1
    print("fabrication lint: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
