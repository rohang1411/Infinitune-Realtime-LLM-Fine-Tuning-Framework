#!/usr/bin/env bash
# Tests that run on Rohan's own Apple-silicon Macs (M4 Air / M4 Pro, 24 GB), no Colab credits needed.
# Run from the repo root:   bash scripts/mac/run_mac_checks.sh            (about 1 to 1.5 h)
#                           GATE_CURVE=1 bash scripts/mac/run_mac_checks.sh   (adds test 4, the gate curve: several more hours)
# Send back the zip it prints at the end. Nothing here is a result until that zip is read; a step that fails says so in its own log.
set -u
cd "$(dirname "$0")/../.."
HOST="$(scutil --get ComputerName 2>/dev/null | tr ' ' '-' || hostname)"
OUT="mac_results_${HOST}_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ needed (brew install python@3.12)"' || exit 1

if [ ! -d .venv-mac ]; then
  "$PY" -m venv .venv-mac
fi
. .venv-mac/bin/activate
pip install -q --upgrade pip
# torch 2.16.0 broke MPS training on GitHub's macOS runners (2026-12-17); 2.15 is the version the project was tested with. Set TORCH_SPEC="torch" to try the newest.
pip install -q "${TORCH_SPEC:-torch<2.16}" 2>&1 | tail -2
pip install -q -e ".[train,eval,kafka,dev]" scikit-learn 2>&1 | tail -2
python -c "import torch; print('torch', torch.__version__, '| MPS available:', torch.backends.mps.is_available())" | tee "$OUT/env.txt"

step() { echo; echo "=== $1"; }

step "1. Machine report (what the fit checker sees)"
python -m infinitune.cli doctor --json > "$OUT/doctor.json" 2> "$OUT/doctor.log" || python -m infinitune.cli doctor > "$OUT/doctor.txt" 2>&1

step "2. Test 7: fit checker accuracy on this Mac (10 short probes, Apple GPU memory sampled)"
python -m infinitune.credibility.fit_accuracy --out "$OUT/credibility/fit_accuracy" 2>&1 | tee "$OUT/fit_accuracy.log"

step "3. Test 7: same seed on MPS as the T4 run (IMDb, DistilGPT-2; T4 seed 42 scored 0.919)"
python -m infinitune.cli bench run imdb-distilgpt2 --seed 42 --device mps --root "$OUT/bench_root" 2>&1 | tee "$OUT/imdb_mps.log"

step "4. Test 2a: TF-IDF baseline on the same IMDb rows (CPU, minutes)"
python -m infinitune.credibility.baselines --out "$OUT/credibility/baselines" 2>&1 | tee "$OUT/baselines.log"

if [ "${GATE_CURVE:-0}" = "1" ]; then
  step "5. Test 4: gate operating curve (IMDb + Yelp; long)"
  python -m infinitune.credibility.gate_curve --out "$OUT/credibility/gate_curve" --device mps 2>&1 | tee "$OUT/gate_curve.log"
fi

step "Collect"
python -m infinitune.cli bench ingest "$OUT/credibility" --ledger-dir "$OUT/ledger" --results-md "$OUT/RESULTS.md" --label "Mac $HOST" > "$OUT/ingest.log" 2>&1 || true
rm -rf "$OUT/bench_root/models" "$OUT/bench_root/cache" 2>/dev/null
zip -qr "$OUT.zip" "$OUT" -x '*.safetensors' -x '*.bin' -x '*.pt'
echo
echo "Done. Send back: $(pwd)/$OUT.zip"
