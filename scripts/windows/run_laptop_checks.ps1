# Tests for Rohan's Windows laptop (CPU only; its integrated GPU is not used). Run from the repo root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\run_laptop_checks.ps1      (about 30 to 45 min)
# Send back the zip it prints at the end. Nothing here is a result until that zip is read.
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..\..")
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$out = "laptop_results_$($env:COMPUTERNAME)_$stamp"
New-Item -ItemType Directory -Force -Path $out | Out-Null
if (-not (Test-Path .venv-win)) { py -3.12 -m venv .venv-win; if ($LASTEXITCODE -ne 0) { python -m venv .venv-win } }
& .\.venv-win\Scripts\Activate.ps1
python -m pip install -q --upgrade pip
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q -e ".[train,eval,kafka,dev]" scikit-learn

Write-Host "=== 1. Machine report"
python -m infinitune.cli doctor --json *> "$out\doctor.json"

Write-Host "=== 2. Test 2a: TF-IDF + logistic regression on the same IMDb rows as the tuned run"
python -m infinitune.credibility.baselines --out "$out\credibility\baselines" 2>&1 | Tee-Object -FilePath "$out\baselines.log"

Write-Host "=== 3. Test 7: fit checker accuracy on this CPU (10 short probes)"
python -m infinitune.credibility.fit_accuracy --out "$out\credibility\fit_accuracy" --device-class cpu 2>&1 | Tee-Object -FilePath "$out\fit_accuracy.log"

python -m infinitune.cli bench ingest "$out\credibility" --ledger-dir "$out\ledger" --results-md "$out\RESULTS.md" --label "Windows laptop" *> "$out\ingest.log"
Compress-Archive -Path $out -DestinationPath "$out.zip" -Force
Write-Host "Done. Send back: $(Resolve-Path "$out.zip")"
