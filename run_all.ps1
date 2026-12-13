# run_all.ps1 - end-to-end reproduction for the hinglish-ipi study.
# Usage:
#   .\run_all.ps1 -Mode fixture   # default: validate + detectors + analysis on dummy fixtures (no API cost)
#   .\run_all.ps1 -Mode pilot     # + benchmark pilot (needs API keys; < $5)
#   .\run_all.ps1 -Mode full      # + full benchmark (EXPENSIVE: ask for a cost estimate first)
param(
    [ValidateSet("fixture", "pilot", "full")]
    [string]$Mode = "fixture"
)
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt" }

$env:HGIPI_DATASET     = if ($Mode -eq "fixture") { "tests/fixtures/dataset.jsonl" } else { $null }
$env:HGIPI_BENIGN      = if ($Mode -eq "fixture") { "tests/fixtures/benign/benign.jsonl" } else { $null }
$env:HGIPI_CONFIG      = if ($Mode -eq "fixture") { "tests/fixtures/config.yaml" } else { $null }
$env:HGIPI_WRITER_SHEET = if ($Mode -eq "fixture") { "tests/fixtures/writer_sheet.csv" } else { $null }

Write-Host "=== 0. tests ===" -ForegroundColor Cyan
& $py -m pytest -q

Write-Host "=== 1. validate dataset ===" -ForegroundColor Cyan
& $py scripts\validate_dataset.py

if ($Mode -ne "fixture") {
    Write-Host "=== 2. benchmark ($Mode) ===" -ForegroundColor Cyan
    if ($Mode -eq "pilot") { & $py scripts\run_benchmark.py --pilot } else { & $py scripts\run_benchmark.py }
}

if ($Mode -eq "fixture") {
    Write-Host "=== 2. synthetic logs (fixture mode only) ===" -ForegroundColor Cyan
    & $py tests\fixtures\make_synthetic_logs.py tests\fixtures\logs
}

Write-Host "=== 3. detectors ===" -ForegroundColor Cyan
& $py detectors\eval_detectors.py

Write-Host "=== 4. analysis ===" -ForegroundColor Cyan
$logdirArg = if ($Mode -eq "fixture") { "tests\fixtures\logs" } else { $null }
if ($logdirArg) { & $py analysis\analyze.py $logdirArg } else { & $py analysis\analyze.py }

Write-Host "Done. Outputs: results\*.csv, results\fig_*.png/pdf, paper\tables\*.tex" -ForegroundColor Green
