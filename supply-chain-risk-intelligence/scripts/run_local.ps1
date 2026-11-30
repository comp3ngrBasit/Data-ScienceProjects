# SCRIP local runner for Windows (PowerShell). Usage:  .\scripts\run_local.ps1  [-Live] [-Retrain] [-Port 8000]
param([switch]$Live, [switch]$Retrain, [int]$Port = 8000)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = (Get-Command python -ErrorAction SilentlyContinue)
if (-not $py) { throw "Python 3.11-3.13 is required (https://www.python.org/downloads/). Tick 'Add python.exe to PATH'." }
if (-not (Test-Path ".venv")) {
  Write-Host "Creating virtual environment..." -ForegroundColor Cyan
  python -m venv .venv
  & .\.venv\Scripts\python.exe -m pip install --upgrade pip
  & .\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  & .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
}
$env:PYTHONPATH = "$Root\backend"
Set-Location "$Root\backend"
$cli = "..\.venv\Scripts\python.exe"
if (-not (Test-Path "$Root\data\scrip.db") -or $Retrain) {
  Write-Host "Loading shipped real data snapshots into SQLite..." -ForegroundColor Cyan
  & $cli -m scrip.pipelines.cli ingest --offline
  if ($Retrain) { & $cli -m scrip.pipelines.cli features; & $cli -m scrip.pipelines.cli train }
  & $cli -m scrip.pipelines.cli seed
}
if ($Live) {
  Write-Host "Pulling live World Bank / NOAA / GDELT / Comtrade data..." -ForegroundColor Cyan
  foreach ($s in "worldbank","noaa","gdelt","comtrade") { & $cli -m scrip.pipelines.cli ingest --source $s }
  & $cli -m scrip.pipelines.cli seed
}
Write-Host "SCRIP running at http://localhost:$Port  (API docs: http://localhost:$Port/docs)" -ForegroundColor Green
& $cli -m uvicorn scrip.api.main:app --host 127.0.0.1 --port $Port
