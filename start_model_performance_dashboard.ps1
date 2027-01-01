# AgriFusion Model Performance Evaluation Dashboard (v2.0) Startup Script
# Uses the verified host Python 3.14 environment with Streamlit 1.62.0 + Plotly 6.9.0.
# Original model_evaluation/app.py (v1) remains preserved untouched.

param(
    [int]$Port = 8501,
    [string]$Address = "127.0.0.1",
    [switch]$LegacyV1
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$PythonExe = "C:\Users\Pavan\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Required Python 3.14 executable not found at: $PythonExe"
}

$EntryScript = if ($LegacyV1) { "model_evaluation\app.py" } else { "model_evaluation\app_v2.py" }
if (-not (Test-Path $EntryScript)) {
    throw "Dashboard entry script not found: $EntryScript"
}

$DataJson = "AGRIFUSION_FINAL_CONSOLIDATED_RESULTS.json"
if (-not $LegacyV1 -and -not (Test-Path $DataJson)) {
    throw "Consolidated evaluation JSON missing: $DataJson. Run phase7_step6_data_builder.py first."
}

$env:PYTHONPATH = "$ProjectRoot;$ProjectRoot\services\api"
$env:AGRIFUSION_WEB_URL = if ($env:AGRIFUSION_WEB_URL) { $env:AGRIFUSION_WEB_URL } else { "http://localhost:3000" }

Write-Host "Starting AgriFusion Evaluation Dashboard ($EntryScript) at http://${Address}:${Port} ..." -ForegroundColor Green
& $PythonExe -m streamlit run $EntryScript `
    --server.port $Port `
    --server.address $Address `
    --server.headless true `
    --browser.gatherUsageStats false
