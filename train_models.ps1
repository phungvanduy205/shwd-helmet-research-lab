param(
    [int]$Epochs = 100,
    [int]$Batch = 8,
    [int]$Workers = 4,
    [string]$Device = '0',
    [string]$RunPrefix = ('shwd_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [switch]$IncludeTest
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
Set-Location $PSScriptRoot
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot 'backend/ultralytics-settings'
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Epochs -lt 1 -or $Batch -lt 1) { throw 'Epochs and Batch must be positive.' }
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run setup.ps1 first.' }
# The training and evaluation scripts resolve the audited catalog selected by
# the backend and record its manifest hash; avoid silently preparing the stale
# legacy 7,542-image catalog here.
# IncludeTest is retained for compatibility; this finalized workflow evaluates the held-out test set.
& $projectPython -X utf8 scripts/full_workflow.py --prefix $RunPrefix --epochs $Epochs --batch $Batch --workers $Workers --device $Device
if ($LASTEXITCODE -ne 0) { throw 'Experiment workflow failed. Inspect runs/workflow.json; checkpoints are preserved.' }
Write-Host 'Completed: both models, train/val/test metrics, error analysis, report and actual prediction checks.'
