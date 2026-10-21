param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv\Scripts\python.exe')) { python -m venv .venv }
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Cpu) { $torchIndex = 'https://download.pytorch.org/whl/cpu' }
else { $torchIndex = 'https://download.pytorch.org/whl/cu128' }
& $projectPython -m pip install torch torchvision --index-url $torchIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $projectPython -m pip install -r backend/requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Python dependencies installation failed' }
& $projectPython -m pip freeze | Set-Content backend/installed-packages.txt
Push-Location frontend
try { npm.cmd ci; if ($LASTEXITCODE -ne 0) { throw 'Frontend installation failed' } }
finally { Pop-Location }
& $projectPython scripts/prepare_dataset.py
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed' }
