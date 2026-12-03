param([ValidateSet('auto','cpu','0')][string]$InferenceDevice = 'auto')
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$projectRoot = $PSScriptRoot
$env:YOLO_CONFIG_DIR = Join-Path $projectRoot 'backend/ultralytics-settings'
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Run setup.ps1 first.' }
$resolvedDevice = $InferenceDevice
if ($resolvedDevice -eq 'auto') {
    try {
        $probe = & $projectPython -c "import torch; print('CUDA_AVAILABLE' if torch.cuda.is_available() else 'NO_CUDA')" 2>$null
        if ($LASTEXITCODE -eq 0 -and ($probe -match 'CUDA_AVAILABLE')) {
            $resolvedDevice = '0'
        }
    } catch {
        $resolvedDevice = 'auto'
    }
}
$env:SHWD_INFERENCE_DEVICE = $resolvedDevice
$portCheck = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback,8000)
try { $portCheck.Start() } catch { throw 'Port 8000 is in use. Stop the previous backend before starting.' }
finally { $portCheck.Stop() }
$backendProcess = Start-Process -FilePath $projectPython -ArgumentList '-m','uvicorn','backend.app:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $projectRoot 'docs/backend.stdout.log') -RedirectStandardError (Join-Path $projectRoot 'docs/backend.stderr.log')
$locationPushed = $false
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 150; $attempt++) {
        if ($backendProcess.HasExited) { throw 'Backend exited. See docs/backend.stderr.log.' }
        try {
            $status = Invoke-RestMethod 'http://127.0.0.1:8000/api/health' -TimeoutSec 2
            if ($status.models) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 200 }
    }
    if (-not $ready) { throw 'Backend readiness timed out. See docs/backend.stderr.log.' }
    Write-Host 'Open http://127.0.0.1:5173 . Press Ctrl+C to stop.'
    Push-Location (Join-Path $projectRoot 'frontend')
    $locationPushed = $true
    npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
    if ($LASTEXITCODE -ne 0) { throw 'Frontend failed to start. Check whether port 5173 is in use.' }
} finally {
    if ($locationPushed) { Pop-Location }
    if (-not $backendProcess.HasExited) { taskkill.exe /PID $backendProcess.Id /T /F | Out-Null }
}
