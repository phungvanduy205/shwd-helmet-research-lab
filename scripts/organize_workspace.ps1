param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not (Test-Path -LiteralPath (Join-Path $workspace '.git'))) { throw 'Not a project root' }
$archive = [IO.Path]::GetFullPath((Join-Path $workspace 'Archive/2026-11-11'))
if (-not $archive.StartsWith($workspace + [IO.Path]::DirectorySeparatorChar)) { throw 'Archive outside project' }
if ($Apply -and (Test-Path -LiteralPath $archive)) { throw 'Archive already exists; refusing to overwrite' }

$tracked = @(& git -C $workspace ls-files)
if ($LASTEXITCODE -ne 0) { throw 'Cannot determine tracked files' }
$codeFiles = @(
    foreach ($folder in 'backend', 'scripts', 'frontend/src', 'frontend/scripts', '.github') {
        Get-ChildItem -LiteralPath (Join-Path $workspace $folder) -Recurse -File |
            Where-Object { $_.Extension -in '.py', '.ps1', '.ts', '.tsx', '.js', '.cjs', '.yaml', '.yml' -and $_.FullName -ne $PSCommandPath -and $_.FullName -notmatch '[\\/]models[\\/]|[\\/]__pycache__[\\/]' }
    }
    foreach ($name in 'start.ps1', 'setup.ps1', 'train_models.ps1') { Get-Item -LiteralPath (Join-Path $workspace $name) }
)
$runtimeText = ($codeFiles | ForEach-Object { [IO.File]::ReadAllText($_.FullName) }) -join "`n"
$plan = @()
$skipped = @()
foreach ($file in Get-ChildItem -LiteralPath $workspace -File) {
    $category = if ($file.Name -like 'tmp_gemini_*') { 'Prompts' }
        elseif ($file.Name -like 'tmp_*') { 'Temp' }
        elseif ($file.Name -like 'camera-*.png' -or $file.Name -like 'ui-*.png') { 'Screenshots' }
        else { $null }
    if (-not $category) { continue }
    if ($file.Name -in $tracked -or $runtimeText.Contains($file.Name)) {
        $skipped += $file.Name
        continue
    }
    $destination = [IO.Path]::GetFullPath((Join-Path $archive "$category/$($file.Name)"))
    if ($file.LinkType -or -not $destination.StartsWith($archive + [IO.Path]::DirectorySeparatorChar)) { throw 'Unsafe archive path' }
    $plan += [pscustomobject]@{
        Original = $file.Name
        Archived = $destination.Substring($workspace.Length + 1).Replace('\', '/')
        Bytes = $file.Length
        Sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$report = [ordered]@{ Mode = $(if ($Apply) { 'Applied' } else { 'Plan' }); Files = $plan; SkippedReferencedOrTracked = $skipped }
if ($Apply) {
    New-Item -ItemType Directory -Path $archive | Out-Null
    $manifest = Join-Path $archive 'manifest.json'
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifest -Encoding utf8
    foreach ($entry in $plan) {
        $from = Join-Path $workspace $entry.Original
        $to = Join-Path $workspace $entry.Archived
        if ((Get-FileHash -LiteralPath $from -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Sha256) { throw "File changed: $from" }
        New-Item -ItemType Directory -Path (Split-Path -Parent $to) -Force | Out-Null
        Move-Item -LiteralPath $from -Destination $to
        if ((Get-FileHash -LiteralPath $to -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Sha256) { throw "Archive verification failed: $to" }
    }
}
$report | ConvertTo-Json -Depth 6
