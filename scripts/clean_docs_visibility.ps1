param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$docs = Join-Path $workspace 'docs'
$archive = Join-Path $workspace 'Archive/2026-11-12/Docs'
$manifestPath = Join-Path $workspace 'Archive/2026-11-12/docs-cleanup-manifest.json'
$reportPath = Join-Path $workspace 'docs/reports/docs-cleanup-20261112.md'

$keepDirs = @('reports','model-quality','supplemental-data-research')
$keepFiles = @(
    'agency-task-contract.md', 'claude-camera-brief.md', 'dataset-audit.json',
    'full-workflow-final.log', 'full-workflow.log', 'gpu-check.json',
    'jpeg-repairs.json', 'phan-viec-trieu-tien-dat.md', 'project-file-map-20261111.md',
    'training-yolov8n-full.log'
)

$plans = @()
$skipped = @()
$moved = @()
foreach ($item in Get-ChildItem -LiteralPath $docs -Force) {
    if ($item.Name -in $keepDirs -or $item.Name -in $keepFiles -or $item.Name -eq 'README.md') { continue }
    $category = if ($item.PSIsContainer) { 'Folders' } else { 'Files' }
    $destination = Join-Path $archive "$category/$($item.Name)"
    if (Test-Path -LiteralPath $destination) { throw "Archive destination already exists: $destination" }
    $hash = $null
    if (-not $item.PSIsContainer) {
        try { $hash = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() }
        catch { $skipped += [pscustomobject]@{ Name=$item.Name; Reason='File is locked or unavailable' }; continue }
    }
    $plans += [pscustomobject]@{
        Source = $item.FullName
        Destination = $destination
        RelativeSource = $item.Name
        RelativeDestination = "Archive/2026-11-12/Docs/$category/$($item.Name)"
        Kind = $category
        Sha256 = $hash
    }
}

if (-not $Apply) {
    [pscustomobject]@{ KeepDirectories=($keepDirs -join ', '); KeepFiles=($keepFiles -join ', '); MoveCount=$plans.Count; SkippedCount=$skipped.Count; Archive=$archive } | ConvertTo-Json
    $plans | Select-Object RelativeSource,RelativeDestination,Kind | Format-Table -AutoSize
    if ($skipped.Count) { Write-Output 'Skipped locked/unavailable files:'; $skipped | Format-Table -AutoSize }
    Write-Output 'Plan only. Use -Apply to archive loose docs files and folders.'
    exit 0
}

New-Item -ItemType Directory -Path $archive -Force | Out-Null
foreach ($plan in $plans) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $plan.Destination) -Force | Out-Null
    if (-not $plan.Kind.Equals('Folders')) {
        $current = (Get-FileHash -LiteralPath $plan.Source -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($current -ne $plan.Sha256) { throw "File changed before move: $($plan.Source)" }
    }
    try { Move-Item -LiteralPath $plan.Source -Destination $plan.Destination -ErrorAction Stop }
    catch { $skipped += [pscustomobject]@{ Name=$plan.RelativeSource; Reason='File or folder is locked during move' }; continue }
    if ($plan.Kind.Equals('Folders')) {
        if (-not (Test-Path -LiteralPath $plan.Destination -PathType Container)) { throw "Folder archive failed: $($plan.RelativeSource)" }
    } else {
        $after = (Get-FileHash -LiteralPath $plan.Destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($after -ne $plan.Sha256) { throw "File archive hash mismatch: $($plan.RelativeSource)" }
    }
    $moved += $plan
}

$manifest = [ordered]@{
    Date = (Get-Date).ToString('o')
    KeptDirectories = $keepDirs
    KeptFiles = $keepFiles
    Archived = @($moved | ForEach-Object {
        @{ Source=$_.RelativeSource; Destination=$_.RelativeDestination; Kind=$_.Kind; Sha256=$_.Sha256 }
    })
    Skipped = @($skipped | ForEach-Object { @{ Name=$_.Name; Reason=$_.Reason } })
    ReportsKept = @('docs/model-quality','docs/reports')
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8
$report = @(
    '# Dọn thư mục docs 2026-11-12', '',
    '- Giữ nguyên `docs/reports` và `docs/model-quality` vì đây là lịch sử kiểm thử và báo cáo.',
    '- Giữ các tệp đầu vào tối thiểu cho script và README.',
    '- Các ảnh chụp giao diện, log, JSONL, bản nháp worker và thư mục trình diễn đã chuyển vào `Archive/2026-11-12/Docs`.',
    '- Không xóa dữ liệu; manifest có hash để kiểm tra và khôi phục.'
)
$report -join "`n" | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Output "PASS: kept reports/model-quality; archived $($moved.Count) loose docs items; skipped $($skipped.Count) locked items."
