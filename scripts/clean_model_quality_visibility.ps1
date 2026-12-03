param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$sourceRoot = Join-Path $workspace 'docs/model-quality'
$archiveRoot = Join-Path $workspace 'Archive/2026-11-12/ModelQuality'
$manifestPath = Join-Path $workspace 'Archive/2026-11-12/model-quality-cleanup-manifest.json'
$reportPath = Join-Path $workspace 'docs/reports/model-quality-cleanup-20261112.md'

function New-HiddenJunction([string]$Path, [string]$Target) {
    if (Test-Path -LiteralPath $Path) { throw "Junction path already exists: $Path" }
    New-Item -ItemType Junction -Path $Path -Target $Target | Out-Null
    # Keep legacy compatibility links out of normal Explorer views while preserving their paths.
    & attrib.exe +H +S $Path /L | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not hide junction: $Path" }
}

$plans = @()
foreach ($item in Get-ChildItem -LiteralPath $sourceRoot -Directory -Force) {
    if ($item.Name -eq 'Final' -or $item.LinkType) { continue }
    $destination = Join-Path $archiveRoot $item.Name
    if (Test-Path -LiteralPath $destination) { throw "Archive destination exists: $destination" }
    $plans += [pscustomobject]@{
        Source = $item.FullName
        Destination = $destination
        Name = $item.Name
    }
}

if (-not $Apply) {
    [pscustomobject]@{ Source=$sourceRoot; MoveCount=$plans.Count; Archive=$archiveRoot } | ConvertTo-Json
    $plans | Select-Object Name,Destination | Format-Table -AutoSize
    Write-Output 'Plan only. Use -Apply to archive model-quality experiments and create hidden compatibility links.'
    exit 0
}

New-Item -ItemType Directory -Path $archiveRoot -Force | Out-Null
foreach ($plan in $plans) {
    [IO.Directory]::Move($plan.Source, $plan.Destination)
}
foreach ($plan in $plans) {
    New-HiddenJunction $plan.Source $plan.Destination
}

$resolved = foreach ($plan in $plans) {
    $link = Get-Item -LiteralPath $plan.Source -Force
    [pscustomobject]@{ Name=$plan.Name; Target=($link.Target -join ';'); Exists=(Test-Path -LiteralPath $plan.Destination -PathType Container) }
}
if (@($resolved | Where-Object { -not $_.Exists }).Count) { throw 'A model-quality compatibility link does not resolve' }

# Hide loose root evidence files while keeping them in place for legacy scripts.
Get-ChildItem -LiteralPath $sourceRoot -File -Force | ForEach-Object { attrib.exe +H +S $_.FullName /L | Out-Null }

$manifest = [ordered]@{
    Date = (Get-Date).ToString('o')
    Source = 'docs/model-quality'
    ArchivedAt = 'Archive/2026-11-12/ModelQuality'
    MovedDirectories = @($plans | ForEach-Object { @{ Name=$_.Name; Destination="Archive/2026-11-12/ModelQuality/$($_.Name)" } })
    CompatibilityLinks = @($resolved | ForEach-Object { @{ Name=$_.Name; Target=($_.Target -join ';'); Exists=$_.Exists } })
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8
$lines = @(
    '# Dọn model-quality 2026-11-12', '',
    '- Đã chuyển toàn bộ thư mục thử nghiệm lịch sử vào `Archive/2026-11-12/ModelQuality`.',
    '- Các tên thư mục cũ vẫn tồn tại dưới dạng junction ẩn để script và báo cáo không hỏng.',
    '- Các tệp bằng chứng rời vẫn giữ nguyên nhưng được ẩn trong Explorer.',
    '- Không xóa dữ liệu; manifest ghi rõ đích lưu trữ và đường dẫn tương thích.'
)
$lines -join "`n" | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Output "PASS: archived $($plans.Count) model-quality directories and rebuilt hidden links."
