param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$datasets = Join-Path $workspace 'datasets'
$archive = Join-Path $workspace 'Archive/2026-11-12/Datasets'
$manifestPath = Join-Path $workspace 'Archive/2026-11-12/dataset-cleanup-manifest.json'
$reportPath = Join-Path $workspace 'docs/reports/dataset-cleanup-20261112.md'

function Assert-PathInside([string]$Path, [string]$Parent) {
    $full = [IO.Path]::GetFullPath($Path)
    $prefix = [IO.Path]::GetFullPath($Parent).TrimEnd('\') + '\'
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe path: $full" }
    return $full
}

function New-HiddenJunction([string]$Path, [string]$Target) {
    if (Test-Path -LiteralPath $Path) { throw "Junction destination exists: $Path" }
    New-Item -ItemType Junction -Path $Path -Target $Target | Out-Null
    # Keep legacy dataset aliases out of normal Explorer views without removing compatibility paths.
    & attrib.exe +H +S $Path /L | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not hide junction: $Path" }
}

$official = Join-Path $datasets 'Official/SHWD_10K'
foreach ($split in 'Train','Val','Test') {
    if (-not (Test-Path (Join-Path $official $split))) { throw "Missing official split: $split" }
}

$groupMoves = [ordered]@{
    'Archive' = 'Legacy/Archive'
    'Experiments' = 'Legacy/Experiments'
    'Supplements' = 'Legacy/Supplements'
    'Sources' = 'Legacy/Sources'
    'Checks' = 'Legacy/Checks'
}
$sourceV11 = Join-Path $datasets 'Official/Source_V11'
$destinationV11 = Join-Path $archive 'Official_Source_V11'
$plans = @()

foreach ($name in $groupMoves.Keys) {
    $source = Join-Path $datasets $name
    $destination = Join-Path $archive $groupMoves[$name]
    if (Test-Path -LiteralPath $source) {
        $item = Get-Item -LiteralPath $source -Force
        if ($item.LinkType) { throw "Expected real directory, got link: $source" }
        if (Test-Path -LiteralPath $destination) { throw "Archive destination exists: $destination" }
        $plans += [pscustomobject]@{ Source=$source; Destination=$destination; Kind='group' }
    }
}
if (Test-Path -LiteralPath $sourceV11) {
    $item = Get-Item -LiteralPath $sourceV11 -Force
    if ($item.LinkType) { throw "Expected real Source_V11 directory, got link" }
    if (Test-Path -LiteralPath $destinationV11) { throw "Archive destination exists: $destinationV11" }
    $plans += [pscustomobject]@{ Source=$sourceV11; Destination=$destinationV11; Kind='dataset' }
}

$links = @(Get-ChildItem -LiteralPath $datasets -Force | Where-Object { $_.LinkType -eq 'Junction' })
$linkPlans = foreach ($link in $links) {
    $item = Get-Item -LiteralPath $link.FullName -Force
    $oldTarget = [IO.Path]::GetFullPath(($item.Target | Select-Object -First 1))
    $newTarget = $oldTarget
    foreach ($move in $plans) {
        $oldRoot = [IO.Path]::GetFullPath($move.Source).TrimEnd('\')
        if ($oldTarget.Equals($oldRoot, [StringComparison]::OrdinalIgnoreCase) -or $oldTarget.StartsWith($oldRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
            $suffix = $oldTarget.Substring($oldRoot.Length).TrimStart('\')
            $newTarget = Join-Path $move.Destination $suffix
            break
        }
    }
    [pscustomobject]@{ Path=$link.FullName; Name=$link.Name; OldTarget=$oldTarget; NewTarget=$newTarget }
}

if (-not $Apply) {
    [pscustomobject]@{ Official=$official; MoveCount=$plans.Count; LinkCount=$linkPlans.Count; Archive=$archive } | ConvertTo-Json
    $plans | Select-Object Source,Destination,Kind | Format-Table -AutoSize
    Write-Output 'Plan only. Use -Apply to move legacy groups and rebuild hidden compatibility junctions.'
    exit 0
}

New-Item -ItemType Directory -Path $archive -Force | Out-Null
foreach ($plan in $plans) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $plan.Destination) -Force | Out-Null
}

# Remove only verified junctions; never recurse through a link.
foreach ($link in $linkPlans) {
    $item = Get-Item -LiteralPath $link.Path -Force
    if ($item.LinkType -ne 'Junction' -or [IO.Path]::GetFullPath(($item.Target | Select-Object -First 1)) -ne $link.OldTarget) { throw "Link changed during cleanup: $($link.Path)" }
    [IO.Directory]::Delete($link.Path)
}
foreach ($plan in $plans) {
    [IO.Directory]::Move($plan.Source, $plan.Destination)
}
foreach ($plan in ($plans | Where-Object Kind -eq 'group')) {
    New-HiddenJunction $plan.Source $plan.Destination
}
foreach ($link in $linkPlans) {
    New-HiddenJunction $link.Path $link.NewTarget
}

$resolved = foreach ($link in $linkPlans) {
    $item = Get-Item -LiteralPath $link.Path -Force
    [pscustomobject]@{ Name=$link.Name; Target=$item.Target; Exists=(Test-Path -LiteralPath $link.NewTarget -PathType Container) }
}
if (@($resolved | Where-Object { -not $_.Exists }).Count) { throw 'One or more compatibility links do not resolve' }

$manifest = [ordered]@{
    Date = (Get-Date).ToString('o')
    Official = 'datasets/Official/SHWD_10K'
    ArchivedAt = 'Archive/2026-11-12/Datasets'
    Moved = @($plans | ForEach-Object { @{ Source=$_.Source.Substring($workspace.Length+1); Destination=$_.Destination.Substring($workspace.Length+1); Kind=$_.Kind } })
    CompatibilityLinks = @(
        ($plans | Where-Object Kind -eq 'group' | ForEach-Object {
            @{ Name=(Split-Path $_.Source -Leaf); Target=$_.Destination.Substring($workspace.Length+1); Exists=(Test-Path -LiteralPath $_.Destination -PathType Container) }
        })
        ($resolved | ForEach-Object { @{ Name=$_.Name; Target=($_.Target -join ';'); Exists=$_.Exists } })
    )
    ReportsKept = @('docs/model-quality','docs/reports')
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8
$lines = @(
    '# Dọn cấu trúc dữ liệu 2026-11-12',
    '',
    '- Lối vào chính thức duy nhất: `datasets/Official/SHWD_10K`.',
    '- Giữ nguyên `Train`, `Val`, `Test`, `Preview`, nhãn và manifest của bộ 10k.',
    '- Dữ liệu thử nghiệm/lịch sử đã chuyển vào `Archive/2026-11-12/Datasets`.',
    '- Các đường dẫn cũ vẫn hoạt động qua junction ẩn; không xóa byte dữ liệu.',
    '- Giữ nguyên toàn bộ `docs/model-quality` và `docs/reports` để làm lịch sử/báo cáo.',
    '',
    'Xem chi tiết và đường khôi phục trong `Archive/2026-11-12/dataset-cleanup-manifest.json`.'
)
$lines -join "`n" | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Output "PASS: official data kept; moved $($plans.Count) legacy groups; rebuilt $($linkPlans.Count) hidden links."
