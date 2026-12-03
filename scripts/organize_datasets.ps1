param(
    [switch]$Apply,
    [switch]$Verify,
    [switch]$Restore,
    [switch]$SelfTest
)

$ErrorActionPreference = 'Stop'

function Get-TreeSnapshot([string]$Path) {
    $root = [IO.Path]::GetFullPath($Path)
    $files = @(Get-ChildItem -LiteralPath $root -File -Recurse -Force | Sort-Object FullName)
    $lines = foreach ($file in $files) {
        $relative = $file.FullName.Substring($root.Length + 1).Replace('\', '/')
        $contentHash = ''
        # Directory renames do not rewrite data. Check every file's metadata and hash key catalogs.
        if (($relative.IndexOf('/') -lt 0 -and $file.Extension -in '.json', '.csv', '.yaml', '.yml', '.md') -or
                $relative -in 'reports/split_manifest.csv', 'reports/image_inventory.csv') {
            $contentHash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
        }
        "$relative|$($file.Length)|$($file.LastWriteTimeUtc.Ticks)|$contentHash"
    }
    $hash = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = [BitConverter]::ToString($hash.ComputeHash([Text.Encoding]::UTF8.GetBytes(($lines -join "`n")))).Replace('-', '').ToLowerInvariant()
    } finally { $hash.Dispose() }
    [pscustomobject]@{ Files = $files.Count; Bytes = [long](($files | Measure-Object Length -Sum).Sum); Fingerprint = $digest }
}

function Assert-Within([string]$Path, [string]$Parent) {
    $full = [IO.Path]::GetFullPath($Path)
    $prefix = [IO.Path]::GetFullPath($Parent).TrimEnd('\') + '\'
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Path outside expected parent: $full" }
    $full
}

function New-CompatibilityLink([string]$Path, [string]$Target) {
    New-Item -ItemType Junction -Path $Path -Target $Target | Out-Null
    # /L applies to the junction, not the actual dataset directory.
    & attrib.exe +H $Path /L
    if ($LASTEXITCODE -ne 0) { throw "Could not mark compatibility link hidden: $Path" }
    $link = Get-Item -LiteralPath $Path -Force
    $actual = Get-Item -LiteralPath $Target -Force
    if ($link.LinkType -ne 'Junction' -or -not ($link.Attributes -band [IO.FileAttributes]::Hidden)) { throw 'Invalid compatibility link' }
    if ($actual.Attributes -band [IO.FileAttributes]::Hidden) { throw 'Actual dataset must not be hidden' }
}

function Restore-One([string]$Source, [string]$Destination) {
    $link = Get-Item -LiteralPath $Source -Force -ErrorAction SilentlyContinue
    if ($link) {
        if ($link.LinkType -ne 'Junction' -or [IO.Path]::GetFullPath($link.Target) -ne [IO.Path]::GetFullPath($Destination)) {
            throw "Refusing to remove anything except the expected junction: $Source"
        }
        # Non-recursive: removes only the verified link, never its dataset contents.
        [IO.Directory]::Delete($Source)
    }
    if (-not (Test-Path -LiteralPath $Destination -PathType Container)) { throw "Missing dataset to restore: $Destination" }
    [IO.Directory]::Move($Destination, $Source)
}

if ($SelfTest) {
    $fixture = Join-Path ([IO.Path]::GetTempPath()) ('dataset-layout-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path (Join-Path $fixture 'old') | Out-Null
    [IO.File]::WriteAllText((Join-Path $fixture 'old/label.txt'), '0 0.5 0.5 0.2 0.2')
    $before = Get-TreeSnapshot (Join-Path $fixture 'old')
    New-Item -ItemType Directory -Path (Join-Path $fixture 'Experiments') | Out-Null
    $target = Join-Path $fixture 'Experiments/Small'
    [IO.Directory]::Move((Join-Path $fixture 'old'), $target)
    New-CompatibilityLink (Join-Path $fixture 'old') $target
    $after = Get-TreeSnapshot (Join-Path $fixture 'old')
    if ($before.Fingerprint -ne $after.Fingerprint) { throw 'Fixture changed' }
    if (-not (Test-Path -LiteralPath (Join-Path $fixture 'old/label.txt'))) { throw 'Legacy lookup failed' }
    Restore-One (Join-Path $fixture 'old') $target
    if ((Get-TreeSnapshot (Join-Path $fixture 'old')).Fingerprint -ne $before.Fingerprint) { throw 'Restore changed fixture' }
    try { Assert-Within (Join-Path $fixture '../escape') $fixture | Out-Null; throw 'Guard failed' } catch {
        if ($_.Exception.Message -eq 'Guard failed') { throw }
    }
    Write-Output "PASS: move, hidden junction, visible target, legacy lookup, fingerprint, restore and path guard. Fixture retained: $fixture"
    exit 0
}

if ((@($Apply, $Verify, $Restore | Where-Object { $_ }).Count) -gt 1) { throw 'Choose one operation' }
$workspace = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$datasetRoot = Join-Path $workspace 'datasets'
$reportPath = Join-Path $workspace 'docs/reports/dataset-layout-20261111.json'
$mapping = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'dataset-layout.json') -Raw | ConvertFrom-Json
$entries = @()
foreach ($property in $mapping.PSObject.Properties) {
    $source = Assert-Within (Join-Path $datasetRoot $property.Name) $datasetRoot
    $destination = Assert-Within (Join-Path $datasetRoot $property.Value) $datasetRoot
    if ((Split-Path -Parent $source) -ne $datasetRoot) { throw 'Legacy source must be a direct dataset child' }
    if ($destination.StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Cannot move inside itself' }
    $entries += [pscustomobject]@{ Old = $property.Name; New = $property.Value; Source = $source; Destination = $destination }
}
if (-not ($Apply -or $Verify -or $Restore)) {
    $entries | Select-Object Old, New | Format-Table -AutoSize
    Write-Output "Plan only: $($entries.Count) datasets. No images, labels or catalog contents will be edited."
    exit 0
}
if ($Verify -or $Restore) {
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    if ($report.State -ne 'Complete') { throw 'Relocation is incomplete; inspect recovery journal' }
    foreach ($entry in $entries) {
        $saved = @($report.Datasets | Where-Object { $_.Old -eq $entry.Old -and $_.New -eq $entry.New })
        if ($saved.Count -ne 1) { throw 'Mapping and relocation journal disagree' }
        $link = Get-Item -LiteralPath $entry.Source -Force
        if ($link.LinkType -ne 'Junction' -or [IO.Path]::GetFullPath($link.Target) -ne $entry.Destination) { throw "Wrong link: $($entry.Old)" }
        $snapshot = Get-TreeSnapshot $entry.Destination
        if ($snapshot.Fingerprint -ne $saved[0].Snapshot.Fingerprint) { throw "Dataset changed: $($entry.Old)" }
        Write-Host "Verified $($entry.New): $($snapshot.Files) files"
    }
    if ($Restore) {
        foreach ($entry in $entries) { Restore-One $entry.Source $entry.Destination }
        $report.State = 'Restored'
        $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
    }
    Write-Output "PASS: $($entries.Count) datasets. Restore=$Restore"
    exit 0
}

if (Test-Path -LiteralPath $reportPath) { throw 'Existing relocation journal; refusing to overwrite' }
foreach ($entry in $entries) {
    $item = Get-Item -LiteralPath $entry.Source -Force
    if ($item.LinkType -or -not $item.PSIsContainer) { throw "Expected real source directory: $($entry.Source)" }
    if (Test-Path -LiteralPath $entry.Destination) { throw "Destination already exists: $($entry.Destination)" }
    $nestedLinks = @(Get-ChildItem -LiteralPath $entry.Source -Directory -Recurse -Force | Where-Object { $_.LinkType })
    if ($nestedLinks.Count) { throw "Nested links require manual review: $($entry.Source)" }
}
$report = [pscustomobject]@{ State = 'Applying'; Started = (Get-Date).ToString('o'); Method = 'Same-volume rename with hidden legacy junctions'; Datasets = @() }
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
foreach ($entry in $entries) {
    Write-Host "Checking $($entry.Old)"
    $before = Get-TreeSnapshot $entry.Source
    $record = [pscustomobject]@{ Old = $entry.Old; New = $entry.New; Snapshot = $before; State = 'Moving' }
    $report.Datasets += $record
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
    New-Item -ItemType Directory -Path (Split-Path -Parent $entry.Destination) -Force | Out-Null
    [IO.Directory]::Move($entry.Source, $entry.Destination)
    try {
        New-CompatibilityLink $entry.Source $entry.Destination
        $after = Get-TreeSnapshot $entry.Destination
        if ($before.Fingerprint -ne $after.Fingerprint) { throw "Snapshot changed: $($entry.Old)" }
    } catch {
        Restore-One $entry.Source $entry.Destination
        $record.State = 'RolledBack'
        $report.State = 'Stopped'
        $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
        throw
    }
    $record.State = 'Verified'
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
    Write-Host "Moved and verified $($entry.New): $($before.Files) files"
}
$report.State = 'Complete'
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
Write-Output "PASS: grouped $($entries.Count) datasets; legacy paths remain hidden junctions."
