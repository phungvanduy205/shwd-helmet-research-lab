param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$manifest = Join-Path $workspace 'Archive/2026-11-11/manifest.json'
$archive = [IO.Path]::GetFullPath((Join-Path $workspace 'Archive/2026-11-11'))
$entries = (Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).Files
$ready = @()
foreach ($entry in $entries) {
    $original = [IO.Path]::GetFullPath((Join-Path $workspace $entry.Original))
    $archived = [IO.Path]::GetFullPath((Join-Path $workspace $entry.Archived))
    if ((Split-Path -Parent $original) -ne $workspace -or -not $archived.StartsWith($archive + [IO.Path]::DirectorySeparatorChar)) { throw 'Invalid manifest path' }
    if (Test-Path -LiteralPath $original) { throw "Refusing to overwrite $original" }
    if ((Get-FileHash -LiteralPath $archived -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Sha256) { throw "Archive changed: $archived" }
    $ready += [pscustomobject]@{ From = $archived; To = $original }
}
if ($Apply) {
    foreach ($entry in $ready) { Move-Item -LiteralPath $entry.From -Destination $entry.To }
}
Write-Output "Validated $($ready.Count) files. Apply=$Apply. No existing file will be overwritten."
