# Verify the bundled recognition assets without downloading any files.
$ErrorActionPreference = 'Stop'
$assets = Join-Path $PSScriptRoot 'models'
$manifest = Get-Content -Raw -LiteralPath (Join-Path $assets 'sha256.json') | ConvertFrom-Json
foreach ($entry in $manifest.PSObject.Properties) {
    $file = Join-Path $assets $entry.Name
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.Value) {
        throw "Checksum mismatch for $file"
    }
}
Write-Output 'Recognition checkpoints and orientation references verified.'
