# Download the draft's OCR model families once for subsequent offline use.
$ErrorActionPreference = 'Stop'
$assets = Join-Path $PSScriptRoot '.runtime'
New-Item -ItemType Directory -Path $assets -Force | Out-Null
$repo = Join-Path $assets 'parseq'
$revision = '1902db043c029a7e03a3818c616c06600af574be'
if (!(Test-Path -LiteralPath $repo)) {
    git init $repo
    if ($LASTEXITCODE) { throw 'Cannot initialize PARSeq checkout' }
    git -C $repo fetch --depth 1 https://github.com/baudm/parseq.git $revision
    if ($LASTEXITCODE) { throw 'PARSeq fetch failed' }
    git -C $repo checkout --detach FETCH_HEAD
    if ($LASTEXITCODE) { throw 'PARSeq checkout failed' }
}
if ((git -C $repo rev-parse HEAD) -ne $revision) { throw 'Unexpected PARSeq source revision' }

$craft = Join-Path $assets 'craft/craft_mlt_25k.pth'
if (!(Test-Path -LiteralPath $craft)) {
    $archive = Join-Path $assets 'craft.zip'
    Invoke-WebRequest 'https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip' -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $assets 'craft') -Force
}
if ((Get-FileHash $craft).Hash -ne '4A5EFBFB48B4081100544E75E1E2B57F8DE3D84F213004B14B85FD4B3748DB17') {
    throw 'Unexpected CRAFT checkpoint checksum'
}
$weights = Join-Path $assets 'parseq-bb5792a6.pt'
if (!(Test-Path -LiteralPath $weights)) {
    Invoke-WebRequest 'https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt' -OutFile $weights
}
if ((Get-FileHash $weights).Hash -ne 'BB5792A68E367476ABCA029CBF8699ABC805F3D3DC7E57AAE45C8EC4F7B7CD00') {
    throw 'Unexpected PARSeq checkpoint checksum'
}
Write-Output 'PARSeq source revision and both OCR checkpoints verified.'

