# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
<# Publish the next RGB image to a running VWW FVP demo. #>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ImagePath,
    [string]$BuildDirectory = 'build/fvp-vww/dedicated-384k',
    [string]$Python = 'resources_downloaded/windows-executorch/env/Scripts/python.exe'
)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).ProviderPath
function Resolve-VwwDemoPath {
    param([string]$Path)
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $repoRoot $Path }
    return (Resolve-Path -LiteralPath $Path).ProviderPath
}
$BuildDirectory = Resolve-VwwDemoPath $BuildDirectory
$Python = Resolve-VwwDemoPath $Python
$ImagePath = Resolve-VwwDemoPath $ImagePath
$cache = Get-Content -LiteralPath (Join-Path $BuildDirectory 'CMakeCache.txt')
if (-not ($cache -match '^vww_INPUT_MODE:[^=]+=SEMIHOST$')) {
    throw 'Build must use vww_INPUT_MODE=SEMIHOST.'
}
$line = @($cache | Where-Object { $_ -match '^vww_IMAGE_SIZE:[^=]+=([0-9]+)$' })
if ($line.Count -ne 1) { throw 'Missing VWW image size in CMakeCache.txt.' }
$size = ($line[0] -split '=', 2)[1]
$saved = @{}
foreach ($name in @('PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV')) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    [Environment]::SetEnvironmentVariable($name, $null, 'Process')
}
try {
    & $Python (Join-Path $repoRoot 'scripts/py/prepare_vww_demo.py') `
        --input $ImagePath --output (Join-Path $BuildDirectory 'demo-input/vww-input.bin') `
        --size $size --preview (Join-Path $BuildDirectory 'vww-input-preview.png')
    if ($LASTEXITCODE -ne 0) { throw 'VWW image preparation failed.' }
} finally {
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}
