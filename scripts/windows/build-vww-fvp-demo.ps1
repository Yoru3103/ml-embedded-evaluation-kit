# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
<# Build the resident Visual Wake Word image demo for Corstone SSE-320 FVP. #>
[CmdletBinding()]
param(
    [string]$ModelPath,
    [string]$RawModelPath = 'resources_downloaded/linux-batch/raw/vww/vww4_128_128_INT8.tflite',
    [string]$VelaExecutable = 'resources_downloaded/windows/env/Scripts/vela.exe',
    [string]$BuildDirectory = 'build/fvp-vww/dedicated-384k',
    [string]$CompilerBin,
    [ValidateSet('Configure', 'Build')][string]$Action = 'Build',
    [ValidateRange(32, 1024)][int]$ImageSize = 128,
    [ValidateRange(1, 4096)][int]$CacheSizeKiB = 384,
    [ValidateRange(1, 128)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
if ($ImageSize % 32) { throw 'ImageSize must be a multiple of 32.' }
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).ProviderPath
$options = @{
    Framework='tflm'; Toolchain='ATFE'; Target='FVP'; Action=$Action; UseCase='vww'
    ModelPath=$ModelPath; BuildDirectory=$BuildDirectory; CompilerBin=$CompilerBin
    MemoryMode='Dedicated_Sram'; CacheSizeKiB=$CacheSizeKiB; BuildType='Release'; Jobs=$Jobs
    ActivationBufferSize='0x00200000'; InputPath='resources/vww/samples/man_in_red_jacket.png'
    ImageSize=$ImageSize
    CMakeArgs=@('-Dvww_INPUT_MODE=SEMIHOST', '-DSEMIHOSTING_ENABLED=ON',
        '-DMPS4_DISPLAY_ENABLED=ON', '-DFVP_VSI_ENABLED=OFF', '-DINTERACTIVE_MODE=OFF',
        '-DETHOS_U_NPU_TIMING_ADAPTER_ENABLED=OFF', '-DML_FWK_TMP_MEM_BASE=0x94000000',
        '-DML_FWK_TMP_MEM_SIZE=0x02000000', '-DHDLCD_FRAME_BUFFER_BASE_ADDRESS=0x74000000')
}
Push-Location $repoRoot
try {
    if (-not $ModelPath -and -not $PSBoundParameters.ContainsKey('RawModelPath') -and
        -not $PSBoundParameters.ContainsKey('VelaExecutable') -and
        $ImageSize -eq 128 -and $CacheSizeKiB -eq 384) {
        $packagedModel = 'resources_downloaded/vww/dedicated-384k/vww4_128_128_INT8_vela.tflite'
        if (Test-Path -LiteralPath $packagedModel -PathType Leaf) {
            $ModelPath = $packagedModel
        }
    }
    if (-not $ModelPath) {
        $resolvedBuildDirectory = if ([IO.Path]::IsPathRooted($BuildDirectory)) {
            [IO.Path]::GetFullPath($BuildDirectory)
        } else {
            Join-Path $repoRoot $BuildDirectory
        }
        if (-not [IO.Path]::IsPathRooted($VelaExecutable)) {
            $VelaExecutable = Join-Path $repoRoot $VelaExecutable
        }
        if (-not [IO.Path]::IsPathRooted($RawModelPath)) {
            $RawModelPath = Join-Path $repoRoot $RawModelPath
        }
        $VelaExecutable = (Resolve-Path -LiteralPath $VelaExecutable).ProviderPath
        $RawModelPath = (Resolve-Path -LiteralPath $RawModelPath).ProviderPath
        $velaOutputDirectory = Join-Path $resolvedBuildDirectory 'vela-model'
        New-Item -ItemType Directory -Path $velaOutputDirectory -Force | Out-Null
        & $VelaExecutable $RawModelPath --config (Join-Path $repoRoot 'scripts/vela/default_vela.ini') `
            --accelerator-config ethos-u85-1024 --system-config Ethos_U85_SYS_DRAM_Mid_1024 `
            --memory-mode Dedicated_Sram --arena-cache-size ($CacheSizeKiB * 1024) `
            --output-dir $velaOutputDirectory --verbose-performance
        if ($LASTEXITCODE -ne 0) { throw 'Vela model compilation failed.' }
        $ModelPath = Join-Path $velaOutputDirectory 'vww4_128_128_INT8_vela.tflite'
    }
    $options.ModelPath = $ModelPath
    & (Join-Path $PSScriptRoot 'build.ps1') @options
}
finally { Pop-Location }
