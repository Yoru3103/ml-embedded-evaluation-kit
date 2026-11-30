# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [ValidateSet('FPGA', 'FVP')][string]$Target = 'FVP',
    [string]$CompilerBin = 'C:/Program Files/Arm/Development Studio 2026.0-1/sw/atfe-pro22.1.0/bin',
    [string]$BuildDirectory,
    [string]$ModelPath,
    [string]$CacheOffsets,
    [ValidateSet(64, 128)][int]$ContextLength = 64,
    [switch]$TimingAdapter,
    [string]$TimingAdapterConfig,
    [ValidateSet('Dedicated_Sram', 'Shared_Sram')][string]$MemoryMode = 'Dedicated_Sram',
    [ValidateSet(512, 1024)][int]$DedicatedCacheKiB = 512,
    [switch]$ProfileStages,
    [switch]$LogNpuCycles,
    [switch]$Int16Kv,
    [switch]$ScratchInSram,
    [switch]$MethodPoolInSram,
    [ValidateSet('Combined', 'DDR', 'SRAM')][string]$KvArena = 'Combined',
    [switch]$Demo,
    [switch]$FastDemo,
    [ValidateRange(1, 64)][int]$Jobs = 8
)
$ErrorActionPreference = 'Stop'
if ($FastDemo -and (-not $Demo -or $Target -ne 'FVP')) {
    throw '-FastDemo requires -Target FVP -Demo'
}
if ($ContextLength -eq 128 -and (-not $ModelPath -or -not $CacheOffsets -or -not $Int16Kv)) {
    throw 'The 128-token build requires -ModelPath, -CacheOffsets, and -Int16Kv from the 128-token PTE.'
}
if ($ScratchInSram -and $Target -ne 'FPGA') {
    throw '-ScratchInSram is only supported for the MPS4 SSE-320 FPGA image.'
}
if ($MethodPoolInSram -and (-not $ScratchInSram -or $Target -ne 'FPGA')) {
    throw '-MethodPoolInSram requires -ScratchInSram and the MPS4 SSE-320 FPGA target.'
}
if ($KvArena -ne 'Combined' -and
    ($ContextLength -ne 128 -or -not $ScratchInSram -or $MethodPoolInSram)) {
    throw 'A separate KV arena requires 128-token INT16 KV, SRAM scratch and a DDR method pool.'
}
if ($MemoryMode -eq 'Shared_Sram' -and -not $ScratchInSram) {
    throw 'Shared SRAM requires SRAM scratch on the FPGA.'
}
$buildType = if ($FastDemo) { 'Release' } else { 'Debug' }
$activationBufferSize = if ($ContextLength -eq 128) { '0x001B0000' } else { '0x00180000' }
if ($KvArena -ne 'Combined') { $activationBufferSize = '0x00130000' }
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../../../..')).ProviderPath
$cmake = Join-Path $repoRoot 'resources_downloaded/windows-tools/env/Scripts/cmake.exe'
$ninja = Join-Path $repoRoot 'resources_downloaded/windows-tools/env/Scripts/ninja.exe'
$pythonEnv = Join-Path $repoRoot 'resources_downloaded/windows-executorch/env'
if (-not $BuildDirectory) {
    $BuildDirectory = "build/minimind2_small/test/$($Target.ToLowerInvariant())"
}
$fpgaEnabled = if ($Target -eq 'FPGA') { 'ON' } else { 'OFF' }
$timingAdapterMode = if ($TimingAdapter) { 'ON' } else { 'OFF' }
$scratchInSramMode = if ($ScratchInSram) { 'ON' } else { 'OFF' }
$methodPoolInSramMode = if ($MethodPoolInSram) { 'ON' } else { 'OFF' }
$fastCacheBytes = if ($MemoryMode -eq 'Shared_Sram') { 0 } else { $DedicatedCacheKiB * 1024 }
$tmpMemBase = if ($ScratchInSram) { '0x{0:X8}' -f (0x31000000 + $fastCacheBytes) } else { '0x73E00000' }
$tmpMemSize = if ($ScratchInSram) { '0x{0:X8}' -f (0x00200000 - $fastCacheBytes) } else { '0x00200000' }
$uartBase = if ($Target -eq 'FPGA') { '0x59303000' } else { '0x58203000' }
if (-not (Test-Path (Join-Path $CompilerBin 'clang.exe'))) {
    throw "Arm compiler not found: $CompilerBin"
}
if (-not [IO.Path]::IsPathRooted($BuildDirectory)) {
    $BuildDirectory = Join-Path $repoRoot $BuildDirectory
}
$options = @(
    '-G', 'Ninja', "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_TOOLCHAIN_FILE=$repoRoot/scripts/cmake/toolchains/bare-metal-llvm.cmake",
    "-DCMAKE_BUILD_TYPE=$buildType", '-DTARGET_PLATFORM=mps4', '-DTARGET_SUBSYSTEM=sse-320',
    "-DFPGA_PLATFORM_SSE_320=$fpgaEnabled", '-DML_FRAMEWORK=executorch',
    "-DMLEK_PYTHON_VENV=$pythonEnv", "-DRESOURCES_PATH=$repoRoot/resources_downloaded/windows-executorch",
    '-DETHOS_U_NPU_ENABLED=ON', '-DETHOS_U_NPU_ID=U85', '-DETHOS_U_NPU_CONFIG_ID=Z1024',
    "-DETHOS_U_NPU_MEMORY_MODE=$MemoryMode", "-DETHOS_U_NPU_CACHE_SIZE=$fastCacheBytes",
    "-DETHOS_U_NPU_TIMING_ADAPTER_ENABLED=$timingAdapterMode", '-DUSE_CASE_BUILD=minimind2_small',
    "-Dminimind2_small_ACTIVATION_BUF_SZ=$activationBufferSize",
    "-Dminimind2_small_CONTEXT_LENGTH=$ContextLength",
    '-DUSE_SINGLE_INPUT=ON', "-DUART0_BASE=$uartBase", '-DUART0_BAUDRATE=115200',
    "-DML_FWK_TMP_MEM_BASE=$tmpMemBase", "-DML_FWK_TMP_MEM_SIZE=$tmpMemSize",
    '-DMPS4_DISPLAY_ENABLED=OFF', '-DSEMIHOSTING_ENABLED=OFF', '-DINTERACTIVE_MODE=OFF',
    '-DCPU_PROFILE_ENABLED=ON'
)
if ($TimingAdapter -and $TimingAdapterConfig) {
    if (Test-Path -LiteralPath $TimingAdapterConfig -PathType Leaf) {
        $TimingAdapterConfig = (Resolve-Path -LiteralPath $TimingAdapterConfig).ProviderPath
    }
    $options += "-DTA_CONFIG_FILE=$TimingAdapterConfig"
}
$options += "-Dminimind2_small_KV_ARENA=$KvArena"
if ($LogNpuCycles) {
    $options += '-DMLEK_LOG_LEVEL=MLEK_LOG_LEVEL_INFO'
} elseif ($Demo) {
    $options += '-DMLEK_LOG_LEVEL=MLEK_LOG_LEVEL_WARN'
}
if ($ModelPath) {
    $options += "-Dminimind2_small_MODEL_PATH=$( (Resolve-Path -LiteralPath $ModelPath).ProviderPath )"
}
if ($CacheOffsets) {
    $options += "-Dminimind2_small_CACHE_OFFSETS=$CacheOffsets"
}
$profileMode = if ($ProfileStages) { 'ON' } else { 'OFF' }
$options += "-Dminimind2_small_PROFILE_STAGES=$profileMode"
$kvMode = if ($Int16Kv) { 'ON' } else { 'OFF' }
$options += "-Dminimind2_small_INT16_KV=$kvMode"
$options += "-Dminimind2_small_SCRATCH_IN_SRAM=$scratchInSramMode"
$options += "-Dminimind2_small_METHOD_POOL_IN_SRAM=$methodPoolInSramMode"
$demoMode = if ($Demo) { 'ON' } else { 'OFF' }
$options += "-Dminimind2_small_DEMO=$demoMode"
$previousPath = $env:PATH
try {
    $env:PATH = "$CompilerBin;$previousPath"
    & $cmake -S $repoRoot -B $BuildDirectory @options
    if ($LASTEXITCODE -ne 0) { throw 'MiniMind2 configuration failed' }
    & $cmake --build $BuildDirectory --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'MiniMind2 build failed' }
    $scratchLocation = if ($ScratchInSram) { "SRAM $tmpMemBase-0x31200000" } else { 'DDR' }
    $methodPoolLocation = if ($MethodPoolInSram) { 'ISRAM1 0x31200000' } else { 'DDR' }
    Write-Output "Target: $Target; TA: $timingAdapterMode; context: $ContextLength tokens"
    Write-Output "Temporary scratch: $scratchLocation"
    Write-Output "Method pool: $methodPoolLocation"
    Write-Output "Firmware: $BuildDirectory/bin/mlek_minimind2_small.axf"
} finally {
    $env:PATH = $previousPath
}
