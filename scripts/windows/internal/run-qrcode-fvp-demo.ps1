# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
<# Start the resident detector; result remains visible until another image is sent. #>
[CmdletBinding(DefaultParameterSetName='Image')]
param(
    [Parameter(Mandatory=$true, ParameterSetName='Image')][string]$ImagePath,
    [Parameter(Mandatory=$true, ParameterSetName='Camera')][switch]$Camera,
    [Parameter(ParameterSetName='Camera')][ValidateRange(0, 32)][int]$CameraIndex = 0,
    [Parameter(ParameterSetName='Camera')][ValidateSet('auto', 'dshow', 'msmf')]
    [string]$CameraBackend = 'dshow',
    [ValidateSet('qrcode', 'hand-pose', 'vww', 'img-class')][string]$Demo = 'qrcode',
    [ValidateSet('square', 'letterbox')][string]$CaptureFraming = 'letterbox',
    [string]$BuildDirectory = 'build/fvp-qrcode/dedicated-384k',
    [string]$Python = 'resources_downloaded/windows-executorch/env/Scripts/python.exe',
    [string]$FvpExecutable = 'C:/Program Files/Arm/FVP_Corstone_SSE-320/models/Win64_VC2019/FVP_Corstone_SSE-320.exe',
    [switch]$Headless,
    [switch]$Fast,
    [ValidateRange(0, 86400)][int]$SmokeTimeoutSeconds = 0
)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).ProviderPath
. (Join-Path $PSScriptRoot 'fvp-audio-process-tools.ps1')
function Resolve-QrRunPath {
    param([string]$Path)
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path $repoRoot $Path }
    return (Resolve-Path -LiteralPath $Path).ProviderPath
}
$BuildDirectory = Resolve-QrRunPath $BuildDirectory
$FvpExecutable = Resolve-QrRunPath $FvpExecutable
$useCase = @{ 'hand-pose'='yolov8_pose'; 'qrcode'='qrcode'; 'vww'='vww'; 'img-class'='img_class' }[$Demo]
$marker = $Demo.ToUpperInvariant().Replace('-', '_')
$inputSetting = if ($Demo -eq 'img-class') { 'img_class_SEMIHOST_INPUT=ON' }
    else { "${useCase}_INPUT_MODE=SEMIHOST" }
$cache = Get-Content -LiteralPath (Join-Path $BuildDirectory 'CMakeCache.txt')
$fastFirmware = $cache -match '^ETHOS_U_NPU_TIMING_ADAPTER_ENABLED:[^=]+=(OFF|FALSE|0)$'
if ($Fast -and -not $fastFirmware) {
    throw '-Fast requires firmware built with the timing adapter disabled.'
}
$timing = if ($Demo -eq 'img-class' -and -not $fastFirmware) { 'ON' } else { 'OFF' }
foreach ($setting in @($inputSetting, 'SEMIHOSTING_ENABLED=ON',
        'TARGET_PLATFORM=mps4', 'TARGET_SUBSYSTEM=sse-320', 'FPGA_PLATFORM_SSE_320=OFF',
        'MPS4_DISPLAY_ENABLED=ON', 'ETHOS_U_NPU_ID=U85', 'ETHOS_U_NPU_CONFIG_ID=Z1024',
        "ETHOS_U_NPU_TIMING_ADAPTER_ENABLED=$timing")) {
    $key, $value = $setting.Split('=')
    $entry = @($cache | Where-Object { $_ -match "^${key}:[^=]+=(.*)$" })
    $actual = if ($entry.Count -eq 1) { ($entry[0] -split '=', 2)[1] } else { $null }
    $matchesValue = if ($value -eq 'ON') { $actual -in @('ON', 'TRUE', '1', 'YES') }
        elseif ($value -eq 'OFF') { $actual -in @('OFF', 'FALSE', '0', 'NO') }
        else { $actual -eq $value }
    if (-not $matchesValue) { throw "Expected $Demo setting: $setting" }
}
if ($Demo -eq 'vww') {
    foreach ($setting in @('ETHOS_U_NPU_MEMORY_MODE=Dedicated_Sram',
            'ETHOS_U_NPU_CACHE_SIZE=393216', 'vww_IMAGE_SIZE=128')) {
        $key, $value = $setting.Split('=')
        if (-not ($cache -match "^${key}:[^=]+=$value`$")) {
            throw "Expected VWW dedicated-384KiB setting: $setting"
        }
    }
}
$firmware = Resolve-QrRunPath (Join-Path $BuildDirectory "bin/mlek_$useCase.axf")
if ($Camera -and $SmokeTimeoutSeconds -gt 0) {
    throw '-SmokeTimeoutSeconds applies only to image-file mode.'
}
$Python = Resolve-QrRunPath $Python
$lock = $null
$fvp = $null
$cameraProcess = $null
$reader = $null
$previousPythonHome = $env:PYTHONHOME
$previousPythonPath = $env:PYTHONPATH
try {
    # One running FVP owns this request directory. Another build can run independently.
    $lock = [IO.File]::Open((Join-Path $BuildDirectory 'demo.lock'), [IO.FileMode]::OpenOrCreate,
        [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    [Mlek.FvpAudioConsole]::Start()
    if ($Camera -or $Demo -eq 'img-class') {
        $inputDirectory = Join-Path $BuildDirectory 'demo-input'
        New-Item -ItemType Directory -Force -Path $inputDirectory | Out-Null
        # Wait for an explicit capture; never replay a previous run's image.
        $requestFile = Join-Path $inputDirectory "$Demo-input.bin"
        if (Test-Path -LiteralPath $requestFile) { Remove-Item -LiteralPath $requestFile }
    } else {
        $sender = switch ($Demo) {
            'hand-pose' { 'send-hand-pose-image.ps1' }
            'vww' { 'send-vww-image.ps1' }
            default { 'send-qrcode-image.ps1' }
        }
        $sendOptions = @{ ImagePath=$ImagePath; BuildDirectory=$BuildDirectory; Python=$Python }
        if ($Demo -eq 'hand-pose') { $sendOptions.Framing = $CaptureFraming }
        & (Join-Path $PSScriptRoot "../$sender") @sendOptions
    }
    $arguments = @('-a', $firmware, '-C', 'mps4_board.subsystem.ethosu.num_macs=1024',
        '-C', 'mps4_board.subsystem.cpu0.semihosting-enable=1',
        '-C', 'mps4_board.visualisation.disable-visualisation=1',
        '-C', "vis_hdlcd.disable_visualisation=$(if ($Headless) {1} else {0})",
        '-C', 'mps4_board.uart0.shutdown_on_eot=0')
    if ($timing -eq 'OFF') { $arguments += @('-C', 'mps4_board.subsystem.ethosu.extra_args=--fast') }
    foreach ($uart in @(0, 1, 2, 5)) {
        $arguments += @('-C', "mps4_board.telnetterminal$uart.start_telnet=0")
    }
    # Image input uses host files, so no VSI/Python extension setup is required in FVP.
    $env:PYTHONHOME = $null
    $env:PYTHONPATH = $null
    $quoted = $arguments | ForEach-Object { '"' + $_.Replace('"', '\"') + '"' }
    $log = Join-Path $BuildDirectory "$Demo-fvp.log"
    $fvp = Start-Process -FilePath $FvpExecutable -ArgumentList $quoted -PassThru `
        -NoNewWindow -WorkingDirectory (Join-Path $BuildDirectory 'demo-input') `
        -RedirectStandardOutput $log `
        -RedirectStandardError (Join-Path $BuildDirectory "$Demo-fvp.err.log")
    $null = $fvp.Handle
    $stream = [IO.File]::Open($log, [IO.FileMode]::Open, [IO.FileAccess]::Read,
        [IO.FileShare]::ReadWrite)
    $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
    if ($Demo -eq 'img-class' -and -not $Camera) {
        & $Python (Join-Path $repoRoot 'scripts/py/qrcode_camera_demo.py') --demo img-class `
            --build-directory $BuildDirectory --framing $CaptureFraming `
            --image (Resolve-QrRunPath $ImagePath)
        if ($LASTEXITCODE -ne 0) { throw 'img_class image preparation failed.' }
    }
    if ($Camera) {
        $cameraArguments = @((Join-Path $repoRoot 'scripts/py/qrcode_camera_demo.py'),
            '--build-directory', $BuildDirectory, '--camera-index', "$CameraIndex",
            '--backend', $CameraBackend, '--demo', $Demo, '--framing', $CaptureFraming)
        $quotedCamera = $cameraArguments | ForEach-Object { '"' + $_.Replace('"', '\"') + '"' }
        $cameraProcess = Start-Process -FilePath $Python -ArgumentList $quotedCamera -PassThru `
            -NoNewWindow -WorkingDirectory $repoRoot `
            -RedirectStandardOutput (Join-Path $BuildDirectory "$Demo-camera.log") `
            -RedirectStandardError (Join-Path $BuildDirectory "$Demo-camera.err.log")
        $null = $cameraProcess.Handle
        Write-Host 'Focus the camera preview: SPACE captures, Q / ESC or closing it stops the demo.'
    }
    $tail = ''
    $deadline = [DateTime]::UtcNow.AddSeconds($SmokeTimeoutSeconds)
    if ($Demo -eq 'qrcode') { Write-Host 'QR/barcode detection only; no encoded-content decoding.' }
    elseif ($Demo -eq 'hand-pose') {
        Write-Host 'Hand pose: RGB image, 21 keypoints and 20 skeleton edges.'
    }
    elseif ($Demo -eq 'vww') {
        Write-Host 'Visual Wake Word: RGB image converted to grayscale for classification.'
    }
    Write-Host 'Press Ctrl+C or Q in this terminal to stop.'
    if (-not $Camera -and $Demo -ne 'img-class') {
        Write-Host 'Send another image from a second terminal.'
    }
    while (-not (Test-FvpAudioStopRequested)) {
        $chunk = $reader.ReadToEnd()
        if ($chunk) {
            Write-Host -NoNewline $chunk
            $tail += $chunk
            if ($tail.Length -gt 8192) { $tail = $tail.Substring($tail.Length - 8192) }
        }
        if ($tail -match "${marker}_ERROR|terminated with failure|Failed to initialise|QR-code .*failed|QR-code .*requires|QR-code .*mismatch|QR-code .*fit") {
            throw "$Demo inference failed; inspect $log"
        }
        $fvp.Refresh()
        if ($cameraProcess) {
            $cameraProcess.Refresh()
            if ($cameraProcess.HasExited) {
                if ($cameraProcess.ExitCode -ne 0) {
                    throw "Camera failed; inspect $BuildDirectory/$Demo-camera.log and $Demo-camera.err.log"
                }
                break
            }
        }
        if ($SmokeTimeoutSeconds -gt 0) {
            if ($tail -match "${marker}_RESULT id=\d+ count=\d+") { break }
            if ([DateTime]::UtcNow -ge $deadline) { throw "$Demo result timeout; inspect $log" }
            if ($fvp.HasExited) { throw "FVP exited before $Demo result; inspect $log" }
        } elseif ($fvp.HasExited) {
            if ($fvp.ExitCode -ne 0) { throw "FVP exited with code $($fvp.ExitCode)" }
            break
        }
        Start-Sleep -Milliseconds 100
    }
} finally {
    if ($reader) { $reader.Dispose() }
    Stop-FvpAudioProcess $cameraProcess
    Stop-FvpAudioProcess $fvp
    if ($lock) { $lock.Dispose() }
    [Mlek.FvpAudioConsole]::Stop()
    $env:PYTHONHOME = $previousPythonHome
    $env:PYTHONPATH = $previousPythonPath
}
