# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
<# Start the resident VWW detector; use -ImagePath or -Camera to submit frames. #>
[CmdletBinding(DefaultParameterSetName='Camera')]
param(
    [Parameter(ParameterSetName='Camera')][switch]$Camera,
    [Parameter(Mandatory=$true, ParameterSetName='Image')][string]$ImagePath,
    [Parameter(ParameterSetName='Camera')][ValidateRange(0, 32)][int]$CameraIndex = 0,
    [Parameter(ParameterSetName='Camera')][ValidateSet('auto', 'dshow', 'msmf')]
    [string]$CameraBackend = 'dshow',
    [string]$BuildDirectory = 'build/fvp-vww/dedicated-384k',
    [string]$Python = 'resources_downloaded/windows-executorch/env/Scripts/python.exe',
    [string]$FvpExecutable = 'C:/Program Files/Arm/FVP_Corstone_SSE-320/models/Win64_VC2019/FVP_Corstone_SSE-320.exe',
    [switch]$Headless,
    [ValidateRange(0, 86400)][int]$SmokeTimeoutSeconds = 0
)
$ErrorActionPreference = 'Stop'
$options = @{
    Demo='vww'; BuildDirectory=$BuildDirectory; Python=$Python
    FvpExecutable=$FvpExecutable; Headless=$Headless; SmokeTimeoutSeconds=$SmokeTimeoutSeconds
}
if ($PSCmdlet.ParameterSetName -eq 'Image') { $options.ImagePath = $ImagePath }
else {
    $options.Camera = $true
    $options.CameraIndex = $CameraIndex
    $options.CameraBackend = $CameraBackend
}
& (Join-Path $PSScriptRoot 'internal/run-qrcode-fvp-demo.ps1') @options
