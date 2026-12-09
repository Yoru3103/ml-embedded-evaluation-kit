# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('coco', 'gesture', 'img-class')]
    [string]$Demo,
    [string]$BuildDirectory,
    [string]$ImagePath,
    [ValidateRange(0, 32)][int]$CameraIndex = 0,
    [ValidateRange(1024, 65535)][int]$VsiPort = 6000,
    [string]$FvpExecutable,
    [string]$FvpPythonExtensions
)

$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'run-fvp.ps1'
& $launcher -Profile Vision -Mode VSI -Fast -ResizeMode letterbox @PSBoundParameters

