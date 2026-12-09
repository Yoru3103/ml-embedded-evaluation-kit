#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Start the VSI camera server on the Windows side of a WSL development machine."""

from importlib import import_module
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts/py"))
    import_module("mlek_cli.bootstrap").ensure_supported_python(
        "scripts/vsi/start_windows_camera_server.py")
    try:
        sys.exit(import_module("mlek_cli.camera").camera_main(root))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
