# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Python 3.9-safe interpreter check and Windows py-launcher handoff."""

import shutil
import subprocess
import sys


def ensure_supported_python(script_name: str):
    """Relaunch under Python 3.10-3.12 on Windows when started with an older Python.

    :param script_name: Entrypoint path shown in the error message.
    """
    if sys.version_info >= (3, 10):
        return
    launcher = shutil.which("py")
    if sys.platform == "win32" and launcher:
        for version in ("-3.12", "-3.11", "-3.10"):
            probe = subprocess.run([launcher, version, "-c", "pass"], check=False,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if probe.returncode == 0:
                sys.exit(subprocess.run([launcher, version, *sys.argv], check=False).returncode)
    sys.exit(f"{script_name} requires Python 3.10-3.12. "
             f"On Windows, run: py -3.12 {script_name} ...")
