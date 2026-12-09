#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Run the repository's unified embedded evaluation kit CLI."""

from importlib import import_module
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts/py"))
    import_module("mlek_cli.bootstrap").ensure_supported_python("mlek.py")
    sys.exit(import_module("mlek_cli.cli").main())
