# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Unified command-line interface for the Arm ML Embedded Evaluation Kit."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

from . import build_runner, compile_runner, package_runner, run_runner, send_runner, setup_runner
from .config import discover, resolve
from .env import PLATFORMS, STRIPPED, detect_platform
from .runtime import Context

ROOT = Path(__file__).resolve().parents[3]
ACTIONS = {"setup": setup_runner.setup, "compile": compile_runner.compile_model,
           "build": build_runner.build_firmware, "run": run_runner.run_firmware,
           "package": package_runner.package, "send": send_runner.send}


@lru_cache(maxsize=1)
def parser() -> argparse.ArgumentParser:
    """Create the command parser.

    :returns:   Configured argument parser.
    """
    top = argparse.ArgumentParser(prog="mlek.py", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="List available profiles and variants")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    for name in ("show", *ACTIONS, "all"):
        cmd = sub.add_parser(name)
        cmd.add_argument("usecase")
        cmd.add_argument("--variant")
        cmd.add_argument("--platform", choices=PLATFORMS)
        cmd.add_argument("--set", dest="settings", action="extend", nargs="+", default=[],
                         metavar="section.key=value")
        if name == "show":
            cmd.add_argument("--json", action="store_true")
        cmd.add_argument("--dry-run", action="store_true")
        if name in ("setup", "compile", "build", "all"):
            cmd.add_argument("--jobs", type=int)
        if name in ("run", "all"):
            cmd.add_argument("--headless", action="store_true")
            cmd.add_argument("--fast", action="store_true")
            cmd.add_argument("--timeout", type=int)
            cmd.add_argument("--image")
            cmd.add_argument("--audio")
        if name == "send":
            cmd.add_argument("target")
            cmd.add_argument("--port", default="TCP")
            cmd.add_argument("--host")
            cmd.add_argument("--baud", type=int)
            cmd.add_argument("--denoise", action="store_true")
        if name == "all":
            cmd.add_argument("--run", action="store_true")
            cmd.add_argument("--package", action="store_true")
    return top


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Resolve and execute a single CLI invocation.

    :param argv:    Optional argument list.
    :param root:    Repository directory.
    :returns:       Zero on success, one on configuration or execution failure.
    """
    args = parser().parse_args(argv)
    try:
        if args.command == "list":
            profiles = discover(root)
            if args.json:
                print(json.dumps(profiles, indent=2))
            else:
                for key, info in profiles.items():
                    print(f"{key} ({info['use_case_dir']}) — {info['description']}\n"
                          f"  Default {info['default_variant']}. "
                          f"Variants: {', '.join(info['variants'])}")
            return 0
        cfg = resolve(root, args.usecase, detect_platform(args.platform),
                      args.variant, args.settings)
        if args.command == "show":
            print(json.dumps(cfg, indent=2, ensure_ascii=False))
            return 0
        ctx = Context(root, cfg, args)
        if getattr(args, "jobs", None) is not None and args.jobs <= 0:
            raise ValueError("--jobs must be positive")
        if getattr(args, "timeout", None) is not None and args.timeout < 0:
            raise ValueError("--timeout must be nonnegative")
        print(f"{cfg['meta']['name']} / {cfg['variant']} on {cfg['platform']}\n"
              f"Venv {ctx.venv()}\nToolchain {ctx.toolchain()[0]}\nBuild {ctx.build_dir}\n"
              f"Clear inherited {', '.join(STRIPPED)}")
        stages = [args.command]
        if args.command == "all":
            stages = ["setup", "compile", "build"]
            stages.extend(stage for stage in ("run", "package") if getattr(args, stage))
        for stage in stages:
            print(f"\n[{stage}]")
            ACTIONS[stage](ctx)
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"mlek: {exc}", file=sys.stderr)
        return 1
