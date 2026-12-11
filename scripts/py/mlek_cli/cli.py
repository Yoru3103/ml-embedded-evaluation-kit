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
from .model_assets import default_files, manifest
from .config import describe_usecase, discover, resolve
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
    descriptions = {
        "show": "Show the effective configuration as JSON",
        "setup": "Prepare tool environments and default resources",
        "compile": "Export a model or register a supplied artifact",
        "build": "Configure and build firmware",
        "run": "Launch the built firmware in FVP or on the native host",
        "package": "Package an FPGA build for SD card deployment",
        "send": "Send or receive data using a resident firmware demo",
        "all": "Set up resources, compile the model when needed and build firmware",
    }
    listing = sub.add_parser("list", help="List the available use cases and variants")
    listing.add_argument("usecase", nargs="?", help="Show details for one use case")
    listing.add_argument("--json", action="store_true", help="Output the catalog as JSON")
    listing.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    for name in ("show", *ACTIONS, "all"):
        cmd = sub.add_parser(name, help=descriptions[name], description=descriptions[name])
        cmd.add_argument("usecase", help="Use-case name from mlek.py list")
        cmd.add_argument("--variant", help="Select a preset from mlek.py list USECASE")
        cmd.add_argument("--platform", choices=PLATFORMS,
                         help="Select the host configuration (auto-detected by default)")
        cmd.add_argument("--set", dest="settings", action="extend", nargs="+", default=[],
                         metavar="section.key=value",
                         help="Override one or more configuration keys")
        if name == "show":
            cmd.add_argument("--json", action="store_true",
                             help="Output JSON (the default for show)")
        cmd.add_argument("--dry-run", action="store_true",
                         help=("Show the effective configuration" if name == "show" else
                               "Print the planned commands without executing them"))
        if name in ("setup", "compile", "build", "all"):
            cmd.add_argument("--jobs", type=int,
                             help="Positive job count for setup, build and supported exporters")
        if name in ("run", "all"):
            cmd.add_argument("--headless", action="store_true",
                             help="Hide the FVP LCD or preview window")
            cmd.add_argument("--fast", action="store_true",
                             help="Enable Ethos-U fast mode in the FVP")
            cmd.add_argument("--timeout", type=int, help="Set the run timeout in seconds")
            cmd.add_argument("--image", help="Supply a file for VSI video or Semihost input")
            cmd.add_argument("--audio", help="Supply a WAV file for VSI audio input")
        if name == "send":
            cmd.add_argument("target",
                             help="Input file, camera, or an output path for image receive")
            cmd.add_argument("--port", default="TCP", help="TCP (default) or a Windows COM port")
            cmd.add_argument("--host", help="TCP host with an optional port")
            cmd.add_argument("--baud", type=int,
                             help="Baud rate for supported Windows UART uploads")
            cmd.add_argument("--denoise", action="store_true",
                             help="Apply RNNoise before supported UART audio uploads")
        if name == "all":
            cmd.add_argument("--run", action="store_true", help="Run after building")
            cmd.add_argument("--package", action="store_true", help="Package the FPGA build")
    return top


def print_listing(root: Path, usecase: str | None, as_json: bool):
    """Print either all use cases or detailed variant descriptions for one use case.

    :param root:    Repository directory.
    :param usecase: Optional single use case to inspect.
    :param as_json: Whether to format output as JSON.
    """
    if usecase:
        info = describe_usecase(root, usecase)
        if as_json:
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return
        print(f"{info['name']} ({info['use_case_dir']}) - {info['description']}\n"
              f"  Config: {info['config_file']}\n"
              f"  Local override (optional, changed keys only): {info['local_override_file']}\n"
              f"  Default variant: {info['default_variant']}\n"
              f"  Variants:")
        for name, desc in info["variants"].items():
            mark = " (default)" if name == info["default_variant"] else ""
            print(f"    - {name}{mark}: {desc}")
        print(f"  Inspect full parameters: python mlek.py show {info['name']} --variant <name>")
        return
    profiles = discover(root)
    if as_json:
        print(json.dumps(profiles, indent=2))
        return
    for key, info in profiles.items():
        print(f"{key} ({info['use_case_dir']}) - {info['description']}\n"
              f"  Default {info['default_variant']}. "
              f"Variants: {', '.join(info['variants'])}")


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Resolve and execute a single CLI invocation.

    :param argv:    Optional argument list.
    :param root:    Repository directory.
    :returns:       Zero on success, one on configuration or execution failure.
    """
    args = parser().parse_args(argv)
    try:
        if args.command == "list":
            print_listing(root, args.usecase, args.json)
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
        use_precompiled = args.command == "all" and default_files(ctx, manifest(ctx))
        if (args.command == "all" and ctx.windows and not ctx.dry and not use_precompiled
                and compile_runner.requires_linux(ctx)):
            compile_runner.linux_plan(ctx)
        print(f"{cfg['meta']['name']} / {cfg['variant']} on {cfg['platform']}\n"
              f"Venv {ctx.venv()}\nToolchain {ctx.toolchain()[0]}\nBuild {ctx.build_dir}\n"
              f"Clear inherited {', '.join(STRIPPED)}")
        stages = [args.command]
        if args.command == "all":
            stages = ["setup", "build"] if use_precompiled else ["setup", "compile", "build"]
            stages.extend(stage for stage in ("run", "package") if getattr(args, stage))
        for stage in stages:
            print(f"\n[{stage}]")
            ACTIONS[stage](ctx)
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"mlek: {exc}", file=sys.stderr)
        return 1
