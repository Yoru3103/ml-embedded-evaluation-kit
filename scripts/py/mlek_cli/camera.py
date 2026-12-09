# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Shared command construction for native and remote VSI video hosts."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys

from .config import machine_settings, resolve
from .runtime import Command, Context


def camera_key(ctx: Context, create: bool = False) -> dict:
    """Share camera authentication through the checkout or an explicit environment key.

    :param ctx:     Invocation.
    :param create:  Create the shared key before exposing a listener.
    :returns:       Private child environment adjustment.
    """
    if key := os.getenv("VSI_VIDEO_AUTHKEY"):
        return {"VSI_VIDEO_AUTHKEY": key}
    path = ctx.root / "resources_downloaded/.vsi-camera-key"
    if ctx.dry:
        print(f"Resolve camera authentication from VSI_VIDEO_AUTHKEY or {path}")
        return {}
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(descriptor, "w", encoding="ascii") as stream:
                stream.write(secrets.token_hex(32))
        print(f"WSL uses {path} from the shared checkout. For separate checkouts, set "
              "VSI_VIDEO_AUTHKEY to the same private value on both hosts.")
    if path.exists():
        key = path.read_text(encoding="ascii").strip()
        if not key:
            raise ValueError(f"Empty camera authentication file: {path}")
        return {"VSI_VIDEO_AUTHKEY": key}
    return {}


def video_command(ctx: Context, options: argparse.Namespace) -> Command:
    """Assemble the camera host command with compatible preview and still-image flags.

    :param ctx:     Invocation.
    :param options: Resolved camera arguments.
    :returns:       Host command.
    """
    python = ctx.python()
    cmd = [python, ctx.root / "scripts/vsi/python/vsi_video_server.py", "--ip", options.ip,
           "--port", options.port, "--camera-index", options.camera_index,
           "--resize-mode", options.resize_mode]
    if options.image:
        cmd.extend(["--image", ctx.root / options.image])
    elif options.preview or options.capture_on_space:
        cmd.append("--preview")
        if options.capture_on_space:
            cmd.append("--capture-on-space")
    return cmd


def show_addresses(ctx: Context):
    """List local IPv4 addresses and identify the Windows WSL adapter when available.

    :param ctx: Invocation.
    """
    if sys.platform == "win32":
        query = ("Get-NetIPAddress -AddressFamily IPv4 | "
                 "Select-Object InterfaceAlias,IPAddress | ConvertTo-Json -Compress")
        cmd = ["powershell", "-NoProfile", "-Command", query]
        ctx.display(cmd)
        if not ctx.dry:
            try:
                rows = json.loads(subprocess.check_output(cmd, text=True, timeout=10))
                for row in rows if isinstance(rows, list) else [rows]:
                    print(f"{row['InterfaceAlias']}: {row['IPAddress']}")
                return
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(socket.gethostname(), None,
                                                                      socket.AF_INET)})
    except socket.gaierror:
        addresses = ["127.0.0.1"]
    print("Local IPv4 addresses:", ", ".join(addresses))


def camera_main(root: Path, argv: list[str] | None = None) -> int:
    """Launch a Windows camera server for a WSL simulator.

    :param root:    Repository directory.
    :param argv:    Optional command-line arguments.
    :returns:       Process status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usecase")
    parser.add_argument("--variant")
    parser.add_argument("--ip", default="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--resize-mode", choices=("crop", "letterbox"))
    parser.add_argument("--camera-index", type=int)
    parser.add_argument("--image")
    for flag in ("preview", "capture-on-space", "dry-run"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    if args.variant and not args.usecase:
        parser.error("--variant requires --usecase")
    cfg = (resolve(root, args.usecase, "windows", args.variant) if args.usecase else
           {"platform": "windows", "build": {"framework": "tflm"}, "run": {},
            "machine": machine_settings(root, "windows")})
    run, machine = cfg["run"], cfg["machine"]
    args.port = args.port or run.get("vsi_port") or machine.get("vsi_port", 6000)
    args.resize_mode = args.resize_mode or run.get("vsi_resize_mode", "crop")
    if args.camera_index is None:
        args.camera_index = machine.get("camera_index", 0)
    args.capture_on_space |= run.get("vsi_capture_on_space", False)
    ctx = Context(root, cfg, args)
    show_addresses(ctx)
    print("WSL NAT can reach the Windows vEthernet address. Mirrored networking uses 127.0.0.1.")
    command = video_command(ctx, args)
    if not ctx.python().is_file():
        command[0] = sys.executable
    extra = {} if ipaddress.ip_address(args.ip).is_loopback else camera_key(ctx, create=True)
    ctx.run(command, extra)
    return 0
