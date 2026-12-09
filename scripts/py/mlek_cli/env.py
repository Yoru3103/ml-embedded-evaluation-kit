# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Resolve host tools without activating a virtual environment."""

import os
from pathlib import Path
import shutil
import socket
import string
import subprocess
import sys

PLATFORMS = ("linux", "wsl", "windows")
STRIPPED = ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PIP_CONFIG_FILE", "SSLKEYLOGFILE")
COMPILERS = {"atfe": ("clang", "llvm"), "gnu": ("arm-none-eabi-gcc", "gcc"),
             "ac6": ("armclang", "armclang")}
INSTALL_DIRS = {
    "atfe": ["Arm/Development Studio */sw/atfe-*/bin", "Arm/atfe-*/bin", "atfe-*/bin"],
    "ac6": ["ArmCompilerforEmbedded*/bin", "Arm/Development Studio */sw/ARMCompiler*/bin"],
    "gnu": ["Arm GNU Toolchain */bin", "Arm GNU Toolchain */*/bin"],
}
LINUX_INSTALL_DIRS = {
    "atfe": ["/opt/atfe*/bin", "/usr/local/atfe*/bin"],
    "ac6": ["/opt/ARMCompiler*/bin", "/usr/local/ARMCompiler*/bin"],
    "gnu": ["/usr/local/bin/arm-gnu-toolchain*/bin", "/opt/arm-gnu-toolchain*/bin"],
}


def windows_program_roots() -> list[Path]:
    """List Windows Program Files roots across all available filesystem drives.

    :returns:   Deduplicated search roots.
    """
    candidates = [Path(os.getenv(key, default)) for key, default in
                  (("ProgramFiles", "C:/Program Files"),
                   ("ProgramFiles(x86)", "C:/Program Files (x86)"))]
    if sys.platform == "win32":
        drives = (os.listdrives() if hasattr(os, "listdrives")
                  else [f"{letter}:\\" for letter in string.ascii_uppercase])
        for drive in drives:
            root = Path(drive)
            for folder in ("Program Files", "Program Files (x86)"):
                candidate = root / folder
                if candidate.is_dir():
                    candidates.append(candidate)
    return list(dict.fromkeys(candidates))


def detect_platform(override: str | None = None) -> str:
    """Identify native Windows, Linux or WSL.

    :param override:    Explicit platform for planning.
    :returns:           Platform name.
    """
    if override in PLATFORMS:
        return override
    if override:
        raise ValueError(f"Unknown platform {override}")
    if sys.platform == "win32":
        return "windows"
    if sys.platform != "linux":
        raise ValueError(f"Unsupported platform {sys.platform}")
    try:
        kernel = Path("/proc/version").read_text(encoding="utf-8")
    except OSError:
        kernel = ""
    return "wsl" if "WSL_DISTRO_NAME" in os.environ or "microsoft" in kernel.lower() else "linux"


def sanitized_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Prepare an isolated child environment.

    :param extra:   Explicit child-only overrides.
    :returns:       Environment suitable for subprocess.run.
    """
    return {k: v for k, v in os.environ.items() if k not in STRIPPED} | (extra or {})


def resolve_venv(repo_root: Path, platform: str, framework: str, kind: str = "ml") -> Path:
    """Locate a managed virtual environment.

    :param repo_root:   Repository directory.
    :param platform:    Host platform.
    :param framework:   ML framework.
    :param kind:        ML, tools or onnx2tf environment.
    :returns:           Environment directory.
    """
    resources = repo_root / "resources_downloaded"
    if platform == "windows":
        group = "windows-executorch" if framework == "executorch" else "windows"
        return resources / ("windows-tools" if kind == "tools" else group) / "env"
    return resources / ("env-onnx2tf" if kind == "onnx2tf" else "env")


def resolve_toolchain(platform: str, toolchain: str, machine_cfg: dict) -> tuple[str, str]:
    """Locate a CMake toolchain and its compiler directory.

    :param platform:    Selected host.
    :param toolchain:   Compiler family.
    :param machine_cfg: Machine settings.
    :returns:           Toolchain filename and optional PATH prefix.
    """
    family = "atfe" if toolchain == "llvm" else toolchain
    compiler, suffix = COMPILERS[family]
    binary = compiler + (".exe" if platform == "windows" else "")
    directory = machine_cfg.get(f"{family}_bin") or os.getenv(f"MLEK_{family.upper()}_BIN")
    if not directory and (program := shutil.which(binary)):
        directory = str(Path(program).parent)
    if not directory and platform == "windows":
        matches = sorted(p for root in windows_program_roots() for pattern in INSTALL_DIRS[family]
                         for p in root.glob(f"{pattern}/{binary}"))
        directory = str(matches[-1].parent) if matches else ""
    if not directory and platform in ("linux", "wsl") and sys.platform == "linux":
        matches = sorted(p for pattern in LINUX_INSTALL_DIRS[family]
                         for p in Path("/").glob(f"{pattern.lstrip('/')}/{binary}"))
        directory = str(matches[-1].parent) if matches else ""
    return f"bare-metal-{suffix}.cmake", directory or ""


def resolve_fvp_executable(repo_root: Path, platform: str, machine_cfg: dict,
                           prefer_key0: bool = False) -> Path:
    """Resolve the SSE-320 simulator.

    :param repo_root:   Repository directory.
    :param platform:    Selected host.
    :param machine_cfg: Machine settings.
    :param prefer_key0: Prefer the prepared Windows button-capable simulator.
    :returns:           Simulator path.
    """
    name = "FVP_Corstone_SSE-320"
    suffix = Path("models/Win64_VC2019") / f"{name}.exe"
    prepared = repo_root / "resources_downloaded/windows/corstone-320-key0" / suffix
    if platform == "windows" and prefer_key0 and prepared.is_file():
        return prepared
    if configured := (machine_cfg.get("fvp_path") or os.getenv("FVP_PATH")):
        return Path(configured).expanduser()
    binary = f"{name}.exe" if platform == "windows" else name
    if ((platform == "windows" and sys.platform == "win32")
            or (platform != "windows" and sys.platform == "linux")):
        if found := shutil.which(binary):
            return Path(found)
    if platform == "windows":
        matches = [root / "Arm" / name / suffix for root in windows_program_roots()
                   if (root / "Arm" / name / suffix).is_file()]
        return matches[0] if matches else Path("C:/Program Files/Arm") / name / suffix
    return (Path.home() / name / "models/Linux64_GCC-9.3" / name).expanduser()


def detect_wsl_host_ip(machine_cfg: dict) -> str:
    """Find the Windows endpoint of a WSL connection.

    :param machine_cfg: Machine settings.
    :returns:           Host address.
    """
    if host := machine_cfg.get("vsi_host") or os.getenv("VSI_VIDEO_HOST"):
        return host
    try:
        route = subprocess.check_output(["ip", "-4", "route", "show", "default"],
                                        text=True, stderr=subprocess.DEVNULL).split()
        return route[route.index("via") + 1]
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return "127.0.0.1"


def planned_wsl_host(machine_cfg: dict) -> str:
    """Read the kernel routing table for an exact WSL dry-run without launching ip.

    :param machine_cfg: Machine settings.
    :returns:           Configured host, default IPv4 gateway or mirrored-mode loopback.
    """
    if host := machine_cfg.get("vsi_host") or os.getenv("VSI_VIDEO_HOST"):
        return host
    try:
        routes = (line.split() for line in Path("/proc/net/route").read_text(
            encoding="ascii").splitlines()[1:])
        defaults = [(int(row[6]), row[2]) for row in routes
                    if len(row) >= 8 and row[1] == "00000000" and int(row[3], 16) & 2]
        if defaults:
            return socket.inet_ntoa(bytes.fromhex(min(defaults)[1])[::-1])
    except (ValueError, OSError):
        pass
    return "127.0.0.1"
