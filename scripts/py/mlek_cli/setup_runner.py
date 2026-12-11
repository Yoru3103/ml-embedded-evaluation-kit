# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Prepare managed host tools and framework-specific Python environments."""

import shutil
import sys

from . import model_assets
from .build_runner import build_environment
from .runtime import Command, Context

WINDOWS_PACKAGES = {"1.3.1": ("2.12.0", "0.17.0"), "1.5.1": ("2.14.0", "0.18.0")}
ENSURE_REQUIREMENTS = "scripts/py/mlek_tools/setup/ensure_requirements.py"


def ensure_venv(ctx: Context, kind: str, framework: str = ""):
    """Create a missing managed environment with a supported interpreter.

    :param ctx:         Invocation.
    :param kind:        Environment purpose.
    :param framework:   Framework selection.
    """
    if ctx.python(kind, framework).is_file():
        print(f"Reuse {ctx.venv(kind, framework)}")
        return
    if ctx.windows:
        launcher = ["py", "-3.12"]
    elif (3, 10) <= sys.version_info[:2] <= (3, 12):
        launcher = [sys.executable]
    else:
        launcher = [next((path for version in ("3.12", "3.11", "3.10")
                          if (path := shutil.which("python" + version))), "python3.12")]
    ctx.run([*launcher, "-m", "venv", ctx.venv(kind, framework)])


def executorch_windows(ctx: Context) -> list[str]:
    """Match host flatc and Python package versions to the pinned Windows submodule.

    :param ctx: Invocation.
    :returns:   Required Python packages for the selected ExecuTorch version.
    """
    source = ctx.root / "dependencies/executorch"
    version_file = source / "version.txt"
    ctx.require(version_file, "Run git submodule update --init --recursive")
    version = version_file.read_text(encoding="utf-8").strip() if version_file.exists() else "1.5.1"
    if version not in WINDOWS_PACKAGES:
        raise ValueError(f"Unsupported ExecuTorch source version {version}")
    torch, torchao = WINDOWS_PACKAGES[version]
    packages = [f"executorch=={version}", f"torch=={torch}", f"torchao=={torchao}"]
    cmake = source / "third-party/CMakeLists.txt"
    ctx.require(cmake, "Initialize the ExecuTorch submodules")
    if cmake.exists() and "if(FLATC_EXECUTABLE)" in cmake.read_text(encoding="utf-8"):
        return packages
    if version == "1.3.1":
        patch = ctx.root / "scripts/windows/patches/executorch-host-flatc.patch"
        apply = ["git", "-C", source, "apply"]
        if cmake.exists() and "MLEK_HOST_FLATC" in cmake.read_text(encoding="utf-8"):
            ctx.run([*apply, "--reverse", "--check", patch])
        else:
            ctx.run([*apply, "--check", patch])
            ctx.run([*apply, patch])
    elif not ctx.dry:
        raise ValueError(f"ExecuTorch {version} must support FLATC_EXECUTABLE")
    return packages


def install_framework(ctx: Context, framework: str):
    """Install framework packages and optional use-case resources.

    :param ctx:         Invocation.
    :param framework:   Framework environment to prepare.
    """
    profile = ctx.cfg["setup"]
    python = ctx.python(framework=framework)
    ensure_venv(ctx, "ml", framework)
    windows_et = ctx.windows and framework == "executorch"
    extra = build_environment(ctx) if ctx.windows else None
    packages: Command = list(profile.get("extra_packages", []))
    for path in profile.get("extra_requirements", []):
        packages.extend(["-r", path])
    if profile.get("use_default_resources") and not windows_et:
        flags = []
        if ctx.windows:
            flags.extend(["--requirements-file", "scripts/py/requirements-model.txt"])
        for config in profile.get("additional_npu_configs", []):
            flags.extend(["--additional-npu-config-name", config])
        if cache := ctx.cfg["model"].get("arena_cache_size"):
            flags.extend(["--arena-cache-size", cache])
        ctx.run([python, "set_up_default_resources.py", "--ml-framework", framework,
                 "--use-case", profile.get("default_resource_use_case") or ctx.usecase,
                 "--downloads-dir", ctx.venv(framework=framework).parent,
                 "--parallel", ctx.jobs, *flags], extra)
    else:
        packages.extend(["-e", "scripts/py[tflite]", "-r", "scripts/py/requirements-common.txt"])
        if windows_et:
            packages.extend(executorch_windows(ctx))
            if profile.get("use_default_resources"):
                print("Windows ExecuTorch setup uses a precompiled PTE. Prepare it on Linux/WSL "
                      "if needed and place it at the model path shown by mlek.py show.")
        elif framework == "executorch":
            packages.extend(["-r", "scripts/py/requirements-executorch.txt"])
    if packages:
        ctx.run([python, ENSURE_REQUIREMENTS, *packages], extra)


def setup(ctx: Context):
    """Prepare all configured environments.

    :param ctx: Invocation.
    """
    profile = ctx.cfg["setup"]
    model_assets.prepare(ctx)
    if ctx.windows:
        ensure_venv(ctx, "tools")
        ctx.run([ctx.python("tools"), ENSURE_REQUIREMENTS, "cmake", "ninja"])
    frameworks = profile.get("environment", ctx.cfg["build"]["framework"])
    for framework in (("tflm", "executorch") if frameworks == "both" else (frameworks,)):
        install_framework(ctx, framework)
    if profile.get("onnx2tf_venv") and not ctx.windows:
        ensure_venv(ctx, "onnx2tf")
        ctx.run([ctx.python("onnx2tf"), ENSURE_REQUIREMENTS, "-r",
                 "scripts/py/requirements-onnx2tf.txt"])
