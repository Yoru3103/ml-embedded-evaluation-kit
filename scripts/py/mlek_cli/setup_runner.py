# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Prepare managed host tools and framework-specific Python environments."""

import shutil
import sys

from .runtime import Context

WINDOWS_PACKAGES = {"1.3.1": ("2.12.0", "0.17.0"), "1.5.1": ("2.14.0", "0.18.0")}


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


def executorch_windows(ctx: Context):
    """Match the Windows Python runtime and host flatc to the pinned submodule.

    :param ctx: Invocation.
    """
    source = ctx.root / "dependencies/executorch"
    version_file = source / "version.txt"
    ctx.require(version_file, "Run git submodule update --init --recursive")
    version = version_file.read_text(encoding="utf-8").strip() if version_file.exists() else "1.5.1"
    if version not in WINDOWS_PACKAGES:
        raise ValueError(f"Unsupported ExecuTorch source version {version}")
    torch, torchao = WINDOWS_PACKAGES[version]
    ctx.run([ctx.python(framework="executorch"), "-m", "pip", "install", f"executorch=={version}",
             f"torch=={torch}", f"torchao=={torchao}"])
    cmake = source / "third-party/CMakeLists.txt"
    ctx.require(cmake, "Initialize the ExecuTorch submodules")
    if cmake.exists() and "if(FLATC_EXECUTABLE)" in cmake.read_text(encoding="utf-8"):
        return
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


def install_framework(ctx: Context, framework: str):
    """Install framework packages and optional use-case resources.

    :param ctx:         Invocation.
    :param framework:   Framework environment to prepare.
    """
    profile = ctx.cfg["setup"]
    python = ctx.python(framework=framework)
    ensure_venv(ctx, "ml", framework)
    pip = [python, "-m", "pip"]
    if ctx.windows and framework == "executorch":
        executorch_windows(ctx)
    if profile.get("use_default_resources"):
        flags = []
        for config in profile.get("additional_npu_configs", []):
            flags.extend(["--additional-npu-config-name", config])
        if cache := ctx.cfg["model"].get("arena_cache_size"):
            flags.extend(["--arena-cache-size", cache])
        ctx.run([python, "set_up_default_resources.py", "--ml-framework", framework,
                 "--use-case", profile.get("default_resource_use_case") or ctx.usecase,
                 "--downloads-dir", ctx.venv(framework=framework).parent,
                 "--parallel", ctx.jobs, *flags])
    else:
        ctx.run([*pip, "install", "-e", "scripts/py[tflite]", "-r",
                 "scripts/py/requirements-common.txt"])
        if framework == "executorch" and not ctx.windows:
            ctx.run([*pip, "install", "-r", "scripts/py/requirements-executorch.txt"])
    if packages := profile.get("extra_packages"):
        ctx.run([*pip, "install", *packages])
    for path in profile.get("extra_requirements", []):
        ctx.run([*pip, "install", "-r", path])
    if ctx.windows:
        ctx.run([*pip, "uninstall", "-y", "cmake", "ninja"])


def setup(ctx: Context):
    """Prepare all configured environments.

    :param ctx: Invocation.
    """
    profile = ctx.cfg["setup"]
    if ctx.windows:
        ensure_venv(ctx, "tools")
        ctx.run([ctx.python("tools"), "-m", "pip", "install", "cmake", "ninja"])
    frameworks = profile.get("environment", ctx.cfg["build"]["framework"])
    for framework in (("tflm", "executorch") if frameworks == "both" else (frameworks,)):
        install_framework(ctx, framework)
    if profile.get("onnx2tf_venv") and not ctx.windows:
        ensure_venv(ctx, "onnx2tf")
        ctx.run([ctx.python("onnx2tf"), "-m", "pip", "install", "-r",
                 "scripts/py/requirements-onnx2tf.txt"])
