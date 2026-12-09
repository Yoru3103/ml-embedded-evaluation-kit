# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Configure CMake, build the requested firmware target and record provenance."""

import os
import shutil

from . import windows_configure
from .contract import contract_path, load_contract, planned_artifact, sha256
from .runtime import Command, Context, write_json

GLOBAL_OPTIONS = {"framework": "ML_FRAMEWORK", "build_type": "CMAKE_BUILD_TYPE",
                  "target_platform": "TARGET_PLATFORM", "target_subsystem": "TARGET_SUBSYSTEM",
                  "npu_enabled": "ETHOS_U_NPU_ENABLED", "npu_id": "ETHOS_U_NPU_ID",
                  "npu_config_id": "ETHOS_U_NPU_CONFIG_ID",
                  "memory_mode": "ETHOS_U_NPU_MEMORY_MODE",
                  "timing_adapter_enabled": "ETHOS_U_NPU_TIMING_ADAPTER_ENABLED",
                  "pmu_group": "ETHOS_U_NPU_PMU_GROUP", "use_single_input": "USE_SINGLE_INPUT",
                  "interactive_mode": "INTERACTIVE_MODE",
                  "cpu_profile_enabled": "CPU_PROFILE_ENABLED",
                  "display_enabled": "MPS4_DISPLAY_ENABLED", "vsi_enabled": "FVP_VSI_ENABLED",
                  "semihosting_enabled": "SEMIHOSTING_ENABLED"}
CASE_OPTIONS = {"model_path": "MODEL_PATH", "input_path": "FILE_PATH",
                "activation_buf_sz": "ACTIVATION_BUF_SZ", "image_size": "IMAGE_SIZE",
                "image_width": "IMAGE_WIDTH", "image_height": "IMAGE_HEIGHT",
                "num_classes": "NUM_CLASSES", "resize_mode": "IMAGE_RESIZE_MODE"}


def definitions(ctx: Context, build: dict) -> dict:
    """Translate schema fields into repository CMake cache definitions.

    :param ctx:     Invocation.
    :param build:   Contract-resolved build configuration.
    :returns:       CMake definitions.
    """
    result = {option: build[key] for key, option in GLOBAL_OPTIONS.items()
              if build.get(key) not in ("", None)}
    result.update(USE_CASE_BUILD=ctx.usecase, MLEK_PYTHON_VENV=ctx.venv().as_posix(),
                  RESOURCES_PATH=ctx.venv().parent.as_posix(),
                  FPGA_PLATFORM_SSE_320=build["deployment"] == "fpga",
                  ETHOS_U_NPU_CACHE_SIZE=int(build["cache_size_kib"] * 1024))
    if build["target_platform"] != "native":
        result["CMAKE_TOOLCHAIN_FILE"] = (ctx.root / "scripts/cmake/toolchains"
                                          / ctx.toolchain()[0]).as_posix()
    if ctx.windows:
        result["CMAKE_MAKE_PROGRAM"] = (ctx.python("tools").parent / "ninja.exe").as_posix()
    if path := build.get("ta_config_file"):
        result["TA_CONFIG_FILE"] = (ctx.root / path).as_posix()
    labels = {"qrcode": "LABELS_FILE", "img_class": "LABELS_TXT_FILE"}
    for key, option in (CASE_OPTIONS | {"labels_path": labels.get(ctx.usecase,
                                                                  "LABELS_YAML_FILE")}).items():
        if value := build.get(key):
            if key.endswith("_path"):
                value = (ctx.root / value).as_posix()
            result[f"{ctx.usecase}_{option}"] = value
    return result | build.get("cmake_options", {})


def cmake_value(value: object) -> str:
    """Format a TOML setting for CMake.

    :param value:   Cache entry.
    :returns:       CMake representation.
    """
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    return str(value)


def build_firmware(ctx: Context):
    """Configure and compile a firmware target.

    :param ctx: Invocation.
    """
    build = ctx.cfg["build"].copy()
    if build.get("from_contract"):
        path = contract_path(ctx)
        ctx.require(path, "Run the compile stage first")
        if path.is_file():
            build.update(load_contract(path, ctx.cfg["model"], build))
        elif not build.get("model_path"):
            build["model_path"] = str(planned_artifact(ctx))
    if not build.get("model_path") and ctx.cfg["model"]["mode"] in ("external", "default_resource"):
        build["model_path"] = ctx.cfg["model"]["source_model"]
    cache = {key: cmake_value(value) for key, value in definitions(ctx, build).items()}
    cmake = ctx.python("tools").parent / "cmake.exe" if ctx.windows else "cmake"
    generator = "Ninja" if ctx.windows or shutil.which("ninja") else "Unix Makefiles"
    configure: Command = [cmake, "-S", ctx.root, "-B", ctx.build_dir, "-G", generator]
    if build.get("ta_config_file"):
        configure.extend(["-U", "SRAM_*", "-U", "EXT_*"])
    configure.extend(f"-D{key}={value}" for key, value in cache.items())
    compile_args = [cmake, "--build", ctx.build_dir, "--target", f"mlek_{ctx.usecase}",
                    "-j", ctx.jobs]
    extra = build_environment(ctx)
    model = ctx.root / cache.get(f"{ctx.usecase}_MODEL_PATH", "")
    if cache.get(f"{ctx.usecase}_MODEL_PATH"):
        ctx.require(model, "Run setup or compile before building")
    info = ctx.build_dir / "build-info.json"
    if not ctx.dry:
        info.unlink(missing_ok=True)
    if ctx.windows and build["framework"] == "tflm" and not ctx.dry:
        windows_configure.configure(ctx, configure, extra)
    else:
        ctx.run(configure, extra)
    ctx.run(compile_args, extra)
    print(f"Firmware {ctx.firmware}\nWrite {info}")
    if not ctx.dry:
        write_json(info, {"status": "built", "use_case": ctx.usecase,
                          "usecase": ctx.cfg["meta"]["name"],
                          "variant": ctx.cfg["variant"], "platform": ctx.cfg["platform"],
                          "framework": build["framework"], "toolchain": build["toolchain"],
                          "model_path": str(model), "model_sha256": sha256(model) if model.is_file()
                          else "", "configuration": cache,
                          "configure_command": list(map(str, configure)),
                          "build_command": list(map(str, compile_args))})



def build_environment(ctx: Context) -> dict[str, str]:
    """Prepend the selected compiler, build tools and generators to the child PATH.

    :param ctx: Invocation.
    :returns:   Build environment overrides.
    """
    separator = ";" if ctx.windows else ":"
    directory = ctx.toolchain()[1]
    paths = [directory, str(ctx.python("tools").parent), str(ctx.python().parent)]
    prefixes = list(dict.fromkeys(p for p in paths if p))
    result = {"PATH": separator.join([*prefixes, os.environ.get("PATH", os.defpath)])}
    if directory:
        family = ctx.cfg["build"]["toolchain"]
        key = "ATFE" if family == "llvm" else family.upper()
        result[f"MLEK_{key}_BIN"] = directory
    return result
