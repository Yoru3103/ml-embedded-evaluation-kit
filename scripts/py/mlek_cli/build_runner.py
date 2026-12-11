# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Configure CMake, build the requested firmware target and record provenance."""

import os
import shutil

from . import windows_configure
from .compile_runner import requires_linux
from .contract import contract_path, load_contract, planned_artifact, sha256
from .model_assets import default_files, manifest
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
                "activation_buf_sz": "ACTIVATION_BUF_SZ"}
LABEL_OPTIONS = dict.fromkeys(("asr", "img_class", "kws", "kws_zh", "vww"),
                              "LABELS_TXT_FILE") | {
    "qrcode": "LABELS_FILE", "yolov8_detection": "LABELS_YAML_FILE",
    "yolov8_pose": "LABELS_YAML_FILE",
}
GEOMETRY_OPTIONS = {"image_size": "IMAGE_SIZE", "num_classes": "NUM_CLASSES"}
SIZED_INPUTS = {
    "img_class": {"image_size": "IMAGE_SIZE"}, "object_detection": {"image_size": "IMAGE_SIZE"},
    "vww": {"image_size": "IMAGE_SIZE"}, "yolov8_pose": GEOMETRY_OPTIONS,
    "yolov8_detection": GEOMETRY_OPTIONS | {"resize_mode": "IMAGE_RESIZE_MODE"},
    "qrcode": {"image_width": "IMAGE_WIDTH", "image_height": "IMAGE_HEIGHT",
               "resize_mode": "IMAGE_RESIZE_MODE"},
}
DUAL_MODEL_PATHS = {"kws_asr_MODEL_PATH_KWS", "kws_asr_MODEL_PATH_ASR",
                    "kws_asr_LABELS_TXT_FILE_KWS", "kws_asr_LABELS_TXT_FILE_ASR"}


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
    result["CMAKE_TOOLCHAIN_FILE"] = (ctx.root / "scripts/cmake/toolchains"
                                      / ctx.toolchain()[0]).as_posix()
    if ctx.windows:
        result["CMAKE_MAKE_PROGRAM"] = (ctx.python("tools").parent / "ninja.exe").as_posix()
    if path := build.get("ta_config_file"):
        result["TA_CONFIG_FILE"] = (ctx.root / path).as_posix()
    options = CASE_OPTIONS | SIZED_INPUTS.get(ctx.usecase, {})
    if ctx.usecase in LABEL_OPTIONS:
        options["labels_path"] = LABEL_OPTIONS[ctx.usecase]
    elif build.get("labels_path"):
        raise ValueError(f"{ctx.usecase} has no single labels_path option. Use build.cmake_options")
    if ctx.usecase == "kws_asr":
        options["model_path"] = "MODEL_PATH_KWS"
    if ctx.usecase == "inference_runner":
        del options["input_path"]
        if ctx.dynamic_model:
            del options["model_path"]
    for key, option in options.items():
        if value := build.get(key):
            if key.endswith("_path"):
                value = (ctx.root / value).as_posix()
            result[f"{ctx.usecase}_{option}"] = value
    overrides = build.get("cmake_options", {})
    return result | {key: (ctx.root / value).as_posix() if key in DUAL_MODEL_PATHS else value
                     for key, value in overrides.items()}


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
        ctx.require(path, model_guidance(ctx))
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
    if build["target_platform"] != "native" and not ctx.dry and not ctx.toolchain()[1]:
        family = "atfe" if build["toolchain"] == "llvm" else build["toolchain"]
        raise ValueError(f"Toolchain '{family}' compiler not found. "
                         f"Set machine.{family}_bin in configs/machine.local.toml "
                         f"or MLEK_{family.upper()}_BIN")
    model_option = "kws_asr_MODEL_PATH_KWS" if ctx.usecase == "kws_asr" else (
        f"{ctx.usecase}_MODEL_PATH")
    model = ctx.root / cache.get(model_option, "")
    if cache.get(model_option):
        ctx.require(model, "Run setup or compile before building")
    additional_model = cache.get("kws_asr_MODEL_PATH_ASR") if ctx.usecase == "kws_asr" else ""
    if additional_model:
        ctx.require(ctx.root / additional_model, "Run setup for the second KWS+ASR model")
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
                          "additional_models": {
                              additional_model: sha256(ctx.root / additional_model)
                          } if additional_model else {},
                          "configure_command": list(map(str, configure)),
                          "build_command": list(map(str, compile_args))})



def model_guidance(ctx: Context) -> str:
    """Explain the prerequisite for a missing build contract.

    :param ctx: Invocation.
    :returns:   How to prepare the selected model.
    """
    if default_files(ctx, manifest(ctx)):
        return "Run mlek.py setup for this use case and variant"
    if ctx.windows and requires_linux(ctx):
        return ("Run the compile stage on Linux/WSL with the same variant. "
                "Use the same checkout or set machine.wsl.model_output_root "
                "in the WSL checkout to the mounted Windows build/models directory")
    return "Run the compile stage first"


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
