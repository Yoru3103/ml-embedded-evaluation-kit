# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Dispatch to repository exporters and publish the compile-to-build handoff."""

import os
import shlex

from .config import resolve
from .contract import contract_path, load_contract, planned_artifact, publish, vela_generated_path
from .model_assets import default_files, manifest
from .runtime import Command, Context, write_json

LINUX_MODEL_MODES = ("export_model", "hand_pose_pt2e", "asr_zh", "qrcode_qoperator")


def requires_linux(ctx: Context) -> bool:
    """Check whether the selected model is to be compiled on Linux or WSL.

    :param ctx: Invocation.
    :returns:   Whether this model compilation requires Linux or WSL.
    """
    model = ctx.cfg["model"]
    return bool(model.get("linux_only")) or model["mode"] in LINUX_MODEL_MODES


def options(model: dict, mapping: dict) -> Command:
    """Translate configured values into argument pairs.

    :param model:   Input settings.
    :param mapping: Setting to option name.
    :returns:       Arguments with empty optional fields omitted.
    """
    args = []
    for key, flag in mapping.items():
        if model.get(key):
            args.extend([flag, str(model[key])])
    return args


def export_command(model: dict) -> Command:
    """Build the invocation of the unified repository exporter.

    :param model:   Model section.
    :returns:       Script name and arguments.
    """
    mapping = {"source_model": "--model", "output_dir": "--output-dir",
               "image_size": "--image-size",
               "image_width": "--image-width", "image_height": "--image-height",
               "calibration_dir": "--calibration-dir", "validation_dir": "--validation-dir",
               "preprocessing": "--preprocessing", "output_type": "--output-type",
               "data_yaml": "--data", "accelerator_config": "--target",
               "system_config": "--system-config", "vela_config": "--vela-config",
               "arena_cache_size": "--arena-cache-size", "memory_mode": "--memory-mode"}
    target = model["format"]
    if model.get("preprocessing") == "crop":
        model = model | {"preprocessing": "mlek-crop"}
    return ["scripts/export_model.py", "--to", "tflite" if target == "tflm" else target,
            *options(model, mapping)]


def adapter(model: dict) -> Command:
    """Select an existing model-specific compiler.

    :param model:   Model settings.
    :returns:       Python script or module and arguments.
    """
    mode = model["mode"]
    if mode == "export_model":
        return export_command(model)
    if mode == "vela":
        mapping = {"accelerator_config": "--accelerator-config", "system_config": "--system-config",
                   "memory_mode": "--memory-mode", "vela_config": "--config",
                   "arena_cache_size": "--arena-cache-size", "output_dir": "--output-dir"}
        return ["-m", "ethosu.vela", model["source_model"], *options(model, mapping)]
    if mode == "asr_zh":
        actions = {"prepare": "prepare_asr_zh", "int8_state": "export_asr_zh_int8_state",
                   "shared": "recompile_asr_zh_shared_pte"}
        action = model.get("sub_action", "prepare")
        if action not in actions:
            raise ValueError(f"Unknown ASR export sub_action {action}")
        return [f"scripts/model_export/asr_zh/{actions[action]}.py",
                *options(model, {"source_model": "--zipformer-root"})]
    adapters = {
        "qrcode_qoperator": (["scripts/export_qrcode_qoperator.py"],
                             {"source_model": "--model", "output_dir": "--output-dir"}),
        "fastcache": (["scripts/model_export/tools/compile_fastcache.py"],
                      {"source_model": "--model-root", "output_dir": "--output-root",
                       "format": "--format", "accelerator_config": "--target",
                       "memory_mode": "--memory-mode", "system_config": "--system-config"}),
        "hand_pose_pt2e": (["scripts/py/requantize_hand_pose.py"],
                           {"source_model": "--weights", "output_dir": "--output",
                            "calibration_list": "--calibration-list",
                            "vela_config": "--vela-ini"}),
        "pico_face": (["-m", "mlek_tools.pico_face.export"],
                      {"source_model": "--checkpoints", "output_dir": "--output",
                       "vela_config": "--vela-config", "memory_mode": "--memory-mode"}),
    }
    prefix, mapping = adapters[mode]
    return prefix + options(model, mapping)


def check_supplied_model(ctx: Context, artifact: str):
    """Verify the default model and publish its contract when the preset uses one.

    :param ctx:         Invocation.
    :param artifact:    Resolved default model path.
    """
    build = ctx.cfg["build"]
    model = ctx.cfg["model"]
    if default_files(ctx, manifest(ctx)):
        report = contract_path(ctx)
        ctx.require(report, "Run mlek.py setup to install the published model")
        if not ctx.dry:
            load_contract(report, model, build)
        return
    if model["mode"] == "external":
        publish(ctx, ctx.root / (model.get("source_model") or artifact))
        return
    guidance = f"Run mlek.py setup {ctx.cfg['meta']['name']}"
    if ctx.windows and build["framework"] == "executorch":
        guidance = "Provide a compatible precompiled PTE or prepare it on Linux/WSL first"
    path = ctx.root / artifact
    ctx.require(path, guidance)
    if build.get("from_contract"):
        publish(ctx, path)


def compile_model(ctx: Context):
    """Execute the selected compiler or validate a supplied model.

    :param ctx: Invocation.
    """
    model = ctx.cfg["model"]
    build = ctx.cfg["build"]
    mode = model["mode"]
    artifact = build.get("model_path") or model.get("source_model", "")
    if ctx.windows and requires_linux(ctx):
        linux_plan(ctx)
        return
    if mode in ("default_resource", "external"):
        check_supplied_model(ctx, artifact)
        return
    if mode == "fastcache" and ctx.cfg["meta"]["name"] == "gesture_detection":
        gesture_fastcache(ctx)
        return
    if mode == "hand_pose_pt2e" and model.get("vela_config"):
        ctx.require(ctx.root / model["vela_config"],
                    "Supply the hand-pose Vela INI with Ethos_U85_SYS_DRAM_1024")
    args = adapter(model)
    if ctx.args.jobs and mode in ("export_model", "hand_pose_pt2e"):
        args.extend(["--threads", ctx.args.jobs])
    if mode == "fastcache" and model.get("memory_mode") == "Dedicated_Sram":
        args.extend(["--cache-kib", build["cache_size_kib"]])
    if mode != "export_model" and not ctx.dry:
        write_json(contract_path(ctx), {"status": "started"})
    paths = [ctx.root / ("scripts/py" if mode == "pico_face" else "scripts")]
    if mode == "hand_pose_pt2e" and model.get("pt2pte_path"):
        paths.append(ctx.root / model["pt2pte_path"])
    ctx.run([ctx.python(), *args, *model.get("extra_args", [])],
            {"PYTHONPATH": os.pathsep.join(map(str, paths))})
    if mode == "export_model":
        path = contract_path(ctx)
        ctx.require(path, "Inspect the exporter's output directory")
        if not ctx.dry:
            load_contract(path, model, build)
        return
    publish_compiled(ctx)


def publish_compiled(ctx: Context):
    """Give configured Vela artifacts a deployment-specific name and register the output.

    :param ctx: Invocation.
    """
    path = planned_artifact(ctx)
    if ctx.cfg["model"]["mode"] == "vela" and not ctx.cfg["build"].get("model_path"):
        generated = vela_generated_path(ctx)
        if generated != path:
            ctx.require(generated, "Inspect Vela compilation output")
            print(f"Rename {generated} -> {path}")
            if not ctx.dry:
                generated.replace(path)
    publish(ctx, path)


def gesture_fastcache(ctx: Context):
    """Recompile the 10-class checkpoint with the gesture-specific cache script.

    :param ctx: Invocation.
    """
    model = ctx.cfg["model"]
    settings = {"accelerator_config": "ethos-u85-1024", "memory_mode": "Dedicated_Sram",
                "system_config": "Ethos_U85_SYS_DRAM_Mid_1024", "format": "pte",
                "vela_config": "scripts/vela/default_vela.ini"}
    for key, value in settings.items():
        if model.get(key) != value:
            raise ValueError(f"Gesture fast-cache uses model.{key}={value}")
    env = {"FASTCACHE_ROOT": str(ctx.root / model["output_dir"]), "MLEK_VENV": str(ctx.venv()),
           "PT_SOURCE": str(ctx.root / model["source_model"])}
    if not ctx.dry:
        write_json(contract_path(ctx), {"status": "started"})
    ctx.run(["bash", "scripts/compile_gesture_fastcache.sh", "pte",
             ctx.cfg["build"]["cache_size_kib"]], env)
    publish(ctx, planned_artifact(ctx))


def linux_plan(ctx: Context):
    """Describe the Windows handoff with the fully resolved WSL compiler command.

    :param ctx: Invocation.
    """
    name, variant = ctx.cfg["meta"]["name"], ctx.cfg["variant"]
    retry = ["python3", "mlek.py", "compile", name, "--variant", variant, "--platform", "wsl"]
    if ctx.args.jobs:
        retry.extend(["--jobs", str(ctx.args.jobs)])
    for setting in ctx.args.settings:
        retry.extend(["--set", setting])
    setup = retry[:2] + ["setup", *retry[3:]]
    contract = contract_path(ctx).name
    message = ("Run on Linux/WSL: " + shlex.join(retry)
               + "\nPrepare the Linux/WSL environment first: " + shlex.join(setup)
               + f"\nMake the compiled model and {contract} available to Windows. Use the same "
                 "checkout or configure machine.wsl.model_output_root in the WSL checkout. "
                 "Then run Windows setup and build with the same use case and variant.")
    if not ctx.dry:
        raise ValueError(message)
    print(message)
    compile_model(Context(ctx.root, resolve(ctx.root, name, "wsl", variant, ctx.args.settings),
                          ctx.args))
