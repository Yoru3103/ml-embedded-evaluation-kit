# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Transfer checked model artifacts and input geometry from compilation to firmware."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath

from mlek_tools.use_case.model_names import compiled_model_name

from .runtime import Context, write_json


def sha256(path: Path) -> str:
    """Hash a model or firmware image in bounded memory.

    :param path:    Input file.
    :returns:       Lowercase hexadecimal SHA-256.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contract_path(ctx: Context) -> Path:
    """Locate the expected exporter report or normalized contract.

    :param ctx: Invocation.
    :returns:   Contract path.
    """
    model = ctx.cfg["model"]
    default = "export_report.json" if model["mode"] == "export_model" else "compile_contract.json"
    path = Path(model.get("contract_file") or default)
    if path.parent == Path("."):
        return ctx.root / model["output_dir"] / path
    return ctx.root / path


def planned_artifact(ctx: Context) -> Path:
    """Locate the expected output before a compile contract exists.

    :param ctx: Invocation.
    :returns:   Expected artifact.
    """
    model, build = ctx.cfg["model"], ctx.cfg["build"]
    source = Path(model.get("source_model", ""))
    output = ctx.root / model["output_dir"]
    if build.get("model_path"):
        return ctx.root / build["model_path"]
    if model["mode"] == "asr_zh":
        files = {
            "prepare": "dedicated-768k/zipformer_small_ctc_zh_u85_1024_dedicated_768k.pte",
            "int8_state": ("int8-state-768k/"
                           "zipformer_small_ctc_zh_u85_1024_dedicated_768k_int8_state.pte"),
            "shared": "int8-state-shared/zipformer_small_ctc_zh_u85_1024_shared_int8_state.pte",
        }
        source = Path("resources_downloaded/asr_zh") / files[model.get("sub_action", "prepare")]
    if model["mode"] in ("external", "default_resource", "asr_zh"):
        return ctx.root / source
    if model["mode"] == "vela":
        return vela_artifact(ctx)
    group = "pte" if build["framework"] == "executorch" else "tflm"
    name = model.get("artifact_name") or ("best.pte" if group == "pte" else "best_int8_vela.tflite")
    if ctx.usecase == "qrcode" and model["mode"] == "export_model" and source.suffix == ".pt2":
        name = qrcode_compile_name(model, ".pte")
    if model["mode"] == "fastcache":
        label = (f"{build['cache_size_kib']}k" if build["memory_mode"] == "Dedicated_Sram"
                 else "shared")
        return output / group / label / name
    fixed = {"hand_pose_pt2e": "hand_pose_u85-1024_ded_256KiB_mixed.pte",
             "pico_face": "pico_face.pte"}
    return output / fixed.get(model["mode"], f"{group}_{build['memory_mode']}/{name}")


def vela_artifact(ctx: Context) -> Path:
    """Resolve the deployment-specific name used for an on-device Vela artifact.

    :param ctx: Invocation.
    :returns:   Final TFLite path.
    """
    model = ctx.cfg["model"]
    native = vela_generated_path(ctx)
    if stem := model.get("artifact_stem"):
        return native.with_name(compiled_model_name(stem, configuration(model), ".tflite"))
    if ctx.usecase == "qrcode":
        return native.with_name(qrcode_compile_name(model, ".tflite"))
    return native


def vela_generated_path(ctx: Context) -> Path:
    """Locate the output name assigned by the native Vela CLI.

    :param ctx: Invocation.
    :returns:   Path before any rename.
    """
    model = ctx.cfg["model"]
    return ctx.root / model["output_dir"] / f"{Path(model['source_model']).stem}_vela.tflite"


def qrcode_compile_name(model: dict, suffix: str) -> str:
    """Resolve a QR-code artifact name from its effective compiler flags.

    :param model:   Resolved model settings.
    :param suffix:  Deployment format extension.
    :returns:       Compiled artifact basename.
    """
    size = model["image_size"]
    width, height = (model.get(dim) or size for dim in ("image_width", "image_height"))
    return compiled_model_name(f"qrcod_{width}x{height}",
                               configuration(model) | {"output_type": model.get("output_type")},
                               suffix)


def configuration(model: dict) -> dict:
    """Translate model settings to exporter configuration names.

    :param model:   Model settings.
    :returns:       Requested contract settings.
    """
    fields = ("memory_mode", "system_config", "arena_cache_size", "preprocessing")
    result = {key: model[key] for key in fields if model.get(key) not in (None, "")}
    if model.get("accelerator_config"):
        result["target"] = model["accelerator_config"]
    return result


def relative_artifact(artifact: Path, report: Path) -> str:
    """Store a relocatable artifact path when the report shares its filesystem drive.

    :param artifact:    Exported file.
    :param report:      Report destination.
    :returns:           Portable path string.
    """
    try:
        return Path(os.path.relpath(artifact, report.parent)).as_posix()
    except ValueError:
        return str(artifact.resolve())


def publish(ctx: Context, artifact: Path):
    """Record a successfully produced or supplied artifact.

    :param ctx:         Invocation.
    :param artifact:    Compiled model file.
    """
    ctx.require(artifact, "Supply the target-compatible model or run its exporter first")
    path = contract_path(ctx)
    print(f"Write {path} with SHA-256 of {artifact}")
    if not ctx.dry:
        fields = {key: ctx.cfg["model"][key] for key in
                    ("image_size", "image_width", "image_height", "labels_path", "num_classes")
                    if ctx.cfg["model"].get(key)}
        location = relative_artifact(artifact, path)
        if labels := fields.get("labels_path"):
            fields["labels_path"] = relative_artifact(ctx.root / labels, path)
        write_json(path, {"status": "completed", "configuration": configuration(ctx.cfg["model"]),
                          "model_path": location, "model_sha256": sha256(artifact),
                          "contract": fields})


def artifact_path(value: str, report: Path, previous_root: str = "") -> Path:
    """Resolve relative artifacts and relocate copied export directories.

    :param value:           Recorded path.
    :param report:          Current report.
    :param previous_root:   Original exporter output directory.
    :returns:               Local artifact path.
    """
    if PureWindowsPath(value).drive and previous_root:
        original = PureWindowsPath(value)
        if original.is_relative_to(previous_root):
            return report.parent.joinpath(*original.relative_to(previous_root).parts)
    path = Path(value)
    if previous_root and path.is_relative_to(previous_root):
        return report.parent / path.relative_to(previous_root)
    return report.parent / path


def geometry(report: dict, path: Path) -> dict:
    """Read input geometry and labels from exporter metadata.

    :param report:  Parsed report.
    :param path:    Current report location.
    :returns:       Build parameters.
    """
    config = report.get("configuration", {})
    metadata = report | config | report.get("contract", {})
    result = {k: metadata[k] for k in ("image_size", "image_width", "image_height", "num_classes")
              if metadata.get(k)}
    size = result.get("image_size")
    if isinstance(size, list):
        result["image_width"], result["image_height"] = result.pop("image_size")
    elif size:
        result.setdefault("image_width", size)
        result.setdefault("image_height", size)
    if labels := metadata.get("labels_path") or report.get("labels_file"):
        result["labels_path"] = str(artifact_path(labels, path, config.get("output_dir", "")))
    if preprocessing := metadata.get("preprocessing"):
        result.update(preprocessing=preprocessing, resize_mode=preprocessing.removeprefix("mlek-"))
    return result



def check_settings(actual: dict, model: dict, build: dict):
    """Verify the selected artifact against compiler and firmware settings.

    :param actual:  Reported configuration for this artifact.
    :param model:   Compiler configuration.
    :param build:   Firmware configuration.
    """
    firmware = {}
    if mode := build.get("memory_mode"):
        firmware["memory_mode"] = mode
    if mode == "Dedicated_Sram" and "cache_size_kib" in build:
        firmware["arena_cache_size"] = int(build["cache_size_kib"] * 1024)
    if build.get("npu_id") and build.get("npu_config_id") and model.get("accelerator_config"):
        firmware["target"] = f"ethos-{build['npu_id'].lower()}-{build['npu_config_id'][1:]}"
    for expected in (configuration(model), firmware):
        for key, value in expected.items():
            if key == "preprocessing" and {value, actual.get(key)} <= {"crop", "mlek-crop"}:
                continue
            if actual.get(key) != value:
                raise ValueError(f"Contract expected {key}={value}, found {actual.get(key)}")


def load_contract(path: Path, model: dict, build: dict) -> dict:
    """Verify a report and extract CMake inputs for the selected framework.

    :param path:    Contract or export report.
    :param model:   Expected compilation settings.
    :param build:   Firmware settings.
    :returns:       Checked build field overrides.
    """
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "completed":
        raise ValueError(f"Incomplete model contract: {path}")
    config = report.get("configuration", {})
    mode = build.get("memory_mode") or model.get("memory_mode")
    group = "pte" if build["framework"] == "executorch" else "tflm"
    record = report if "model_path" in report else report.get(group, {}).get(mode, {})
    value = record.get("model_path") or record.get("path")
    if not value:
        raise ValueError(f"No {group} artifact for {mode} in {path}")
    actual = config | record
    if group in report and config.get("memory_mode") == "all":
        actual["memory_mode"] = record.get("memory_mode", mode)
    check_settings(actual, model, build)
    artifact = artifact_path(value, path, config.get("output_dir", "")).resolve()
    if not artifact.is_file():
        raise ValueError(f"Missing model artifact {artifact}. Run mlek.py compile")
    digest = record.get("model_sha256") or record.get("sha256")
    if ("model_path" in report or digest) and digest != sha256(artifact):
        raise ValueError(f"Model SHA-256 mismatch: {artifact}")
    fields = geometry(report, path) | {"model_path": str(artifact)}
    return fields | asr_companion(report, path, build)


def asr_companion(report: dict, path: Path, build: dict) -> dict:
    """Resolve the second checked model in a combined keyword/ASR contract.

    :param report:  Loaded model report containing the optional ASR companion.
    :param path:    Current report location.
    :param build:   Firmware settings.
    :returns:       Updated CMake paths, if a companion was recorded.
    """
    if not (record := report.get("asr_model")):
        return {}
    previous = report.get("configuration", {}).get("output_dir", "")
    artifact = artifact_path(record["path"], path, previous).resolve()
    if not artifact.is_file():
        raise ValueError(f"Missing ASR companion model {artifact}. Run mlek.py setup")
    if sha256(artifact) != record["sha256"]:
        raise ValueError(f"ASR model SHA-256 mismatch: {artifact}")
    key = "kws_asr_MODEL_PATH_ASR"
    options = build.get("cmake_options", {})
    return {"cmake_options": options | {key: options.get(key) or str(artifact)}}
