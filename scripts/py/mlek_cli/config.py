# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Load versioned profiles and fold machine, platform, variant and user overrides."""

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from typing import Any

from .env import PLATFORMS

MODEL_MODES = ("default_resource", "export_model", "vela", "qrcode_qoperator", "fastcache",
               "hand_pose_pt2e", "asr_zh", "pico_face", "external")
RUN_MODES = ("static", "vsi_video", "vsi_audio", "semihost", "uart")


def read_toml(path: Path) -> dict:
    """Read a profile on all supported Python versions.

    :param path:    TOML document.
    :returns:       Parsed tables.
    """
    try:
        parser = import_module("tomllib")
    except ModuleNotFoundError:
        try:
            parser = import_module("tomli")
        except ModuleNotFoundError as exc:
            raise ValueError("Python 3.10 requires tomli. Run python -m pip install tomli") from exc
    with path.open("rb") as stream:
        return parser.load(stream)


def merge(base: dict, overlay: dict) -> dict:
    """Recursively merge tables and replace scalar and list values.

    :param base:    Lower-priority settings.
    :param overlay: Higher-priority settings.
    :returns:       Independent merged dictionary.
    """
    result = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def folded(table: dict, platform: str) -> dict:
    """Apply platform settings within every table.

    :param table:       Settings at one layer.
    :param platform:    Selected host.
    :returns:           Settings without platform-specific subtables.
    """
    result = {key: folded(value, platform) if isinstance(value, dict) else value
              for key, value in table.items() if key not in PLATFORMS}
    for host in (("linux", "wsl") if platform == "wsl" else (platform,)):
        if host in table:
            result = merge(result, folded(table[host], platform))
    return result


def discover(root: Path) -> dict:
    """List selectable use cases in stable order.

    :param root:    Repository directory.
    :returns:       Metadata and variant names indexed by profile stem.
    """
    profiles = {}
    for path in sorted((root / "configs/usecases").glob("*.toml")):
        if not path.name.endswith(".local.toml"):
            profile = read_toml(path)
            profiles[path.stem] = profile["meta"] | {"variants": list(profile["variants"])}
    return profiles


def describe_usecase(root: Path, usecase: str) -> dict:
    """Inspect one use case's config files and variant descriptions.

    :param root:    Repository directory.
    :param usecase: Business use-case name.
    :returns:       Metadata, config paths and variant descriptions.
    """
    path = root / "configs/usecases" / f"{usecase}.toml"
    if not path.is_file():
        raise ValueError(f"Unknown usecase {usecase}. Run mlek.py list")
    profile = read_toml(path)
    local = path.with_suffix(".local.toml")
    variants = {name: data.get("description", "") for name, data in profile["variants"].items()}
    if local.is_file():
        for name, data in read_toml(local).get("variants", {}).items():
            variants[name] = data.get("description", variants.get(name, "(local variant)"))
    return profile["meta"] | {
        "config_file": f"configs/usecases/{usecase}.toml",
        "local_override_file": f"configs/usecases/{usecase}.local.toml",
        "variants": variants,
    }


def coerce(value: str) -> Any:
    """Interpret command-line booleans, numbers and JSON arrays.

    :param value:   Override text.
    :returns:       Typed setting.
    """
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    if value.startswith("["):
        return json.loads(value)
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def apply_setting(profile: dict, setting: str):
    """Set a dotted option in place.

    :param profile: Mutable effective configuration.
    :param setting: Dotted key=value expression.
    """
    key, sep, value = setting.partition("=")
    parts = key.split(".")
    if not sep or len(parts) < 2 or not all(parts):
        raise ValueError(f"Expected --set section.key=value, got {setting!r}")
    current = profile
    for part in parts[:-1]:
        current = current.setdefault(part, {})
        if not isinstance(current, dict):
            raise ValueError(f"Cannot set a field inside scalar {part}")
    current[parts[-1]] = coerce(value)


def validate(profile: dict, platform: str):
    """Check the configuration used by runners.

    :param profile:     Effective configuration.
    :param platform:    Selected host.
    """
    build = profile["build"]
    for section, key, choices in (("build", "framework", ("tflm", "executorch")),
                                  ("build", "toolchain", ("ac6", "atfe", "llvm", "gnu")),
                                  ("run", "mode", RUN_MODES), ("model", "mode", MODEL_MODES)):
        if profile[section][key] not in choices:
            raise ValueError(f"Invalid {section}.{key}: expected one of {', '.join(choices)}")
    forbidden = {"tflm": "gnu", "executorch": "ac6"}
    if platform == "windows" and forbidden[build["framework"]] == build["toolchain"]:
        raise ValueError(f"Windows {build['framework']} does not support {build['toolchain']}")


def machine_settings(root: Path, platform: str) -> dict:
    """Load the template defaults and personal machine settings.

    :param root:        Repository root.
    :param platform:    Selected host.
    :returns:           Machine settings.
    """
    machine = {}
    for name in ("machine.example.toml", "machine.local.toml"):
        path = root / "configs" / name
        if path.is_file():
            data = read_toml(path)
            machine = merge(machine, folded(data.get("machine", data), platform))
    return machine


def resolve(root: Path, name: str, platform: str, variant: str | None = None,
            settings: list[str] | None = None) -> dict:
    """Resolve one complete profile for a host.

    :param root:        Repository directory.
    :param name:        Use-case profile stem.
    :param platform:    Selected host.
    :param variant:     Optional named variant.
    :param settings:    Dotted command-line overrides.
    :returns:           Validated effective profile.
    """
    path = root / "configs/usecases" / f"{name}.toml"
    if name != Path(name).name or name.endswith(".local") or not path.is_file():
        raise ValueError(f"Unknown use case {name}. Run mlek.py list")
    profile = read_toml(path)
    variants = profile.pop("variants")
    variant = variant or profile["meta"]["default_variant"]
    if variant not in variants:
        raise ValueError(f"Unknown variant {variant} for {name}: {', '.join(variants)}")
    result = merge({"machine": machine_settings(root, platform)}, folded(profile, platform))
    result = merge(result, folded(variants[variant], platform))
    local = path.with_suffix(".local.toml")
    if local.is_file():
        overrides = read_toml(local)
        local_variant = overrides.pop("variants", {}).get(variant, {})
        result = merge(merge(result, folded(overrides, platform)), folded(local_variant, platform))
    for setting in settings or []:
        apply_setting(result, setting)
    result.update(variant=variant, platform=platform)
    directories(result, name, variant)
    result["run"].setdefault("vsi_port", result["machine"].get("vsi_port", 6000))
    validate(result, platform)
    return result


def directories(profile: dict, name: str, variant: str):
    """Fill omitted output directories for the selected variant.

    :param profile: Mutable effective configuration.
    :param name:    Profile name.
    :param variant: Variant name.
    """
    model_root = Path(profile["machine"].get("model_output_root") or "build/models").expanduser()
    for section, key, value in (("build", "build_dir", f"build/{name}/{variant}"),
                                ("model", "output_dir", (model_root / name / variant).as_posix()),
                                ("package", "output_dir", f"build/packages/{name}/{variant}")):
        table = profile.setdefault(section, {})
        table[key] = table.get(key) or value
