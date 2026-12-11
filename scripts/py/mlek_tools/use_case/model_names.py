# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Names for model artifacts that encode their deployment configuration."""


def compiled_model_name(stem: str, options: dict, suffix: str) -> str:
    """Append accelerator, memory mode and output interface to a model name.

    :param stem:    Model identifier and input dimensions.
    :param options: Compiler options with a cache budget in bytes, if set.
    :param suffix:  Deployment format extension, including its leading dot.
    :returns:       Compiled artifact basename.
    """
    target = options["target"].lower().removeprefix("ethos-").replace("-", "_")
    mode = {"Dedicated_Sram": "dedicated", "Shared_Sram": "shared",
            "Sram_Only": "sram_only"}[options["memory_mode"]]
    parts = [stem, target, mode]
    if mode == "dedicated" and (cache := options.get("arena_cache_size")):
        parts.append(f"{cache}b" if cache % 1024 else f"{cache // 1024}kib")
    if options.get("output_type") == "float32":
        parts.append("fp32out")
    return "_".join(parts) + suffix
