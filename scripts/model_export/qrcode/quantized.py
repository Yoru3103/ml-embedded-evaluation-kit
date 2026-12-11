# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Lower a published QR-code PT2 with its checked tensor contract."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import torch

from mlek_tools.use_case.model_names import compiled_model_name

from model_export.common.reporting import export_manifest
from model_export.qrcode.backends import lower_quantized_qrcode
from model_export.qrcode.pt2_cache import file_hash


def run_export(args: argparse.Namespace) -> dict:
    """Compile a shipped quantized QR model without calibration or original weights.

    :param args:    Checked export arguments.
    :returns:       Build-ready model report and artifact hash.
    """
    sidecar = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    metadata = sidecar["contract"]
    size = metadata["image_size"]
    dimensions = (size, size) if isinstance(size, int) else tuple(size)
    if ((args.image_width, args.image_height) != dimensions
            or args.preprocessing != sidecar["preprocessing"]
            or args.io_layout != sidecar["io_layout"]):
        raise ValueError("The published PT2 has fixed image dimensions, preprocessing and layout")
    if args.format != "pte" or file_hash(args.model) != sidecar["sha256"]:
        raise ValueError("Use --to pte and the quantized PT2 matching its model metadata")
    os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
    torch.set_num_threads(args.threads)
    program = torch.export.load(args.model)
    graph = program.module(check_guards=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = args.output_dir / "labels.txt"
    report = {"status": "started", "source_sha256": sidecar["sha256"],
              "configuration": {key: str(value) if isinstance(value, Path) else value
                                for key, value in vars(args).items()},
              "contract": metadata, "labels_file": labels.name, "pte": {}}
    modes = ["Dedicated_Sram", "Shared_Sram"] if args.memory_mode == "all" else [args.memory_mode]
    with export_manifest(args.output_dir / "export_report.json", report):
        labels.write_text("\n".join(sidecar["labels"]) + "\n", encoding="utf-8")
        for mode in modes:
            options = argparse.Namespace(**vars(args))
            options.memory_mode = mode
            if mode == "Shared_Sram":
                options.arena_cache_size = None
            name = compiled_model_name(f"qrcod_{dimensions[0]}x{dimensions[1]}",
                                       vars(options), ".pte")
            relative = Path(f"pte_{mode}") / name
            options.output = args.output_dir / relative
            record = lower_quantized_qrcode(deepcopy(graph), program.example_inputs[0][0],
                                            metadata, options)
            report["pte"][mode] = record | {"path": relative.as_posix(),
                                             "sha256": file_hash(options.output)}
    return report
