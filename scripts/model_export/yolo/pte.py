#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

"""Export Ultralytics PT to Ethos-U PTE with an explicit, checked output contract."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import torch
from executorch.backends.arm.ethosu import EthosUPartitioner, EthosUCompileSpec
from executorch.backends.cortex_m.passes.quantized_op_fusion_pass import QuantizedOpFusionPass
from executorch.backends.cortex_m.passes.replace_quant_nodes_pass import ReplaceQuantNodesPass
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.passes.quantize_io_pass import QuantizeOutputs
from executorch.exir.schema import ExecutionPlan, ScalarType

from model_export.yolo.utils import compare_outputs, load_model, pack_outputs
from model_export.common.cli import DEFAULT_MIN_EQUIVALENT_BOX_IOU, add_detect_output_options
from model_export.common.images import find_images, load_image
from model_export.common.layout import ChannelLastIO, model_input

from model_export.common.paths import ROOT
from model_export.common.quantization import make_compile_spec, quantize
from model_export.common.reporting import save_report


def parse_args() -> argparse.Namespace:
    """Parse model, calibration, NPU and memory options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path,
                        help="Independent images for quantization checks; defaults to calibration")
    parser.add_argument("--calibration-limit", type=int, default=128, help="0 uses all images")
    parser.add_argument("--validation-limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--preprocessing", choices=("mlek-crop", "letterbox"), default="mlek-crop")
    add_detect_output_options(parser)
    parser.add_argument("--io-layout", choices=("nhwc", "nchw"), default="nchw",
                        help="Deployment input layout; unified export defaults to nhwc")
    parser.add_argument("--per-channel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-score-drop", type=float, default=0.20,
                        help="Abort if the candidate-aware confidence drop exceeds this limit")
    parser.add_argument("--min-equivalent-box-iou", type=float,
                        default=DEFAULT_MIN_EQUIVALENT_BOX_IOU,
                        help="Minimum IoU for equivalent same-class top boxes")
    parser.add_argument("--diagnose-only", action="store_true",
                        help="Check float and PT2E results without compiling a PTE")
    parser.add_argument("--save-intermediate", action=argparse.BooleanOptionalAction, default=True,
                        help="Save float.pt2 and quantized.pt2 for Netron (default: enabled)")
    npu = parser.add_argument_group("NPU / Vela")
    npu.add_argument("--target", default="ethos-u85-1024")
    npu.add_argument("--vela-config", type=Path, default=ROOT / "scripts/vela/default_vela.ini")
    npu.add_argument("--system-config", default="Ethos_U85_SYS_DRAM_Mid_1024",
                     help="System_Config with a writable arena port for Dedicated_Sram")
    npu.add_argument("--memory-mode", default="Dedicated_Sram",
                     help="Memory_Mode section in the Vela INI, including custom modes")
    npu.add_argument("--arena-cache-size", type=int, default=393216,
                     help="Vela arena cache bytes; meaningful for cache-based memory modes")
    npu.add_argument("--extra-flag", action="append", default=[],
                     help="Repeat as --extra-flag=--verbose-performance")
    memory = parser.add_argument_group("ExecuTorch memory")
    memory.add_argument("--memory-alignment", type=int, default=16)
    memory.add_argument("--max-planned-memory", type=int,
                        help="Abort if total planned nonconstant memory exceeds this byte budget")
    args = parser.parse_args()
    if not args.model.is_file() or not args.vela_config.is_file():
        parser.error("--model and --vela-config must name existing files")
    if args.output.suffix != ".pte":
        parser.error("--output must have a .pte suffix")
    if args.image_size <= 0 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    if args.calibration_limit < 0 or args.validation_limit <= 0 or args.threads <= 0:
        parser.error("Invalid image limit or thread count")
    if not 0 <= args.max_score_drop <= 1:
        parser.error("--max-score-drop must be in [0, 1]")
    if not 0 < args.min_equivalent_box_iou <= 1:
        parser.error("--min-equivalent-box-iou must be in (0, 1]")
    if args.memory_alignment < 16 or args.memory_alignment & (args.memory_alignment - 1):
        parser.error("--memory-alignment must be a power of two >= 16")
    if any(value is not None and value <= 0 for value in
           (args.arena_cache_size, args.max_planned_memory)):
        parser.error("Memory sizes must be positive byte counts")
    return args






def validate(model: torch.nn.Module, quantized: torch.fx.GraphModule,
             paths: list[Path], args: argparse.Namespace) -> list[dict]:
    """Check the FP32 graph and quantized outputs on the same input tensors.

    :param model:       FP32 detection model.
    :param quantized:   PT2E graph.
    :param paths:       Validation images.
    :param args:        Image preprocessing and top-box equivalence options.
    :returns:           Per-image diagnostics.
    """
    example = load_image(paths[0], args.image_size, args.preprocessing)
    layout = getattr(args, "io_layout", "nchw")
    example = model_input(example, layout)
    exported = torch.export.export(model, (example,), strict=True).module(check_guards=False)
    results = []
    with torch.no_grad():
        for path in paths:
            inputs = model_input(load_image(path, args.image_size, args.preprocessing), layout)
            reference = model(inputs)
            torch.testing.assert_close(actual=exported(inputs), expected=reference)
            result = {"image": str(path), **compare_outputs(
                pack_outputs(reference, args.image_size),
                pack_outputs(quantized(inputs), args.image_size),
                args.min_equivalent_box_iou)}
            results.append(result)
            print(f"{path.name}: FP32={result['float_max_probability']:.4f}, "
                  f"PT2E={result['quantized_max_probability']:.4f}, "
                  f"IoU={result['top_box_iou']:.3f}, "
                  f"change={result['top_detection_change']}, "
                  f"drop={result['validation_probability_drop']:.4f}", flush=True)
    return results


def summarize_validation(results: list[dict], max_score_drop: float) -> dict:
    """Count candidate changes and score-limit failures.

    :param results:         Per-image Detect validation results.
    :param max_score_drop:  Allowed confidence drop.
    :returns:               Counts and worst candidate-aware confidence drop.
    """
    return {
        "top_detection_changes": dict(Counter(item["top_detection_change"] for item in results)),
        "images_over_raw_score_drop_limit": sum(
            item["best_probability_drop"] > max_score_drop for item in results),
        "images_over_score_drop_limit": sum(
            item["validation_probability_drop"] > max_score_drop for item in results),
        "max_validation_probability_drop": max(
            item["validation_probability_drop"] for item in results),
    }


def detect_output_mode(args: argparse.Namespace) -> str:
    """Resolve the mutually exclusive Detect export options.

    :param args:    Detect PTE export options.
    :returns:       Requested representation of scores and box geometry.
    """
    if getattr(args, "deferred_fp32_box_decode", False):
        return "deferred_fp32"
    if getattr(args, "split_int8_outputs", False):
        return "split_int8"
    if getattr(args, "fp32_box_decode", False):
        return "fp32_decode"
    return "packed"


def lower(quantized: torch.fx.GraphModule, example: torch.Tensor,
          spec: EthosUCompileSpec, args: argparse.Namespace) -> tuple[object, list[dict]]:
    """Lower to Ethos-U, preserving optional integer output metadata.

    :param quantized:   Calibrated PT2E graph.
    :param example:     Example input for graph capture.
    :param spec:        Vela compiler configuration.
    :param args:        Output format and allocation alignment.
    :returns:           ExecuTorch program and integer output parameters in tensor order.
    """
    # 将量化好的计算图转化为编译接口需要的ExportedProgram
    exported = torch.export.export(quantized, (example,), strict=True)
    edge = to_edge_transform_and_lower(exported, partitioner=[EthosUPartitioner(spec)],
                                      compile_config=EdgeCompileConfig(_check_ir_validity=False))
    output_quantization = []
    if detect_output_mode(args) in ("split_int8", "deferred_fp32"):
        outputs = QuantizeOutputs(edge, [0, 1])
        edge = edge.transform([outputs])
        for index in (0, 1):
            scale, zero_point, minimum, maximum, dtype = outputs.dequant_args[index]
            output_quantization.append({"scale": float(scale), "zero_point": int(zero_point),
                                        "quant_min": minimum, "quant_max": maximum,
                                        "dtype": str(dtype)})
    edge = edge.transform([ReplaceQuantNodesPass(), QuantizedOpFusionPass()])
    program = edge.to_executorch(config=ExecutorchBackendConfig(
        extract_delegate_segments=False,
        memory_planning_pass=MemoryPlanningPass(alignment=args.memory_alignment)))
    return program, output_quantization


def check_io_contract(plan: ExecutionPlan, image_size: int, num_classes: int,
                      layout: str = "nchw", *, output_mode: str = "packed") -> dict:
    """Check tensor types, dimensions and contiguous order for MLEK.

    :param plan:            Main ExecuTorch execution plan.
    :param image_size:      Square input dimension.
    :param num_classes:     Number of classifier scores per candidate.
    :param layout:          Input tensor layout.
    :param output_mode:     Requested representation of scores and box geometry.
    :returns:               Serialized input and output layouts.
    """
    if output_mode == "deferred_fp32":
        channels = (4, num_classes, 3)
        types = (ScalarType.CHAR, ScalarType.CHAR, ScalarType.FLOAT)
    elif output_mode == "split_int8":
        channels = (4, num_classes)
        types = (ScalarType.CHAR, ScalarType.CHAR)
    else:
        channels = (4 + num_classes,)
        types = (ScalarType.FLOAT,)
    if len(plan.inputs) != 1 or len(plan.outputs) != len(channels):
        raise ValueError(f"Expected one input and {len(channels)} outputs")
    input_tensor = plan.values[plan.inputs[0]].val
    output_tensors = [plan.values[index].val for index in plan.outputs]
    input_shape = ([1, image_size, image_size, 3] if layout == "nhwc"
                   else [1, 3, image_size, image_size])
    if input_tensor.sizes != input_shape:
        raise ValueError("Unexpected input shape")
    if input_tensor.scalar_type != ScalarType.FLOAT:
        raise ValueError("Expected float32 input")
    for tensor, attributes, output_type in zip(output_tensors, channels, types):
        if (len(tensor.sizes) != 3 or tensor.sizes[:2] != [1, attributes]
                or tensor.sizes[2] <= 0 or tensor.sizes[2] != output_tensors[0].sizes[2]):
            raise ValueError("Expected [1, attributes, N] outputs with a common candidate count")
        if tensor.scalar_type != output_type:
            raise ValueError("Unexpected output type")
    for tensor in (input_tensor, *output_tensors):
        if tensor.dim_order != list(range(len(tensor.sizes))):
            raise ValueError("MLEK input/output must use contiguous dimension order")
    return {label: [{"shape": tensor.sizes, "dim_order": tensor.dim_order} for tensor in tensors]
            for label, tensors in (("inputs", [input_tensor]), ("outputs", output_tensors))}




def prepare_detect(args: argparse.Namespace, paths: list[Path], spec: EthosUCompileSpec) -> tuple:
    """Prepare the float reference and PT2E graphs for the selected Detect export.

    :param args:    Detect export and quantization options.
    :param paths:   Representative calibration images.
    :param spec:    Ethos-U compiler configuration.
    :returns:       Reference model, class names, example input and quantized graph.
    """
    example = load_image(paths[0], args.image_size, args.preprocessing)
    output_mode = detect_output_mode(args)
    model, names = load_model(args.model, args.image_size, example, output_mode=output_mode)
    if args.io_layout == "nhwc":
        model = ChannelLastIO(model).eval()
    fp32_module = None
    if output_mode == "fp32_decode":
        fp32_module = "model.box_decode" if args.io_layout == "nhwc" else "box_decode"
    example = model_input(example, args.io_layout)
    quantized = quantize(model, paths, args, spec, fp32_module=fp32_module)
    return model, names, example, quantized


def run_export(args: argparse.Namespace) -> dict:
    """Export a PT source through reusable quantization and lowering APIs.

    :param args:    Validated PT export options.
    :returns:       Quantization diagnostics and deployment report.
    """
    # Do not resolve python symlinks: flatc lives in the virtualenv bin directory.
    os.environ["PATH"] = os.pathsep.join(
        (str(Path(sys.executable).absolute().parent), os.environ.get("PATH", "")))
    torch.set_num_threads(args.threads)
    # paths[0] 是第一张、paths[1]（若存在）是第二张；一般地，paths[i] 是第 i+1 张校准图片的
    # 文件路径 Path（i 从 0 到 len(paths)-1），不是加载后的图像张量。
    # 图片来自 calibration_dir 下的 jpg/jpeg/png/bmp 文件；先排序，再按 seed 打乱，
    # 最多取 calibration_limit 张（0 表示全部），所以各索引对应的文件名由 seed 决定。
    paths = find_images(args.calibration_dir, args.calibration_limit, args.seed)
    checks = find_images(args.validation_dir or args.calibration_dir,
                         args.validation_limit, args.seed + 1)
    spec = make_compile_spec(args)          # 后续vela编译参数 供后续量化器和后端编译使用
    model, names, example, quantized = prepare_detect(args, paths, spec)
    results = validate(model, quantized, checks, args)
    report = {
        "status": "quantization_checked",
        "configuration": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
        "classes": names,
        "contract": {"input": f"float32 contiguous RGB {args.io_layout.upper()} /255",
                     "output": "float32 contiguous [1,4+C,N]: normalized XYWH + probabilities",
                     "postprocessing": "original MLEK YOLO; no sigmoid or score scaling"},
        "calibration_images": [str(path) for path in paths],
        "validation": results,
        "validation_summary": summarize_validation(results, args.max_score_drop),
        "validation_scope": "FP32 versus host PT2E; compiled NPU execution is not tested here",
    }
    if report["validation_summary"]["images_over_score_drop_limit"]:
        report["status"] = "score_drop_exceeded"
        save_report(args.output, report)
        raise RuntimeError(
            "Quantization confidence drop exceeds --max-score-drop; inspect the report")
    save_report(args.output, report)
    if args.diagnose_only:
        return report
    program, output_quantization = lower(quantized, example, spec, args)
    plan = program.executorch_program.execution_plan[0]
    report["serialized_tensor_layouts"] = check_io_contract(
        plan, args.image_size, len(names), args.io_layout,
        output_mode=detect_output_mode(args))
    if output_quantization:
        report["contract"]["output"] = "int8 [1,4,N] normalized XYWH; int8 [1,C,N] probabilities"
        report["contract"]["postprocessing"] = "integer score screening and class-aware NMS"
        report["output_quantization"] = output_quantization
    if getattr(args, "deferred_fp32_box_decode", False):
        report["contract"]["output"] = (
            "int8 [1,4,N] DFL distances; int8 [1,C,N] probabilities; float32 [1,3,N] decode grid")
        report["contract"]["postprocessing"] = (
            "integer score screening, FP32 box decode of selected candidates, class-aware NMS")
    report["planned_buffer_bytes"] = list(plan.non_const_buffer_sizes)
    report["planned_total_bytes"] = sum(plan.non_const_buffer_sizes)
    if (args.max_planned_memory is not None
            and report["planned_total_bytes"] > args.max_planned_memory):
        report["status"] = "memory_budget_exceeded"
        save_report(args.output, report)
        raise RuntimeError(
            f"Planned memory {report['planned_total_bytes']} exceeds budget "
            f"{args.max_planned_memory}")
    temporary = args.output.with_suffix(".pte.tmp")
    try:
        with temporary.open("wb") as stream:
            program.write_to_file(stream)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    report["status"] = "pte_written"
    report["pte_bytes"] = args.output.stat().st_size
    save_report(args.output, report)
    print(f"PTE: {args.output}; planned memory: {report['planned_total_bytes']} bytes",
          flush=True)
    return report


def main():
    """Run the PT export stages, rejecting excessive score degradation."""
    run_export(parse_args())


if __name__ == "__main__":
    main()
