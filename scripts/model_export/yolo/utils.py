# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

"""Detection-model adaptation and host output checks for YOLO PTE export."""

from pathlib import Path
import types
from typing import NamedTuple

import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import dist2bbox

from model_export.common.cli import DEFAULT_MIN_EQUIVALENT_BOX_IOU


# 返回boxes与logits
def split_inference(head: torch.nn.Module, predictions: dict) -> tuple:
    """Decode boxes without combining their quantization range with class logits."""
    return getattr(head, "_get_decode_boxes")(predictions), predictions["scores"]


def split_dfl(head: torch.nn.Module, predictions: dict) -> tuple:
    """Return the four DFL distances and classification logits.

    :param head:        Ultralytics Detect head.
    :param predictions: Raw regression and classification heads.
    :returns:           Distances in grid units and unnormalized class scores.
    """
    return head.dfl(predictions["boxes"]), predictions["scores"]


class ExportYolo(torch.nn.Module):
    """Return normalized XYWH and class probabilities, packed or as two tensors."""

    def __init__(self, model: torch.nn.Module, image_size: int, *, split_outputs: bool = False):
        """Store the detection model and its fixed square input size.

        :param model:           Detector returning decoded boxes and logits.
        :param image_size:      Width and height of the detector input.
        :param split_outputs:  Return boxes and scores as separate tensors.
        """
        super().__init__()
        self.model = model
        self.image_size = image_size
        self.split_outputs = split_outputs

    def forward(self, inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Normalize XYWH and convert logits to probabilities.

        :param inputs:  Normalized NCHW image.
        :returns:       Boxes and scores, optionally packed along the attribute axis.
        """
        boxes, logits = self.model(inputs)
        boxes, scores = boxes / self.image_size, logits.sigmoid()
        if self.split_outputs:
            return boxes.contiguous(), scores.contiguous()
        return torch.cat((boxes, scores), dim=1).contiguous()


class Fp32BoxDecode(torch.nn.Module):
    """Decode grid distances and pack the Detect output in FP32."""

    def __init__(self, head: torch.nn.Module, image_size: int):
        """Capture the grid and strides after the fixed-size warm-up.

        :param head:        Initialized Detect head.
        :param image_size:  Width and height of the square model input.
        """
        super().__init__()
        self.register_buffer("anchors", head.anchors.detach().clone().unsqueeze(0))
        self.register_buffer("strides", head.strides.detach().clone())
        self.image_size = image_size

    def forward(self, distances: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Return the existing contiguous detection tensor.

        :param distances:       DFL output in grid units.
        :param probabilities:   Class probabilities after sigmoid.
        :returns:               Normalized XYWH followed by class probabilities.
        """
        boxes = dist2bbox(distances, self.anchors, xywh=True, dim=1)
        boxes = boxes * self.strides / self.image_size
        return torch.cat((boxes, probabilities), dim=1).contiguous()


class ExportYoloFp32Decode(torch.nn.Module):
    """Keep DFL and sigmoid separate from the FP32 decoder."""

    def __init__(self, model: torch.nn.Module, image_size: int):
        """Wrap a Detect model with a named decoder.

        :param model:       Initialized detector that returns DFL distances and logits.
        :param image_size:  Width and height of the square model input.
        """
        super().__init__()
        self.model = model
        self.box_decode = Fp32BoxDecode(model.model[-1], image_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the detector and apply the FP32 decoder.

        :param inputs:  Normalized NCHW RGB input.
        :returns:       Contiguous detections in the original MLEK layout.
        """
        distances, logits = self.model(inputs)
        return self.box_decode(distances, logits.sigmoid())


class ExportYoloDeferredDecode(torch.nn.Module):
    """Expose DFL distances and probabilities with the detector's exact grid."""

    def __init__(self, model: torch.nn.Module):
        """Capture the anchors and strides from the initialized head.

        :param model:   Initialized detector that returns DFL distances and logits.
        """
        super().__init__()
        self.model = model
        head = model.model[-1]
        self.register_buffer("decode_grid", torch.cat((head.anchors, head.strides)).unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return DFL distances, sigmoid scores and the constant decode grid.

        :param inputs:  Normalized NCHW RGB input.
        :returns:       Contiguous distances, probabilities and grid.
        """
        distances, logits = self.model(inputs)
        return distances.contiguous(), logits.sigmoid().contiguous(), self.decode_grid


def load_model(path: Path, image_size: int, example: torch.Tensor, *,
               output_mode: str = "packed") -> tuple:
    """Adapt a supported Detect head and verify parity with its original output.

    :param path:        Ultralytics Detect checkpoint.
    :param image_size:  Width and height of the square model input.
    :param example:     Normalized NCHW image for initializing the fixed grid.
    :param output_mode: Requested representation of scores and box geometry.
    :returns:           Wrapped model and class names.
    """
    yolo = YOLO(str(path))                      # 加载 Ultralytics 权重
    model = yolo.model.cpu().float().eval()
    head = model.model[-1]                      # 取模型结构中的最后一个模块（YOLO的检测头）
    # 检查模型类型，如果是分类、分割等任务，就拒绝处理
    # 读取检测头的 end2end 属性；没有这个属性时返回默认值 False。如果属性为 True，也拒绝处理。
    if yolo.task != "detect" or getattr(head, "end2end", False):
        raise ValueError("Only non-end-to-end Ultralytics detection checkpoints are supported")
    # 检查框解码接口是否存在
    if not callable(getattr(head, "_get_decode_boxes", None)):
        raise ValueError("This Ultralytics Detect version lacks _get_decode_boxes")
    head.export = True
    with torch.no_grad():       # 不记录梯度，运行原始模型
        original = model(example)   # 保存检测头尚未被修改时的输出
    if output_mode in ("fp32_decode", "deferred_fp32"):
        setattr(head, "_inference", types.MethodType(split_dfl, head))
        wrapper = (ExportYoloDeferredDecode(model) if output_mode == "deferred_fp32"
                   else ExportYoloFp32Decode(model, image_size)).eval()
    else:
        setattr(head, "_inference", types.MethodType(split_inference, head))
        wrapper = ExportYolo(model, image_size, split_outputs=output_mode == "split_int8").eval()
    with torch.no_grad():
        output = pack_outputs(wrapper(example), image_size)
        boxes, probabilities = output[:, :4], output[:, 4:]
        if boxes.shape[1] != 4 or probabilities.shape[1] != head.nc:
            raise ValueError("Unexpected detection output layout")
        torch.testing.assert_close(boxes * image_size, original[:, :4])
        torch.testing.assert_close(probabilities, original[:, 4:])
    return wrapper, model.names


def pack_outputs(output: torch.Tensor | tuple[torch.Tensor, ...],
                 image_size: int = 0) -> torch.Tensor:
    """Use a common box and score representation for host diagnostics.

    :param output:      Packed detections or dequantized PT2E outputs.
    :param image_size:  Input size for decoding grid-space distances.
    :returns:           Normalized XYWH and probabilities packed along the attribute axis.
    :raises ValueError: A deferred output lacks its input dimension.
    """
    if not isinstance(output, tuple):
        return output
    if len(output) == 3:
        if image_size <= 0:
            raise ValueError("Deferred box decoding requires the input image size")
        distances, probabilities, grid = output
        boxes = dist2bbox(distances, grid[:, :2], xywh=True, dim=1)
        return torch.cat((boxes * grid[:, 2:3] / image_size, probabilities), dim=1)
    return torch.cat(output, dim=1)


class TopDetection(NamedTuple):
    """Highest-scoring class and decoded box in a Detect output."""

    class_index: int
    candidate: int
    score: float
    box: torch.Tensor


def top_detection(output: torch.Tensor) -> TopDetection:
    """Find the first highest-scoring class and candidate in a Detect output.

    :param output:  Output with shape [1, 4 + classes, candidates].
    :returns:       Winning class, candidate, score and normalized XYWH box.
    """
    probabilities = output[0, 4:]
    class_index, candidate = divmod(int(probabilities.argmax()), probabilities.shape[1])
    return TopDetection(class_index, candidate, float(probabilities[class_index, candidate]),
                        output[0, :4, candidate])


def compare_outputs(reference: torch.Tensor, actual: torch.Tensor,
                    min_equivalent_box_iou: float = DEFAULT_MIN_EQUIVALENT_BOX_IOU) -> dict:
    """Compare Detect outputs and measure the drop for an equivalent top detection.

    :param reference:                   FP32 output with shape [1, 4 + classes, candidates].
    :param actual:                      PT2E output in the same layout.
    :param min_equivalent_box_iou:      Minimum IoU for same-class top boxes to match.
    :returns:                           Raw and candidate-aware validation metrics.
    :raises ValueError:                 An output has an unexpected shape or value.
    """
    if (reference.shape != actual.shape or actual.ndim != 3 or actual.shape[0] != 1
            or actual.shape[1] < 5 or actual.shape[2] == 0):
        raise ValueError("Expected matching [1, 4 + classes, candidates] outputs")
    if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
        raise ValueError("Non-finite inference result")
    probabilities, quant_probabilities = reference[0, 4:], actual[0, 4:]
    if quant_probabilities.min() < 0 or quant_probabilities.max() > 1:
        raise ValueError("Quantized probabilities are outside [0, 1]")
    float_top, quant_top = top_detection(reference), top_detection(actual)
    same_candidate_score = float(quant_probabilities[float_top.class_index, float_top.candidate])
    iou = top_box_overlap(float_top.box, quant_top.box)
    same_class = float_top.class_index == quant_top.class_index
    boxes_equivalent = iou >= min_equivalent_box_iou
    change = classify_top_detection(same_class, boxes_equivalent,
                                    float_top.candidate == quant_top.candidate)
    validation_score = quant_top.score if same_class and boxes_equivalent else same_candidate_score
    return {
        "float_max_probability": float_top.score,
        "quantized_max_probability": quant_top.score,
        "quantized_probability_at_float_best": same_candidate_score,
        "best_probability_drop": float_top.score - same_candidate_score,
        "float_best_class": float_top.class_index,
        "quantized_best_class": quant_top.class_index,
        "float_best_candidate": float_top.candidate,
        "quantized_best_candidate": quant_top.candidate,
        "float_best_box_xywh": float_top.box.tolist(),
        "quantized_best_box_xywh": quant_top.box.tolist(),
        "top_box_iou": iou,
        "top_detection_change": change,
        "validation_probability_drop": float_top.score - validation_score,
        "probability_mae": float((probabilities - quant_probabilities).abs().mean()),
        "box_mae_normalized": float((reference[:, :4] - actual[:, :4]).abs().mean()),
        "float_probability_range": [float(probabilities.min()), float(probabilities.max())],
        "quantized_probability_range": [float(quant_probabilities.min()),
                                        float(quant_probabilities.max())],
    }


def top_box_overlap(reference: torch.Tensor, actual: torch.Tensor) -> float:
    """Measure the IoU of two decoded boxes in normalized model coordinates.

    :param reference:   FP32 box as normalized XYWH.
    :param actual:      PT2E box as normalized XYWH.
    :returns:           IoU, or zero for invalid boxes.
    """
    if (reference[2:] <= 0).any() or (actual[2:] <= 0).any():
        return 0.0
    overlap = box_iou(xywh2xyxy(reference[None]), xywh2xyxy(actual[None]), eps=0.0)
    return float(overlap.nan_to_num(nan=0.0))


def classify_top_detection(same_class: bool, boxes_equivalent: bool, same_candidate: bool) -> str:
    """Identify what changed between the two highest-score detections.

    :param same_class:          The winning class agrees.
    :param boxes_equivalent:    The winning boxes meet the IoU threshold.
    :param same_candidate:      The winning candidate index agrees.
    :returns:                   The report category for the observation.
    """
    if not same_class:
        return "class_changed" if boxes_equivalent else "class_and_box_changed"
    if not boxes_equivalent:
        return "box_shifted"
    return "same_candidate" if same_candidate else "candidate_reselected"
