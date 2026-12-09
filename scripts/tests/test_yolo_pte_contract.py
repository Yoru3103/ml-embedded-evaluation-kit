# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the original MLEK input/output contract."""

from types import SimpleNamespace
import unittest

import torch

from executorch.exir.schema import ScalarType

from model_export.yolo import pte
from model_export.yolo.pte import check_io_contract
from model_export.yolo.utils import ExportYolo, compare_outputs
from model_export.yolo import utils


class DetectionHead(torch.nn.Module):
    """Expose independent boxes and logits to exercise the export adapter."""

    def forward(self, inputs: torch.Tensor) -> tuple:
        """Return known pixel XYWH and logits without combining their ranges."""
        return inputs[:, :4], inputs[:, 4:]


class ExportContractTests(unittest.TestCase):
    """Protect the deployment boundary instead of adding compatibility branches."""

    def test_probabilities_and_normalized_boxes(self):
        """Keep sigmoid and normalization inside the exported model."""
        values = torch.tensor([160., 80., 64., 32., 0., 2.]).reshape(1, 6, 1)
        output = ExportYolo(DetectionHead(), 320)(values)
        self.assertEqual(tuple(output.shape), (1, 6, 1))
        self.assertTrue(output.is_contiguous())
        torch.testing.assert_close(output[:, :4], values[:, :4] / 320)
        torch.testing.assert_close(output[:, 4:], values[:, 4:].sigmoid())

    def test_fp32_box_decode_preserves_dfl_and_score_semantics(self):
        """Convert grid distances into normalized XYWH and pass scores through."""
        head = torch.nn.Module()
        head.anchors = torch.tensor([[10., 20.], [20., 30.]])
        head.strides = torch.tensor([[8., 16.]])
        distances = torch.tensor([[[1., 1.], [2., 1.], [3., 1.], [4., 1.]]])
        probabilities = torch.tensor([[[0.7, 0.2], [0.1, 0.9]]])
        expected_boxes = torch.tensor([[[88., 320.], [168., 480.], [32., 32.], [48., 32.]]])
        result = utils.Fp32BoxDecode(head, 320)(distances, probabilities)
        self.assertTrue(result.is_contiguous())
        torch.testing.assert_close(result[:, :4], expected_boxes / 320)
        torch.testing.assert_close(result[:, 4:], probabilities)

    def test_reject_incompatible_serialized_interfaces(self):
        """Reject interleaved input, split output, wrong class count and int8 I/O."""
        input_tensor = SimpleNamespace(sizes=[1, 3, 320, 320],
                                       dim_order=[0, 1, 2, 3], scalar_type=ScalarType.FLOAT)
        output_tensor = SimpleNamespace(sizes=[1, 14, 2100], dim_order=[0, 1, 2],
                                        scalar_type=ScalarType.FLOAT)
        plan = SimpleNamespace(inputs=[0], outputs=[1],
                               values=[SimpleNamespace(val=input_tensor),
                                       SimpleNamespace(val=output_tensor)])
        self.assertEqual(check_io_contract(plan, 320, 10)["outputs"][0]["shape"], [1, 14, 2100])
        input_tensor.dim_order = [2, 0, 3, 1]
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 10)
        input_tensor.dim_order = [0, 1, 2, 3]
        plan.outputs = [1, 1]
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 10)
        plan.outputs = [1]
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 80)
        output_tensor.scalar_type = ScalarType.CHAR
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 10)

    def test_nhwc_input_contract(self):
        """An NHWC PT deployment retains the decoded three-dimensional output."""
        tensors = [SimpleNamespace(sizes=[1, 320, 320, 3], dim_order=[0, 1, 2, 3],
                                    scalar_type=ScalarType.FLOAT),
                   SimpleNamespace(sizes=[1, 14, 2100], dim_order=[0, 1, 2],
                                    scalar_type=ScalarType.FLOAT)]
        plan = SimpleNamespace(inputs=[0], outputs=[1],
                               values=[SimpleNamespace(val=tensor) for tensor in tensors])
        self.assertEqual(check_io_contract(plan, 320, 10, "nhwc")["inputs"][0]["shape"],
                         [1, 320, 320, 3])
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 10, "nchw")

    def test_full_gesture_class_contract(self):
        """Accept all 33 gesture classes while rejecting a stale ten-class firmware contract."""
        tensors = [SimpleNamespace(sizes=[1, 320, 320, 3], dim_order=[0, 1, 2, 3],
                                    scalar_type=ScalarType.FLOAT),
                   SimpleNamespace(sizes=[1, 37, 2100], dim_order=[0, 1, 2],
                                    scalar_type=ScalarType.FLOAT)]
        plan = SimpleNamespace(inputs=[0], outputs=[1],
                               values=[SimpleNamespace(val=tensor) for tensor in tensors])
        self.assertEqual(check_io_contract(plan, 320, 33, "nhwc")["outputs"][0]["shape"],
                         [1, 37, 2100])
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 10, "nhwc")


    def test_split_int8_gesture_contract(self):
        """Keep distinct box and score tensors on the same candidate grid."""
        values = torch.tensor([160., 80., 64., 32., 0., 2.]).reshape(1, 6, 1)
        boxes, scores = ExportYolo(DetectionHead(), 320, split_outputs=True)(values)
        torch.testing.assert_close(boxes, values[:, :4] / 320)
        torch.testing.assert_close(scores, values[:, 4:].sigmoid())
        tensors = [SimpleNamespace(sizes=shape, dim_order=list(range(len(shape))),
                                   scalar_type=scalar_type)
                   for shape, scalar_type in (([1, 320, 320, 3], ScalarType.FLOAT),
                                              ([1, 4, 2100], ScalarType.CHAR),
                                              ([1, 33, 2100], ScalarType.CHAR))]
        plan = SimpleNamespace(inputs=[0], outputs=[1, 2],
                               values=[SimpleNamespace(val=tensor) for tensor in tensors])
        result = check_io_contract(plan, 320, 33, "nhwc", output_mode="split_int8")
        self.assertEqual([output["shape"] for output in result["outputs"]],
                         [[1, 4, 2100], [1, 33, 2100]])
        tensors[2].sizes[2] = 2000
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 33, "nhwc", output_mode="split_int8")

    def test_deferred_fp32_gesture_contract(self):
        """Preserve the original FP32 decode with an explicit unquantized grid."""
        distances = torch.tensor([[[1.], [0.5], [3.], [1.5]]])
        scores = torch.tensor([[[0.1], [0.75]]])
        grid = torch.tensor([[[10.], [12.], [8.]]])
        decoded = utils.pack_outputs((distances, scores, grid), 320)
        torch.testing.assert_close(
            decoded, torch.tensor([[[88/320], [100/320], [32/320], [16/320], [0.1], [0.75]]]))
        tensors = [SimpleNamespace(sizes=shape, dim_order=list(range(len(shape))),
                                   scalar_type=scalar_type)
                   for shape, scalar_type in (([1, 320, 320, 3], ScalarType.FLOAT),
                                              ([1, 4, 2100], ScalarType.CHAR),
                                              ([1, 33, 2100], ScalarType.CHAR),
                                              ([1, 3, 2100], ScalarType.FLOAT))]
        plan = SimpleNamespace(inputs=[0], outputs=[1, 2, 3],
                               values=[SimpleNamespace(val=tensor) for tensor in tensors])
        outputs = check_io_contract(plan, 320, 33, "nhwc", output_mode="deferred_fp32")["outputs"]
        self.assertEqual([output["shape"] for output in outputs],
                         [[1, 4, 2100], [1, 33, 2100], [1, 3, 2100]])
        tensors[3].scalar_type = ScalarType.CHAR
        with self.assertRaises(ValueError):
            check_io_contract(plan, 320, 33, "nhwc", output_mode="deferred_fp32")


class DetectionValidationTests(unittest.TestCase):
    """Keep equivalent boxes and genuine prediction differences distinguishable."""

    def setUp(self):
        """Use a FP32 winner at class 0 and candidate 0."""
        self.reference = torch.tensor([[[0.4, 0.41], [0.5, 0.5],
                                        [0.3, 0.3], [0.4, 0.4],
                                        [0.95, 0.92], [0.01, 0.02]]])
        self.actual = self.reference.clone()
        self.actual[0, 4, :] = torch.tensor([0.35, 0.87])

    def test_overlapping_same_class_reselection_uses_new_score(self):
        """Measure the score loss at the equivalent high-overlap candidate."""
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "candidate_reselected")
        self.assertGreater(result["top_box_iou"], 0.90)
        self.assertEqual(result["float_best_candidate"], 0)
        self.assertEqual(result["quantized_best_candidate"], 1)
        self.assertAlmostEqual(result["best_probability_drop"], 0.60)
        self.assertAlmostEqual(result["validation_probability_drop"], 0.08)
        summary = pte.summarize_validation([result], 0.20)
        self.assertEqual(summary["images_over_score_drop_limit"], 0)

    def test_equivalent_box_can_still_lose_confidence(self):
        """Preserve the actual confidence decrease of the replacement."""
        self.actual[0, 4, 1] = 0.55
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "candidate_reselected")
        self.assertAlmostEqual(result["validation_probability_drop"], 0.40)
        self.assertEqual(pte.summarize_validation([result], 0.20)
                         ["images_over_score_drop_limit"], 1)

    def test_same_candidate_score_decrease_is_retained(self):
        """Treat a confidence loss at the same candidate as a confidence loss."""
        self.actual[0, 4, 1] = 0.30
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "same_candidate")
        self.assertAlmostEqual(result["validation_probability_drop"], 0.60)

    def test_overlapping_class_flip_is_not_equivalent(self):
        """Keep the original-class loss despite a strong new top score."""
        self.actual[0, 5, 1] = 0.98
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "class_changed")
        self.assertEqual(result["float_best_class"], 0)
        self.assertEqual(result["quantized_best_class"], 1)
        self.assertAlmostEqual(result["validation_probability_drop"], 0.60)

    def test_far_same_class_box_keeps_original_loss(self):
        """Treat a move to a disjoint box as a localization change."""
        self.actual[0, 0, 1] = 0.9
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "box_shifted")
        self.assertAlmostEqual(result["top_box_iou"], 0.0)
        self.assertAlmostEqual(result["validation_probability_drop"], 0.60)

    def test_report_keeps_both_class_and_box_changes(self):
        """Expose both changes when neither category nor location agrees."""
        self.actual[0, 0, 1] = 0.9
        self.actual[0, 5, 1] = 0.98
        result = compare_outputs(self.reference, self.actual)
        self.assertEqual(result["top_detection_change"], "class_and_box_changed")

    def test_requested_iou_threshold_controls_equivalence(self):
        """Apply a more stringent IoU limit when requested."""
        result = compare_outputs(self.reference, self.actual, min_equivalent_box_iou=0.99)
        self.assertEqual(result["top_detection_change"], "box_shifted")

    def test_invalid_box_is_not_equivalent(self):
        """A zero-area prediction never matches a valid candidate."""
        self.actual[0, 2, 1] = 0.0
        result = compare_outputs(self.reference, self.actual)
        self.assertAlmostEqual(result["top_box_iou"], 0.0)
        self.assertEqual(result["top_detection_change"], "box_shifted")


if __name__ == "__main__":
    unittest.main()
