# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

"""Image preprocessing shared by model calibration, static samples, and VSI."""

from collections.abc import Sequence

import numpy as np
from PIL import Image


def letterbox_geometry(
        source_size: Sequence[int], image_size: Sequence[int]
) -> tuple[int, int, int, int]:
    """Calculate the resized dimensions and centered padding offsets.

    :param source_size: Source image width and height.
    :param image_size:  Target image width and height.
    :returns:           Resized width, resized height, left offset, top offset.
    """
    source_width, source_height = source_size
    target_width, target_height = image_size
    scale_ratio = min(target_width / source_width, target_height / source_height)
    resized_width = min(target_width, max(1, round(source_width * scale_ratio)))
    resized_height = min(target_height, max(1, round(source_height * scale_ratio)))
    return (resized_width, resized_height, (target_width - resized_width) // 2,
            (target_height - resized_height) // 2)


def resize_letterbox_image(
        original_image: Image.Image, image_size: Sequence[int]
) -> np.ndarray:
    """Resize proportionally and pad to the requested dimensions.

    :param original_image:  RGB or grayscale image.
    :param image_size:      Target image width and height.
    :returns:               Flattened uint8 image with centered padding.
    """
    target_width, target_height = image_size
    resized_width, resized_height, left, top = letterbox_geometry(
        original_image.size, image_size)
    resized_image = original_image.resize(
        (resized_width, resized_height), resample=Image.Resampling.BILINEAR)
    fill = 114 if original_image.mode == "L" else (114, 114, 114)
    output = Image.new(original_image.mode, (target_width, target_height), fill)
    output.paste(resized_image, (left, top))
    return np.array(output, dtype=np.uint8).flatten()
