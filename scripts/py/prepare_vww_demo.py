# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Publish an atomic RGB image request for the semihosted VWW demo."""
import argparse
from pathlib import Path
import secrets
from typing import Optional
import zlib

from PIL import Image

from prepare_qrcode_demo import HEADER, prepare_pixels, publish_request


def encode_request(image: Image.Image, request_id: int) -> bytes:
    """Encode a VWW-specific header and packed RGB pixels.

    :param image:       Prepared RGB image at model input dimensions.
    :param request_id:  Unsigned 32-bit identifier, changed for each image.
    :returns:           Header and CRC-protected RGB payload.
    """
    if image.mode != "RGB" or not 0 <= request_id <= 0xFFFFFFFF:
        raise ValueError("Expected RGB image and uint32 request ID")
    pixels = image.tobytes()
    return HEADER.pack(b"VWW1", request_id, image.width, image.height, len(pixels),
                       zlib.crc32(pixels)) + pixels


def main(argv: Optional[list[str]] = None) -> int:
    """Prepare and publish one RGB image for a running VWW FVP demo.

    :param argv:    Optional command-line arguments.
    :returns:       Zero on successful publication, one on preparation failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--preview", type=Path)
    options = parser.parse_args(argv)
    try:
        if options.output.resolve() == options.input.resolve():
            raise ValueError("Output must not overwrite the input image")
        with Image.open(options.input) as source:
            image = prepare_pixels(source, options.size, options.size, "RGB")
        if options.preview is not None:
            if options.preview.resolve() in (options.input.resolve(), options.output.resolve()):
                raise ValueError("Preview must not overwrite input or request")
            options.preview.parent.mkdir(parents=True, exist_ok=True)
            image.save(options.preview, format="PNG")
        request_id = secrets.randbits(32)
        publish_request(options.output, encode_request(image, request_id))
        print(f"VWW image published: id={request_id} size={image.width}x{image.height} "
              f"file={options.input.name}", flush=True)
        return 0
    except (OSError, ValueError) as error:
        print(f"VWW image preparation failed: {error}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
