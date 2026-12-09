# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

"""Check that calibration, generated samples, and VSI agree on RGB input bytes."""

from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from mlek_tools.gen import gen_rgb_cpp
from model_export.common.images import load_image_array

ROOT = Path(__file__).resolve().parents[2]
INPUT_SIZE = 8


def generate_sample(image: Path) -> bytes:
    """Generate an embedded RGB array with the same CLI used by CMake.

    :param image:   Source image file.
    :returns:       Bytes parsed from the generated array.
    """
    args = ["gen-rgb-cpp", "--image_path", str(image), "--package_gen_dir",
            str(image.parent), "--image_size", str(INPUT_SIZE), str(INPUT_SIZE),
            "--resize_mode", "letterbox"]
    with patch("sys.argv", args):
        gen_rgb_cpp.main()
    source = image.with_suffix(".c").read_text(encoding="utf-8")
    return bytes(int(value, 16) for value in re.findall(r"0x[0-9a-f]+", source))


@unittest.skipUnless(find_spec("cv2"), "VSI requires OpenCV")
class LetterboxInputTests(unittest.TestCase):
    """Exercise the entry points that produce the deployment input."""

    def setUp(self):
        """Load the server in the OpenCV-enabled test environment."""
        self.video = import_module("vsi.python.vsi_video_server")

    def capture_frame(self, rgb: np.ndarray, image: Path | None = None,
                      **server_options: str) -> bytes:
        """Read one frame through the VSI server's command loop.

        :param rgb:             Pixels for a simulated webcam.
        :param image:           Input file path when exercising image-file mode.
        :param server_options:  VideoServer options to override.
        :returns:               Byte payload sent to the client.
        """
        capture = Mock()
        capture.read.return_value = True, np.ascontiguousarray(rgb[..., ::-1])
        with patch.object(self.video, "Listener") as listener, \
             patch.object(self.video.cv2, "VideoCapture", return_value=capture) as camera:
            server = self.video.VideoServer(("127.0.0.1", 0), "test", **server_options)
            connection = listener.return_value.accept.return_value
            input_mode = self.video.MODE_Input
            setup = []
            if image is not None:
                setup.append((server.SET_FILENAME, str(image.parent), image.name, input_mode))
            setup += [(server.STREAM_CONFIGURE, INPUT_SIZE, INPUT_SIZE, server.RGB888, 30),
                      (server.STREAM_ENABLE, input_mode)]
            connection.recv.side_effect = [
                *setup, (server.FRAME_READ,), (server.CLOSE_SERVER,), EOFError]
            server.run()
            self.assertEqual(connection.send.call_args_list,
                             [call(True)] * len(setup) + [call(image is not None)])
            connection.send_bytes.assert_called_once()
            if image is not None:
                camera.assert_not_called()
            return bytes(connection.send_bytes.call_args.args[0])

    def test_letterbox_bytes_match_for_static_and_vsi_inputs(self):
        """Match calibration for landscape, portrait, and square fixtures."""
        cases = (
            (13, 8, (slice(1, 6), slice(None))),
            (8, 13, (slice(None), slice(1, 6))),
            (8, 8, (slice(None), slice(None))),
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            for width, height, bounds in cases:
                with self.subTest(width=width, height=height):
                    image = Path(directory) / "frame.png"
                    rgb = (np.arange(width * height * 3) % 113).reshape(height, width, 3)
                    rgb = rgb.astype(np.uint8)
                    Image.fromarray(rgb).save(image)
                    generated = generate_sample(image)
                    normalized = load_image_array(image, INPUT_SIZE, "letterbox")[0]
                    calibration = np.rint(normalized.transpose(1, 2, 0) * 255).astype(np.uint8)

                    self.assertEqual(self.capture_frame(rgb, image, resize_mode="letterbox"),
                                     generated)
                    self.assertEqual(generated, calibration.tobytes())
                    self.assertEqual(self.capture_frame(rgb, resize_mode="letterbox"), generated)

                    padding = np.ones((INPUT_SIZE, INPUT_SIZE), dtype=bool)
                    padding[bounds] = False
                    self.assertTrue(np.all(calibration[padding] == 114))
                    self.assertTrue(np.all(calibration[~padding] < 114))

    def test_default_vsi_mode_still_crops(self):
        """Keep the center region of a wide frame with the default server options."""
        rgb = np.zeros((INPUT_SIZE, 13, 3), dtype=np.uint8)
        rgb[:, :2] = (200, 40, 30)
        rgb[:, 2:10] = (30, 80, 160)
        rgb[:, 10:] = (10, 60, 200)
        self.assertEqual(self.capture_frame(rgb), rgb[:, 2:10].tobytes())


if __name__ == "__main__":
    unittest.main()
