# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# Copyright (c) 2023-2024 Arm Limited. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Python VSI Video Server module

from __future__ import annotations

try:
    import argparse
    import ipaddress
    import logging
    import os
    from importlib import import_module
    from multiprocessing.connection import Listener
    from pathlib import Path
    from threading import Condition, Thread

    import cv2
    import numpy as np
except ImportError as err:
    print(f"VSI:Video:Server:ImportError: {err}")
except Exception as e:
    print(f"VSI:Video:Server:Exception: {type(e).__name__}")

logger = logging.getLogger(__name__)

## Set verbosity level
#verbosity = logging.DEBUG
#verbosity = logging.INFO
#verbosity = logging.WARNING
verbosity = logging.ERROR

# [debugging] Verbosity settings
level = { 10: "DEBUG",  20: "INFO",  30: "WARNING",  40: "ERROR" }
logging.basicConfig(format='VSI Server: [%(levelname)s]\t%(message)s', level = verbosity)
logger.info("Verbosity level is set to " + level[verbosity])

# Default Server configuration
default_address       = ('127.0.0.1', 6000)
default_authkey       = os.environ.get("VSI_VIDEO_AUTHKEY", "vsi_video")

# Supported file extensions
video_file_extensions = ('wmv', 'avi', 'mp4')
image_file_extensions = ('bmp', 'png', 'jpg')
video_fourcc          = {'wmv' : 'WMV1', 'avi' : 'MJPG', 'mp4' : 'mp4v'}

# Mode Input/Output
MODE_IO_Msk           = 1<<0
MODE_Input            = 0<<0
MODE_Output           = 1<<0

class VideoPreview:
    """Show the last VSI input and, when available, the live camera."""

    WIDTH = 640
    IMAGE_HEIGHT = 320
    HEADER_HEIGHT = 40

    def __init__(self, camera: cv2.VideoCapture | None, capture_on_space: bool):
        """Prepare the preview and the frame shared with the VSI thread.

        :param camera:              Open camera device, or None for still images.
        :param capture_on_space:    Wait for Space before satisfying each frame request.
        """
        self.camera = camera
        self.capture_on_space = capture_on_space
        self.panel_height = self.IMAGE_HEIGHT + self.HEADER_HEIGHT
        self.window_height = self.panel_height * (2 if camera is not None else 1)
        self.condition = Condition()
        self.latest = None
        self.selected = None
        self.sent = None
        self.closed = False

    def get_frame(self) -> np.ndarray | None:
        """Return the current frame or wait for a preview capture."""
        with self.condition:
            if not self.capture_on_space:
                return self.latest
            self.condition.wait_for(lambda: self.selected is not None or self.closed)
            frame, self.selected = self.selected, None
            return frame

    def show(self, window: str) -> bool:
        """Refresh the window and report whether the user kept it open.

        :param window: Title of the OpenCV window.
        :returns:      Whether to keep the camera running.
        """
        frame = None
        if self.camera is not None:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read from the camera")
        with self.condition:
            self.latest = frame
            sent = self.sent

        display = np.zeros((self.window_height, self.WIDTH, 3), dtype=np.uint8)
        if frame is not None:
            shutter = "Space to capture" if self.capture_on_space else "FVP KEY0 to capture"
            prompt = f"Live camera - {shutter} | Q / Esc to quit"
            self._draw_panel(display, 0, prompt, frame)
        sent_label = ("Last sent frame - waiting for an FVP request" if sent is None else
                      f"Last sent frame - {sent.shape[1]} x {sent.shape[0]}")
        offset = self.panel_height if frame is not None else 0
        self._draw_panel(display, offset, sent_label, sent)

        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and self.capture_on_space:
            with self.condition:
                self.selected = frame
                self.condition.notify()
        return (key not in (ord("q"), 27) and
                cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1)

    def _draw_panel(self, display: np.ndarray, offset: int, label: str, image: np.ndarray | None):
        """Draw a labeled frame centered within one panel.

        :param display: Composite preview image.
        :param offset:  First row of the panel in the preview.
        :param label:   Text displayed above the image.
        :param image:   Optional BGR frame.
        """
        width = self.WIDTH
        height = self.IMAGE_HEIGHT
        header = self.HEADER_HEIGHT
        display[offset:offset + header] = (35, 35, 35)
        cv2.putText(display, label, (12, offset + 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (240, 240, 240), 1, cv2.LINE_AA)
        if image is None:
            return

        rows, cols = image.shape[:2]
        scale = min(width / cols, height / rows)
        if offset or self.camera is None:
            scale = min(scale, 1.0)
        resized_width = max(1, min(width, int(cols * scale)))
        resized_height = max(1, min(height, int(rows * scale)))
        left = (width - resized_width) // 2
        top = offset + header + (height - resized_height) // 2
        display[top:top + resized_height, left:left + resized_width] = cv2.resize(
            image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

    def close(self):
        """Wake a pending frame request and release camera and GUI resources."""
        with self.condition:
            self.closed = True
            self.condition.notify()
        if self.camera is not None:
            self.camera.release()
        cv2.destroyAllWindows()


class VideoServer:
    def __init__(self, address: tuple[str, int], authkey: str,
                 image: Path | None = None, camera_index: int = 0,
                 resize_mode: str = "crop"):
        """Listen for a VSI connection and configure the host input source.

        :param address:         Loopback address and port for the video listener.
        :param authkey:         Authentication key shared with the VSI client.
        :param image:           Optional still image served on each capture.
        :param camera_index:    Index of the OpenCV camera device.
        :param resize_mode:     Input framing policy ('crop' or 'letterbox').
        """
        self._resize_input = self.__resizeFrame
        if resize_mode == "letterbox":
            preprocessing = import_module("mlek_tools.image_preprocessing")
            image_from_array = import_module("PIL.Image").fromarray

            def resize_letterbox_frame(
                    frame: np.ndarray, resolution: tuple[int, int]
            ) -> np.ndarray:
                """Resize the channels independently, preserving OpenCV's BGR order.

                :param frame:       Input frame from OpenCV.
                :param resolution:  Target width and height.
                :returns:           Padded BGR frame.
                """
                width, height = resolution
                pixels = preprocessing.resize_letterbox_image(image_from_array(frame), resolution)
                return pixels.reshape((height, width, 3))

            self._resize_input = resize_letterbox_frame

        # Server commands
        self.SET_FILENAME     = 1
        self.STREAM_CONFIGURE = 2
        self.STREAM_ENABLE    = 3
        self.STREAM_DISABLE   = 4
        self.FRAME_READ       = 5
        self.FRAME_WRITE      = 6
        self.CLOSE_SERVER     = 7
        # Color space
        self.GRAYSCALE8       = 1
        self.RGB888           = 2
        self.BGR565           = 3
        self.YUV420           = 4
        self.NV12             = 5
        self.NV21             = 6
        # Variables
        self.listener         = Listener(address, authkey=authkey.encode('utf-8'))
        self.image            = image
        self.camera_index     = camera_index
        self.preview: VideoPreview | None = None
        self.filename         = ""
        self.mode             = None
        self.active           = False
        self.video            = True
        self.stream           = None
        self.frame_ratio      = 0
        self.frame_drop       = 0
        self.frame_index      = 0
        self.eos              = False
        # Stream configuration
        self.resolution       = (None, None)
        self.color_format     = None
        self.frame_rate       = None

    # Set filename
    def _setFilename(self, base_dir, filename, mode):
        filename_valid = False

        if self.active:
            return filename_valid

        self.filename    = ""
        self.frame_index = 0

        file_extension = str(filename).split('.')[-1].lower()

        if file_extension in video_file_extensions:
            self.video = True
        else:
            self.video = False

        file_path = os.path.join(base_dir, filename)
        logger.debug(f"File path: {file_path}")

        if (mode & MODE_IO_Msk) == MODE_Input:
            self.mode = MODE_Input
            if os.path.isfile(file_path):
                if file_extension in (video_file_extensions + image_file_extensions):
                    self.filename  = file_path
                    filename_valid = True
        else:
            self.mode = MODE_Output
            if file_extension in (video_file_extensions + image_file_extensions):
                if os.path.isfile(file_path):
                    os.remove(file_path)
                self.filename  = file_path
                filename_valid = True

        return filename_valid

    # Configure video stream
    def _configureStream(self, frame_width, frame_height, color_format, frame_rate):
        if (frame_width == 0 or frame_height == 0 or frame_rate == 0):
            return False

        self.resolution   = (frame_width, frame_height)
        self.color_format = color_format
        self.frame_rate   = frame_rate

        return True

    def _configure_default_source(self, mode: int):
        """Select camera or display defaults when no filename has been set.

        :param mode:    VSI stream mode bit field.
        """
        if self.filename:
            return
        self.video = True
        self.mode = mode & MODE_IO_Msk
        if self.mode == MODE_Input and self.image is not None:
            self.video = False
            self.filename = str(self.image)

    # Enable video stream
    def _enableStream(self, mode):
        if self.active:
            return

        self.eos = False
        self.frame_ratio = 0
        self.frame_drop  = 0

        if self.stream is not None:
            self.stream.release()
            self.stream = None

        self._configure_default_source(mode)

        if self.video:
            if self.mode == MODE_Input:
                if self.filename == "":
                    if self.preview is not None:
                        self.active = True
                        return
                    self.stream = cv2.VideoCapture(self.camera_index)
                    if not self.stream.isOpened():
                        logger.error("Failed to open Camera interface")
                        return
                else:
                    self.stream = cv2.VideoCapture(self.filename)
                    self.stream.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
                    video_fps = self.stream.get(cv2.CAP_PROP_FPS)
                    if video_fps > self.frame_rate:
                        self.frame_ratio = video_fps / self.frame_rate
                        logger.debug(f"Frame ratio: {self.frame_ratio}")
            else:
                if self.filename != "":
                    extension = str(self.filename).split('.')[-1].lower()
                    fourcc = cv2.VideoWriter_fourcc(*f'{video_fourcc[extension]}')

                    if os.path.isfile(self.filename) and (self.frame_index != 0):
                        tmp_filename = f'{self.filename.rstrip(f".{extension}")}_tmp.{extension}'
                        os.rename(self.filename, tmp_filename)
                        cap    = cv2.VideoCapture(tmp_filename)
                        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        self.resolution = (width, height)
                        self.frame_rate = cap.get(cv2.CAP_PROP_FPS)
                        self.stream = cv2.VideoWriter(self.filename, fourcc, self.frame_rate, self.resolution)

                        while cap.isOpened():
                            ret, frame = cap.read()
                            if not ret:
                                cap.release()
                                os.remove(tmp_filename)
                                break
                            self.stream.write(frame)
                            del frame

                    else:
                        self.stream = cv2.VideoWriter(self.filename, fourcc, self.frame_rate, self.resolution)

        self.active = True
        logger.info("Stream enabled")

    # Disable Video Server
    def _disableStream(self):
        self.active = False
        if self.stream is not None:
            if self.mode == MODE_Input:
                self.frame_index = self.stream.get(cv2.CAP_PROP_POS_FRAMES)
            self.stream.release()
            self.stream = None
        logger.info("Stream disabled")

    # Resize frame to requested resolution in pixels
    def __resizeFrame(self, frame, resolution):
        frame_h = frame.shape[0]
        frame_w = frame.shape[1]

        # Calculate requested aspect ratio (width/height):
        crop_aspect_ratio  = resolution[0] / resolution[1]

        if crop_aspect_ratio != (frame_w / frame_h):
            # Crop into image with resize aspect ratio
            crop_w = int(frame_h * crop_aspect_ratio)
            crop_h = int(frame_w / crop_aspect_ratio)

            if   crop_w > frame_w:
                # Crop top and bottom part of the image
                top    = (frame_h - crop_h) // 2
                bottom = top + crop_h
                frame  = frame[top : bottom, 0 : frame_w]
            elif crop_h > frame_h:
                # Crop left and right side of the image``
                left   = (frame_w - crop_w) // 2
                right  = left + crop_w
                frame  = frame[0 : frame_h, left : right]
            else:
                # Crop to the center of the image
                left   = (frame_w - crop_w) // 2
                right  = left + crop_w
                top    = (frame_h - crop_h) // 2
                bottom = top + crop_h
                frame  = frame[top : bottom, left : right]
            logger.debug(f"Frame cropped from ({frame_w}, {frame_h}) to ({frame.shape[1]}, {frame.shape[0]})")

        logger.debug(f"Resize frame from ({frame.shape[1]}, {frame.shape[0]}) to ({resolution[0]}, {resolution[1]})")
        try:
            frame = cv2.resize(frame, resolution)
        except Exception as e:
            logger.error(f"Error in resizeFrame(): {e}")

        return frame

    # Change color space of a frame from BGR to selected profile
    def __changeColorSpace(self, frame, color_space):
        color_format = None

        # Default OpenCV color profile: BGR
        if self.mode == MODE_Input:
            if   color_space == self.GRAYSCALE8:
                color_format = cv2.COLOR_BGR2GRAY
            elif color_space == self.RGB888:
                color_format = cv2.COLOR_BGR2RGB
            elif color_space == self.BGR565:
                color_format = cv2.COLOR_BGR2BGR565
            elif color_space == self.YUV420:
                color_format = cv2.COLOR_BGR2YUV_I420
            elif color_space == self.NV12:
                frame = self.__changeColorSpace(frame, self.YUV420)
                color_format = cv2.COLOR_YUV2RGB_NV12
            elif color_space == self.NV21:
                frame = self.__changeColorSpace(frame, self.YUV420)
                color_format = cv2.COLOR_YUV2RGB_NV21

        else:
            if   color_space == self.GRAYSCALE8:
                color_format = cv2.COLOR_GRAY2BGR
            elif color_space == self.RGB888:
                color_format = cv2.COLOR_RGB2BGR
            elif color_space == self.BGR565:
                color_format = cv2.COLOR_BGR5652BGR
            elif color_space == self.YUV420:
                color_format = cv2.COLOR_YUV2BGR_I420
            elif color_space == self.NV12:
                color_format = cv2.COLOR_YUV2BGR_I420
            elif color_space == self.NV21:
                color_format = cv2.COLOR_YUV2BGR_I420

        if color_format != None:
            logger.debug(f"Change color space to {color_format}")
            try:
                frame = cv2.cvtColor(frame, color_format)
            except Exception as e:
                logger.error(f"Error in changeColorSpace(): {e}")

        return frame

    # Read frame from source
    def _readFrame(self):
        frame = bytearray()

        if not self.active:
            return frame

        if self.eos:
            return frame

        if self.preview is not None and self.filename == "" and self.mode == MODE_Input:
            tmp_frame = self.preview.get_frame()
            self.eos = tmp_frame is None
        elif self.video:
            if self.frame_ratio > 1:
                _, tmp_frame = self.stream.read()
                self.frame_drop += (self.frame_ratio - 1)
                if self.frame_drop > 1:
                    logger.debug(f"Frames to drop: {self.frame_drop}")
                    drop = int(self.frame_drop // 1)
                    for i in range(drop):
                        _, _ = self.stream.read()
                    logger.debug(f"Frames dropped: {drop}")
                    self.frame_drop -= drop
                    logger.debug(f"Frames left to drop: {self.frame_drop}")
            else:
                _, tmp_frame = self.stream.read()
            if tmp_frame is None:
                self.eos = True
                logger.debug("End of stream.")
        else:
            tmp_frame = cv2.imread(self.filename)
            # The launcher-provided image acts as a camera frame for every capture.
            self.eos = tmp_frame is None or self.filename != str(self.image)

        if tmp_frame is not None:
            tmp_frame = self._resize_input(tmp_frame, self.resolution)
            tmp_frame = self.__changeColorSpace(tmp_frame, self.color_format)
            frame = bytearray(tmp_frame.tobytes())

        return frame

    # Write frame to destination
    def _writeFrame(self, frame):
        if not self.active:
            return

        try:
            decoded_frame = np.frombuffer(frame, dtype=np.uint8)
            decoded_frame = decoded_frame.reshape((self.resolution[0], self.resolution[1], 3))
            bgr_frame = self.__changeColorSpace(decoded_frame, self.RGB888)

            if self.filename == "":
                cv2.imshow(self.filename, bgr_frame)
                cv2.waitKey(10)
            else:
                if self.video:
                    self.stream.write(np.uint8(bgr_frame))
                    self.frame_index += 1
                else:
                    cv2.imwrite(self.filename, bgr_frame)
        except Exception:
            pass

    # Run Video Server
    def run(self):
        logger.info("Video server started")

        while True:
            try:
                conn = self.listener.accept()
                logger.info(f'Connection accepted {self.listener.address}')
                break
            except (EOFError, ConnectionError):
                # A TCP readiness probe disconnects before the authentication exchange.
                continue
            except Exception:
                logger.error("Connection not accepted")
                return

        while True:
            try:
                recv = conn.recv()
            except (EOFError, ConnectionResetError):
                return

            cmd     = recv[0]  # Command
            payload = recv[1:] # Payload

            if  cmd == self.SET_FILENAME:
                logger.info("Set filename called")
                filename_valid = self._setFilename(payload[0], payload[1], payload[2])
                conn.send(filename_valid)

            elif cmd == self.STREAM_CONFIGURE:
                logger.info("Stream configure called")
                configuration_valid = self._configureStream(
                    payload[0], payload[1], payload[2], payload[3])
                conn.send(configuration_valid)

            elif cmd == self.STREAM_ENABLE:
                logger.info("Enable stream called")
                self._enableStream(payload[0])
                conn.send(self.active)

            elif cmd == self.STREAM_DISABLE:
                logger.info("Disable stream called")
                self._disableStream()
                conn.send(self.active)

            elif cmd == self.FRAME_READ:
                logger.info("Read frame called")
                frame = self._readFrame()
                conn.send_bytes(frame)
                conn.send(self.eos)
                if frame and self.preview is not None and self.color_format == self.RGB888:
                    width, height = self.resolution
                    pixels = np.frombuffer(frame, np.uint8).reshape(height, width, 3)
                    sent = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                    with self.preview.condition:
                        self.preview.sent = sent
                print(f"VSI video sent {len(frame)} bytes", flush=True)

            elif cmd == self.FRAME_WRITE:
                logger.info("Write frame called")
                frame = conn.recv_bytes()
                self._writeFrame(frame)

            elif cmd == self.CLOSE_SERVER:
                logger.info("Close server connection")
                return

    # Stop Video Server
    def stop(self):
        self._disableStream()
        if (self.mode == MODE_Output) and (self.filename == ""):
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        self.listener.close()
        logger.info("Video server stopped")


# Validate IP address
def ip(ip):
    try:
        _ = ipaddress.ip_address(ip)
        return ip
    except:
        raise argparse.ArgumentTypeError(f"Invalid IP address: {ip}!")

def parse_arguments() -> argparse.Namespace:
    """Parse and validate the host video server options."""
    formatter = lambda prog: argparse.HelpFormatter(prog, max_help_position=41)
    parser = argparse.ArgumentParser(formatter_class=formatter, description="VSI Video Server")

    parser_optional = parser.add_argument_group("optional")
    parser_optional.add_argument("--ip", dest="ip",  metavar="<IP>",
                                        help=f"Server IP address (default: {default_address[0]})",
                                        type=ip, default=default_address[0])
    parser_optional.add_argument("--port", dest="port",  metavar="<TCP Port>",
                                        help=f"TCP port (default: {default_address[1]})",
                                        type=int, default=default_address[1])
    parser_optional.add_argument("--authkey", dest="authkey",  metavar="<Auth Key>",
                                        help=f"Authorization key (default: {default_authkey})",
                                        type=str, default=default_authkey)
    parser_optional.add_argument("--image", type=Path, help="Serve a still image on capture")
    parser_optional.add_argument("--camera-index", type=int, default=0)
    parser_optional.add_argument("--resize-mode", choices=("crop", "letterbox"), default="crop",
                                 help="Frame resizing policy (default: crop)")
    parser_optional.add_argument("--preview", action="store_true",
                                 help="Show the last sent frame and the live camera, if used")
    parser_optional.add_argument("--capture-on-space", action="store_true",
                                 help="Wait for Space in the live preview before sending a frame")

    args = parser.parse_args()
    if args.capture_on_space and (not args.preview or args.image is not None):
        parser.error("--capture-on-space requires a live camera preview")

    return args

def main():
    """Run the VSI server alongside the optional OpenCV preview."""
    args = parse_arguments()
    preview = None
    server = None
    window = "VSI image preview" if args.image is not None else "VSI camera preview"
    try:
        try:
            server = VideoServer((args.ip, args.port), args.authkey, args.image,
                                 args.camera_index, args.resize_mode)
        except ImportError as error:
            raise SystemExit(
                f"{error}. Install mlek-tools in the VSI Python environment "
                "with 'python -m pip install -e scripts/py' from the MLEK root."
            ) from None

        if args.preview:
            camera = cv2.VideoCapture(args.camera_index) if args.image is None else None
            preview = VideoPreview(camera, args.capture_on_space)
            if camera is not None and not camera.isOpened():
                raise RuntimeError(f"Cannot open camera {args.camera_index}")
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, preview.WIDTH, preview.window_height)
            if not preview.show(window):
                raise RuntimeError("Preview closed before the VSI server started")

        server.preview = preview
        print(f"VSI video listening {args.ip}:{args.port}", flush=True)
        if preview is None:
            server.run()
        else:
            worker = Thread(target=server.run, daemon=True)
            worker.start()
            while worker.is_alive() and preview.show(window):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        if preview is not None:
            preview.close()
        if server is not None:
            server.stop()


if __name__ == '__main__':
    main()
