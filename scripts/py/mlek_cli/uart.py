# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Send the resident firmware's acknowledged file protocol over a raw TCP UART."""

import argparse
from importlib import import_module
from pathlib import Path
import re
import secrets
import socket
import struct
from typing import BinaryIO
import wave
import zlib


def packet(demo: str, path: Path, request: int, size: tuple[int, int]) -> tuple[bytes, bytes]:
    """Encode the same header and input payload as the board upload scripts.

    :param demo:    Firmware protocol.
    :param path:    Input file.
    :param request: Transaction identifier.
    :param size:    Image dimensions.
    :returns:       Header and payload.
    """
    if demo in ("asr", "asr_zh", "kws_zh"):
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Expected a 16 kHz mono PCM16 WAV")
            data = audio.readframes(audio.getnframes())
        samples = len(data) // 2
        if demo == "asr":
            return struct.pack("<4sIII", b"ASR1", request, samples, zlib.crc32(data)), data
        magic = b"ZHD1" if demo == "asr_zh" else b"KWD1"
        width, height = 16000, samples
    elif demo == "qrcode":
        width, height = size
        image = import_module("prepare_qrcode_demo").prepare_image(path, width, height)
        magic, data = b"QRD1", image.tobytes()
    elif demo == "hand-pose":
        width = height = size[0]
        with import_module("PIL.Image").open(path) as image:
            pixels = import_module("prepare_hand_pose_demo").prepare_hand_pixels(image, width,
                                                                                 "square")
        magic, data = b"HPD1", pixels.tobytes()
    else:
        raise ValueError(f"Unknown file protocol {demo}")
    return struct.pack("<4sIIIII", magic, request, width, height, len(data), zlib.crc32(data)), data


def reply(stream: BinaryIO, pattern: str) -> re.Match:
    """Read firmware lines until the expected response or a target error.

    :param stream:  Connected TCP UART.
    :param pattern: Expected response pattern.
    :returns:       Matched response.
    """
    while line := stream.readline(8192):
        text = line.decode("utf-8", errors="replace").strip()
        if text.startswith(("ASR_ERROR ", "FILE_ERROR ")):
            raise ValueError(text)
        if matched := re.fullmatch(pattern, text):
            return matched
        print(text)
    raise ValueError("UART disconnected before the transfer completed")


def transfer(stream: BinaryIO, demo: str, header: bytes, payload: bytes):
    """Negotiate capacity and acknowledge each 512-byte block.

    :param stream:  Unbuffered duplex transport.
    :param demo:    Protocol selection.
    :param header:  Packed transaction header.
    :param payload: Encoded input.
    """
    stream.write(b"?")
    stream.flush()
    request = struct.unpack_from("<I", header, 4)[0]
    if demo == "asr":
        prefix = "ASR"
        hello = reply(stream, r"ASR_HELLO 1 16000 (\d+) 512")
        valid = len(payload) // 2 <= int(hello[1])
    else:
        prefix = "FILE"
        magic, _, width, height, _, _ = struct.unpack("<4sIIIII", header)
        hello = reply(stream, rf"FILE_HELLO {magic.decode()} (\d+) (\d+) (\d+) 512")
        valid = (width == int(hello[1]) and len(payload) <= int(hello[3])
                 and (demo in ("asr_zh", "kws_zh") or height == int(hello[2])))
    if not valid:
        raise ValueError("Input dimensions or capacity differ from the UART firmware")
    stream.write(header)
    stream.flush()
    reply(stream, f"{prefix}_READY {request}")
    for offset in range(0, len(payload), 512):
        block = payload[offset:offset + 512]
        stream.write(block)
        stream.flush()
        reply(stream, f"{prefix}_ACK {request} {offset + len(block)}")
    print(reply(stream, rf"{prefix}_RESULT {request} .*")[0])


def main():
    """Upload a file using the framework environment's image and audio helpers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo")
    parser.add_argument("file", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    args = parser.parse_args()
    with socket.create_connection((args.host, args.port), timeout=5) as connection:
        connection.settimeout(180)
        with connection.makefile("rwb") as stream:
            if args.demo == "receive_pico_face":
                receiver = import_module("mlek_tools.pico_face.receive")
                stream.write(b"I")
                stream.flush()
                frame = receiver.read_frame(stream)
                receiver.save_frame(frame, receiver.resolve_output_prefix(args.file, frame.seed,
                                                                          frame.steps))
            else:
                header, data = packet(args.demo, args.file, secrets.randbits(31),
                                      (args.width, args.height))
                transfer(stream, args.demo, header, data)


if __name__ == "__main__":
    main()
