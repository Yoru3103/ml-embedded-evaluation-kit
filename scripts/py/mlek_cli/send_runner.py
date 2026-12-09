# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Feed a resident semihost, serial or TCP UART demo."""

from .run_runner import camera_feeder
from .runtime import Command, Context


def windows_command(ctx: Context, mode: str, host: str, port: int) -> Command:
    """Delegate a UART operation to the existing Windows implementation.

    :param ctx:     Invocation.
    :param mode:    Send mode.
    :param host:    TCP host.
    :param port:    TCP port.
    :returns:       PowerShell command.
    """
    args = ctx.args
    profile = ctx.cfg["send"]
    target = args.target
    if mode == "receive_pico_face":
        return ["powershell", "-NoProfile", "-File", "scripts/windows/receive-pico-face.ps1",
                "-Port", args.port, "-Output", target]
    transport = ["-TcpHost", host, "-TcpPort", port] if args.port.upper() == "TCP" else [
        "-Port", args.port]
    options = ["-BaudRate", args.baud or profile.get("baud_rate", 115200), *transport]
    if mode == "uart_asr":
        script = "send-asr-audio.ps1"
        options.extend(["-WavPath", target])
        if args.denoise:
            options.extend(["-Denoise", "-DenoisePython", ctx.python()])
    else:
        script = "send-fpga-demo-file.ps1"
        options.extend(["-UseCase", profile["protocol_demo"], "-InputPath", target,
                        "-Python", ctx.python()])
    return ["powershell", "-NoProfile", "-File", f"scripts/windows/{script}", *options]


def send(ctx: Context):
    """Send a file or camera capture using the selected firmware protocol.

    :param ctx: Invocation.
    """
    mode = ctx.cfg["send"]["mode"]
    build = ctx.cfg["build"]
    demo = ctx.cfg["send"].get("protocol_demo")
    if mode == "none":
        message = "This variant has no send protocol. Select a semihost or UART variant"
        if not ctx.dry:
            raise ValueError(message)
        print(message)
        return
    if ctx.args.denoise and mode != "uart_asr" and demo not in ("asr", "asr_zh", "kws_zh"):
        raise ValueError("--denoise requires an audio UART demo")
    if mode.startswith("semihost_"):
        if ctx.args.target == "camera" or demo == "img-class":
            ctx.run(camera_feeder(ctx, ctx.args.target))
        else:
            script = "hand_pose" if mode == "semihost_hand_pose" else "qrcode"
            geometry = (["--size", build.get("image_size") or 224] if script == "hand_pose"
                        else ["--width", build.get("image_width") or 256,
                              "--height", build.get("image_height") or 256])
            ctx.run([ctx.python(), f"scripts/py/prepare_{script}_demo.py", "--input",
                     ctx.args.target,
                     "--output", ctx.build_dir / f"demo-input/{demo}-input.bin", *geometry])
        return
    host, separator, number = (ctx.args.host or "127.0.0.1").partition(":")
    port = int(number) if separator else ctx.cfg["run"].get("uart_port", 5000)
    tcp = ctx.args.port.upper() == "TCP"
    if ctx.windows and not (mode == "receive_pico_face" and tcp):
        if ctx.args.denoise and mode != "uart_asr":
            ctx.args.target = denoise(ctx)
        ctx.run(windows_command(ctx, mode, host, port))
        return
    if not tcp:
        raise ValueError("Use --port TCP --host host:port for FVP, or run mlek.py send on Windows "
                         "with --port COMx for the board")
    target = denoise(ctx) if ctx.args.denoise else ctx.args.target
    demo = "asr" if mode == "uart_asr" else demo
    ctx.run([ctx.python(), "-m", "mlek_cli.uart", mode if mode == "receive_pico_face" else demo,
             target, "--host", host, "--port", port, "--width",
             build.get("image_width") or build.get("image_size") or 256, "--height",
             build.get("image_height") or build.get("image_size") or 256],
            {"PYTHONPATH": str(ctx.root / "scripts/py")})

def denoise(ctx: Context) -> str:
    """Prepare a denoised copy of a UART utterance.

    :param ctx: Invocation.
    :returns:   Path to the denoised WAV.
    """
    directory = ctx.build_dir / "asr-denoise"
    ctx.run([ctx.python(), "scripts/py/denoise_asr_wav.py", ctx.args.target,
             "--output-directory", directory])
    return str(directory / "denoised.wav")
