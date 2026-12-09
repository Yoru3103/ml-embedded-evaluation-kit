# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Launch the SSE-320 FVP and its configured camera, audio or UART transport."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import subprocess
from tempfile import mkdtemp

from mlek_tools.pico_face.preview import FRAME_BYTES

from .camera import camera_key, video_command
from .contract import planned_artifact
from .env import detect_wsl_host_ip, planned_wsl_host, resolve_fvp_executable, sanitized_env
from .process import background
from .runtime import Command, Context


def fvp_command(ctx: Context, executable: Path) -> Command:
    """Build the simulator arguments for this firmware and host.

    :param ctx:         Invocation.
    :param executable:  Simulator executable.
    :returns:           Platform-specific launch command.
    """
    run, build = ctx.cfg["run"], ctx.cfg["build"]
    mode = run["mode"]
    headless = ctx.args.headless or run.get("headless")
    settings = {"mps4_board.subsystem.ethosu.num_macs": build["npu_config_id"][1:],
                "mps4_board.subsystem.cpu0.semihosting-enable": int(build["semihosting_enabled"]),
                "mps4_board.visualisation.disable-visualisation":
                    int(not run.get("button_capture")),
                "vis_hdlcd.disable_visualisation": int(bool(headless)),
                "mps4_board.uart0.out_file": "-", "mps4_board.uart0.unbuffered_output": 1,
                "mps4_board.uart0.shutdown_on_eot": int(mode not in ("uart", "semihost"))}
    settings.update({f"mps4_board.telnetterminal{i}.start_telnet": 0 for i in (0, 1, 2, 5)})
    if ctx.args.fast or run.get("fast"):
        settings["mps4_board.subsystem.ethosu.extra_args"] = "--fast"
    if mode in ("vsi_audio", "vsi_video"):
        path = "scripts/py/fvp_audio_demo_vsi" if mode == "vsi_audio" else "scripts/vsi/python"
        settings["mps4_board.v_path"] = ctx.root / path
    if mode == "uart":
        settings.update({"mps4_board.telnetterminal0.mode": "raw",
                         "mps4_board.telnetterminal0.start_port": run["uart_port"]})
    cmd = [executable, "-a", ctx.firmware]
    for key, value in settings.items():
        cmd.extend(["-C", f"{key}={value}"])
    if ctx.dynamic_model:
        cmd.extend(dynamic_inputs(ctx))
    cmd.extend(run.get("extra_fvp_args", []))
    if ctx.windows:
        return cmd
    runtime = executable.parents[2] / "scripts/runtime.sh"
    wrapper = 'set +eu; source "$1" || exit $?; shift; exec "$@"'
    return ["bash", "-c", wrapper, "mlek", runtime, *cmd]


def dynamic_inputs(ctx: Context) -> Command:
    """Load the inference runner model and optional packed input into FVP DDR.

    :param ctx: Invocation.
    :returns:   Simulator data-loading arguments.
    """
    build = ctx.cfg["build"]
    options = build["cmake_options"]
    model = planned_artifact(ctx)
    ctx.require(model, "Run setup or compile before launching dynamic inference")
    args: Command = ["--data", f"{model}@{options.get('DYNAMIC_MODEL_BASE', '0x90000000')}"]
    if build.get("input_path"):
        inputs = ctx.root / build["input_path"]
        ctx.require(inputs, "Supply the packed input tensor file")
        offset = int(str(options.get("DYNAMIC_MODEL_BASE", "0x90000000")), 0)
        offset += int(str(options.get("DYNAMIC_MODEL_SIZE", "0x02000000")), 0)
        args.extend(["--data", f"{inputs}@{options.get('DYNAMIC_IFM_BASE', hex(offset))}"])
    return args


def windows_vsi_env(ctx: Context, exe: Path) -> dict:
    """Prepare the private Python runtime used inside Windows FVP.

    :param ctx: Invocation.
    :param exe: FVP executable.
    :returns:   Child-only environment overrides.
    """
    home = exe.parents[2] / "python"
    extensions = Path(ctx.cfg["machine"].get("fvp_python_extensions")
                      or Path(os.getenv("LOCALAPPDATA", "~/AppData/Local")).expanduser()
                      / "Programs/Python/Python39/DLLs")
    for name in ("_socket.pyd", "_multiprocessing.pyd", "select.pyd"):
        ctx.require(extensions / name, "Set machine.fvp_python_extensions to Python 3.9 DLLs")
    return {"PYTHONHOME": str(home), "PYTHONPATH": f"{extensions};{home / 'Lib'}",
            "PATH": f"{extensions};{home};{os.environ.get('PATH', '')}"}


def remote_camera(ctx: Context, port: int) -> str:
    """Check the remote Windows listener before starting FVP under WSL.

    :param ctx:     Invocation.
    :param port:    VSI video port.
    :returns:       Host address or a symbolic address during planning.
    """
    machine = ctx.cfg["machine"]
    if ctx.dry:
        print("Resolve WSL host with ip -4 route show default (dry-run reads the routing table)")
        host = planned_wsl_host(machine)
    else:
        host = detect_wsl_host_ip(machine)
    helper = (f"python scripts/vsi/start_windows_camera_server.py --usecase "
              f"{ctx.cfg['meta']['name']} --variant {ctx.cfg['variant']}")
    if getattr(ctx.args, "image", None):
        helper += " --image " + subprocess.list2cmdline([ctx.args.image])
    run = ctx.cfg["run"]
    helper += f" --port {port} --resize-mode {run.get('vsi_resize_mode', 'crop')}"
    if not getattr(ctx.args, "image", None):
        helper += f" --camera-index {machine.get('camera_index', 0)}"
        if not (getattr(ctx.args, "headless", False) or run.get("headless")):
            helper += " --preview"
        if run.get("vsi_capture_on_space"):
            helper += " --capture-on-space"
    print(f"Probe TCP {host}:{port}. Windows camera command: {helper}")
    if not ctx.dry:
        try:
            with socket.create_connection((host, port), timeout=3):
                pass
        except OSError as exc:
            raise ValueError(f"Camera unreachable at {host}:{port}. Run on Windows: {helper}\n"
                             "WSL NAT uses the Windows gateway. Mirrored networking can use "
                             "127.0.0.1. Set machine.vsi_host accordingly.") from exc
    return host


def vsi_host(ctx: Context, stack: ExitStack) -> dict:
    """Start a host helper, or check the external camera under WSL.

    :param ctx:     Invocation.
    :param stack:   Resources owned by this FVP run.
    :returns:       FVP transport environment.
    """
    run, machine = ctx.cfg["run"], ctx.cfg["machine"]
    port = run.get("vsi_port") or machine.get("vsi_port", 6000)
    if run["mode"] == "vsi_audio":
        audio = ctx.args.audio or (ctx.cfg["build"].get("input_path")
                                   if run.get("audio_source") in ("wav", "loop") else "")
        source = ["--wav", audio, "--realtime"] if audio else ["--microphone"]
        if run.get("audio_source") == "loop":
            source.append("--loop")
        elif not audio and ctx.usecase == "asr_zh":
            source.append("--auto-utterances")
        cmd = [ctx.python(), "scripts/py/fvp_audio_demo.py", "--port", port, *source]
        stack.enter_context(background(ctx, cmd, ctx.build_dir / "vsi-audio.log",
                                       "Audio listening"))
        return {"FVP_AUDIO_DEMO_PORT": str(port)}
    host = "127.0.0.1"
    if ctx.cfg["platform"] == "wsl":
        host = remote_camera(ctx, port)
    else:
        opts = argparse.Namespace(ip=host, port=port, image=ctx.args.image,
                                  camera_index=machine.get("camera_index", 0),
                                  preview=not (ctx.args.headless or run.get("headless")),
                                  capture_on_space=run.get("vsi_capture_on_space", False),
                                  resize_mode=run.get("vsi_resize_mode", "crop"))
        stack.enter_context(background(ctx, video_command(ctx, opts),
                                       ctx.build_dir / "vsi-video.log",
                                       "VSI video listening"))
    auth = camera_key(ctx) if ctx.cfg["platform"] == "wsl" else {}
    return auth | {"VSI_VIDEO_HOST": host, "VSI_VIDEO_PORT": str(port)}


def camera_feeder(ctx: Context, target: str) -> Command:
    """Construct a semihosted file or interactive camera submission.

    :param ctx:     Invocation.
    :param target:  Image path or camera.
    :returns:       Feeder command.
    """
    demo = ctx.cfg["send"].get("protocol_demo") or ctx.usecase.replace("_", "-")
    cmd = [ctx.python(), "scripts/py/qrcode_camera_demo.py", "--build-directory", ctx.build_dir,
           "--demo", demo, "--backend", "dshow" if ctx.windows else "auto",
           "--camera-index", ctx.cfg["machine"].get("camera_index", 0)]
    return cmd if target == "camera" else [*cmd, "--image", ctx.root / target]


def semihost(ctx: Context, command: Command, timeout: int | None):
    """Run resident firmware with its request directory and camera feedback log.

    :param ctx:     Invocation.
    :param command: Simulator command.
    :param timeout: Optional wall-clock limit.
    """
    demo = ctx.cfg["send"].get("protocol_demo") or ctx.usecase.replace("_", "-")
    directory = ctx.build_dir / "demo-input"
    log = ctx.build_dir / f"{demo}-fvp.log"
    ctx.display(command, cwd=directory)
    print(f"Simulator output {log}")
    with ExitStack() as stack:
        if not ctx.dry:
            directory.mkdir(exist_ok=True)
            (directory / f"{demo}-input.bin").unlink(missing_ok=True)
            stream = stack.enter_context(log.open("wb"))
        if ctx.args.image or ctx.cfg["run"].get("camera", False):
            stack.enter_context(background(ctx, camera_feeder(ctx, ctx.args.image or "camera"),
                                           ctx.build_dir / "camera.log"))
        if not ctx.dry:
            subprocess.run(list(map(str, command)), env=sanitized_env(), cwd=directory,
                           stdout=stream,
                           stderr=subprocess.STDOUT, check=True, timeout=timeout)


def run_firmware(ctx: Context):
    """Execute the simulator with deterministic helper cleanup.

    :param ctx: Invocation.
    """
    run, build = ctx.cfg["run"], ctx.cfg["build"]
    timeout = ctx.args.timeout if ctx.args.timeout is not None else run.get("timeout_seconds", 0)
    ctx.require(ctx.firmware, "Build the selected variant first")
    if build["target_platform"] == "native":
        ctx.run([ctx.firmware], timeout=timeout or None)
        return
    if build["deployment"] == "fpga":
        print(f"Load {ctx.firmware} on the MPS4 board. Use package for SD-card deployment.")
        return
    exe = resolve_fvp_executable(ctx.root, ctx.cfg["platform"], ctx.cfg["machine"],
                                 run.get("button_capture", False))
    ctx.require(exe, "Set machine.fvp_path or FVP_PATH")
    print(f"FVP timeout: {timeout or 'unlimited'}")
    command = fvp_command(ctx, exe)
    if run["mode"] == "semihost":
        semihost(ctx, command, timeout or None)
        return
    if ctx.cmake_enabled("pico_face_PREVIEW"):
        pico_preview(ctx, command, timeout or 180)
        return
    if ctx.cmake_enabled("pico_face_SAVE_IMAGE"):
        pico_image(ctx, command, timeout or None)
        return
    cwd = exe.parent if ctx.windows else ctx.root
    if ctx.cmake_enabled("noise_reduction_SAVE_WAV"):
        cwd = ctx.build_dir
        print(f"Semihost output directory {cwd}")
    with ExitStack() as stack:
        extra = {}
        if run["mode"] in ("vsi_audio", "vsi_video"):
            extra = windows_vsi_env(ctx, exe) if ctx.windows else {}
            extra.update(vsi_host(ctx, stack))
        if run["mode"] == "uart" and ctx.cfg["send"]["mode"] != "none":
            print(f"UART localhost:{run['uart_port']}. Send with python mlek.py send "
                  f"{ctx.cfg['meta']['name']} INPUT --variant {ctx.cfg['variant']} --port TCP")
        elif run["mode"] == "uart":
            print(f"Connect a raw TCP terminal to 127.0.0.1:{run['uart_port']}")
        ctx.run(command, extra, cwd, timeout or None)


def pico_image(ctx: Context, command: Command, timeout: int | None):
    """Validate a newly generated RGB image and preserve its simulator log.

    :param ctx:     Invocation.
    :param command: Simulator command.
    :param timeout: Wall-clock limit in seconds.
    """
    directory = ctx.build_dir / "pico-face-run"
    if not ctx.dry:
        directory = Path(mkdtemp(prefix="pico-face-", dir=ctx.build_dir))
    log = directory / "fvp.log"
    rgb = directory / "pico_face.rgb"
    ctx.display(command, cwd=directory)
    print(f"Simulator output {log}\nImage {rgb}")
    if not ctx.dry:
        with log.open("wb") as stream:
            subprocess.run(list(map(str, command)), cwd=directory, env=sanitized_env(),
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=timeout)
        if (not rgb.is_file() or rgb.stat().st_size != FRAME_BYTES
                or b"PICO_FACE_PASS" not in log.read_bytes()):
            raise ValueError(f"Pico-face did not finish generating an RGB frame. See {log}")


def pico_preview(ctx: Context, command: Command, timeout: int):
    """Run the existing host preview client and preserve its per-run RGB output.

    :param ctx:     Invocation.
    :param command: Simulator command.
    :param timeout: Wall-clock limit in seconds.
    """
    options = ctx.cfg["build"]["cmake_options"]
    preview = [ctx.python(), "-m", "mlek_tools.pico_face.preview", "--timeout", timeout,
               "--seed", options["pico_face_SEED"], "--class-id", options["pico_face_CLASS_ID"]]
    if ctx.args.headless or ctx.cfg["run"].get("headless"):
        preview.append("--headless")
    ctx.run([*preview, ctx.build_dir / "preview", "--", *command],
            {"PYTHONPATH": str(ctx.root / "scripts/py")})
