# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Exercise the CLI against isolated profiles, contracts, transports and build artifacts."""

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from importlib import import_module
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import subprocess
import struct
import sys
import tempfile
import unittest
import wave
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from mlek_cli import camera, cli, config, contract, env, package_runner, process, run_runner, uart
from mlek_cli.runtime import Context, write_json
from mlek_cli.windows_configure import recover


class CliTests(unittest.TestCase):
    """Use a fresh repository fixture for each CLI scenario."""

    def setUp(self):
        """Copy only version-controlled reference profiles into a private workspace."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for path in (cli.ROOT / "configs").rglob("*.toml"):
            if not path.name.endswith(".local.toml"):
                dest = self.root / path.relative_to(cli.ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)

    def invoke(self, *args: str, status: int = 0) -> str:
        """Run the real parser and return its combined output.

        :param args:    Command-line arguments.
        :param status:  Expected return code.
        :returns:       Captured plan, output or diagnostic.
        """
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            result = cli.main(list(args), self.root)
        self.assertEqual(status, result, stream.getvalue())
        return stream.getvalue()

    def test_detection_and_environment(self):
        """Detect native hosts and both WSL indicators while isolating child environments."""
        with patch.object(sys, "platform", "win32"):
            self.assertEqual("windows", env.detect_platform())
        with patch.object(sys, "platform", "linux"), patch.dict(env.os.environ, {}, clear=True):
            with patch.object(Path, "read_text", return_value="Linux version"):
                self.assertEqual("linux", env.detect_platform())
                with patch.dict(env.os.environ, WSL_DISTRO_NAME="Ubuntu"):
                    self.assertEqual("wsl", env.detect_platform())
            with patch.object(Path, "read_text", return_value="Linux MiCrOsOfT"):
                self.assertEqual("wsl", env.detect_platform())
            with patch.object(Path, "read_text", side_effect=OSError):
                self.assertEqual("linux", env.detect_platform())
        with patch.dict(env.os.environ, dict.fromkeys(env.STRIPPED, "old")):
            self.assertTrue(set(env.STRIPPED).isdisjoint(env.sanitized_env()))
            self.assertEqual("new", env.sanitized_env({"PYTHONHOME": "new"})["PYTHONHOME"])
            self.assertEqual("old", env.os.environ["PYTHONHOME"])
        with self.assertRaises(ValueError):
            env.detect_platform("unknown")

    def test_host_tool_resolution(self):
        """Resolve managed venvs, compiler precedence, FVP priority and WSL routes."""
        for platform, framework, kind, suffix in (
                ("windows", "tflm", "ml", "windows/env"),
                ("windows", "executorch", "ml", "windows-executorch/env"),
                ("windows", "tflm", "tools", "windows-tools/env"),
                ("wsl", "tflm", "onnx2tf", "env-onnx2tf"), ("linux", "executorch", "ml", "env")):
            with self.subTest(platform=platform, kind=kind):
                self.assertEqual(self.root / "resources_downloaded" / suffix,
                                 env.resolve_venv(self.root, platform, framework, kind))
        with patch.dict(env.os.environ, MLEK_ATFE_BIN="env-bin"):
            self.assertEqual(("bare-metal-llvm.cmake", "machine-bin"),
                             env.resolve_toolchain("windows", "llvm", {"atfe_bin": "machine-bin"}))
            self.assertEqual("env-bin", env.resolve_toolchain("windows", "atfe", {})[1])
        exe = self.root / "resources_downloaded/windows/corstone-320-key0/models/Win64_VC2019"
        exe.mkdir(parents=True)
        exe = exe / "FVP_Corstone_SSE-320.exe"
        exe.touch()
        machine = {"fvp_path": str(self.root / "FVP")}
        self.assertEqual(exe, env.resolve_fvp_executable(self.root, "windows", machine, True))
        self.assertEqual(self.root / "FVP", env.resolve_fvp_executable(self.root, "wsl", machine))
        with patch.dict(env.os.environ, {}, clear=True):
            with patch("subprocess.check_output", return_value="default via 172.24.16.1 dev eth0"):
                self.assertEqual("172.24.16.1", env.detect_wsl_host_ip({}))
            with patch("subprocess.check_output", side_effect=FileNotFoundError):
                self.assertEqual("127.0.0.1", env.detect_wsl_host_ip({}))
        fake_drive = self.root / "drive-d"
        atfe = fake_drive / "Program Files/Arm/Development Studio 2026.0-1/sw/atfe-pro22.1.0/bin"
        atfe.mkdir(parents=True)
        (atfe / "clang.exe").touch()
        fvp_d = (fake_drive / "Program Files/Arm/FVP_Corstone_SSE-320"
                 / "models/Win64_VC2019/FVP_Corstone_SSE-320.exe")
        fvp_d.parent.mkdir(parents=True)
        fvp_d.touch()
        with patch.dict(env.os.environ, {}, clear=True), \
                patch("shutil.which", return_value=None), \
                patch.object(env, "windows_program_roots",
                             return_value=[fake_drive / "Program Files"]):
            self.assertEqual(("bare-metal-llvm.cmake", str(atfe)),
                             env.resolve_toolchain("windows", "atfe", {}))
            self.assertEqual(fvp_d, env.resolve_fvp_executable(self.root, "windows", {}))

    def test_merge_precedence(self):
        """Resolve all layers, including a local variant and typed final overrides."""
        directory = self.root / "configs"
        (directory / "machine.local.toml").write_text(
            '[machine]\nuri="base"\n[machine.linux]\nuri="linux"\n[machine.wsl]\nuri="wsl"\n',
            encoding="utf-8")
        profile = directory / "usecases/img_class.toml"
        with profile.open("a", encoding="utf-8") as stream:
            stream.write('[build.linux]\npmu_group="inherited"\n[build.wsl]\nimage_width=17\n'
                         '[variants.tflm_fvp.build.linux]\ncache_size_kib=88\n'
                         '[variants.tflm_fvp.build.wsl]\nimage_width=19\n')
        profile.with_suffix(".local.toml").write_text(
            '[build]\nimage_size=101\n[build.wsl]\nimage_size=202\n'
            '[variants.tflm_fvp.build]\nimage_height=91\n', encoding="utf-8")
        effective = json.loads(self.invoke("show", "img_class", "--platform", "wsl", "--json",
                                           "--set", "build.image_height=12", "run.headless=true",
                                           'run.extra_fvp_args=["--stat"]',
                                           "build.cmake_options.THRESHOLD=0.25"))
        self.assertEqual(effective["machine"]["uri"], "wsl")
        build = effective["build"]
        self.assertEqual([build[k] for k in ("cache_size_kib", "image_width", "image_size",
                                             "image_height", "pmu_group")],
                         [88, 19, 202, 12, "inherited"])
        self.assertIs(effective["run"]["headless"], True)
        self.assertEqual(effective["run"]["extra_fvp_args"], ["--stat"])
        self.assertEqual(build["cmake_options"]["THRESHOLD"], 0.25)
        self.assertTrue(set(env.PLATFORMS).isdisjoint(build))
        self.assertEqual(["one"], config.merge({"a": [1, 2]}, {"a": ["one"]})["a"])
        self.assertNotIn("img_class.local", json.loads(self.invoke("list", "--json")))
        detail = self.invoke("list", "img_class")
        self.assertIn("configs/usecases/img_class.toml", detail)
        self.assertIn("tflm_fvp (default)", detail)
        detail_json = json.loads(self.invoke("list", "img_class", "--json"))
        self.assertIn("tflm_fvp", detail_json["variants"])

    def test_invalid_profiles(self):
        """Reject invalid selections and malformed or incompatible overrides."""
        for args in (["absent"], ["qrcode", "--variant", "absent"],
                     ["qrcode", "--set", "build.framework=invalid"],
                     ["img_class", "--platform", "windows", "--set", "build.toolchain=gnu"],
                     ["qrcode", "--platform", "windows", "--set", "build.toolchain=ac6"],
                     ["qrcode", "--set", "run.mode=invalid"],
                     ["qrcode", "--set", "build.toolchain=invalid"],
                     ["qrcode", "--set", "model.mode=invalid"],
                     ["qrcode", "--set", "build.framework.subkey=x"],
                     ["qrcode", "--set", "invalid"]):
            with self.subTest(args=args):
                self.assertIn("mlek:", self.invoke("show", *args, status=1))
        self.assertIn("gnu", self.invoke("show", "img_class", "--platform", "linux"))

    def test_every_reference_plan(self):
        """Plan every variant on every host without launching processes or changing files."""
        profiles = json.loads(self.invoke("list", "--json"))
        references = ("img_class", "qrcode", "asr_zh", "tinystories")
        profiles = {name: profiles[name] for name in references}
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch("subprocess.Popen", side_effect=AssertionError("spawn in dry-run")), \
                patch("shutil.which", return_value=None), \
                patch("socket.create_connection", side_effect=AssertionError("probe in dry-run")):
            for name, meta in profiles.items():
                for variant in meta["variants"]:
                    for platform in env.PLATFORMS:
                        selection = [name, "--variant", variant, "--platform", platform]
                        with self.subTest(name=name, variant=variant, platform=platform):
                            shown = json.loads(self.invoke("show", *selection, "--json"))
                            self.assertEqual(variant, shown["variant"])
                            for action in ("setup", "compile", "build", "run", "package", "send"):
                                args = ["camera"] if action == "send" else []
                                plan = self.invoke(action, *selection, *args, "--dry-run")
                                self.assertIn(f"[{action}]", plan)
                                self.assertIn(f"on {platform}", plan)
                            plan = self.invoke("all", *selection, "--run", "--package", "--dry-run")
                            stages = ["setup", "build", "run", "package"]
                            if (name, variant) in (("qrcode", "pte_fvp_dedicated"),
                                                   ("img_class", "tflm_fvp")):
                                self.assertNotIn("[compile]", plan)
                            else:
                                stages.insert(1, "compile")
                            offsets = [plan.index(f"[{stage}]") for stage in stages]
                            self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertFalse((self.root / "build").exists())

    def test_shared_model_output(self):
        """Use one model directory across separate WSL and Windows checkouts."""
        windows_root = self.root / "windows-checkout"
        shutil.copytree(self.root / "configs", windows_root / "configs")
        shared = windows_root / "build/models"
        local = self.root / "configs/machine.local.toml"
        local.write_text(f'[machine.wsl]\nmodel_output_root = "{shared.as_posix()}"\n',
                         encoding="utf-8")
        name, variant = "qrcode", "pte_fvp_dedicated"
        wsl = config.resolve(self.root, name, "wsl", variant)
        windows = config.resolve(windows_root, name, "windows", variant)
        self.assertEqual(shared / name / variant, Path(wsl["model"]["output_dir"]))
        self.assertEqual(self.root / f"build/{name}/{variant}",
                         self.root / wsl["build"]["build_dir"])
        self.assertEqual(self.root / wsl["model"]["output_dir"],
                         windows_root / windows["model"]["output_dir"])
        override = config.resolve(self.root, name, "wsl", variant, ["model.output_dir=custom"])
        self.assertEqual("custom", override["model"]["output_dir"])

        qoperator = config.resolve(self.root, name, "wsl", "qoperator_fvp")
        ctx = Context(self.root, qoperator, argparse.Namespace(dry_run=True, jobs=1))
        self.assertEqual(shared / name / "qoperator_fvp/tflm_Dedicated_Sram/best_int8_vela.tflite",
                         contract.planned_artifact(ctx))

    def test_export_handoff(self):
        """Check a relocated exporter report and propagate rectangular input dimensions."""
        output = self.root / "export"
        folder = output / "pte_Dedicated_Sram"
        folder.mkdir(parents=True)
        model = folder / "best.pte"
        model.write_bytes(b"model")
        report = output / "export_report.json"
        settings = {"target": "ethos-u85-1024", "memory_mode": "Dedicated_Sram",
                    "system_config": "Ethos_U85_SYS_DRAM_Mid_1024", "arena_cache_size": 393216,
                    "preprocessing": "mlek-crop", "output_dir": "/old/export"}
        record = {"path": "/old/export/pte_Dedicated_Sram/best.pte",
                  "sha256": contract.sha256(model)}
        data = {"status": "completed", "configuration": settings,
                "labels_file": "/old/export/labels",
                "contract": {"image_size": [320, 192], "num_classes": 15},
                "pte": {"Dedicated_Sram": record}}
        write_json(report, data)
        args = ["build", "qrcode", "--platform", "linux", "--dry-run", "--jobs", "3",
                "--set", f"model.output_dir={output}"]
        plan = self.invoke(*args)
        for flag in [f"-Dqrcode_MODEL_PATH={model.as_posix()}", "-Dqrcode_IMAGE_WIDTH=320",
                     "-Dqrcode_IMAGE_HEIGHT=192", "-Dqrcode_IMAGE_RESIZE_MODE=crop",
                     f"-Dqrcode_LABELS_FILE={(output / 'labels').as_posix()}",
                     "--target mlek_qrcode -j 3"]:
            self.assertIn(flag, plan)
        for key in ("target", "preprocessing", "arena_cache_size", "memory_mode", "system_config"):
            write_json(report, data | {"configuration": settings | {key: "wrong"}})
            self.assertIn(key, self.invoke(*args, status=1))
        write_json(report, data | {"status": "started"})
        self.assertIn("Incomplete", self.invoke(*args, status=1))
        write_json(report, data)
        model.write_bytes(b"tampered")
        self.assertIn("SHA-256", self.invoke(*args, status=1))
        model.unlink()
        self.assertIn("Missing model", self.invoke(*args, status=1))

    def test_external_compile_build(self):
        """Execute external compilation and record the exact successful build commands."""
        model = self.root / "external model.pte"
        model.write_bytes(b"precompiled")
        args = ["tinystories", "--platform", "linux", "--set", f"model.source_model={model}"]
        self.invoke("compile", *args)
        manifest = self.root / "build/models/tinystories/test_fvp/compile_contract.json"
        self.assertEqual(contract.sha256(model), json.loads(manifest.read_bytes())["model_sha256"])
        with patch("subprocess.run") as child:
            self.invoke("build", *args)
        info = json.loads((self.root / "build/tinystories/test_fvp/build-info.json").read_bytes())
        self.assertEqual(info["configure_command"], child.call_args_list[0].args[0])
        self.assertEqual(info["build_command"], child.call_args_list[1].args[0])
        self.assertEqual(info["model_sha256"], contract.sha256(model))
        model.write_bytes(b"changed")
        self.assertIn("SHA-256", self.invoke("build", *args, status=1))

    def test_windows_compile_and_run(self):
        """Distinguish native Vela from Linux-only export and isolate bundled FVP Python."""
        cmd = ["compile", "qrcode", "--platform", "windows", "--variant"]
        self.assertIn("python3 mlek.py compile qrcode --variant pte_fvp_dedicated --platform wsl",
                      self.invoke(*cmd, "pte_fvp_dedicated", status=1))
        self.assertIn("-m ethosu.vela", self.invoke(*cmd, "tflm_fvp_dedicated", "--dry-run"))
        plan = self.invoke("run", "img_class", "--variant", "vsi_camera", "--platform", "windows",
                           "--headless", "--image", "camera image.png", "--dry-run")
        for flag in ("_socket.pyd", "select.pyd", "_multiprocessing.pyd", "PYTHONHOME",
                     "--image", "vis_hdlcd.disable_visualisation=1"):
            self.assertIn(flag, plan)
        self.assertNotIn("bash -c", plan)

    def test_windows_requires_wsl_export(self):
        """Explain the WSL model handoff in Windows all and build diagnostics."""
        with patch.dict(cli.ACTIONS, setup=MagicMock(side_effect=AssertionError("setup ran"))):
            report = self.invoke("all", "qrcode", "--variant", "pte_fvp_shared",
                                 "--platform", "windows", "--run", status=1)
        self.assertIn("Run on Linux/WSL: python3 mlek.py compile qrcode", report)
        self.assertIn("export_report.json", report)

        report = self.invoke("build", "qrcode", "--variant", "pte_fvp_shared",
                             "--platform", "windows", status=1)
        self.assertIn("export_report.json", report)
        self.assertIn("machine.wsl.model_output_root", report)
        report = self.invoke("build", "qrcode", "--platform", "windows", status=1)
        self.assertIn("Run mlek.py setup", report)

    def test_remote_camera_guidance(self):
        """Provide the correct Windows startup command when a WSL probe cannot connect."""
        cfg = config.resolve(self.root, "img_class", "wsl", "vsi_camera")
        cfg["machine"]["vsi_host"] = "192.0.2.1"
        ctx = Context(self.root, cfg, argparse.Namespace(dry_run=False))
        with patch("socket.create_connection", side_effect=ConnectionRefusedError), \
                self.assertRaisesRegex(ValueError, "Mirrored networking") as raised:
            run_runner.remote_camera(ctx, 6000)
        args = "scripts/vsi/start_windows_camera_server.py --usecase img_class --variant vsi_camera"
        self.assertIn(f"python {args}", str(raised.exception))
        with redirect_stdout(StringIO()) as stream, patch("subprocess.Popen") as child:
            self.assertEqual(0, camera.camera_main(self.root, args.split()[1:] + ["--dry-run"]))
            child.assert_not_called()
        self.assertIn("--ip 0.0.0.0", stream.getvalue())
        self.assertIn("--port 6000", stream.getvalue())

    def test_windows_recovery(self):
        """Retry only recognized build-local dependency renames."""
        deps = self.root / "_deps"
        name = "tensorflow-ruy"
        source = deps / f"ex-{name}-populate123/tree"
        source.mkdir(parents=True)
        dest = deps / f"{name}-src"
        script = (deps / f"{name}-subbuild/{name}-populate-prefix/src/{name}-populate-stamp"
                  / f"extract-{name}-populate.cmake")
        script.parent.mkdir(parents=True)
        script.touch()
        msg = f"file RENAME failed to rename\n {source}\nto\n {dest}\nbecause: access denied"
        seen = set()
        self.assertIn(dest.as_posix(), recover(self.root, msg, seen))
        self.assertEqual({name}, seen)
        with self.assertRaises(ValueError):
            recover(self.root, msg, seen)
        with self.assertRaisesRegex(ValueError, "outside"):
            recover(self.root, msg.replace(str(dest), str(self.root / dest.name)), set())

    def test_verified_package(self):
        """Stage an SD card, check its ZIP and reject mismatched binaries and stale models."""
        cfg = config.resolve(self.root, "qrcode", "linux", "pte_fpga_dedicated")
        ctx = Context(self.root, cfg, argparse.Namespace(dry_run=False))
        sectors = ctx.firmware.parent / "sectors"
        (sectors / ctx.usecase).mkdir(parents=True)
        for tag in ("boot", "bram", "ddr"):
            (sectors / ctx.usecase / f"{tag}.bin").write_bytes(tag.encode())
        ctx.firmware.write_bytes(b"fixture ELF")
        ctx.firmware.with_suffix(".map").touch()
        (sectors / "images.txt").write_text("image addresses", encoding="utf-8")
        model = self.root / "fixture.pte"
        model.write_bytes(b"pte")
        second = self.root / "second.tflite"
        second.write_bytes(b"secondary model")
        info = {"status": "built", "use_case": ctx.usecase, "variant": cfg["variant"],
                "configuration": {"TARGET_PLATFORM": "mps4", "TARGET_SUBSYSTEM": "sse-320",
                                  "FPGA_PLATFORM_SSE_320": "ON"},
                "model_sha256": contract.sha256(model), "model_path": str(model),
                "additional_models": {str(second): contract.sha256(second)}}
        write_json(ctx.build_dir / "build-info.json", info)
        output = self.root / cfg["package"]["output_dir"]
        with patch("subprocess.run", side_effect=elf_tool), redirect_stdout(StringIO()):
            package_runner.package(ctx)
            archive = output.with_suffix(".zip")
            with ZipFile(archive) as bundle:
                self.assertEqual(b"ddr", bundle.read("SOFTWARE/ddr.bin"))
                self.assertEqual(b"segments", bundle.read("validation/elf-segments.txt"))
                self.assertEqual(second.read_bytes(), bundle.read("model/second.tflite"))
                manifest = json.loads(bundle.read("manifest.json"))
                self.assertIs(manifest["binary_sections_verified"], True)
                self.assertIs(manifest["board_execution_tested"], False)
            checksum = Path(str(archive) + ".sha256").read_text(encoding="utf-8")
            self.assertIn(contract.sha256(archive), checksum)
            checksums = (output / "SHA256SUMS.txt").read_text(encoding="utf-8")
            self.assertIn(contract.sha256(model), checksums)
            second.write_bytes(b"changed secondary model")
            with self.assertRaisesRegex(ValueError, "Model changed"):
                package_runner.package(ctx)
            second.write_bytes(b"secondary model")
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Model changed"):
                package_runner.package(ctx)
            (sectors / ctx.usecase / "bram.bin").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "AXF/bin mismatch: bram"):
                package_runner.package(ctx)
            self.assertEqual(b"bram", (output / "SOFTWARE/bram.bin").read_bytes())

    def test_model_adapters(self):
        """Invoke each repository adapter with its actual option names and sub-action."""
        for mode, script, option in (
                ("vela", "-m ethosu.vela", "--accelerator-config"),
                ("export_model", "scripts/export_model.py", "--to pte"),
                ("fastcache", "compile_fastcache.py", "--cache-kib 384"),
                ("qrcode_qoperator", "export_qrcode_qoperator.py", "--output-dir"),
                ("hand_pose_pt2e", "requantize_hand_pose.py", "--weights"),
                ("pico_face", "-m mlek_tools.pico_face.export", "--checkpoints")):
            with self.subTest(mode=mode):
                plan = self.invoke("compile", "qrcode", "--platform", "linux", "--dry-run",
                                   "--set", f"model.mode={mode}")
                self.assertIn(script, plan)
                self.assertIn(option, plan)
        for action, script in (("prepare", "prepare_asr_zh.py"),
                               ("int8_state", "export_asr_zh_int8_state.py"),
                               ("shared", "recompile_asr_zh_shared_pte.py")):
            plan = self.invoke("compile", "asr_zh", "--set", "model.mode=asr_zh",
                               f"model.sub_action={action}", "--platform", "linux", "--dry-run")
            self.assertIn(script, plan)
            self.assertIn("--zipformer-root", plan)
        plan = self.invoke("setup", "img_class", "--platform", "windows", "--variant", "et_fvp",
                           "--dry-run")
        self.assertIn("windows-tools", plan)
        self.assertIn("windows-executorch", plan)
        self.assertNotIn("uninstall -y cmake ninja", plan)
        self.assertNotIn("set_up_default_resources.py", plan)
        self.assertIn("executorch==", plan)
        tflm = self.invoke("setup", "img_class", "--platform", "windows", "--dry-run")
        self.assertIn("mobilenet_v2_1p0_224x224_u85_1024_dedicated_384kib.tflite", tflm)
        self.assertNotIn("set_up_default_resources.py", tflm)
        vsi = self.invoke("setup", "img_class", "--variant", "vsi_camera", "--dry-run",
                          "--platform", "windows")
        self.assertIn("--requirements-file scripts/py/requirements-model.txt", vsi)

    def test_helper_lifetime(self):
        """Reap a companion process after FVP raises or exceeds its deadline."""
        cfg = config.resolve(self.root, "img_class", "linux", "vsi_camera")
        ctx = Context(self.root, cfg, argparse.Namespace(dry_run=False))
        log = self.root / "host.log"
        with patch("subprocess.Popen") as spawn, redirect_stdout(StringIO()):
            child = spawn.return_value
            child.poll.return_value = None
            child.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
            with self.assertRaisesRegex(ValueError, "simulator"):
                with process.background(ctx, ["camera-host"], log):
                    raise ValueError("simulator failed")
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(2, child.wait.call_count)

    def test_camera_pairing(self):
        """Create a shared private key only for a live listener and redact its value."""
        cfg = config.resolve(self.root, "img_class", "wsl", "vsi_camera")
        args = argparse.Namespace(dry_run=True)
        ctx = Context(self.root, cfg, args)
        with patch.dict(env.os.environ, {}, clear=True), redirect_stdout(StringIO()) as output:
            self.assertFalse(camera.camera_key(ctx, create=True))
            self.assertFalse((self.root / "resources_downloaded").exists())
            args.dry_run = False
            private = camera.camera_key(ctx, create=True)
            self.assertEqual(private, camera.camera_key(ctx))
            self.assertEqual(private, camera.camera_key(ctx, create=True))
            ctx.display(["simulator"], private)
        self.assertNotIn(private["VSI_VIDEO_AUTHKEY"], output.getvalue())

    def test_audio_loop(self):
        """Loop a two-sample WAV to a fixed duration through the existing VSI source."""
        path = self.root / "audio.wav"
        with wave.Wave_write(str(path)) as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"abcd")
        sources = import_module("fvp_audio_demo_sources")
        options = argparse.Namespace(wav=path, loop=True, realtime=False, queue_ms=1000,
                                     duration=6 / 16000)
        source = sources.AudioSource(options)
        try:
            blocks = [source.pull() for _ in range(3)]
            self.assertEqual(b"abcd" * 3, b"".join(block.pcm for block in blocks))
            self.assertEqual([0, 2, 4], [block.first_sample for block in blocks])
        finally:
            source.close()

    def test_uart_acknowledgements(self):
        """Wait for the target's capacity, ready and chunk acknowledgements."""
        stream = MagicMock()
        stream.readline.side_effect = BytesIO(
            b"FILE_HELLO QRD1 32 32 1024 512\nFILE_READY 7\nFILE_ACK 7 512\n"
            b"FILE_ACK 7 1024\nFILE_RESULT 7 1\n").readline
        header = struct.pack("<4sIIIII", b"QRD1", 7, 32, 32, 1024, 0)
        with redirect_stdout(StringIO()):
            uart.transfer(stream, "qrcode", header, b"A" * 1024)
        self.assertEqual([b"?", header, b"A" * 512, b"A" * 512],
                         [call.args[0] for call in stream.write.call_args_list])


def elf_tool(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    """Emulate objcopy extraction and readelf segment output.

    :param command: ELF tool argument vector.
    :param kwargs:  Subprocess execution settings.
    :returns:       Successful tool status.
    """
    if "-O" in command:
        tag = command[3].split("_")[-1]
        Path(command[-1]).write_bytes(tag.encode())
    else:
        kwargs["stdout"].write(b"segments")
    return subprocess.CompletedProcess(command, 0)


if __name__ == "__main__":
    unittest.main()
