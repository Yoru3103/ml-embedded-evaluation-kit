# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Validate the versioned CLI catalog against the CMake source and every host planner."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlek_cli import build_runner, cli, config, env
from mlek_cli.runtime import Context

NAMES = {
    "ad", "asr", "asr_zh", "coco_detection", "gesture_detection", "hand_pose", "img_class",
    "inference_runner", "kws", "kws_asr", "kws_zh", "minimind2_small", "noise_reduction",
    "object_detection", "pico_face", "qrcode", "tinystories", "vww",
}
CASES = cli.ROOT / "source/app/use_case"
BUILTIN_CACHE_KEYS = {"CMAKE_BUILD_TYPE", "CMAKE_MAKE_PROGRAM", "CMAKE_TOOLCHAIN_FILE"}
OPTION = re.compile(r"\b(?:USER_OPTION|option)\s*\(\s*(\$\{use_case\}_\w+|\w+)",
                    re.IGNORECASE)
CACHE_SET = re.compile(r'\bset\s*\(\s*(\w+)\s+(?:[^)"]|"[^"]*")*?\bCACHE\s+\w+',
                       re.IGNORECASE)
CONSUMED = {"MLEK_PYTHON_VENV", "minimind2_small_CACHE_OFFSETS"}


def declared_options(path: Path, case: str = "") -> set[str]:
    """Read option and cache names, including the shared sample-path helper.

    :param path:    CMake source file.
    :param case:    Use-case prefix for a usecase.cmake file.
    :returns:       Declared option names.
    """
    source = re.sub(r"(?m)^\s*#.*", "", path.read_text(encoding="utf-8"))
    options = {key.replace("${use_case}", case) for key in OPTION.findall(source)}
    options.update(CACHE_SET.findall(source))
    options.update(key for key in CONSUMED if re.search(rf"\bDEFINED\s+{key}\b", source))
    if case and re.search(r"\bset_input_file_path_user_option\s*\(", source):
        options.add(f"{case}_FILE_PATH")
    return options


class CatalogTests(unittest.TestCase):
    """Exercise a clean catalog without personal overlays, build files or installed tools."""

    @classmethod
    def setUpClass(cls):
        """Copy the checked-in TOML profiles once, for all host and variant combinations."""
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(TemporaryDirectory()))
        shutil.copytree(cli.ROOT / "configs", cls.root / "configs",
                        ignore=shutil.ignore_patterns("*.local.toml"))
        cls.profiles = config.discover(cls.root)
        subdirs = ("scripts/cmake", "source/hal", "source/app", "source/lib")
        files = [cli.ROOT / "CMakeLists.txt"]
        for subdir in subdirs:
            directory = cli.ROOT / subdir
            files.extend(path for path in directory.rglob("CMakeLists.txt")
                         if CASES not in path.parents)
            files.extend(path for path in directory.rglob("*.cmake") if CASES not in path.parents)
        cls.global_options = BUILTIN_CACHE_KEYS.union(*(declared_options(path) for path in files))

    def invoke(self, *args: str) -> str:
        """Invoke the real CLI with subprocess execution and sockets disabled.

        :param args:    Arguments after mlek.py.
        :returns:       Captured CLI output.
        """
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output), \
                patch("subprocess.Popen", side_effect=AssertionError("process in dry-run")), \
                patch("shutil.which", return_value=None), \
                patch("socket.create_connection", side_effect=AssertionError("dry-run used TCP")):
            status = cli.main(list(args), self.root)
        self.assertEqual(status, 0, output.getvalue())
        return output.getvalue()

    def test_exact_catalog(self):
        """Require exactly 18 profiles and exactly the 17 firmware directories."""
        self.assertEqual(set(self.profiles), NAMES)
        self.assertEqual({meta["use_case_dir"] for meta in self.profiles.values()},
                         {path.name for path in CASES.iterdir() if path.is_dir()})
        for name, meta in self.profiles.items():
            with self.subTest(name=name):
                self.assertEqual(meta["name"], name)
                self.assertIn(meta["default_variant"], meta["variants"])

    def test_every_variant_on_every_host(self):
        """Plan enabled stages and verify every emitted option against CMake."""
        for name, meta in self.profiles.items():
            case = meta["use_case_dir"]
            local = declared_options(CASES / case / "usecase.cmake", case)
            for variant in meta["variants"]:
                for platform in env.PLATFORMS:
                    with self.subTest(name=name, variant=variant, platform=platform):
                        self.check_variant(name, variant, platform, local)
        self.assertFalse((self.root / "build").exists())

    def check_variant(self, name: str, variant: str, platform: str, local: set[str]):
        """Verify resolved settings, CLI stage plans and the CMake command.

        :param name:        Business use case.
        :param variant:     Named catalog variant.
        :param platform:    Selected host.
        :param local:       Options declared by the firmware use case.
        """
        selection = [name, "--variant", variant, "--platform", platform, "--dry-run"]
        shown = json.loads(self.invoke("show", *selection))
        self.assertEqual((shown["variant"], shown["platform"]), (variant, platform))
        case = shown["meta"]["use_case_dir"]
        stages = ["setup", "compile", "build", "run"]
        if shown["package"]["enabled"]:
            stages.append("package")
        allowed = local | {key for key in self.global_options if not key.startswith(f"{case}_")}
        self.assertFalse(shown["build"]["cmake_options"].keys() - allowed)
        if shown["build"]["cmake_options"].get("minimind2_small_PROFILE_STAGES"):
            self.assertIn(shown["build"]["toolchain"], ("atfe", "llvm"))
        for stage in stages:
            plan = self.invoke(stage, *selection)
            self.assertIn(f"[{stage}]", plan)
            if stage == "build":
                keys = set(re.findall(r"-D(\w+)=", plan))
                self.assertIn(f"-DUSE_CASE_BUILD={case}", plan)
                self.assertIn(f"--target mlek_{case}", plan)
                self.assertEqual(keys - allowed, set(), plan)
        if shown["send"]["mode"] != "none":
            self.assertIn("[send]", self.invoke("send", *selection, "fixture.bin"))

    def test_text_label_option(self):
        """Generate the exact CMake key for an ASR text vocabulary override."""
        args = cli.parser().parse_args(["build", "img_class", "--dry-run"])
        profile = config.resolve(self.root, "img_class", "linux")
        profile["meta"]["use_case_dir"] = "asr"
        build = profile["build"] | {"labels_path": "vocabulary.txt"}
        definitions = build_runner.definitions(Context(self.root, profile, args), build)
        self.assertEqual(definitions.get("asr_LABELS_TXT_FILE"),
                         (self.root / "vocabulary.txt").as_posix())

    def test_special_build_and_run_plans(self):
        """Use the host binary, dynamic loader and separate two-stage model keys."""
        native = self.invoke("run", "ad", "--variant", "native", "--platform", "linux", "--dry-run")
        self.assertIn("/bin/mlek_ad", native)
        self.assertNotIn("FVP_Corstone", native)
        self.assertNotIn("mlek_ad.axf", native)
        dynamic = ["inference_runner", "--variant", "tflm_fvp_dynamic", "--platform", "linux",
                   "--dry-run"]
        build = self.invoke("build", *dynamic)
        self.assertNotIn("-Dinference_runner_MODEL_PATH=", build)
        enabled = "build.cmake_options.inference_runner_DYNAMIC_MEM_LOAD_ENABLED=YES"
        self.assertRegex(self.invoke("run", *dynamic, "--set", enabled),
                         r"--data \S+\.tflite@0x90000000")
        tandem = self.invoke("build", "kws_asr", "--platform", "windows", "--dry-run")
        self.assertIn("-Dkws_asr_MODEL_PATH_KWS=", tandem)
        self.assertIn("-Dkws_asr_MODEL_PATH_ASR=", tandem)
        self.assertNotIn("-Dkws_asr_MODEL_PATH=", tandem)
        self.assertIn("-Dkws_asr_LABELS_TXT_FILE_KWS=", tandem)
        self.assertIn("-Dkws_asr_LABELS_TXT_FILE_ASR=", tandem)

    def test_special_export_and_preview_plans(self):
        """Pass toolchain-specific inputs to the legacy exporter and preview client."""
        pose = self.invoke("compile", "hand_pose", "--platform", "linux", "--dry-run",
                           "--set", "model.pt2pte_path=toolkit/src")
        self.assertIn(str(self.root / "toolkit/src"), pose)
        self.assertIn("--calibration-list resources_downloaded/yolov8_pose/train_seed42_500.txt",
                      pose)
        gesture = self.invoke("compile", "gesture_detection", "--variant", "fastcache_384k",
                              "--platform", "windows", "--dry-run")
        self.assertIn("Run on Linux/WSL", gesture)
        self.assertIn("scripts/compile_gesture_fastcache.sh pte 384", gesture)
        pico_setup = self.invoke("setup", "pico_face", "--platform", "windows", "--dry-run")
        self.assertIn("tosa-tools==2026.5.0", pico_setup)
        preview = self.invoke("run", "pico_face", "--variant", "fvp_preview_8step",
                              "--platform", "linux", "--headless", "--dry-run")
        self.assertIn("-m mlek_tools.pico_face.preview --timeout 180 --seed 3 --class-id 1",
                      preview)
        self.assertIn("--headless", preview)
        settled = self.invoke("run", "pico_face", "--variant", "fvp_preview_8step",
                              "--platform", "linux", "--dry-run", "--set",
                              "build.cmake_options.pico_face_PREVIEW=OFF")
        self.assertNotIn("pico_face.preview", settled)
        self.assertIn("pico_face.rgb", settled)
