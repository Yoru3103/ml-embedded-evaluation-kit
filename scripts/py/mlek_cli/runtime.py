# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Common command rendering, paths and side-effect boundary for every runner."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile

from .env import resolve_toolchain, resolve_venv, sanitized_env

Command = list[str | Path | int]


def write_json(path: Path, data: dict):
    """Atomically publish metadata beside its artifacts.

    :param path:    Destination file.
    :param data:    Serializable metadata.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temp.unlink()
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass
class Context:
    """One resolved CLI invocation shared by all stages."""

    root: Path
    cfg: dict
    args: argparse.Namespace

    @property
    def windows(self) -> bool:
        """Identify Windows tool and environment layouts."""
        return self.cfg["platform"] == "windows"

    @property
    def dry(self) -> bool:
        """Select planning without external processes or writes."""
        return self.args.dry_run

    @property
    def usecase(self) -> str:
        """Return the underlying firmware target name."""
        return self.cfg["meta"]["use_case_dir"]

    @property
    def build_dir(self) -> Path:
        """Locate firmware artifacts."""
        return self.root / self.cfg["build"]["build_dir"]

    @property
    def firmware(self) -> Path:
        """Locate the linked firmware image or native executable."""
        suffix = ".axf"
        if self.cfg["build"]["target_platform"] == "native":
            suffix = ".exe" if self.windows else ""
        return self.build_dir / "bin" / f"mlek_{self.usecase}{suffix}"

    @property
    def dynamic_model(self) -> bool:
        """Identify an inference runner that loads its model into FVP memory."""
        return self.usecase == "inference_runner" and self.cmake_enabled(
            "inference_runner_DYNAMIC_MEM_LOAD_ENABLED")

    def cmake_enabled(self, key: str) -> bool:
        """Read a boolean CMake option from TOML or a CLI override.

        :param key: CMake option name.
        :returns:   Whether the option is enabled.
        """
        options = self.cfg["build"].get("cmake_options", {})
        value = options.get(key, False)
        if isinstance(value, (bool, int, float)):
            return bool(value)
        return str(value).upper() in ("ON", "YES", "TRUE", "Y", "1")

    @property
    def jobs(self) -> int:
        """Return the requested parallelism."""
        return self.args.jobs or self.cfg["machine"].get("default_jobs") or os.cpu_count() or 1

    def venv(self, kind: str = "ml", framework: str = "") -> Path:
        """Locate an environment for this profile.

        :param kind:        Environment purpose.
        :param framework:   Optional framework override.
        :returns:           Virtual environment root.
        """
        return resolve_venv(self.root, self.cfg["platform"],
                            framework or self.cfg["build"]["framework"], kind)

    def python(self, kind: str = "ml", framework: str = "") -> Path:
        """Return a managed interpreter.

        :param kind:        Environment purpose.
        :param framework:   Optional framework override.
        :returns:           Python executable.
        """
        return self.venv(kind, framework) / ("Scripts/python.exe" if self.windows else "bin/python")

    def toolchain(self) -> tuple[str, str]:
        """Return the toolchain filename and binary directory."""
        if self.cfg["build"]["target_platform"] == "native":
            return "native-gcc.cmake", ""
        return resolve_toolchain(self.cfg["platform"], self.cfg["build"]["toolchain"],
                                 self.cfg["machine"])

    def display(self, command: Command, extra: dict | None = None, cwd: Path | None = None):
        """Render exact arguments and explicit child environment adjustments.

        :param command: Subprocess argument vector.
        :param extra:   Environment adjustments.
        :param cwd:     Child working directory.
        """
        args = list(map(str, command))
        if extra:
            print("env", json.dumps(extra | ({"VSI_VIDEO_AUTHKEY": "<private>"}
                                             if "VSI_VIDEO_AUTHKEY" in extra else {})))
        print(f"[{cwd or self.root}]", subprocess.list2cmdline(args) if self.windows
              else shlex.join(args))

    def run(self, command: Command, extra: dict | None = None, cwd: Path | None = None,
            timeout: int | None = None):
        """Print a step and execute only during a live invocation.

        :param command: Argument vector.
        :param extra:   Child environment overrides.
        :param cwd:     Child working directory.
        :param timeout: Optional timeout in seconds.
        """
        self.display(command, extra, cwd)
        if not self.dry:
            subprocess.run(list(map(str, command)), cwd=cwd or self.root, env=sanitized_env(extra),
                           check=True, timeout=timeout)

    def require(self, path: Path, guidance: str):
        """Check a prerequisite during execution and describe it in plans.

        :param path:        Required file.
        :param guidance:    Recovery instruction.
        """
        print(f"Require {path}")
        if not self.dry and not path.is_file():
            raise ValueError(f"Missing {path}. {guidance}")
