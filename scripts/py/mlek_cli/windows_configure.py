# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Recover the build-local TFLM extraction rename failure on Windows."""

from pathlib import Path
import re
import subprocess
import time

from .env import sanitized_env
from .runtime import Command, Context


def recover(build_dir: Path, output: str, recovered: set[str]) -> str:
    """Complete a verified FetchContent extraction and produce its source override.

    :param build_dir:   Failing build directory.
    :param output:      Combined CMake diagnostic.
    :param recovered:   Dependencies already recovered in this configure operation.
    :returns:           CMake cache override.
    """
    match = re.search(r"file RENAME failed to rename\s+([^\r\n]+)\s+to\s+([^\r\n]+)\s+because:",
                      output)
    if not match:
        raise ValueError("CMake configure failed. See the diagnostic above")
    source, dest = (Path(item.strip().strip('"')).resolve() for item in match.groups())
    deps = (build_dir / "_deps").resolve()
    name = dest.name.removesuffix("-src")
    if (dest.parent != deps or dest.name != f"{name}-src" or not source.is_relative_to(deps)
            or name not in ("tensorflow-flatbuffers", "tensorflow-gemlowp", "tensorflow-ruy")):
        raise ValueError("CMake rename is outside the supported build-local dependencies")
    extract = (deps / f"{name}-subbuild/{name}-populate-prefix/src/{name}-populate-stamp"
               / f"extract-{name}-populate.cmake")
    if (name in recovered or dest.exists() or not source.is_dir() or not extract.is_file()
            or not re.fullmatch(rf"ex-{name}-populate\d+(?:/[^/]+)?", source.relative_to(deps)
                                .as_posix())):
        raise ValueError(f"Cannot safely recover {name}")
    for attempt in range(5):
        try:
            source.rename(dest)
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)
    recovered.add(name)
    return f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={dest.as_posix()}"


def configure(ctx: Context, command: Command, extra: dict):
    """Retry CMake only after recovering a recognized rename error.

    :param ctx:     Invocation.
    :param command: Configure arguments updated with successful overrides.
    :param extra:   Build environment.
    """
    recovered = set()
    while True:
        ctx.display(command, extra)
        process = subprocess.run(list(map(str, command)), cwd=ctx.root, env=sanitized_env(extra),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 errors="replace", check=False)
        print(process.stdout, end="")
        if not process.returncode:
            return
        option = recover(ctx.build_dir, process.stdout, recovered)
        prefix = option.split("=", 1)[0] + "="
        command[:] = [item for item in command if not str(item).startswith(prefix)]
        command.append(option)
