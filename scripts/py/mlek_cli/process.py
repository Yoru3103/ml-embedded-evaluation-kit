# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Manage child process lifetime and wait for host-server readiness."""

from contextlib import contextmanager
from pathlib import Path
import subprocess
from time import monotonic, sleep
from typing import Iterator

from .env import sanitized_env
from .runtime import Command, Context


@contextmanager
def background(ctx: Context, command: Command, log: Path,
               ready: str = "") -> Iterator[subprocess.Popen | None]:
    """Run a helper while its consumer is active and reap it on every exit.

    :param ctx:     Invocation.
    :param command: Helper command.
    :param log:     Combined helper log.
    :param ready:   Listening marker, when the helper starts a server.
    :returns:       Context yielding the child process during execution.
    """
    ctx.display(command)
    print(f"Log {log}" + (f", wait for {ready!r}" if ready else ""))
    if ctx.dry:
        yield None
        return
    with log.open("wb") as stream:
        child = subprocess.Popen(list(map(str, command)), cwd=ctx.root, env=sanitized_env(),
                                 stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 30
            while ready and ready not in log.read_text(encoding="utf-8", errors="replace"):
                if child.poll() is not None or monotonic() >= deadline:
                    raise ValueError(f"Host failed to start. Inspect {log}")
                sleep(0.1)
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
