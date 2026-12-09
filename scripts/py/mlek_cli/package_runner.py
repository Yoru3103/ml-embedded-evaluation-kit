# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Stage and verify MPS4 SSE-320 SD-card packages before publishing them."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .contract import planned_artifact, sha256
from .env import sanitized_env
from .runtime import Context, write_json


def binary_tool(ctx: Context, tool: str) -> str:
    """Find an ELF utility in the compiler directory or PATH.

    :param ctx:     Invocation.
    :param tool:    Utility basename.
    :returns:       Executable path or expected command.
    """
    compiler = ctx.toolchain()[1]
    names = [prefix + tool + (".exe" if ctx.windows else "")
             for prefix in ("llvm-", "arm-none-eabi-")]
    for name in names:
        if compiler and (Path(compiler) / name).is_file():
            return str(Path(compiler) / name)
        if found := shutil.which(name):
            return found
    return names[0]


def verify_sections(ctx: Context, directory: Path):
    """Extract loadable sections and compare each to the generated sector binary.

    :param ctx:         Invocation.
    :param directory:   Staged SOFTWARE directory.
    """
    for tag in ("boot", "bram", "ddr"):
        sector = ctx.build_dir / f"bin/sectors/{ctx.usecase}/{tag}.bin"
        dest = directory / f"{tag}.bin"
        ctx.require(sector, "Build the FPGA variant first")
        ctx.run([binary_tool(ctx, "objcopy"), "-O", "binary", f"--only-section=*.at_{tag}",
                 ctx.firmware, dest])
        print(f"Compare SHA-256 of {sector} and {dest}")
        if not ctx.dry and (not sector.stat().st_size or sha256(sector) != sha256(dest)):
            raise ValueError(f"AXF/bin mismatch: {tag}")


def stage(ctx: Context, directory: Path, info: dict):
    """Assemble a verified package in an empty staging directory.

    :param ctx:         Invocation.
    :param directory:   Package staging directory.
    :param info:        Build provenance.
    """
    profile = ctx.cfg["package"]
    models = {ctx.root / path: digest for path, digest in info.get("additional_models", {}).items()}
    models[ctx.root / info["model_path"]] = info.get("model_sha256", "")
    copies = [(ctx.firmware, "debug"), (ctx.firmware.with_suffix(".map"), "debug"),
              (ctx.build_dir / "build-info.json", ".")]
    copies.extend((model, "model") for model in models)
    copies.extend((ctx.root / path, "host") for path in profile.get("bundle_host_scripts", []))
    board = Path(profile["board_config"])
    if board.is_absolute() or ".." in board.parts:
        raise ValueError("board_config must be a relative SD-card directory")
    for folder in ("SOFTWARE", "debug", "model", "validation", *[dest for _, dest in copies],
                   board):
        if not ctx.dry:
            (directory / folder).mkdir(parents=True, exist_ok=True)
    verify_sections(ctx, directory / "SOFTWARE")
    images = ctx.build_dir / "bin/sectors/images.txt"
    copies.extend([(images, "SOFTWARE"), (images, str(board))])
    for source, folder in copies:
        print(f"Copy {source} to {directory / folder}")
        if not ctx.dry:
            shutil.copy2(source, directory / folder)
    command = [binary_tool(ctx, "readelf"), "-l", str(ctx.firmware)]
    ctx.display(command)
    segments = directory / "validation/elf-segments.txt"
    print(f"Write {segments}, manifest.json and SHA256SUMS.txt")
    if not ctx.dry:
        changed = [model.name for model, digest in models.items()
                   if sha256(directory / "model" / model.name) != digest]
        if changed:
            raise ValueError(f"Model changed after build: {', '.join(changed)}. Rebuild first")
        with segments.open("wb") as stream:
            subprocess.run(command, check=True, stdout=stream, env=sanitized_env(), cwd=ctx.root)
        write_json(directory / "manifest.json", info | {"board_execution_tested": False,
                   "binary_sections_verified": True, "board_config": board.as_posix()})
        lines = [f"{sha256(p)}  {p.relative_to(directory).as_posix()}\n"
                 for p in sorted(directory.rglob("*")) if p.is_file()]
        (directory / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")


def package(ctx: Context):
    """Verify and publish a directory, ZIP and detached digest.

    :param ctx: Invocation.
    """
    output = ctx.root / ctx.cfg["package"]["output_dir"]
    archive = output.parent / (output.name + ".zip")
    print(f"FPGA package {output}, {archive} and {archive}.sha256")
    if ctx.dry:
        metadata = ctx.build_dir / "build-info.json"
        info = (json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file()
                else {"model_path": str(planned_artifact(ctx))})
        second = ctx.cfg["build"].get("cmake_options", {}).get("kws_asr_MODEL_PATH_ASR")
        if second and not metadata.is_file():
            info["additional_models"] = {second: ""}
        stage(ctx, output, info)
        print("Requires a completed MPS4 SSE-320 FPGA build")
        return
    if not ctx.cfg["package"].get("enabled", True):
        raise ValueError("Packaging is disabled in this profile")
    info = json.loads((ctx.build_dir / "build-info.json").read_text(encoding="utf-8"))
    config = info["configuration"]
    expected = {"status": "built", "use_case": ctx.usecase, "variant": ctx.cfg["variant"]}
    if (any(info.get(k) != v for k, v in expected.items())
            or config.get("TARGET_PLATFORM") != "mps4"
            or config.get("TARGET_SUBSYSTEM") != "sse-320"
            or config.get("FPGA_PLATFORM_SSE_320") != "ON"):
        raise ValueError("Select a completed MPS4 SSE-320 FPGA build")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "payload"
        stage(ctx, staging, info)
        zipped = Path(temp) / "archive.zip"
        with ZipFile(zipped, "w", ZIP_DEFLATED) as bundle:
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(staging))
        checksum = Path(temp) / "checksum"
        checksum.write_text(f"{sha256(zipped)}  {archive.name}\n", encoding="ascii")
        publish_files({staging: output, zipped: archive, checksum: Path(str(archive) + ".sha256")},
                      Path(temp), info)


def publish_files(files: dict[Path, Path], staging: Path, info: dict):
    """Replace the verified package and roll back partially published outputs on failure.

    :param files:   Prepared files and directories mapped to their destinations.
    :param staging: Private staging directory on the destination filesystem.
    :param info:    Build identity.
    """
    output = next(iter(files.values()))
    if output.exists():
        manifest = output / "manifest.json"
        if not manifest.is_file():
            raise ValueError(f"Package output already exists without a manifest: {output}")
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if any(previous.get(k) != info[k] for k in ("use_case", "variant")):
            raise ValueError(f"Package directory belongs to another variant: {output}")
    backups = {}
    published = {}
    try:
        for index, (source, destination) in enumerate(files.items()):
            if destination.exists():
                backup = staging / f"previous-{index}"
                destination.rename(backup)
                backups[destination] = backup
            source.replace(destination)
            published[destination] = source
    except OSError:
        for destination, source in reversed(published.items()):
            destination.rename(source)
        for destination, backup in backups.items():
            backup.replace(destination)
        raise
