# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Install pinned model resources for the selected use case and preset."""

from http.client import IncompleteRead
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin

from mlek_tools.setup.util import download_file

from .config import read_toml
from .contract import contract_path, load_contract, sha256
from .runtime import Context


def manifest(ctx: Context) -> dict:
    """Read the configured model resource manifest.

    :param ctx: Invocation.
    :returns:   Pinned resource configuration, if provided.
    """
    path = ctx.cfg["setup"].get("model_manifest")
    return read_toml(ctx.root / path) if path else {}


def default_files(ctx: Context, assets: dict) -> list[dict]:
    """Select the released model only when the preset and compiler options match.

    :param ctx:     Invocation.
    :param assets:  Pinned resource configuration.
    :returns:       Files for the matching precompiled model.
    """
    bundle = assets.get("precompiled", {})
    model, build = ctx.cfg["model"], ctx.cfg["build"]
    if (bundle.get("variant") != ctx.cfg["variant"] or bundle.get("source") != model["source_model"]
            or not build.get("from_contract") or build.get("model_path")
            or model.get("contract_file")):
        return []
    match = bundle.get("match", {})
    if size := match.get("model", {}).get("image_size"):
        if any((model.get(f"image_{dim}") or model.get("image_size")) != size
               for dim in ("width", "height")):
            return []
    if any(ctx.cfg[section].get(key) != val for section, fields in match.items()
           for key, val in fields.items()):
        return []
    return bundle["files"]


def download(url: str, path: Path, digest: str, dry: bool, replace_digest: str = ""):
    """Verify cached resources and publish verified downloads atomically.

    :param url:             Pinned download URL.
    :param path:            Destination.
    :param digest:          Expected SHA-256.
    :param dry:             Print plans without reading or writing downloaded files.
    :param replace_digest:  Exact digest of a verified prior report that may be replaced.
    """
    if path.is_file() and not dry:
        existing = sha256(path)
        if existing == digest:
            print(f"Reuse {path}")
            return
        if existing != replace_digest:
            raise ValueError(f"SHA-256 mismatch for local model resource {path}. "
                             "Move it aside to install the pinned version")
    print(f"Download {url} -> {path}")
    if dry:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        temporary = Path(work) / path.name
        fetch(url, temporary, digest)
        if path.is_file() and sha256(path) not in (digest, replace_digest):
            raise ValueError(f"Model resource changed during download: {path}")
        temporary.replace(path)


def fetch(url: str, path: Path, digest: str):
    """Fetch a verified model with bounded retries for interrupted transfers.

    :param url:     Pinned download URL.
    :param path:    Temporary download location.
    :param digest:  Expected SHA-256.
    """
    # Avoid inherited SSLKEYLOGFILE, just as the CLI does for child tools.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    for attempt in range(1, 4):
        try:
            download_file(url, path, {}, digest, context=context)
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        except (IncompleteRead, URLError, TimeoutError, ConnectionError, ssl.SSLEOFError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise ValueError(f"Download failed for {url}: {exc}") from exc
            print(f"Retry download {url} after interrupted transfer ({attempt}/2)")
        else:
            return


def matches_renamed_release(report: Path, fields: dict, files: list[dict]) -> bool:
    """Check that a legacy contract references the same model and labels as the release.

    :param report:  Existing compile report.
    :param fields:  Verified artifact paths from the existing report.
    :param files:   Pinned files for the release.
    :returns:       Whether setup may replace the report to adopt the revised filename.
    """
    model = Path(fields["model_path"])
    renamed = any(file.get("renamed_from")
                  and (report.parent / file["renamed_from"]).resolve() == model
                  and sha256(model) == file["sha256"] for file in files)
    if not renamed or not fields.get("labels_path"):
        return renamed
    labels = Path(fields["labels_path"]).resolve()
    return any((report.parent / file["path"]).resolve() == labels
               and labels.is_file() and sha256(labels) == file["sha256"] for file in files)


def prepare(ctx: Context):
    """Install the selected quantized input and compatible default model.

    :param ctx: Invocation.
    """
    assets = manifest(ctx)
    if not assets:
        return
    base_url = assets["base_url"]
    model = ctx.cfg["model"]
    for file in assets.get("inputs", []):
        if file["for_source"] == model["source_model"]:
            download(urljoin(base_url, file["file"]), ctx.root / file["path"],
                     file["sha256"], ctx.dry)
    files = default_files(ctx, assets)
    if not files:
        return
    report = contract_path(ctx)
    locked_report = next(file for file in files if file["path"] == report.name)
    previous_digest = sha256(report) if not ctx.dry and report.is_file() else ""
    if previous_digest and previous_digest != locked_report["sha256"]:
        fields = load_contract(report, model, ctx.cfg["build"])
        if not matches_renamed_release(report, fields, files):
            print(f"Reuse local export {report}")
            return
    for file in files:
        download(urljoin(base_url, file["file"]), report.parent / file["path"],
                 file["sha256"], ctx.dry, previous_digest if file is locked_report else "")
    if not ctx.dry:
        load_contract(report, model, ctx.cfg["build"])
