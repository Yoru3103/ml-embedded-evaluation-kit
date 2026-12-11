# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Verify setup-to-build handoff for pinned model resources."""

from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlek_cli import cli, contract, model_assets
from mlek_cli.runtime import write_json
from mlek_tools.use_case.model_names import compiled_model_name


class ModelAssetsTests(unittest.TestCase):
    """Install a pinned bundle in a fresh checkout without network or pip."""

    def test_partial_response_retries(self):
        """Recover from an interrupted response before installing the artifact."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            complete = root / "complete"
            complete.write_bytes(b"checked model")
            with patch("mlek_cli.model_assets.download_file",
                       side_effect=[IncompleteRead(b"part", 3), None]) as transfer:
                model_assets.fetch("https://example.invalid/model.pte", complete,
                                   contract.sha256(complete))
                self.assertEqual(2, transfer.call_count)

    def test_dual_model_contract(self):
        """Resolve and check the companion ASR network in a combined build."""
        with TemporaryDirectory() as temp:
            output = Path(temp)
            kws, asr = output / "kws.tflite", output / "asr.tflite"
            for path in (kws, asr):
                path.write_bytes(path.name.encode())
            report = output / "compile_contract.json"
            write_json(report, {"status": "completed", "model_path": kws.name,
                                "model_sha256": contract.sha256(kws), "asr_model": {
                                    "path": asr.name, "sha256": contract.sha256(asr),
                                }})
            cfg = {"framework": "tflm", "cmake_options": {
                "kws_asr_LABELS_TXT_FILE_ASR": "asr-labels.txt",
            }}
            resolved = contract.load_contract(report, {}, cfg)
            options = resolved["cmake_options"]
            self.assertEqual(str(asr.resolve()), options["kws_asr_MODEL_PATH_ASR"])
            self.assertEqual("asr-labels.txt", options["kws_asr_LABELS_TXT_FILE_ASR"])
            asr.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                contract.load_contract(report, {}, cfg)

    def test_compiled_model_names(self):
        """Encode geometry, target, memory mode and the applicable cache budget."""
        options = {"target": "ethos-u85-1024", "memory_mode": "Dedicated_Sram",
                   "arena_cache_size": 393216}
        self.assertEqual("qrcod_256x256_u85_1024_dedicated_384kib.pte",
                         compiled_model_name("qrcod_256x256", options, ".pte"))
        shared = options | {"memory_mode": "Shared_Sram"}
        self.assertEqual("qrcod_256x160_u85_1024_shared.tflite",
                         compiled_model_name("qrcod_256x160", shared, ".tflite"))
        fp32 = options | {"output_type": "float32", "arena_cache_size": 262144}
        self.assertEqual("qrcod_256x256_u85_1024_dedicated_256kib_fp32out.pte",
                         compiled_model_name("qrcod_256x256", fp32, ".pte"))

    def test_setup_installs_and_reuses_a_pinned_default(self):
        """Install resources, build directly, and preserve a local quantized file."""
        with TemporaryDirectory() as temp, patch("mlek_cli.setup_runner.install_framework"):
            root = Path(temp)
            config = root / "configs/usecases/qrcode.toml"
            config.parent.mkdir(parents=True)
            shutil.copyfile(cli.ROOT / "configs/usecases/qrcode.toml", config)
            release = root / "release"
            release.mkdir()
            (release / "quantized.pt2").write_bytes(b"quantized")
            (release / "best.pte").write_bytes(b"precompiled")
            model = "resources_downloaded/qrcode/quantized/quantized.pt2"
            report = {"status": "completed", "model_path": "best.pte",
                      "model_sha256": contract.sha256(release / "best.pte"),
                      "configuration": {"target": "ethos-u85-1024", "memory_mode": "Dedicated_Sram",
                                        "system_config": "Ethos_U85_SYS_DRAM_Mid_1024",
                                        "preprocessing": "mlek-crop", "arena_cache_size": 393216}}
            write_json(release / "export_report.json", report)
            manifest = root / "models.toml"
            manifest.write_text(
                f'base_url = "{release.as_uri()}/"\n'
                '[[inputs]]\nfile = "quantized.pt2"\n'
                f'for_source = "{model}"\npath = "{model}"\n'
                f'sha256 = "{contract.sha256(release / "quantized.pt2")}"\n'
                '[precompiled]\nvariant = "pte_fvp_dedicated"\n'
                f'source = "{model}"\n'
                + ''.join(f'[[precompiled.files]]\nfile = "{name}"\npath = "{name}"\n'
                          f'sha256 = "{contract.sha256(release / name)}"\n'
                          for name in ("best.pte", "export_report.json")), encoding="utf-8")
            args = ["qrcode", "--platform", "linux", "--set", "setup.model_manifest=models.toml",
                    "model.mode=export_model", f"model.source_model={model}"]
            stream = StringIO()
            with redirect_stdout(stream), redirect_stderr(stream):
                self.assertEqual(0, cli.main(["setup", *args], root), stream.getvalue())
                self.assertTrue((root / model).is_file(), stream.getvalue())
                status = cli.main(["build", "--dry-run", *args], root)
                self.assertEqual(0, status, stream.getvalue())
                self.assertIn("build/models/qrcode/pte_fvp_dedicated/best.pte", stream.getvalue())
                plan = StringIO()
                with redirect_stdout(plan):
                    self.assertEqual(0, cli.main(["all", "--dry-run", *args], root))
                self.assertIn("[build]", plan.getvalue())
                self.assertNotIn("[compile]", plan.getvalue())
                rename_asset_release(release, manifest, report)
                self.assertEqual(0, cli.main(["setup", *args], root), stream.getvalue())
                model_dir = root / "build/models/qrcode/pte_fvp_dedicated"
                self.assertTrue((model_dir / "renamed.pte").is_file(), stream.getvalue())
                self.assertIn("renamed.pte", (model_dir / "export_report.json").read_text())
                (release / "renamed.pte").unlink()
                self.assertEqual(0, cli.main(["setup", *args], root), stream.getvalue())
                (root / model).write_bytes(b"local model")
                self.assertEqual(1, cli.main(["setup", *args], root), stream.getvalue())
                self.assertEqual(b"local model", (root / model).read_bytes())


def rename_asset_release(release: Path, manifest: Path, report: dict):
    """Publish a revised filename for the test fixture's identical model.

    :param release:     Test asset repository.
    :param manifest:    Test download manifest.
    :param report:      Original model contract.
    """
    path = release / "export_report.json"
    old_digest = contract.sha256(path)
    (release / "best.pte").rename(release / "renamed.pte")
    write_json(path, report | {"model_path": "renamed.pte"})
    updated = manifest.read_text().replace(old_digest, contract.sha256(path))
    updated = updated.replace('file = "best.pte"\npath = "best.pte"',
                              'file = "renamed.pte"\npath = "renamed.pte"\n'
                              'renamed_from = "best.pte"')
    manifest.write_text(updated, encoding="utf-8")
