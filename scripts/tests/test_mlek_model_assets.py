# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Verify setup-to-build handoff for pinned model resources."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlek_cli import cli, contract
from mlek_cli.runtime import write_json


class ModelAssetsTests(unittest.TestCase):
    """Install a pinned bundle in a fresh checkout without network or pip."""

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
            (root / "models.toml").write_text(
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
                (release / "best.pte").unlink()
                self.assertEqual(0, cli.main(["setup", *args], root), stream.getvalue())
                (root / model).write_bytes(b"local model")
                self.assertEqual(1, cli.main(["setup", *args], root), stream.getvalue())
                self.assertEqual(b"local model", (root / model).read_bytes())
