# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for dependency reuse in repository-created environments."""

from importlib import metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mlek_tools.setup.ensure_requirements import already_satisfied


class RequirementsTests(unittest.TestCase):
    """Check versions and local editable sources without modifying a real venv."""

    def test_versioned_dependencies_are_reused(self):
        """Skip an unchanged set, including its dependencies and selected extras."""
        with TemporaryDirectory() as folder:
            source = Path(folder)
            requirements = source / "requirements.txt"
            requirements.write_text("-r nested.txt\n--extra-index-url https://example.invalid\n",
                                    encoding="utf-8")
            (source / "nested.txt").write_text("demo[tools]==1.0  # pinned\n", encoding="utf-8")
            packages = {
                "demo": SimpleNamespace(version="1.0", requires=[
                    'converter>=2; extra == "tools"', 'irrelevant; python_version < "3"']),
                "converter": SimpleNamespace(version="2.1", requires=[]),
                "other": SimpleNamespace(version="3.0", requires=[]),
            }

            def distribution(name: str) -> SimpleNamespace:
                """Read synthetic installed metadata from the test environment."""
                if name not in packages:
                    raise metadata.PackageNotFoundError(name)
                return packages[name]

            args = ["other==3.0", "-r", str(requirements), "converter>=2"]
            with patch("importlib.metadata.distribution", side_effect=distribution):
                self.assertTrue(already_satisfied(args))
                packages["converter"].version = "1.9"
                self.assertFalse(already_satisfied(args))
                del packages["converter"]
                self.assertFalse(already_satisfied(args))

    def test_editable_checkout_is_verified(self):
        """Refresh an editable from another checkout and keep the same one installed."""
        with TemporaryDirectory() as folder:
            source = Path(folder).resolve()
            (source / "pyproject.toml").write_text(
                '[project]\nname = "demo"\nversion = "1.0"\n'
                '[project.scripts]\ndemo = "demo:main"\n', encoding="utf-8")
            origin = {"url": source.as_uri(), "dir_info": {"editable": True}}
            installed = SimpleNamespace(
                version="1.0", requires=[],
                entry_points=[SimpleNamespace(group="console_scripts", name="demo",
                                              value="demo:main")],
                read_text=lambda _: json.dumps(origin),
            )
            with patch("importlib.metadata.distribution", return_value=installed):
                self.assertTrue(already_satisfied(["-e", str(source)]))
                origin["url"] = (source / "different").as_uri()
                self.assertFalse(already_satisfied(["-e", str(source)]))
                self.assertFalse(already_satisfied(["--force-reinstall", "demo"]))
