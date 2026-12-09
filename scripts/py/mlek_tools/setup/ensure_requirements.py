# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Reuse provisioned packages, falling back to pip for installation and resolution."""

import argparse
from importlib import import_module, metadata
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import url2pathname

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name


def requirements_from_file(path: Path, parents: tuple[Path, ...] = ()) -> list[str]:
    """Read local requirement includes and ordinary PEP 508 requirements.

    :param path:    Requirements file to inspect.
    :param parents: Files already visited on this include path.
    :returns:       Requirement strings for installed package checks.
    :raises ValueError: Cyclic include or an option requiring pip's resolver.
    """
    path = path.resolve()
    if path in parents:
        raise ValueError("Cyclic requirements include")
    requirements = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = re.split(r"(?:^|\s+)#", raw, maxsplit=1)[0].strip()
        if not line:
            continue
        flag, _, value = line.partition(" ")
        if flag in ("-r", "--requirement"):
            included, = shlex.split(value)
            requirements.extend(requirements_from_file(path.parent / included, (*parents, path)))
        elif flag in ("--index-url", "--extra-index-url") and value:
            continue
        elif line.startswith("-"):
            raise ValueError("Use pip for advanced requirements options")
        else:
            requirements.append(line)
    return requirements


def editable_requirements(spec: str) -> list[str]:
    """Check the identity of an installed editable project and read its declared dependencies.

    :param spec: Editable directory, optionally followed by extras in brackets.
    :returns:    Installed project and dependency requirements.
    :raises ValueError: The installed editable project needs to be refreshed.
    """
    directory, extras = spec, []
    if spec.endswith("]"):
        directory, _, names = spec[:-1].rpartition("[")
        extras = names.split(",")
    source = Path(directory).resolve()
    toml = import_module("tomllib" if sys.version_info >= (3, 11) else "pip._vendor.tomli")
    project = toml.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    installed = metadata.distribution(project["name"])
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    url = urlsplit(origin.get("url", ""))
    location = f"//{url.netloc}{url.path}" if url.netloc else url.path
    if (url.scheme != "file" or not origin.get("dir_info", {}).get("editable")
            or Path(url2pathname(location)).resolve() != source):
        raise ValueError("Editable project is missing or points to another checkout")
    scripts = {point.name: point.value for point in installed.entry_points
               if point.group == "console_scripts"}
    if any(scripts.get(name) != target for name, target in project.get("scripts", {}).items()):
        raise ValueError("Editable project entry points changed")
    optional = project.get("optional-dependencies", {})
    requirements = [f"{project['name']}=={project['version']}", *project.get("dependencies", [])]
    for extra in extras:
        requirements.extend(optional[extra.strip()])
    return requirements


def installed_requirements(specs: list[str]) -> bool:
    """Check requested versions and their dependencies in the current interpreter.

    :param specs: Top-level requirement strings for this setup operation.
    :returns:     Whether all applicable requirements are already satisfied.
    """
    pending = [(spec, "") for spec in specs]
    checked = set()
    while pending:
        spec, parent_extra = pending.pop()
        requirement = Requirement(spec)
        if requirement.marker and not requirement.marker.evaluate({"extra": parent_extra}):
            continue
        if requirement.url:
            return False
        installed = metadata.distribution(requirement.name)
        if not requirement.specifier.contains(installed.version, prereleases=True):
            return False
        for extra in {"", *requirement.extras}:
            key = (canonicalize_name(requirement.name), extra)
            if key not in checked:
                checked.add(key)
                pending.extend((item, extra) for item in installed.requires or ())
    return True


def already_satisfied(arguments: list[str]) -> bool:
    """Recognize common install inputs and leave advanced inputs to pip.

    :param arguments: Arguments to pass through to pip install when necessary.
    :returns:         Whether the install can be skipped.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("-r", "--requirement", type=Path, action="append", default=[])
    parser.add_argument("-e", "--editable", action="append", default=[])
    parser.add_argument("packages", nargs="*")
    try:
        args, other = parser.parse_known_intermixed_args(arguments)
        if other:
            return False
        specs = list(args.packages)
        for path in args.requirement:
            specs.extend(requirements_from_file(path))
        for editable in args.editable:
            specs.extend(editable_requirements(editable))
        return bool(specs) and installed_requirements(specs)
    except (argparse.ArgumentError, ImportError, KeyError, OSError, ValueError):
        return False


def main() -> int:
    """Reuse satisfied dependencies or invoke pip in the selected environment.

    :returns: Process exit status.
    """
    arguments = sys.argv[1:]
    if already_satisfied(arguments):
        print("Reuse installed Python dependencies")
        return 0
    return subprocess.run([sys.executable, "-m", "pip", "install", *arguments],
                          check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
