"""The commands in the README and the examples must stay correct when the command line changes."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import ROOT

from torch_suite.catalog import BY_ID
from torch_suite.cli import build_parser

SLURM = sorted((ROOT / "examples" / "slurm").glob("*.sbatch"))
KUBERNETES = sorted((ROOT / "examples" / "kubernetes").glob("*.yaml"))
VALUES = {"SLURM_SUBMIT_DIR": "/tmp", "SLURM_JOB_ID": "1"}


def _commands(text: str) -> list[list[str]]:
    """Find every call of the suite, with line breaks removed and variables filled in."""
    text = text.replace("\\\n", " ").replace("/a/shared/folder", "/tmp")
    text = re.sub(r"\$\{?(\w+)(?::-[^}]*)?\}?", lambda match: VALUES.get(match[1], "8"), text)
    found = re.findall(r"^[ \t]*(?:\$ |exec )?(?:.* -m torch_suite|torch-suite) (.+)$", text, re.M)
    return [shlex.split(command, comments=True) for command in found]


def _in_readme() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    return "\n".join(re.findall(r"^```\w+\n(.*?)^```", readme, re.M | re.S))


SOURCES = {"README.md": _in_readme()} | {
    path.name: path.read_text(encoding="utf-8") for path in [*SLURM, *KUBERNETES]
}


@pytest.mark.parametrize("name", SOURCES)
def test_commands_are_understood(name: str) -> None:
    commands = _commands(SOURCES[name])
    assert commands
    for command in commands:
        arguments = build_parser().parse_args(command)
        assert set(arguments.test) <= set(BY_ID), command


def test_gpu_examples_ask_for_gpus() -> None:
    """Without it, a machine whose GPUs are missing would pass on its CPU."""
    for path in [*SLURM, *KUBERNETES]:
        for command in _commands(SOURCES[path.name]):
            assert build_parser().parse_args(command).require_gpus, path.name


@pytest.mark.parametrize("path", SLURM, ids=lambda path: path.name)
def test_slurm_scripts_are_valid_bash(path: Path) -> None:
    bash = shutil.which("bash")
    assert bash
    subprocess.run([bash, "-n", str(path)], check=True)


@pytest.mark.parametrize("path", KUBERNETES, ids=lambda path: path.name)
def test_kubernetes_jobs_have_shared_memory(path: Path) -> None:
    documents: list[dict[str, Any]] = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    job = next(document for document in documents if document["kind"] == "Job")
    pod = job["spec"]["template"]["spec"]
    mounts = [mount["mountPath"] for mount in pod["containers"][0]["volumeMounts"]]
    assert "/dev/shm" in mounts
    assert pod["volumes"][0]["emptyDir"]["medium"] == "Memory"


def test_every_example_is_marked_as_not_run() -> None:
    for path in [*SLURM, *KUBERNETES]:
        assert "Not yet run on a real" in path.read_text(encoding="utf-8"), path.name
