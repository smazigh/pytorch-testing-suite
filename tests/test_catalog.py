"""The descriptions must be complete, and must match the code and the README."""

from __future__ import annotations

import ast
import subprocess
import sys

import pytest
from conftest import ROOT

from torch_suite.catalog import BY_ID, SPECS, Spec


def test_ids_are_unique() -> None:
    assert len(BY_ID) == len(SPECS)


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.id)
def test_every_test_explains_itself(spec: Spec) -> None:
    for text in (spec.checks, spec.pass_means, *spec.on_failure):
        assert len(text) > 30
        assert text.endswith((".", "?"))
    assert spec.on_failure


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.id)
def test_every_entry_exists(spec: Spec) -> None:
    module, function = spec.entry.split(":")
    source = ROOT / "src" / (module.replace(".", "/") + ".py")
    names = {
        node.name
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
    }
    assert function in names


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.id)
def test_the_readme_names_every_test(spec: Spec) -> None:
    assert f"`{spec.id}`" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_list_and_explain_work_without_torch() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; from torch_suite.cli import main; "
        "sys.exit(main(['list']) or main(['explain']))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "device-math" in done.stdout
