from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from torch_suite.catalog import Kind, Spec

TESTS = Path(__file__).parent
ROOT = TESTS.parent


@pytest.fixture
def make_spec(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Spec]:
    """Build a test from a function in ``samples.py`` or ``faults.py``."""
    monkeypatch.setenv("PYTHONPATH", str(TESTS))

    def make(entry: str, kind: Kind = "device", **changes: object) -> Spec:
        values: dict[str, object] = {
            "id": "sample",
            "title": "A sample",
            "kind": kind,
            "entry": entry,
            "checks": "Something.",
            "pass_means": "It works.",
            "on_failure": ("Look here.",),
            "timeout_s": 90,
        }
        return Spec(**{**values, **changes})  # type: ignore[arg-type]

    return make
