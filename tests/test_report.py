"""The report: JSON for programs and Markdown for people."""

from __future__ import annotations

import json
from typing import Any

from torch_suite import report
from torch_suite.runner import Result

ENVIRONMENT: dict[str, Any] = {
    "python": "3.13.0",
    "system": "Linux x86_64",
    "cpus": 8,
    "torch": "2.16.0",
    "cuda_build": "13.2",
    "gpus": [{"name": "Test GPU", "memory_gb": 24.0}] * 2,
}
RESULTS = [
    Result("ddp", "DDP", "passed", "cuda", "nccl", 2, 4.0, facts=["gradients are equal"]),
    Result(
        "stress",
        "Load",
        "failed",
        reason="product number 5 differs",
        look_at=["Look at the temperature."],
        log=["line one"],
    ),
    Result("gpu-memory", "Memory", "skipped", reason="needs a GPU"),
]


def test_json_has_everything_a_program_needs() -> None:
    document = json.loads(report.as_json(RESULTS, ENVIRONMENT, 1, "2026-01-01T00:00:00+00:00"))
    assert document["schema_version"] == 1
    assert document["exit_code"] == 1
    assert document["summary"] == {"passed": 1, "failed": 1, "skipped": 1}
    assert [entry["status"] for entry in document["results"]] == ["passed", "failed", "skipped"]
    assert document["results"][1]["look_at"] == ["Look at the temperature."]


def test_markdown_starts_with_the_verdict_and_explains_failures() -> None:
    text = report.as_markdown(RESULTS, ENVIRONMENT, 1, "2026-01-01T00:00:00+00:00")
    assert "1 passed, 1 failed, 1 skipped. NOT OK" in text.splitlines()[2]
    assert "| PASS | ddp: DDP | cuda, 2 processes, nccl | 4.0 |" in text
    assert "1. Look at the temperature." in text
    assert "line one" in text


def test_a_failed_line_shows_reason_and_advice() -> None:
    text = report.line(RESULTS[1])
    assert text.startswith("FAIL  stress")
    assert "product number 5 differs" in text
    assert "- Look at the temperature." in text
    assert "| line one" in text
