"""Turns results into text for people and JSON for programs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from torch_suite import __version__
from torch_suite.environment import one_line
from torch_suite.runner import Result

SCHEMA_VERSION = 1
SCREEN_LINES = 12
WORDS = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}
VERDICTS = {
    0: "OK: everything that ran passed.",
    1: "NOT OK: at least one test failed.",
    3: "NOT CHECKED: the hardware that you asked for is missing, or every test was skipped.",
}


def count(results: Sequence[Result]) -> dict[str, int]:
    return {
        status: sum(result.status == status for result in results)
        for status in ("passed", "failed", "skipped")
    }


def where(result: Result) -> str:
    """Say on what the test ran, for example ``cpu, 2 processes, gloo``."""
    if result.status == "skipped" and not result.facts:
        return "-"
    parts = [result.device]
    if result.processes > 1:
        parts.append(f"{result.processes} processes")
    if result.backend:
        parts.append(result.backend)
    return ", ".join(parts)


def as_json(
    results: Sequence[Result], environment: dict[str, Any], code: int, started_at: str
) -> str:
    document = {
        "schema_version": SCHEMA_VERSION,
        "suite_version": __version__,
        "started_at": started_at,
        "exit_code": code,
        "summary": count(results),
        "environment": environment,
        "results": [result.as_dict() for result in results],
    }
    return json.dumps(document, indent=2) + "\n"


def line(result: Result) -> str:
    text = (
        f"{WORDS[result.status]}  {result.id:<19}{result.duration_s:>6.1f} s  "
        f"{where(result):<24} {result.title}"
    )
    if result.status != "passed" and result.reason:
        text += f"\n      {result.reason}"
    if result.status == "failed":
        text += "\n      What to look at:"
        text += "".join(f"\n      - {hint}" for hint in result.look_at)
        if result.log:
            text += "\n      End of the log (--report FILE keeps more):"
            text += "".join(f"\n      | {entry}" for entry in result.log[-SCREEN_LINES:])
    return text


def summary(results: Sequence[Result], code: int) -> str:
    counts = count(results)
    return (
        f"{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped. "
        f"{VERDICTS[code]}"
    )


def as_markdown(
    results: Sequence[Result], environment: dict[str, Any], code: int, started_at: str
) -> str:
    out = [
        "# torch-suite report",
        "",
        f"**{summary(results, code)}**",
        "",
        f"- Machine: {one_line(environment)}",
        f"- Started: {started_at}",
        f"- Suite version: {__version__}",
        "",
        "| Result | Test | Ran on | Seconds |",
        "|---|---|---|---:|",
    ]
    out += [
        f"| {WORDS[result.status]} | {result.id}: {result.title} | {where(result)} "
        f"| {result.duration_s:.1f} |"
        for result in results
    ]
    for result in results:
        out += ["", f"## {WORDS[result.status]}: {result.title} (`{result.id}`)", ""]
        if result.reason:
            out += [f"{result.reason}", ""]
        out += [f"- {fact}" for fact in result.facts]
        out += [
            f"- For information: {name} {entry['value']:g} {entry['unit']}"
            for name, entry in result.measurements.items()
        ]
        if result.look_at:
            out += ["", "What to look at:", ""]
            out += [f"1. {hint}" for hint in result.look_at]
        if result.log:
            out += ["", "Last lines of the log:", "", "```text", *result.log, "```"]
    return "\n".join(out) + "\n"
