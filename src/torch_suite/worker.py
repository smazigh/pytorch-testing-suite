"""Runs one test in its own process, or one rank of a distributed test.

The runner starts this module as ``python -m torch_suite.worker``. A process of its own means that
a crash, a hang or a leak in one test cannot disturb the next one.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


class CheckFailed(Exception):
    """A comparison inside a test came out wrong."""


class SkipTest(Exception):
    """The machine lacks something that the test needs."""


@dataclass
class Context:
    """What a test gets to work with, and where it writes down what it found."""

    device: torch.device
    workdir: Path
    rank: int = 0
    world_size: int = 1
    backend: str | None = None
    stress_seconds: float = 20.0
    facts: list[str] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)

    def expect(self, ok: bool, fact: str, problem: str) -> None:
        """Record ``fact`` if ``ok`` is true. Otherwise fail the test with ``problem``."""
        if not ok:
            raise CheckFailed(problem)
        self.facts.append(fact)

    def measure(self, name: str, value: float, unit: str) -> None:
        """Record a number for information. It never decides between pass and fail."""
        self.measurements[name] = {"value": round(float(value), 3), "unit": unit}

    def skip(self, reason: str) -> None:
        raise SkipTest(reason)


def load(entry: str) -> Callable[[Context], None]:
    """Import ``package.module:function``."""
    module_name, function_name = entry.split(":")
    function: Callable[[Context], None] = getattr(
        importlib.import_module(module_name), function_name
    )
    return function


def execute(entry: str, context: Context) -> dict[str, Any]:
    """Run the test and describe the outcome as plain data."""
    started = time.monotonic()
    outcome: dict[str, Any] = {"status": "passed", "reason": None, "traceback": None}
    try:
        load(entry)(context)
    except SkipTest as skipped:
        outcome.update(status="skipped", reason=str(skipped))
    except CheckFailed as failed:
        outcome.update(status="failed", reason=str(failed))
    except Exception as error:  # noqa: BLE001 - any error at all means that the test failed
        outcome.update(
            status="failed",
            reason=f"{type(error).__name__}: {error}".strip(),
            traceback=traceback.format_exc(),
        )
    outcome.update(
        rank=context.rank,
        device=str(context.device),
        facts=context.facts,
        measurements=context.measurements,
        duration_s=round(time.monotonic() - started, 3),
    )
    return outcome


def pick_device(kind: str, local_rank: int) -> torch.device:
    import torch

    if kind == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return device
    return torch.device("cpu")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m torch_suite.worker")
    parser.add_argument("entry", help="module:function")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--rendezvous", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--stress-seconds", type=float, default=20.0)
    args = parser.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    context = Context(
        device=pick_device(args.device, int(os.environ.get("LOCAL_RANK", "0"))),
        workdir=args.workdir,
        rank=rank,
        world_size=world_size,
        stress_seconds=args.stress_seconds,
    )

    if args.distributed:
        import torch.distributed as dist

        context.backend = "nccl" if args.device == "cuda" else "gloo"
        dist.init_process_group(
            context.backend,
            init_method=args.rendezvous.resolve().as_uri(),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=args.timeout),
        )
    outcome = execute(args.entry, context)
    # The result goes to disk before the process group closes: a peer that failed can make the
    # closing step hang, and the reason must not be lost.
    partial = args.result.with_suffix(".partial")
    partial.write_text(json.dumps(outcome), encoding="utf-8")
    partial.replace(args.result)
    if args.distributed and outcome["status"] != "failed":
        dist.destroy_process_group()
    return 1 if outcome["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
