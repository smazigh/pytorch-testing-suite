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
from typing import TYPE_CHECKING, Any, NoReturn
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import torch
    from torch.distributed import Store


class CheckFailed(Exception):  # noqa: N818 - it is an outcome, not an accident
    """A comparison inside a test came out wrong."""


class SkipTest(Exception):  # noqa: N818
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
            self.fail(problem)
        self.facts.append(fact)

    def fail(self, problem: str) -> NoReturn:
        raise CheckFailed(problem)

    def measure(self, name: str, value: float, unit: str) -> None:
        """Record a number for information. It never decides between pass and fail."""
        self.measurements[name] = {"value": round(float(value), 3), "unit": unit}

    def skip(self, reason: str) -> NoReturn:
        raise SkipTest(reason)


def load(entry: str) -> Callable[[Context], None]:
    """Import ``package.module:function``."""
    module_name, function_name = entry.split(":")
    function: Callable[[Context], None] = getattr(
        importlib.import_module(module_name), function_name
    )
    return function


def execute(entry: str, prepare: Callable[[], Context]) -> dict[str, Any]:
    """Prepare and run a test, and describe the outcome as plain data.

    The preparation is inside as well: a PyTorch that does not import, or processes that cannot
    reach each other, are findings and not accidents.
    """
    started = time.monotonic()
    outcome: dict[str, Any] = {"status": "passed", "reason": None, "traceback": None}
    context: Context | None = None
    try:
        context = prepare()
        load(entry)(context)
    except SkipTest as skipped:
        outcome.update(status="skipped", reason=str(skipped))
    except CheckFailed as failed:
        outcome.update(status="failed", reason=str(failed))
    except Exception as error:
        outcome.update(
            status="failed",
            cause="error",
            reason=f"{type(error).__name__}: {error}".strip(),
            traceback=traceback.format_exc(),
        )
    outcome.update(
        facts=context.facts if context else [],
        measurements=context.measurements if context else {},
        duration_s=round(time.monotonic() - started, 3),
    )
    return outcome


def meeting_point(address: str, world_size: int, timeout: timedelta) -> Store:
    """Open the store through which the ranks of one test find each other.

    ``address`` is a file for ranks on one machine, or ``tcp://host:port/prefix`` for ranks that
    torchrun has started, where the store already exists.
    """
    import torch.distributed as dist

    if address.startswith("tcp://"):
        url = urlsplit(address)
        assert url.hostname is not None
        assert url.port is not None
        server = dist.TCPStore(url.hostname, url.port, is_master=False, timeout=timeout)
        return dist.PrefixStore(url.path.strip("/"), server)
    return dist.FileStore(address, world_size)


def use_full_precision() -> None:
    """Switch off TF32, which reads only about 3 of the 7 digits of a 32-bit number.

    PyTorch allows it for convolutions on NVIDIA GPUs unless told otherwise, and an environment
    variable can allow it for matrix products too. Healthy GPUs would then fail the comparisons.
    """
    import torch

    # Not the newer 'fp32_precision': together with that variable it trips a check in PyTorch.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _prepare(args: argparse.Namespace, rank: int, world_size: int) -> Context:
    import torch

    use_full_precision()
    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    context = Context(
        device=device,
        workdir=args.workdir,
        rank=rank,
        world_size=world_size,
        stress_seconds=args.stress_seconds,
    )
    if args.distributed:
        import torch.distributed as dist

        context.backend = "nccl" if args.device == "cuda" else "gloo"
        timeout = timedelta(seconds=args.timeout)
        dist.init_process_group(
            context.backend,
            store=meeting_point(args.rendezvous, world_size, timeout),
            rank=rank,
            world_size=world_size,
            timeout=timeout,
        )
    return context


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m torch_suite.worker")
    parser.add_argument("entry", help="module:function")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--rendezvous", help="a file, or tcp://host:port/prefix")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--stress-seconds", type=float, default=20.0)
    args = parser.parse_args(argv)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    outcome = execute(args.entry, lambda: _prepare(args, rank, world_size))
    outcome["rank"] = rank
    # The result goes to disk before the process group closes: a peer that failed can make the
    # closing step hang, and the reason must not be lost.
    partial = args.result.with_suffix(".partial")
    partial.write_text(json.dumps(outcome), encoding="utf-8")
    partial.replace(args.result)
    if args.distributed and outcome["status"] != "failed":
        import torch.distributed as dist

        dist.destroy_process_group()
    return 1 if outcome["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
