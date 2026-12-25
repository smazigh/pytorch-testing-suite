"""Small stand-ins for real tests, to see how the runner reacts to each kind of outcome."""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from torch_suite.worker import Context


def passes(context: Context) -> None:
    context.expect(True, "one and one is two", "arithmetic is broken")
    context.measure("answer", 42, "points")


def fails(context: Context) -> None:
    context.expect(True, "the first step works", "")
    context.expect(False, "", "the second step is wrong")


def raises(context: Context) -> None:
    raise ValueError("something unexpected")


def skips(context: Context) -> None:
    context.skip("needs a unicorn")


def crashes(context: Context) -> None:
    print("last words", flush=True)
    os.kill(os.getpid(), signal.SIGSEGV)


def crashes_while_closing(context: Context) -> None:
    context.facts.append("everything is fine")
    atexit.register(os.kill, os.getpid(), signal.SIGSEGV)


def leaves(context: Context) -> None:
    os._exit(0)


def hangs_with_a_child(context: Context) -> None:
    """Hang, and leave a child process that has to be cleaned up as well."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    Path(os.environ["CHILD_PID_FILE"]).write_text(str(child.pid), encoding="utf-8")
    time.sleep(600)


def one_rank_fails(context: Context) -> None:
    """Rank 1 gives up, so rank 0 waits in vain."""
    if context.rank == 1:
        context.fail("this rank found a problem")
    dist.barrier()


def says_who_it_is(context: Context) -> None:
    context.facts.append(f"rank {context.rank} of {context.world_size} with {context.backend}")


def odd_ranks_fail_and_rank_0_takes_longer(context: Context) -> None:
    if context.rank % 2:
        context.fail("bad GPU")
    time.sleep(3 if context.rank == 0 else 0)


def calculates_in_full_precision(context: Context) -> None:
    context.expect(
        not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
        "TF32 is off",
        "TF32 is on, so healthy GPUs would fail",
    )
