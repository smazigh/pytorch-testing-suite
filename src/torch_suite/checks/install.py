"""Does the installed PyTorch fit this machine?"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from torch_suite.worker import Context


def granted_gpus(dev: Path = Path("/dev")) -> int:
    """Count the NVIDIA GPUs that this system or container may use.

    The driver makes one device file for each. A container only gets the files of the GPUs that it
    was given, and Slurm forbids the use of the others. So a job without a GPU on a GPU machine
    correctly counts as zero.
    """
    if not dev.is_dir():
        return 0
    return sum(
        re.fullmatch(r"nvidia\d+", entry.name) is not None and os.access(entry, os.R_OK | os.W_OK)
        for entry in dev.iterdir()
    )


def visible_limit(setting: str | None, granted: int) -> int:
    """How many GPUs PyTorch should see, given CUDA_VISIBLE_DEVICES."""
    if setting is None:
        return granted
    entries = []
    for entry in setting.split(","):
        # CUDA stops at the first entry that is not valid, such as -1.
        if entry.strip() in ("", "-1", "NoDevFiles"):
            break
        entries.append(entry.strip())
    return min(len(entries), granted)


def run(context: Context) -> None:
    total = (torch.arange(10, dtype=torch.float64) ** 2).sum().item()
    context.expect(
        total == 285.0,
        f"PyTorch {torch.__version__} imports and calculates",
        f"the sum of the squares of 0 to 9 came out as {total:g}, not 285",
    )

    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    context.expect(
        np.array_equal(torch.from_numpy(array).numpy(), array),
        f"arrays pass between PyTorch and NumPy {np.__version__} unchanged",
        "an array changed on its way from NumPy to PyTorch and back",
    )

    granted = granted_gpus()
    setting = os.environ.get("CUDA_VISIBLE_DEVICES")
    expected = visible_limit(setting, granted)
    seen = torch.cuda.device_count() if torch.cuda.is_available() else 0
    build = f"built for CUDA {torch.version.cuda}" if torch.version.cuda else "a CPU-only build"
    context.expect(
        seen >= expected,
        f"PyTorch ({build}) sees {seen} GPU, the system offers {granted}",
        f"the system offers {granted} GPU and CUDA_VISIBLE_DEVICES is "
        f"{'not set' if setting is None else repr(setting)}, but PyTorch ({build}) sees {seen}",
    )

    context.expect(
        dist.is_available() and dist.is_gloo_available(),
        "distributed training is built in: gloo yes, NCCL "
        + ("yes" if dist.is_nccl_available() else "no"),
        "this PyTorch was built without torch.distributed or without gloo",
    )
    for index in range(seen):
        properties = torch.cuda.get_device_properties(index)
        context.facts.append(
            f"GPU {index}: {properties.name}, {properties.total_memory / 1e9:.1f} GB"
        )
