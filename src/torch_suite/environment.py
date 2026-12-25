"""Describes the software and hardware for the report, without naming the machine or its user."""

from __future__ import annotations

import contextlib
import json
import os
import platform
import subprocess
import sys
from typing import Any

from torch_suite.runner import describe_exit


def describe() -> dict[str, Any]:
    """Collect versions and hardware in a process of its own.

    Asking for the GPUs starts CUDA. If this process did that, it would hold memory on a GPU during
    all tests, and GPUs that allow only one process would refuse the tests.
    """
    command = [sys.executable, "-P", "-m", "torch_suite.environment"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode == 0:
        info: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
        return info
    return {**_basics(), "torch_error": describe_exit(done.returncode)}


def _basics() -> dict[str, Any]:
    """What can be said without PyTorch. Host name and user name are left out on purpose."""
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "cpus": _usable_cpus(),
        "torch": None,
        "cuda_build": None,
        "gpus": [],
    }


def _usable_cpus() -> int:
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def collect() -> dict[str, Any]:
    info = _basics()
    try:
        import torch
    except Exception as error:  # a broken install must still give a report
        info["torch_error"] = f"{type(error).__name__}: {error}"
        return info
    info["torch"] = str(torch.__version__)
    info["cuda_build"] = torch.version.cuda
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            gpu: dict[str, Any] = {"name": "unknown", "memory_gb": None}
            # A GPU that another process holds may refuse to answer, but it is still there.
            with contextlib.suppress(RuntimeError):
                properties = torch.cuda.get_device_properties(index)
                gpu["name"] = properties.name
                gpu["memory_gb"] = round(properties.total_memory / 1e9, 1)
            info["gpus"].append(gpu)
    return info


def one_line(info: dict[str, Any]) -> str:
    gpus = info["gpus"]
    if gpus:
        names = sorted({gpu["name"] for gpu in gpus})
        hardware = f"{len(gpus)} GPU ({', '.join(names)})"
    else:
        hardware = "no GPU"
    text = (
        f"PyTorch {info['torch'] or 'not importable'}, Python {info['python']}, {info['system']}, "
        f"{info['cpus']} CPU cores, {hardware}"
    )
    if "machines" in info:
        plural = "s" if info["machines"] != 1 else ""
        text += f". Started by torchrun: {info['processes']} processes on "
        text += f"{info['machines']} machine{plural}"
    return text


if __name__ == "__main__":
    print(json.dumps(collect()))
