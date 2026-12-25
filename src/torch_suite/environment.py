"""Describes the software and hardware for the report, without naming the machine or its user."""

from __future__ import annotations

import os
import platform
import sys
from typing import Any


def describe() -> dict[str, Any]:
    """Collect versions and hardware. Host name and user name are left out on purpose."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.machine()}",
        "cpus": _usable_cpus(),
        "torch": None,
        "cuda_build": None,
        "gpus": [],
    }
    try:
        import torch
    except Exception as error:  # noqa: BLE001 - a broken install must still give a report
        info["torch_error"] = f"{type(error).__name__}: {error}"
        return info
    info["torch"] = str(torch.__version__)
    info["cuda_build"] = torch.version.cuda
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            info["gpus"].append(
                {"name": properties.name, "memory_gb": round(properties.total_memory / 1e9, 1)}
            )
    return info


def _usable_cpus() -> int:
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def one_line(info: dict[str, Any]) -> str:
    gpus = info["gpus"]
    if gpus:
        names = sorted({gpu["name"] for gpu in gpus})
        hardware = f"{len(gpus)} GPU ({', '.join(names)})"
    else:
        hardware = "no GPU"
    torch_version = info["torch"] or "not importable"
    return (
        f"PyTorch {torch_version}, Python {info['python']}, {info['system']}, "
        f"{info['cpus']} CPU cores, {hardware}"
    )
