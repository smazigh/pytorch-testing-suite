"""Data loading with worker processes."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, DistributedSampler, get_worker_info

from torch_suite.worker import Context

WORKERS = 2
SAMPLES = 1000
SHARED_MEMORY = Path("/dev/shm")  # noqa: S108 - only its size is read
LARGE_BATCHES = 4
LARGE_BATCH_MB = 24


class Numbers(Dataset[int]):
    """Sample number ``i`` is the number ``i``."""

    def __len__(self) -> int:
        return SAMPLES

    def __getitem__(self, index: int) -> int:
        return index


class RandomDraws(Dataset[tuple[int, float, float]]):
    """Each sample is a random number from PyTorch and one from NumPy, drawn in the worker."""

    def __len__(self) -> int:
        return 64

    def __getitem__(self, index: int) -> tuple[int, float, float]:
        worker = get_worker_info()
        assert worker is not None
        return worker.id, torch.rand(1, dtype=torch.float64).item(), float(np.random.random())


class LargeBatches(Dataset[Tensor]):
    """Each sample is a large tensor that is filled with its own number."""

    def __len__(self) -> int:
        return LARGE_BATCHES

    def __getitem__(self, index: int) -> Tensor:
        return torch.full((LARGE_BATCH_MB * 2**20 // 4,), float(index + 1))


def _order(seed: int) -> list[int]:
    loader = DataLoader(
        Numbers(),
        batch_size=32,
        shuffle=True,
        num_workers=WORKERS,
        generator=torch.Generator().manual_seed(seed),
    )
    return [int(number) for batch in loader for number in batch]


def run(context: Context) -> None:
    started = time.monotonic()
    order = _order(seed=1)
    seconds = time.monotonic() - started
    context.expect(
        sorted(order) == list(range(SAMPLES)),
        f"{WORKERS} workers deliver each of {SAMPLES} samples exactly once",
        f"{WORKERS} workers delivered {len(order)} samples, {len(set(order))} of them different; "
        f"expected each of {SAMPLES} exactly once",
    )
    context.measure("start two workers and load 1000 samples", seconds, "s")
    context.expect(
        order == _order(seed=1) and order != _order(seed=2) and order != sorted(order),
        "shuffling follows the seed: same seed same order, other seed other order",
        "shuffling does not follow the seed",
    )

    draws = [
        (int(worker), float(first), float(second))
        for workers, firsts, seconds_ in DataLoader(RandomDraws(), batch_size=8, num_workers=2)
        for worker, first, second in zip(workers, firsts, seconds_, strict=True)
    ]
    used = {worker for worker, _, _ in draws}
    different = [len({draw[column] for draw in draws}) for column in (1, 2)]
    context.expect(
        used == set(range(WORKERS)) and different == [len(draws)] * 2,
        "each worker draws its own random numbers, in PyTorch and in NumPy",
        f"workers {sorted(used)} repeated each other's random numbers: of {len(draws)} draws only "
        f"{different[0]} (PyTorch) and {different[1]} (NumPy) are different",
    )

    ranks = 4
    shards = []
    for rank in range(ranks):
        sampler: DistributedSampler[int] = DistributedSampler(
            Numbers(), num_replicas=ranks, rank=rank, seed=3
        )
        sampler.set_epoch(1)
        shards.append(list(sampler))
    context.expect(
        sorted(index for shard in shards for index in shard) == list(range(SAMPLES)),
        f"shards for {ranks} ranks cover all samples and do not overlap",
        f"the shards for {ranks} ranks overlap or miss samples",
    )

    _check_shared_memory(context)
    if torch.cuda.is_available():
        batch = next(iter(DataLoader(Numbers(), batch_size=8, pin_memory=True)))
        context.expect(
            batch.is_pinned(),
            "batches arrive in pinned memory for fast copies to the GPU",
            "pin_memory=True gave a batch that is not pinned",
        )


def _check_shared_memory(context: Context) -> None:
    total = LARGE_BATCHES * LARGE_BATCH_MB
    # The list keeps every batch alive, so all of them are in shared memory at the same time.
    batches = list(DataLoader(LargeBatches(), batch_size=None, num_workers=WORKERS))
    intact = all(
        batch.is_shared() and bool((batch == number).all())
        for number, batch in enumerate(batches, 1)
    )
    context.expect(
        intact and len(batches) == LARGE_BATCHES,
        f"{total} MB of batches pass through shared memory unchanged",
        f"{total} MB of batches did not arrive intact through shared memory",
    )
    if SHARED_MEMORY.is_dir():
        disk = os.statvfs(SHARED_MEMORY)
        context.measure("size of /dev/shm", disk.f_blocks * disk.f_frsize / 2**20, "MB")
