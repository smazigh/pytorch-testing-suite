"""Real tests on a machine that is broken on purpose.

Each function breaks one thing and then runs the real test. The test must notice. A test that
cannot fail is worth nothing, so every test in the catalogue has at least one entry here.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from torch_suite.checks import (
    checkpoint,
    data,
    determinism,
    device,
    distributed,
    install,
    precision,
    stress,
)
from torch_suite.worker import Context


def gpu_without_driver(context: Context) -> None:
    """The system has a GPU that PyTorch cannot see."""
    with (
        mock.patch.object(install, "granted_gpus", return_value=1),
        mock.patch.dict("os.environ"),
    ):
        import os

        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        install.run(context)


def one_wrong_number(context: Context) -> None:
    """One of 65,536 values of a convolution is slightly off, only in 32 bits."""
    real = F.conv2d

    def broken(*args: Any, **kwargs: Any) -> Tensor:
        result = real(*args, **kwargs)
        if result.dtype == torch.float32:
            result.view(-1)[1234] += 0.01
        return result

    with mock.patch.object(F, "conv2d", broken):
        device.run_math(context)


def optimizer_does_nothing(context: Context) -> None:
    with mock.patch.object(torch.optim.AdamW, "step", lambda self: None):
        device.run_train(context)


def overflow_is_applied(context: Context) -> None:
    """The scaler does not notice infinite gradients."""

    def broken(self: Any, optimizer: torch.optim.Optimizer) -> None:
        self.unscale_(optimizer)
        optimizer.step()

    with mock.patch.object(torch.amp.GradScaler, "step", broken):
        precision.run(context)


def seed_is_ignored(context: Context) -> None:
    with mock.patch.object(torch, "manual_seed", lambda seed: torch.seed()):
        determinism.run(context)


def every_seed_is_the_same(context: Context) -> None:
    real = torch.manual_seed
    with mock.patch.object(torch, "manual_seed", lambda seed: real(0)):
        determinism.run(context)


def samples_are_repeated(context: Context) -> None:
    def broken(self: Any) -> Iterator[int]:
        return iter([0, *range(1, data.SAMPLES - 1), 0])

    with mock.patch.object(torch.utils.data.RandomSampler, "__iter__", broken):
        data.run(context)


def random_state_is_not_restored(context: Context) -> None:
    with mock.patch.object(torch, "set_rng_state", lambda state: None):
        checkpoint.run(context)


def optimizer_is_not_restored(context: Context) -> None:
    with mock.patch.object(torch.optim.AdamW, "load_state_dict", lambda self, state: None):
        checkpoint.run(context)


def one_number_changes_on_the_way(context: Context) -> None:
    """Rank 1 receives one wrong value in large messages only."""
    real = dist.all_reduce

    def broken(tensor: Tensor, *args: Any, **kwargs: Any) -> Any:
        work = real(tensor, *args, **kwargs)
        if context.rank == 1 and tensor.numel() > 100_000:
            tensor.view(-1)[-1] += 1
        return work

    with mock.patch.object(dist, "all_reduce", broken):
        distributed.run_collectives(context)


class _NoExchange(nn.Module):
    """Looks like DDP but never averages the gradients."""

    def __init__(self, module: nn.Module, device_ids: Any = None) -> None:
        super().__init__()
        self.module = module
        for value in module.state_dict().values():
            dist.broadcast(value, src=0)

    def forward(self, tokens: Tensor) -> Any:
        return self.module(tokens)

    @contextlib.contextmanager
    def no_sync(self) -> Iterator[None]:
        yield


def gradients_are_not_averaged(context: Context) -> None:
    with mock.patch.object(distributed, "DistributedDataParallel", _NoExchange):
        distributed.run_ddp(context)


def one_rank_skips_its_step(context: Context) -> None:
    real = torch.optim.SGD.step

    def broken(self: Any) -> None:
        if context.rank == 0:
            real(self)

    with mock.patch.object(torch.optim.SGD, "step", broken):
        distributed.run_fsdp(context)


def sharded_file_is_not_loaded(context: Context) -> None:
    with mock.patch.object(dcp, "load", lambda state, checkpoint_id: None):
        distributed.run_sharded_checkpoint(context)


def one_bit_flips_under_load(context: Context) -> None:
    """The fifth large product has one wrong value."""
    real = Tensor.__matmul__
    calls = 0

    def broken(self: Tensor, other: Tensor) -> Tensor:
        nonlocal calls
        result = real(self, other)
        if self.shape == other.shape and self.shape[0] >= 1024:
            calls += 1
            if calls == 5:
                result[7, 7] += 1
        return result

    with mock.patch.object(Tensor, "__matmul__", broken):
        stress.run(context)
