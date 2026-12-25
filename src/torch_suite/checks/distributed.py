"""Tests that need several processes: collectives, DDP, FSDP and sharded checkpoints."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from torch_suite.checks.models import (
    TinyTransformer,
    largest_difference,
    reversal_batch,
    token_loss,
)
from torch_suite.worker import Context

if TYPE_CHECKING:
    from torch.distributed.tensor import DTensor

# Sharding changes the order in which numbers are added, so the last digits may differ.
TOLERANCE = 1e-4
BATCH_PER_RANK = 8


def _needs_two(context: Context) -> None:
    if context.world_size < 2:
        context.skip("needs at least 2 processes (use --nproc 2)")


def _same_everywhere(tensors: list[Tensor], context: Context) -> bool:
    """True if every rank holds the same bits. All ranks get the same answer."""
    flat = torch.cat([tensor.detach().reshape(-1) for tensor in tensors])
    from_first = flat.clone()
    dist.broadcast(from_first, src=0)
    same = torch.tensor([int(torch.equal(flat, from_first))], device=context.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN)
    return bool(same.item())


def _mean_over_ranks(value: Tensor, context: Context) -> float:
    total = value.detach().clone()
    dist.all_reduce(total)
    return total.item() / context.world_size


def _operations(context: Context, size: int) -> dict[str, Callable[[], tuple[Tensor, Tensor]]]:
    """Each entry returns what arrived and what should have arrived.

    All values are small whole numbers, so the comparison can be exact.
    """
    rank, world, device = context.rank, context.world_size, context.device
    base = torch.arange(size, device=device, dtype=torch.float32) % 1000
    everyone = [base + 1000 * other for other in range(world)]
    mine = everyone[rank]

    def all_reduce_sum() -> tuple[Tensor, Tensor]:
        value = mine.clone()
        dist.all_reduce(value)
        return value, torch.stack(everyone).sum(0)

    def all_reduce_max() -> tuple[Tensor, Tensor]:
        value = mine.clone()
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return value, everyone[-1]

    def broadcast() -> tuple[Tensor, Tensor]:
        value = mine.clone()
        dist.broadcast(value, src=world - 1)
        return value, everyone[-1]

    def all_gather() -> tuple[Tensor, Tensor]:
        value = torch.empty(world * size, device=device)
        dist.all_gather_into_tensor(value, mine)
        return value, torch.cat(everyone)

    def reduce_scatter() -> tuple[Tensor, Tensor]:
        # Part p of rank r is base + 1000 * p + r, so part p adds up to a known value.
        parts = torch.cat([base + 1000 * part + rank for part in range(world)])
        value = torch.empty(size, device=device)
        dist.reduce_scatter_tensor(value, parts)
        return value, world * (base + 1000 * rank) + world * (world - 1) / 2

    def all_to_all() -> tuple[Tensor, Tensor]:
        outgoing = torch.cat([base + 10 * rank + part for part in range(world)])
        value = torch.empty(world * size, device=device)
        dist.all_to_all_single(value, outgoing)
        return value, torch.cat([base + 10 * other + rank for other in range(world)])

    def send_and_receive() -> tuple[Tensor, Tensor]:
        value = torch.empty(size, device=device)
        # In one batch: if every rank first sent and then received, NCCL would wait for ever.
        batch = [
            dist.P2POp(dist.isend, mine, (rank + 1) % world),
            dist.P2POp(dist.irecv, value, (rank - 1) % world),
        ]
        for work in dist.batch_isend_irecv(batch):
            work.wait()
        return value, everyone[(rank - 1) % world]

    return {
        "all-reduce (sum)": all_reduce_sum,
        "all-reduce (max)": all_reduce_max,
        "broadcast": broadcast,
        "all-gather": all_gather,
        "reduce-scatter": reduce_scatter,
        "all-to-all": all_to_all,
        "send and receive": send_and_receive,
    }


def run_collectives(context: Context) -> None:
    _needs_two(context)
    sizes = (1, 1_000, 1_000_000)
    checked: list[str] = []
    missing: list[str] = []
    for name in _operations(context, 1):
        for size in sizes:
            operation = _operations(context, size)[name]
            try:
                arrived, expected = operation()
            except (RuntimeError, NotImplementedError) as error:
                if "support" in str(error) or isinstance(error, NotImplementedError):
                    missing.append(name)
                    break
                raise
            if not torch.equal(arrived, expected):
                context.fail(f"{name} with {size:,} numbers gave wrong values on this rank")
        else:
            checked.append(name)
    context.expect(
        "all-reduce (sum)" in checked,
        f"exact with 1, 1,000 and 1,000,000 numbers: {', '.join(checked)}",
        "all-reduce is not available",
    )
    if missing:
        context.facts.append(f"not offered by {context.backend}: {', '.join(missing)}")
    dist.barrier()
    context.facts.append("barrier: every process arrived")

    data = torch.ones(16 * 2**20, device=context.device)
    dist.all_reduce(data)
    started = time.monotonic()
    rounds = 5
    for _ in range(rounds):
        dist.all_reduce(data)
    if context.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.monotonic() - started
    context.measure("all-reduce of 64 MB", rounds * data.numel() * 4 / seconds / 1e9, "GB/s")


def _share(whole: Tensor, context: Context) -> Tensor:
    return whole.chunk(context.world_size)[context.rank]


def run_ddp(context: Context) -> None:
    _needs_two(context)
    torch.manual_seed(0)
    alone = TinyTransformer().to(context.device)
    torch.manual_seed(100 + context.rank)
    model = TinyTransformer().to(context.device)
    if context.rank == 0:
        model.load_state_dict(alone.state_dict())
    ddp = DistributedDataParallel(
        model, device_ids=[context.device.index] if context.device.type == "cuda" else None
    )
    context.expect(
        _same_everywhere(list(model.parameters()), context),
        "all processes start from the weights of rank 0",
        "the processes start with different weights, although DDP should copy those of rank 0",
    )

    # Same numbers on every rank: each trains on its share, the single process on everything.
    generator = torch.Generator().manual_seed(1)
    whole = BATCH_PER_RANK * context.world_size
    tokens, answer = reversal_batch(whole, context.device, generator)
    token_loss(alone(tokens), answer).backward()
    token_loss(ddp(_share(tokens, context)), _share(answer, context)).backward()
    difference = _gradient_difference(model, alone)
    context.expect(
        difference <= TOLERANCE,
        f"gradients equal those of one process with the whole batch "
        f"(largest difference {difference:.1e}, limit {TOLERANCE:.0e})",
        f"gradients differ from those of one process with the whole batch by {difference:.1e}, "
        f"the limit is {TOLERANCE:.0e}",
    )
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    context.expect(
        _same_everywhere(gradients, context),
        "every process holds the same gradients, bit for bit",
        "the processes hold different gradients after the backward pass",
    )

    # Two half batches with one exchange must give the same gradients as one full batch.
    model.zero_grad()
    first_x, second_x = _share(tokens, context).chunk(2)
    first_y, second_y = _share(answer, context).chunk(2)
    with ddp.no_sync():
        (token_loss(ddp(first_x), first_y) / 2).backward()
    (token_loss(ddp(second_x), second_y) / 2).backward()
    difference = _gradient_difference(model, alone)
    context.expect(
        difference <= TOLERANCE,
        f"gradient accumulation gives the same gradients (largest difference {difference:.1e})",
        f"gradient accumulation gives other gradients: difference {difference:.1e}, the limit is "
        f"{TOLERANCE:.0e}",
    )

    steps = 10
    pairs = [
        (alone, torch.optim.SGD(alone.parameters(), lr=0.05, momentum=0.9), False),
        (ddp, torch.optim.SGD(ddp.parameters(), lr=0.05, momentum=0.9), True),
    ]
    for _ in range(steps):
        tokens, answer = reversal_batch(whole, context.device, generator)
        for network, optimizer, shared in pairs:
            x, y = (
                (_share(tokens, context), _share(answer, context)) if shared else (tokens, answer)
            )
            optimizer.zero_grad()
            token_loss(network(x), y).backward()
            optimizer.step()
    context.expect(
        _same_everywhere(list(model.parameters()), context),
        f"after {steps} steps every process holds the same weights, bit for bit",
        f"after {steps} steps the processes hold different weights",
    )
    difference = _weight_difference(dict(model.named_parameters()), alone)
    context.expect(
        difference <= 10 * TOLERANCE,
        f"after {steps} steps the weights equal those of one process "
        f"(largest difference {difference:.1e}, limit {10 * TOLERANCE:.0e})",
        f"after {steps} steps the weights differ from those of one process by {difference:.1e}, "
        f"the limit is {10 * TOLERANCE:.0e}",
    )


def _gradient_difference(model: nn.Module, reference: nn.Module) -> float:
    pairs = zip(model.parameters(), reference.parameters(), strict=True)
    differences = []
    for mine, other in pairs:
        if mine.grad is None or other.grad is None:
            return float("inf")
        differences.append(largest_difference(mine.grad, other.grad))
    return max(differences)


def _weight_difference(weights: dict[str, Any], reference: nn.Module) -> float:
    return max(
        largest_difference(weights[name], value) for name, value in reference.named_parameters()
    )


def _shard(model: TinyTransformer, context: Context) -> TinyTransformer:
    """Split the weights over all ranks with FSDP2: first each block, then what is left."""
    try:
        from torch.distributed.fsdp import fully_shard
    except ImportError:
        context.skip("this PyTorch has no torch.distributed.fsdp.fully_shard (FSDP2)")
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(context.device.type, (context.world_size,))
    for block in model.blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _shares(model: nn.Module) -> dict[str, DTensor]:
    """FSDP2 turns every weight into a DTensor, which knows its share and can collect the rest."""
    from torch.distributed.tensor import DTensor

    return {name: value for name, value in model.named_parameters() if isinstance(value, DTensor)}


def _whole_weights(model: nn.Module) -> dict[str, Tensor]:
    """Collect the shares of all ranks. Every rank has to call this."""
    return {name: share.full_tensor() for name, share in _shares(model).items()}


def _train_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, tokens: Tensor, answer: Tensor
) -> Tensor:
    optimizer.zero_grad()
    loss = token_loss(model(tokens), answer)
    loss.backward()
    optimizer.step()
    return loss.detach()


def run_fsdp(context: Context) -> None:
    _needs_two(context)
    torch.manual_seed(0)
    alone = TinyTransformer().to(context.device)
    sharded = _shard(copy.deepcopy(alone), context)

    whole_count = sum(parameter.numel() for parameter in alone.parameters())
    local_count = sum(share.to_local().numel() for share in _shares(sharded).values())
    counts = torch.tensor([local_count], device=context.device)
    dist.all_reduce(counts)
    context.expect(
        counts.item() == whole_count and local_count < whole_count,
        f"{whole_count:,} weights are split over {context.world_size} processes, this one holds "
        f"{local_count:,}",
        f"the shares of all processes add up to {counts.item():,} weights, the model has "
        f"{whole_count:,}; this process holds {local_count:,}",
    )

    # Not Adam: it divides by the size of the gradient, which blows up harmless rounding.
    alone_optimizer = torch.optim.SGD(alone.parameters(), lr=0.05, momentum=0.9)
    sharded_optimizer = torch.optim.SGD(sharded.parameters(), lr=0.05, momentum=0.9)
    generator = torch.Generator().manual_seed(1)
    steps = 10
    worst = 0.0
    for _ in range(steps):
        tokens, answer = reversal_batch(
            BATCH_PER_RANK * context.world_size, context.device, generator
        )
        expected = _train_step(alone, alone_optimizer, tokens, answer).item()
        found = _train_step(
            sharded, sharded_optimizer, _share(tokens, context), _share(answer, context)
        )
        worst = max(worst, abs(_mean_over_ranks(found, context) - expected) / expected)
    context.expect(
        worst <= TOLERANCE,
        f"losses of {steps} steps equal those of one process without sharding "
        f"(largest difference {worst:.1e}, limit {TOLERANCE:.0e})",
        f"losses differ from those of one process without sharding by {worst:.1e}, the limit is "
        f"{TOLERANCE:.0e}",
    )
    difference = _weight_difference(_whole_weights(sharded), alone)
    context.expect(
        difference <= 10 * TOLERANCE,
        f"after {steps} steps the collected weights equal those of one process "
        f"(largest difference {difference:.1e}, limit {10 * TOLERANCE:.0e})",
        f"after {steps} steps the collected weights differ from those of one process by "
        f"{difference:.1e}, the limit is {10 * TOLERANCE:.0e}",
    )


def run_sharded_checkpoint(context: Context) -> None:
    _needs_two(context)
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    def start(seed: int) -> tuple[TinyTransformer, torch.optim.Optimizer]:
        torch.manual_seed(seed)
        model = _shard(TinyTransformer().to(context.device), context)
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3)

    def advance(model: nn.Module, optimizer: torch.optim.Optimizer, steps: range) -> None:
        for step in steps:
            generator = torch.Generator().manual_seed(1000 + step)
            tokens, answer = reversal_batch(
                BATCH_PER_RANK * context.world_size, context.device, generator
            )
            _train_step(model, optimizer, _share(tokens, context), _share(answer, context))

    folder = context.workdir / "sharded-checkpoint"
    never_stopped = start(seed=1)
    advance(*never_stopped, range(10))

    first_half = start(seed=1)
    advance(*first_half, range(5))
    model_state, optimizer_state = get_state_dict(*first_half)
    dcp.save({"model": model_state, "optimizer": optimizer_state}, checkpoint_id=folder)
    dist.barrier()
    files = list(folder.glob("*.distcp"))
    context.expect(
        len(files) >= context.world_size,
        f"{context.world_size} processes wrote {len(files)} files",
        f"found {len(files)} checkpoint files from {context.world_size} processes in the shared "
        "folder",
    )

    resumed = start(seed=99)
    model_state, optimizer_state = get_state_dict(*resumed)
    state: dict[str, Any] = {"model": model_state, "optimizer": optimizer_state}
    dcp.load(state, checkpoint_id=folder)
    set_state_dict(*resumed, model_state_dict=state["model"], optim_state_dict=state["optimizer"])
    advance(*resumed, range(5, 10))
    expected, found = _whole_weights(never_stopped[0]), _whole_weights(resumed[0])
    different = [name for name in expected if not torch.equal(expected[name], found[name])]
    context.expect(
        not different,
        "stopped at step 5 and resumed: after step 10 the weights equal those of a run that never "
        "stopped, bit for bit",
        f"the resumed run ends with other weights in: {', '.join(different[:3])}",
    )
