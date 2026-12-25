"""Mixed precision: the right data types, the same learning, and safe handling of overflow."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from torch_suite.checks.models import TinyTransformer, reversal_batch, token_loss
from torch_suite.worker import Context

# An untrained model has a loss of about 2.8, a trained one is close to 0.
LOSS_LIMIT = 0.05


def _data_types(context: Context) -> list[torch.dtype]:
    if context.device.type == "cpu":
        return [torch.bfloat16]
    if torch.cuda.is_bf16_supported():
        return [torch.bfloat16, torch.float16]
    return [torch.float16]


def _train(context: Context, dtype: torch.dtype | None, steps: int = 60) -> float:
    """Train from a fixed start. Return the mean loss over the last ten steps."""
    torch.manual_seed(0)
    kind = context.device.type
    model = TinyTransformer(blocks=1).to(context.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    # Only float16 needs loss scaling: bfloat16 covers the same range as float32.
    scaler = torch.amp.GradScaler(kind, enabled=dtype == torch.float16)
    generator = torch.Generator().manual_seed(1)
    losses = []
    for _ in range(steps):
        tokens, answer = reversal_batch(64, context.device, generator)
        with torch.autocast(kind, dtype=dtype, enabled=dtype is not None):
            loss = token_loss(model(tokens), answer)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return sum(losses[-10:]) / 10


def _check_types(context: Context, dtype: torch.dtype) -> None:
    kind = context.device.type
    left = torch.randn(32, 32, device=context.device)
    target = torch.arange(32, device=context.device)
    with torch.autocast(kind, dtype=dtype):
        product = left @ left
        found = {
            "matrix multiply": product.dtype,
            "loss": F.cross_entropy(product, target).dtype,
        }
    context.expect(
        found == {"matrix multiply": dtype, "loss": torch.float32},
        f"autocast calculates a matrix product in {_name(dtype)} and the loss in float32",
        "autocast chose other data types than it should: "
        + ", ".join(f"{key} in {_name(value)}" for key, value in found.items()),
    )


def _check_overflow(context: Context) -> None:
    weight = torch.nn.Parameter(torch.ones(4, device=context.device))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler(context.device.type, init_scale=1024.0)

    scaler.scale((weight * float("inf")).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    context.expect(
        torch.equal(weight.detach().cpu(), torch.ones(4)) and scaler.get_scale() == 512.0,
        "a step whose gradients overflow is skipped and the loss scale is halved",
        f"a step with overflowing gradients gave weights {weight.tolist()} (expected all 1) and a "
        f"loss scale of {scaler.get_scale():g} (expected 512)",
    )

    optimizer.zero_grad()
    scaler.scale(weight.sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    context.expect(
        torch.allclose(weight.detach().cpu(), torch.full((4,), 0.9)),
        "the next normal step is applied with the right size",
        f"a normal step after the skipped one gave weights {weight.tolist()}, expected all 0.9",
    )


def run(context: Context) -> None:
    full = _train(context, None)
    for dtype in _data_types(context):
        _check_types(context, dtype)
        mixed = _train(context, dtype)
        context.expect(
            abs(mixed - full) <= LOSS_LIMIT,
            f"training in {_name(dtype)} ends at loss {mixed:.4f}, full precision at {full:.4f}",
            f"training in {_name(dtype)} ends at loss {mixed:.4f}, but full precision reaches "
            f"{full:.4f}; the limit for the difference is {LOSS_LIMIT:g}",
        )
    _check_overflow(context)


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")
