"""Arithmetic and training on one device."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from torch_suite.checks.models import (
    LENGTH,
    VOCABULARY,
    TinyTransformer,
    largest_difference,
    reversal_batch,
    token_loss,
)
from torch_suite.worker import Context

# 32-bit numbers carry about 7 digits, and a correct device usually stays below 1e-6. The limit
# leaves room for fast convolution methods on GPUs, which round more.
TOLERANCE = 1e-4


def _matmul(inputs: Tensor) -> Tensor:
    return inputs @ inputs.T


def _convolution(inputs: Tensor) -> Tensor:
    images = inputs[:128, :512].reshape(4, 4, 64, 64)
    kernels = inputs[128:140, :12].reshape(4, 4, 3, 3)
    return F.conv2d(images, kernels, padding=1)


def _attention(inputs: Tensor) -> Tensor:
    query, key, value = inputs[:384].reshape(3, 4, 32, 512).unbind()
    return F.scaled_dot_product_attention(query, key, value)


def _softmax(inputs: Tensor) -> Tensor:
    return torch.softmax(inputs * 4, dim=-1)


def _gradient(inputs: Tensor) -> Tensor:
    weights = inputs.clone().requires_grad_()
    hidden = torch.tanh(inputs @ weights / 8)
    (F.layer_norm(hidden, hidden.shape[-1:]) * inputs).mean().backward()
    assert weights.grad is not None
    return weights.grad


OPERATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "matrix multiply": _matmul,
    "convolution": _convolution,
    "attention": _attention,
    "softmax": _softmax,
    "gradient of a small network": _gradient,
}


def run_math(context: Context) -> None:
    generator = torch.Generator().manual_seed(0)
    reference_input = torch.randn(512, 512, dtype=torch.float64, generator=generator)
    device_input = reference_input.to(context.device, torch.float32)
    # The reference must start from the same rounded numbers.
    reference_input = device_input.cpu().double()

    for name, operation in OPERATIONS.items():
        difference = largest_difference(operation(device_input), operation(reference_input))
        context.expect(
            difference <= TOLERANCE,
            f"{name}: largest difference from the reference {difference:.1e} "
            f"(limit {TOLERANCE:.0e})",
            f"{name} is wrong on {context.device}: largest relative difference from the "
            f"reference is {difference:.1e}, the limit is {TOLERANCE:.0e}",
        )

    ordered = torch.arange(1_000_000)
    shuffled = ordered[torch.randperm(len(ordered), generator=generator)].to(context.device)
    context.expect(
        torch.equal(shuffled.sort().values.cpu(), ordered),
        "sorting 1,000,000 whole numbers: exact",
        f"sorting 1,000,000 whole numbers gave a wrong order on {context.device}",
    )

    data = torch.randint(0, 256, (64 * 2**20,), dtype=torch.uint8, generator=generator)
    context.expect(
        torch.equal(data.to(context.device, copy=True).cpu(), data),
        "copying 64 MB to the device and back: exact",
        f"64 MB of data changed on the way to {context.device} and back",
    )


def run_train(context: Context) -> None:
    torch.manual_seed(0)
    model = TinyTransformer().to(context.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    generator = torch.Generator().manual_seed(1)
    first = last = 0.0
    steps = 80
    for step in range(steps):
        tokens, answer = reversal_batch(64, context.device, generator)
        loss = token_loss(model(tokens), answer)
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            missing = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is None
                or not torch.isfinite(parameter.grad).all()
                or not parameter.grad.any()
            ]
            context.expect(
                not missing,
                f"all {len(list(model.parameters()))} weight tensors get a finite gradient",
                f"no usable gradient for: {', '.join(missing)}",
            )
            first = loss.item()
        optimizer.step()
        last = loss.item()

    tokens, answer = reversal_batch(512, context.device, generator)
    with torch.no_grad():
        accuracy = (model(tokens).argmax(-1) == answer).float().mean().item()
    context.expect(
        accuracy >= 0.95,
        f"after {steps} steps the model turns {accuracy:.1%} of new tokens round correctly "
        f"(guessing gives {1 / VOCABULARY:.1%}); loss {first:.2f} to {last:.4f}",
        f"the model did not learn to turn rows of {LENGTH} tokens round: {accuracy:.1%} correct "
        f"after {steps} steps, at least 95% expected; loss {first:.2f} to {last:.4f}",
    )
