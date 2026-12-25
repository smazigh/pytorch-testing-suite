"""The same seed must give the same run."""

from __future__ import annotations

import torch
from torch import Tensor

from torch_suite.checks.models import TinyTransformer, reversal_batch, token_loss
from torch_suite.worker import Context

STEPS = 20


def _run_once(context: Context, seed: int) -> tuple[list[float], list[Tensor]]:
    """Train with dropout, so that the random numbers matter in every step."""
    torch.manual_seed(seed)
    model = TinyTransformer(dropout=0.1).to(context.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(STEPS):
        tokens, answer = reversal_batch(32, context.device)
        loss = token_loss(model(tokens), answer)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses, [parameter.detach().cpu() for parameter in model.parameters()]


def run(context: Context) -> None:
    torch.use_deterministic_algorithms(True)
    losses, weights = _run_once(context, seed=1)
    losses_again, weights_again = _run_once(context, seed=1)
    losses_other, weights_other = _run_once(context, seed=2)

    changed = [
        step for step, (a, b) in enumerate(zip(losses, losses_again, strict=True), 1) if a != b
    ]
    context.expect(
        not changed,
        f"same seed: all {STEPS} losses are identical",
        f"same seed, but the loss differs from step {changed[0] if changed else 0} on",
    )
    context.expect(
        all(torch.equal(a, b) for a, b in zip(weights, weights_again, strict=True)),
        f"same seed: all {len(weights)} weight tensors are identical, bit for bit",
        "same seed and same losses, but the final weights differ",
    )
    # Without this a test that ignores its seed would pass as well.
    context.expect(
        losses != losses_other
        and not all(torch.equal(a, b) for a, b in zip(weights, weights_other, strict=True)),
        "another seed gives other losses and weights",
        "another seed gave exactly the same run, so the seed has no effect",
    )
