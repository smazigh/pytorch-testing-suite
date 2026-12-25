"""Stop, save, load and go on, with exactly the same result."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from torch_suite.checks.models import TinyTransformer, reversal_batch, token_loss
from torch_suite.worker import Context

STEPS = 12


@dataclass
class Job:
    """Everything that a training job has to carry over a restart."""

    model: TinyTransformer
    optimizer: torch.optim.Optimizer
    schedule: torch.optim.lr_scheduler.LRScheduler
    done: int = 0

    @classmethod
    def start(cls, context: Context, seed: int) -> Job:
        torch.manual_seed(seed)
        model = TinyTransformer(dropout=0.1).to(context.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)
        return cls(model, optimizer, schedule)

    def advance(self, context: Context, until: int) -> None:
        while self.done < until:
            tokens, answer = reversal_batch(32, context.device)
            loss = token_loss(self.model(tokens), answer)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.schedule.step()
            self.done += 1

    def save(self, path: Path) -> None:
        state: dict[str, Any] = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "schedule": self.schedule.state_dict(),
            "done": self.done,
            "random": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda_random"] = torch.cuda.get_rng_state()
        # Write next to the target and rename, so that a crash cannot leave half a file.
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        os.replace(partial, path)

    def load(self, path: Path, context: Context) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.done = state["done"]
        torch.set_rng_state(state["random"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_random"])


def _first_difference(left: TinyTransformer, right: TinyTransformer) -> str | None:
    other = right.state_dict()
    for name, value in left.state_dict().items():
        if not torch.equal(value, other[name]):
            return name
    return None


def run(context: Context) -> None:
    torch.use_deterministic_algorithms(True)
    path = context.workdir / f"checkpoint-{context.rank}.pt"

    never_stopped = Job.start(context, seed=1)
    never_stopped.advance(context, STEPS)

    first_half = Job.start(context, seed=1)
    first_half.advance(context, STEPS // 2)
    first_half.save(path)
    context.measure("checkpoint size", path.stat().st_size / 2**20, "MB")

    resumed = Job.start(context, seed=99)
    context.expect(
        _first_difference(resumed.model, first_half.model) is not None,
        "the new model starts with other weights, so the file must supply them",
        "the new model already had the saved weights, so this test proves nothing",
    )
    resumed.load(path, context)
    difference = _first_difference(resumed.model, first_half.model)
    context.expect(
        difference is None,
        "loaded weights equal the saved ones, bit for bit",
        f"after loading, {difference} differs from what was saved",
    )
    resumed.advance(context, STEPS)
    difference = _first_difference(resumed.model, never_stopped.model)
    context.expect(
        difference is None,
        f"stopped at step {STEPS // 2} and resumed: after step {STEPS} the weights equal those of "
        "a run that never stopped, bit for bit",
        f"the resumed run ends with other weights than the run that never stopped; the first "
        f"difference is in {difference}",
    )

    content = path.read_bytes()
    path.write_bytes(content[: len(content) // 2])
    try:
        torch.load(path, map_location="cpu", weights_only=True)
        refused = False
    except Exception:  # noqa: BLE001 - which error it is depends on the PyTorch version
        refused = True
    context.expect(
        refused,
        "a file that was cut short is refused",
        "a checkpoint file that was cut in half was loaded without an error",
    )
