"""One run over several processes, on one or more machines, that torchrun has started.

Each process that torchrun starts looks after one rank. It does not run the tests itself: like the
runner on one machine it starts a new process for each test, so that a crash or a hang ends one
test and not the whole run. The processes tell each other their outcomes through the key-value
store that torchrun already keeps. Rank 0 puts them together and is the only one that prints.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from torch_suite.catalog import Spec
from torch_suite.runner import Options, Outcome, Result, launch, merge, without_gpu

if TYPE_CHECKING:
    from torch.distributed import Store

# How much longer than the test itself we wait for news from another rank.
PATIENCE_S = 60.0
# The first import of PyTorch from a network disk can take minutes on a cold machine.
FIRST_PATIENCE_S = 300.0


@dataclass(frozen=True)
class Place:
    """Where this process stands among all the processes of the run."""

    rank: int
    local_rank: int
    world_size: int
    local_world_size: int
    node: int
    host: str
    port: int

    @property
    def several_machines(self) -> bool:
        return self.world_size > self.local_world_size


def find_place(environment: Mapping[str, str]) -> Place | None:
    """Return our place if torchrun started this process, otherwise None."""
    if "TORCHELASTIC_RUN_ID" not in environment:
        return None
    return Place(
        rank=int(environment["RANK"]),
        local_rank=int(environment["LOCAL_RANK"]),
        world_size=int(environment["WORLD_SIZE"]),
        local_world_size=int(environment["LOCAL_WORLD_SIZE"]),
        node=int(environment["GROUP_RANK"]),
        host=environment["MASTER_ADDR"],
        port=int(environment["MASTER_PORT"]),
    )


class Team:
    """All processes of the run, connected through the store."""

    def __init__(self, place: Place, store: Store) -> None:
        self.place = place
        self.store = store

    @classmethod
    def join(cls, place: Place) -> Team:
        from torch.distributed import TCPStore

        # torchrun normally keeps the store. If it does not, rank 0 has to.
        kept_by_torchrun = os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == "True"
        store = TCPStore(
            place.host,
            place.port,
            is_master=place.rank == 0 and not kept_by_torchrun,
            timeout=timedelta(seconds=PATIENCE_S),
        )
        return cls(place, store)

    def gather(self, topic: str, value: str, patience: float = PATIENCE_S) -> list[str | None]:
        """Collect a value from every rank on rank 0. None stands for a rank without an answer.

        The other ranks get an empty list at once.
        """
        keys = [f"torch-suite/{topic}/{rank}" for rank in range(self.place.world_size)]
        self.store.set(keys[self.place.rank], value)
        if self.place.rank != 0:
            return []
        deadline = time.monotonic() + patience
        values: list[str | None] = []
        for key in keys:
            left = max(0.1, deadline - time.monotonic())
            try:
                self.store.wait([key], timedelta(seconds=left))
                values.append(self.store.get(key).decode())
            except RuntimeError:
                values.append(None)
        return values

    def tell(self, topic: str, value: str, patience: float = PATIENCE_S) -> str:
        """Pass a value from rank 0 to every rank."""
        key = f"torch-suite/{topic}"
        if self.place.rank == 0:
            self.store.set(key, value)
            return value
        self.store.wait([key], timedelta(seconds=patience))
        return self.store.get(key).decode()


def gpus_of_each_machine(team: Team, gpus: int) -> list[int]:
    """How many GPUs each machine offers. Every rank gets the same list."""
    answers = team.gather("gpus", json.dumps([team.place.node, gpus]), FIRST_PATIENCE_S)
    silent = [str(rank) for rank, answer in enumerate(answers) if answer is None]
    if silent:
        raise SystemExit(
            f"torch-suite: no sign of rank {', '.join(silent)} after {FIRST_PATIENCE_S:g} seconds"
        )
    machines = dict(json.loads(answer) for answer in answers if answer is not None)
    counts = json.dumps([machines[node] for node in sorted(machines)])
    everyone: list[int] = json.loads(team.tell("gpu-list", counts, FIRST_PATIENCE_S + PATIENCE_S))
    return everyone


def run_all(
    team: Team,
    specs: Sequence[Spec],
    options: Options,
    on_result: Callable[[Result], None] = lambda result: None,
) -> list[Result]:
    """Run the tests on all ranks together. Every rank returns the same results."""
    place = team.place
    results = []
    name = ""
    if place.rank == 0:
        name = tempfile.mkdtemp(prefix="torch-suite-", dir=options.workdir)
    try:
        shared = Path(team.tell("folder", name))
        for number, spec in enumerate(specs):
            result = _run_one(team, spec, options, number, shared)
            results.append(result)
            on_result(result)
        # Rank 0 may keep the store, so it must be the last one to leave.
        team.gather("finished", "yes")
    finally:
        if name:
            shutil.rmtree(name, ignore_errors=True)
    return results


def _run_one(team: Team, spec: Spec, options: Options, number: int, shared: Path) -> Result:
    place = team.place
    folder_is_shared = options.workdir is not None or not place.several_machines
    if spec.needs_gpu and options.device != "cuda":
        return without_gpu(spec)
    if spec.id == "sharded-checkpoint" and not folder_is_shared:
        reason = "needs a folder that all machines share: name one with --workdir"
        return Result(spec.id, spec.title, "skipped", reason=reason)

    started = time.monotonic()
    outcome: Outcome | None = None
    # A test of the whole machine runs once for each machine.
    if spec.kind != "host" or place.local_rank == 0:
        with tempfile.TemporaryDirectory(prefix="torch-suite-") as own:
            folder = shared / f"{number}" if folder_is_shared else Path(own)
            # A network disk may show the folder of rank 0 late.
            folder.mkdir(parents=True, exist_ok=True)
            outcome = _run_rank(team, spec, options, number, folder)

    patience = options.timeout_for(spec) + PATIENCE_S
    answers = team.gather(f"{number}/outcome", json.dumps(outcome), patience)
    text = ""
    if place.rank == 0:
        outcomes = [
            _silent(rank) if answer is None else json.loads(answer)
            for rank, answer in enumerate(answers)
            if answer != "null"
        ]
        text = json.dumps(merge(spec, options.device, outcomes, started).as_dict())
    return Result(**json.loads(team.tell(f"{number}/result", text, 2 * patience)))


def _run_rank(team: Team, spec: Spec, options: Options, number: int, folder: Path) -> Outcome:
    """Run our own rank of a test, and raise the alarm for the others if it fails."""
    place = team.place
    together = spec.kind == "distributed"
    alarm = f"torch-suite/{number}/failed"
    outcome = launch(
        spec,
        options,
        options.device,
        {place.rank: {} if together else {"WORLD_SIZE": "1"}},
        f"tcp://{place.host}:{place.port}/torch-suite/{number}/ranks",
        folder,
        peer_failed=lambda: together and team.store.check([alarm]),
    )[0]
    if together and outcome["status"] == "failed":
        team.store.set(alarm, "yes")
    return outcome


def _silent(rank: int) -> Outcome:
    return {
        "status": "failed",
        "reason": "this process did not report back",
        "cause": "crash",
        "traceback": None,
        "facts": [],
        "measurements": {},
        "rank": rank,
        "log": [],
    }
