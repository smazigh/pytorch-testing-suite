"""Starts each test in processes of its own, watches the clock and collects the results."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from torch_suite.catalog import Spec

Status = Literal["passed", "failed", "skipped"]
Outcome = dict[str, Any]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_CHECKED = 3
EXIT_INTERRUPTED = 130

LOG_LINES = 40
LOG_RANKS = 3
GRACE_S = 5.0


@dataclass
class Result:
    """The outcome of one test over all its processes."""

    id: str
    title: str
    status: Status
    device: str = "cpu"
    backend: str | None = None
    processes: int = 1
    duration_s: float = 0.0
    reason: str | None = None
    facts: list[str] = field(default_factory=list)
    measurements: dict[str, Any] = field(default_factory=dict)
    look_at: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Options:
    device: Literal["cpu", "cuda"] = "cpu"
    gpus: int = 0
    nproc: int | None = None
    timeout_s: float | None = None
    stress_seconds: float = 20.0
    workdir: Path | None = None

    def timeout_for(self, spec: Spec) -> float:
        timeout = self.timeout_s or spec.timeout_s
        return max(timeout, self.stress_seconds + 60) if spec.id == "stress" else timeout


def plan(spec: Spec, options: Options) -> tuple[str, int]:
    """Return the device type and the number of processes for a test on one machine."""
    if spec.kind == "distributed":
        if options.device == "cuda" and options.gpus >= 2:
            return "cuda", min(options.nproc or options.gpus, options.gpus)
        return "cpu", options.nproc or 2
    if spec.kind == "device" and options.device == "cuda":
        return "cuda", max(options.gpus, 1)
    return options.device if spec.kind == "host" else "cpu", 1


def exit_code(results: Sequence[Result]) -> int:
    """0 if something passed and nothing failed, 1 if a test failed, 3 if nothing was checked."""
    statuses = {result.status for result in results}
    if "failed" in statuses:
        return EXIT_FAILED
    if "passed" not in statuses:
        return EXIT_NOT_CHECKED
    return EXIT_OK


def usable_cpus(quota_file: Path = Path("/sys/fs/cgroup/cpu.max")) -> int:
    """How many CPU cores this process may use, also inside a container with a CPU limit.

    PyTorch looks at the cores of the machine and not at the limit. With 64 threads on 2 cores the
    threads mostly wait for each other, and small tests take minutes.
    """
    cpus = len(os.sched_getaffinity(0)) if sys.platform == "linux" else os.cpu_count() or 1
    with contextlib.suppress(OSError, ValueError):
        quota, period = quota_file.read_text(encoding="utf-8").split()
        cpus = min(cpus, math.ceil(int(quota) / int(period)))  # 'max' is not a number: no limit
    return max(cpus, 1)


def local_environment(rank: int, world_size: int) -> dict[str, str]:
    """The settings for a worker when all ranks are on this machine."""
    changes = {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world_size)}
    # The loopback interface always works, also when the host name does not resolve, which is
    # common in containers and on laptops.
    if world_size > 1 and Path("/sys/class/net/lo").exists():
        changes["GLOO_SOCKET_IFNAME"] = os.environ.get("GLOO_SOCKET_IFNAME", "lo")
    # With several ranks one thread each, as torchrun does, so that they do not fight over the CPU.
    threads = 1 if world_size > 1 else usable_cpus()
    changes["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", str(threads))
    return changes


def launch(
    spec: Spec,
    options: Options,
    device: str,
    environments: Mapping[int, Mapping[str, str]],
    rendezvous: str,
    shared: Path,
    peer_failed: Callable[[], bool] = lambda: False,
) -> list[Outcome]:
    """Run some ranks of a test on this machine. ``environments`` maps each rank to its settings.

    Returns one outcome for each rank, whatever happens to its process.
    """
    timeout = options.timeout_for(spec)
    processes: dict[int, subprocess.Popen[bytes]] = {}
    with tempfile.TemporaryDirectory(prefix="torch-suite-") as name:
        folder = Path(name)
        try:
            for rank, changes in environments.items():
                command = [
                    sys.executable,
                    "-P",  # Keep a folder named 'torch' in the current directory out of the way.
                    "-m",
                    "torch_suite.worker",
                    spec.entry,
                    *(["--distributed"] if spec.kind == "distributed" else []),
                    f"--device={device}",
                    f"--result={folder / f'{rank}.json'}",
                    f"--workdir={shared}",
                    f"--rendezvous={rendezvous}",
                    f"--timeout={timeout}",
                    f"--stress-seconds={options.stress_seconds}",
                ]
                # CUDA reads CUBLAS_WORKSPACE_CONFIG once, when it starts. Without it
                # deterministic mode refuses to multiply matrices.
                environment = {
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    **changes,
                }
                with (folder / f"{rank}.log").open("wb") as log:
                    processes[rank] = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=environment,
                        start_new_session=True,
                    )
            together = spec.kind == "distributed"
            timed_out = _wait(list(processes.values()), timeout, together, peer_failed)
        finally:
            _stop(list(processes.values()))
        return [
            _outcome(folder, rank, process.returncode, timeout if timed_out else None)
            for rank, process in processes.items()
        ]


def _wait(
    processes: Sequence[subprocess.Popen[bytes]],
    timeout: float,
    together: bool,
    peer_failed: Callable[[], bool],
) -> bool:
    """Wait for all ranks and return True on a time-out.

    When a rank fails that works ``together`` with others, those may wait for it for ever. They get
    a moment to notice. Ranks that work alone always run to the end, so that one bad GPU does not
    hide a second one.
    """
    deadline = time.monotonic() + timeout
    next_question = time.monotonic()
    failed_at: float | None = None
    while True:
        codes = [process.poll() for process in processes]
        if all(code is not None for code in codes):
            return False
        now = time.monotonic()
        if together and failed_at is None:
            broken = any(code not in (None, 0) for code in codes)
            if not broken and now >= next_question:
                broken = peer_failed()
                next_question = now + 1
            failed_at = now if broken else None
        elif failed_at is not None and now - failed_at > GRACE_S:
            return False
        if now > deadline:
            return True
        time.sleep(0.05)


def _stop(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    """End every process group that is still there: DataLoader workers must go too."""
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal_number)
        deadline = time.monotonic() + GRACE_S
        while time.monotonic() < deadline:
            if all(process.poll() is not None for process in processes):
                return
            time.sleep(0.05)


def _outcome(folder: Path, rank: int, code: int, timed_out_after: float | None) -> Outcome:
    """Read what a rank wrote down, or say how it ended if it wrote nothing."""
    log = (folder / f"{rank}.log").read_text(encoding="utf-8", errors="replace")
    path = folder / f"{rank}.json"
    outcome: Outcome = {"status": "failed", "traceback": None, "facts": [], "measurements": {}}
    finished = path.exists()
    if finished:
        outcome = json.loads(path.read_text(encoding="utf-8"))
    # A process that breaks while it closes fails a real job too, so it cannot count as passed.
    if not finished or (code != 0 and outcome["status"] != "failed"):
        if timed_out_after is not None and code < 0:
            reason, cause = f"no result after {timed_out_after:g} seconds (time-out)", "timeout"
            if finished:
                reason = f"the process did not end within {timed_out_after:g} seconds (time-out)"
        elif code in (-signal.SIGTERM, -signal.SIGKILL) and timed_out_after is None:
            # The runner ended it because another rank failed, or something outside did.
            reason, cause = describe_exit(code), "stopped"
        else:
            reason, cause = describe_exit(code), "crash"
        if finished:
            reason = f"all comparisons passed, but then {reason}"
        outcome.update(status="failed", reason=reason, cause=cause)
    outcome["rank"] = rank
    outcome["log"] = log.strip().splitlines()[-LOG_LINES:]
    return outcome


def describe_exit(code: int) -> str:
    """Say in words how a process ended."""
    if code >= 0:
        return f"the process stopped with exit code {code}"
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = f"signal {-code}"
    hints = {
        "SIGKILL": " (often the out-of-memory killer)",
        "SIGBUS": " (often a full /dev/shm)",
        "SIGILL": " (this PyTorch build uses instructions that this CPU does not have)",
    }
    return f"the process was killed by {name}{hints.get(name, '')}"


def merge(spec: Spec, device: str, outcomes: Sequence[Outcome], started: float) -> Result:
    """Turn the outcomes of all ranks into one result. One failed rank fails the test."""
    result = Result(
        id=spec.id,
        title=spec.title,
        status="failed",
        device=device,
        backend={"cuda": "nccl", "cpu": "gloo"}[device] if spec.kind == "distributed" else None,
        processes=len(outcomes),
        duration_s=round(time.monotonic() - started, 2),
    )
    failed = [outcome for outcome in outcomes if outcome["status"] == "failed"]
    # Show the rank that found something first. When one rank fails, the others often follow with a
    # lost connection or a time-out, and that is not the cause.
    order = {None: 0, "error": 1, "crash": 2, "timeout": 3, "stopped": 4}
    failed.sort(key=lambda outcome: order[outcome.get("cause")])
    skipped = [outcome for outcome in outcomes if outcome["status"] == "skipped"]
    shown = (failed or skipped or outcomes)[0]
    result.status = shown["status"]
    result.reason = shown["reason"]
    result.facts = shown["facts"]
    result.measurements = shown["measurements"]
    if failed:
        if len(outcomes) > 1:
            result.reason = f"rank {shown['rank']}: {shown['reason']}"
            also = [o["rank"] for o in failed[1:] if o.get("cause") == shown.get("cause")]
            if also:
                result.reason += f" (rank {', '.join(map(str, also))} failed too)"
        result.look_at = list(spec.on_failure)
        for outcome in failed[:LOG_RANKS]:
            prefix = f"[rank {outcome['rank']}] " if len(outcomes) > 1 else ""
            lines = outcome["log"] + (outcome["traceback"] or "").strip().splitlines()
            result.log += [prefix + line for line in lines[-LOG_LINES:]]
    return result


def without_gpu(spec: Spec) -> Result:
    reason = "needs an NVIDIA GPU, and PyTorch sees none"
    return Result(spec.id, spec.title, "skipped", reason=reason)


def run_one(spec: Spec, options: Options) -> Result:
    """Run one test on this machine. Never raises because of what the test does."""
    device, world_size = plan(spec, options)
    if spec.needs_gpu and device != "cuda":
        return without_gpu(spec)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="torch-suite-", dir=options.workdir) as folder:
        shared = Path(folder) / "shared"
        shared.mkdir()
        environments = {rank: local_environment(rank, world_size) for rank in range(world_size)}
        rendezvous = str(Path(folder) / "rendezvous")
        outcomes = launch(spec, options, device, environments, rendezvous, shared)
    return merge(spec, device, outcomes, started)


def run_all(
    specs: Sequence[Spec],
    options: Options,
    on_result: Callable[[Result], None] = lambda result: None,
) -> list[Result]:
    results = []
    for spec in specs:
        result = run_one(spec, options)
        results.append(result)
        on_result(result)
    return results
