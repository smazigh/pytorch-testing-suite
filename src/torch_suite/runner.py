"""Starts each test in processes of its own, watches the clock and collects the results."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from torch_suite.catalog import Spec

Status = Literal["passed", "failed", "skipped"]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_NOT_CHECKED = 3
EXIT_INTERRUPTED = 130

LOG_LINES = 40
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


def plan(spec: Spec, options: Options) -> tuple[str, int]:
    """Return the device type and the number of processes for a test."""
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


def _worker_env(rank: int, world_size: int) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        PYTHONUNBUFFERED="1",
    )
    # CUDA reads this once, when it starts. Without it deterministic mode refuses to multiply.
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if world_size > 1:
        # All ranks are on this machine. The loopback interface always works, also when the host
        # name does not resolve, which is common in containers and on laptops.
        if sys.platform == "linux" and Path("/sys/class/net/lo").exists():
            env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        # One thread per rank, as torchrun does, so that ranks do not fight over the CPU.
        env.setdefault("OMP_NUM_THREADS", "1")
    return env


def _stop(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    """End every process group that is still there: DataLoader workers must go too."""
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal_number)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + GRACE_S
        while time.monotonic() < deadline:
            if all(process.poll() is not None for process in processes):
                return
            time.sleep(0.05)


def _describe_exit(code: int) -> str:
    if code < 0:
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
    return f"the process stopped with exit code {code} and gave no result"


def run_one(spec: Spec, options: Options) -> Result:
    """Run one test from start to finish. Never raises because of what the test does."""
    device, world_size = plan(spec, options)
    result = Result(
        id=spec.id,
        title=spec.title,
        status="failed",
        device=device,
        backend={"cuda": "nccl", "cpu": "gloo"}[device] if spec.kind == "distributed" else None,
        processes=world_size,
    )
    if spec.needs_gpu and device != "cuda":
        result.status = "skipped"
        result.reason = "needs an NVIDIA GPU, and PyTorch sees none"
        return result

    timeout = options.timeout_s or spec.timeout_s
    if spec.id == "stress":
        timeout = max(timeout, options.stress_seconds + 60)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="torch-suite-", dir=options.workdir) as folder:
        outcomes, problem = _launch(spec, options, Path(folder), device, world_size, timeout)
        result.log = _read_logs(Path(folder), world_size)
    result.duration_s = round(time.monotonic() - started, 2)
    _merge(result, outcomes, problem)
    if result.status == "failed":
        result.look_at = list(spec.on_failure)
    else:
        result.log = []
    return result


def _launch(
    spec: Spec, options: Options, folder: Path, device: str, world_size: int, timeout: float
) -> tuple[list[dict[str, Any]], str | None]:
    """Start all ranks and wait. Return their results and a problem that no rank could report."""
    shared = folder / "shared"
    shared.mkdir()
    processes: list[subprocess.Popen[bytes]] = []
    logs = []
    problem: str | None = None
    try:
        for rank in range(world_size):
            log = (folder / f"rank{rank}.log").open("wb")
            logs.append(log)
            command = [
                sys.executable,
                "-m",
                "torch_suite.worker",
                spec.entry,
                *(["--distributed"] if spec.kind == "distributed" else []),
                f"--device={device}",
                f"--result={folder / f'rank{rank}.json'}",
                f"--workdir={shared}",
                f"--rendezvous={folder / 'rendezvous'}",
                f"--timeout={timeout}",
                f"--stress-seconds={options.stress_seconds}",
            ]
            processes.append(
                subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=_worker_env(rank, world_size),
                    start_new_session=True,
                )
            )
        problem = _wait(processes, timeout)
    finally:
        _stop(processes)
        for log in logs:
            log.close()
    outcomes = []
    for rank, process in enumerate(processes):
        path = folder / f"rank{rank}.json"
        if path.exists():
            outcomes.append(json.loads(path.read_text(encoding="utf-8")))
        elif problem is None:
            where = f"rank {rank}: " if world_size > 1 else ""
            problem = where + _describe_exit(process.returncode)
    return outcomes, problem


def _wait(processes: Sequence[subprocess.Popen[bytes]], timeout: float) -> str | None:
    """Wait for all ranks. When one fails, give the others a moment and then stop waiting."""
    deadline = time.monotonic() + timeout
    failed_at: float | None = None
    while True:
        codes = [process.poll() for process in processes]
        if all(code is not None for code in codes):
            return None
        now = time.monotonic()
        if failed_at is None and any(code not in (None, 0) for code in codes):
            failed_at = now
        if failed_at is not None and now - failed_at > GRACE_S:
            return None
        if now > deadline:
            running = [str(rank) for rank, code in enumerate(codes) if code is None]
            if len(processes) == 1:
                return f"no result after {timeout:g} seconds (time-out)"
            return f"no result after {timeout:g} seconds (time-out) from rank {', '.join(running)}"
        time.sleep(0.05)


def _read_logs(folder: Path, world_size: int) -> list[str]:
    lines: list[str] = []
    for rank in range(world_size):
        path = folder / f"rank{rank}.log"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        prefix = f"[rank {rank}] " if world_size > 1 else ""
        lines.extend(prefix + line for line in text.splitlines()[-LOG_LINES:])
    return lines


def _merge(result: Result, outcomes: list[dict[str, Any]], problem: str | None) -> None:
    failed = [outcome for outcome in outcomes if outcome["status"] == "failed"]
    skipped = [outcome for outcome in outcomes if outcome["status"] == "skipped"]
    first = failed[0] if failed else (outcomes[0] if outcomes else None)
    if first is not None:
        result.facts = first["facts"]
        result.measurements = first["measurements"]
    if failed:
        where = f"rank {failed[0]['rank']}: " if result.processes > 1 else ""
        result.reason = where + failed[0]["reason"]
        if failed[0]["traceback"]:
            result.log += failed[0]["traceback"].strip().splitlines()[-LOG_LINES:]
        result.status = "failed"
    elif problem is not None or not outcomes:
        result.status = "failed"
        result.reason = problem or "no process gave a result"
    elif skipped:
        result.status = "skipped"
        result.reason = skipped[0]["reason"]
    else:
        result.status = "passed"


def run_all(
    specs: Sequence[Spec],
    options: Options,
    on_start: Callable[[Spec], None] = lambda spec: None,
    on_result: Callable[[Result], None] = lambda result: None,
) -> list[Result]:
    results = []
    for spec in specs:
        on_start(spec)
        result = run_one(spec, options)
        results.append(result)
        on_result(result)
    return results
