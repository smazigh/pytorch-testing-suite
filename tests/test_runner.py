"""The runner must survive whatever a test does, and say what happened."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from torch_suite.catalog import BY_ID, Spec
from torch_suite.runner import (
    Options,
    Result,
    exit_code,
    launch,
    merge,
    plan,
    run_one,
    usable_cpus,
)

MakeSpec = Callable[..., Spec]


@pytest.mark.parametrize(
    ("statuses", "code"),
    [
        (["passed"], 0),
        (["passed", "skipped"], 0),
        (["passed", "failed"], 1),
        (["skipped", "failed"], 1),
        (["skipped"], 3),
        ([], 3),
    ],
)
def test_exit_code(statuses: list[str], code: int) -> None:
    results = [Result("x", "X", status) for status in statuses]  # type: ignore[arg-type]
    assert exit_code(results) == code


@pytest.mark.parametrize(
    ("test", "options", "expected"),
    [
        ("install", Options("cuda", gpus=8), ("cuda", 1)),
        ("device-math", Options("cpu"), ("cpu", 1)),
        ("device-math", Options("cuda", gpus=8), ("cuda", 8)),
        ("ddp", Options("cpu"), ("cpu", 2)),
        ("ddp", Options("cpu", nproc=4), ("cpu", 4)),
        ("ddp", Options("cuda", gpus=1), ("cpu", 2)),
        ("ddp", Options("cuda", gpus=8), ("cuda", 8)),
        ("ddp", Options("cuda", gpus=8, nproc=4), ("cuda", 4)),
        ("ddp", Options("cuda", gpus=2, nproc=4), ("cuda", 2)),
    ],
)
def test_plan(test: str, options: Options, expected: tuple[str, int]) -> None:
    assert plan(BY_ID[test], options) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [("150000 100000", 2), ("50000 100000", 1), ("max 100000", None), ("", None), (None, None)],
)
def test_a_container_limit_counts(
    tmp_path: Path, content: str | None, expected: int | None
) -> None:
    file = tmp_path / "cpu.max"
    if content is not None:
        file.write_text(content, encoding="utf-8")
    everything = len(os.sched_getaffinity(0))
    assert usable_cpus(file) == min(expected or everything, everything)


def test_a_gpu_test_is_skipped_without_a_gpu() -> None:
    result = run_one(BY_ID["gpu-memory"], Options())
    assert result.status == "skipped"
    assert "needs an NVIDIA GPU" in (result.reason or "")


@pytest.mark.workers
def test_pass(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:passes"), Options())
    assert result.status == "passed", result.reason
    assert result.facts == ["one and one is two"]
    assert result.measurements == {"answer": {"value": 42.0, "unit": "points"}}
    assert result.look_at == []


@pytest.mark.workers
def test_failure_keeps_reason_and_advice(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:fails"), Options())
    assert result.status == "failed"
    assert result.reason == "the second step is wrong"
    assert result.facts == ["the first step works"]
    assert result.look_at == ["Look here."]


@pytest.mark.workers
def test_an_unexpected_error_is_a_failure(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:raises"), Options())
    assert result.status == "failed"
    assert result.reason == "ValueError: something unexpected"
    assert any("in raises" in line for line in result.log)


@pytest.mark.workers
def test_skip(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:skips"), Options())
    assert (result.status, result.reason) == ("skipped", "needs a unicorn")


@pytest.mark.workers
def test_a_crash_is_named(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:crashes"), Options())
    assert result.status == "failed"
    assert "killed by SIGSEGV" in (result.reason or "")
    assert "last words" in result.log


@pytest.mark.workers
def test_leaving_without_a_result_is_a_failure(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:leaves"), Options())
    assert result.status == "failed"
    assert result.reason == "the process stopped with exit code 0"


@pytest.mark.workers
def test_a_crash_after_the_last_comparison_is_a_failure(make_spec: MakeSpec) -> None:
    result = run_one(make_spec("samples:crashes_while_closing"), Options())
    assert result.status == "failed"
    assert result.reason == ("all comparisons passed, but then the process was killed by SIGSEGV")


@pytest.mark.workers
def test_a_hang_ends_and_leaves_nothing_behind(
    make_spec: MakeSpec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("CHILD_PID_FILE", str(pid_file))
    result = run_one(make_spec("samples:hangs_with_a_child"), Options(timeout_s=30))
    assert result.status == "failed"
    assert result.reason == "no result after 30 seconds (time-out)"
    child = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while _is_running(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _is_running(child)


def _is_running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


@pytest.mark.workers
def test_reduced_precision_is_always_off(
    make_spec: MakeSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Some containers set this, and it switches TF32 on for matrix products.
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    result = run_one(make_spec("samples:calculates_in_full_precision"), Options())
    assert result.status == "passed", result.reason


@pytest.mark.workers
def test_one_failing_rank_ends_the_test_early(make_spec: MakeSpec) -> None:
    started = time.monotonic()
    result = run_one(make_spec("samples:one_rank_fails", "distributed"), Options())
    assert result.status == "failed"
    assert result.reason == "rank 1: this rank found a problem"
    assert time.monotonic() - started < 60


@pytest.mark.workers
def test_independent_ranks_run_to_the_end(
    make_spec: MakeSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bad GPU must not hide another one, or stop the test of the good ones."""
    monkeypatch.setattr("torch_suite.runner.GRACE_S", 0.1)
    spec = make_spec("samples:odd_ranks_fail_and_rank_0_takes_longer")
    environments = {rank: {"RANK": str(rank), "WORLD_SIZE": "4"} for rank in range(4)}
    outcomes = launch(spec, Options(), "cpu", environments, "", Path())
    assert [outcome["status"] for outcome in outcomes] == ["passed", "failed", "passed", "failed"]
    result = merge(spec, "cpu", outcomes, 0)
    assert result.reason == "rank 1: bad GPU (rank 3 failed too)"


@pytest.mark.workers
def test_sigterm_leaves_no_worker_behind(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "torch_suite", "run", "stress", "--stress-seconds=300"]
    suite = subprocess.Popen(command, cwd=tmp_path, stdout=subprocess.DEVNULL)
    children = Path(f"/proc/{suite.pid}/task/{suite.pid}/children")
    deadline = time.monotonic() + 60
    worker = 0
    while not worker and time.monotonic() < deadline:
        for child in children.read_text(encoding="utf-8").split():
            line = Path(f"/proc/{child}/cmdline")
            if line.exists() and b"torch_suite.worker" in line.read_bytes():
                worker = int(child)
        time.sleep(0.05)
    assert worker
    suite.terminate()
    assert suite.wait(timeout=30) == 128 + 15
    assert not _is_running(worker)


@pytest.mark.workers
def test_ranks_know_each_other(make_spec: MakeSpec) -> None:
    spec = make_spec("samples:says_who_it_is", "distributed")
    result = run_one(spec, Options(nproc=3))
    assert result.status == "passed", result.reason
    assert (result.processes, result.backend) == (3, "gloo")
    assert result.facts == ["rank 0 of 3 with gloo"]


@pytest.mark.workers
def test_a_folder_named_torch_does_not_get_in_the_way(
    make_spec: MakeSpec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text("raise RuntimeError('wrong torch')")
    monkeypatch.chdir(tmp_path)
    assert run_one(make_spec("samples:passes"), Options()).status == "passed"
    assert os.listdir(tmp_path) == ["torch"]  # noqa: PTH208
