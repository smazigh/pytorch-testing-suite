"""The command line: which tests are chosen, what is printed where, and the exit codes."""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import pytest

from torch_suite import cli, environment
from torch_suite.catalog import SPECS, Spec
from torch_suite.runner import Options, Result

NO_GPU: dict[str, Any] = {
    "python": "3.13.0",
    "system": "Linux x86_64",
    "cpus": 2,
    "torch": "2.16.0",
    "cuda_build": None,
    "gpus": [],
}


class FakeRun:
    """Takes the place of the runner and remembers what it was asked to do."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.options = Options()
        self.status = "passed"

    def __call__(self, specs: list[Spec], options: Options, on_result: Any) -> list[Result]:
        self.ids = [spec.id for spec in specs]
        self.options = options
        results = [
            Result(spec.id, spec.title, self.status, reason=None)  # type: ignore[arg-type]
            for spec in specs
        ]
        for result in results:
            on_result(result)
        return results


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(cli, "run_all", fake)
    monkeypatch.setattr(environment, "describe", lambda: NO_GPU)
    return fake


QUICK = [spec.id for spec in SPECS if spec.quick]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ([], QUICK),
        (["--quick"], QUICK),
        (["--all"], [spec.id for spec in SPECS]),
        (["ddp"], ["ddp"]),
        (["fsdp", "ddp"], ["ddp", "fsdp"]),
    ],
)
def test_run_chooses_tests(fake_run: FakeRun, arguments: list[str], expected: list[str]) -> None:
    assert cli.main(["run", *arguments]) == 0
    assert fake_run.ids == expected


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "nonsense"],
        ["run", "ddp", "--all"],
        ["run", "--quick", "--all"],
        ["run", "--nproc", "0"],
        ["run", "--timeout", "-1"],
        ["run", "--timeout", "soon"],
        ["run", "--workdir", "/does/not/exist"],
        ["run", "--json", "/does/not/exist/report.json"],
        ["run", "--report", "/tmp"],
        ["explain", "nonsense"],
        [],
    ],
)
def test_wrong_use_gives_exit_code_2(fake_run: FakeRun, arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(arguments)
    assert stopped.value.code == 2
    assert fake_run.ids == []


def test_an_unknown_name_shows_the_known_ones(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["run", "dpp"])
    message = capsys.readouterr().err
    assert "unknown test: dpp" in message
    assert "ddp" in message


@pytest.mark.parametrize(("status", "code"), [("passed", 0), ("failed", 1), ("skipped", 3)])
def test_exit_code_follows_the_results(fake_run: FakeRun, status: str, code: int) -> None:
    fake_run.status = status
    assert cli.main(["run"]) == code


@pytest.mark.parametrize("arguments", [["--require-gpus", "1"], ["--device", "cuda"]])
def test_a_missing_gpu_stops_the_run(
    fake_run: FakeRun, capsys: pytest.CaptureFixture[str], tmp_path: Path, arguments: list[str]
) -> None:
    target = tmp_path / "report.json"
    assert cli.main(["run", *arguments, "--json", str(target)]) == 3
    assert fake_run.ids == []
    assert "his run needs 1 GPU, but PyTorch sees 0" in capsys.readouterr().out
    assert json.loads(target.read_text(encoding="utf-8"))["exit_code"] == 3


def test_gpus_are_used_when_present(fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch) -> None:
    two = {**NO_GPU, "gpus": [{"name": "Test GPU", "memory_gb": 24.0}] * 2}
    monkeypatch.setattr(environment, "describe", lambda: two)
    assert cli.main(["run", "--require-gpus", "2"]) == 0
    assert (fake_run.options.device, fake_run.options.gpus) == ("cuda", 2)
    assert cli.main(["run", "--device", "cpu"]) == 0
    assert fake_run.options.device == "cpu"


def test_json_on_stdout_is_only_json(fake_run: FakeRun, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "ddp", "--json", "-"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["results"][0]["id"] == "ddp"
    assert "1 passed" in captured.err


def test_report_files_are_written(fake_run: FakeRun, tmp_path: Path) -> None:
    target = tmp_path / "report.md"
    assert cli.main(["run", "--report", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("# torch-suite report")


def test_a_broken_torch_still_gives_a_report(
    fake_run: FakeRun, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = {**NO_GPU, "torch": None, "torch_error": "ImportError: libfoo.so"}
    monkeypatch.setattr(environment, "describe", lambda: broken)
    cli.main(["run", "install"])
    assert "PyTorch cannot be imported: ImportError: libfoo.so" in capsys.readouterr().out


def test_the_old_reaction_to_sigterm_comes_back(fake_run: FakeRun) -> None:
    before = signal.getsignal(signal.SIGTERM)
    cli.main(["run", "install"])
    assert signal.getsignal(signal.SIGTERM) is before


def test_list_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in rows] == [spec.id for spec in SPECS]
