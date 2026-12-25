"""The suite under torchrun: two processes on one machine, and two machines played by one."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from torch_suite.cluster import find_place


def _torchrun(*arguments: str) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run", *arguments, "-m", "torch_suite", "run"]


def _environment() -> dict[str, str]:
    # Two agents on one machine must not look for each other under the host name.
    return {**os.environ, "GLOO_SOCKET_IFNAME": "lo", "OMP_NUM_THREADS": "1"}


def _results(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in document["results"]}


def test_place_comes_from_torchrun_only() -> None:
    kubeflow = {"RANK": "1", "WORLD_SIZE": "2", "MASTER_ADDR": "a", "MASTER_PORT": "1"}
    assert find_place(kubeflow) is None
    place = find_place(
        {
            **kubeflow,
            "TORCHELASTIC_RUN_ID": "x",
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
            "GROUP_RANK": "1",
        }
    )
    assert place is not None
    assert place.several_machines
    assert (place.rank, place.node) == (1, 1)


@pytest.mark.workers
def test_two_processes_on_one_machine(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    command = _torchrun("--standalone", "--nproc-per-node=2")
    command += ["install", "device-math", "ddp", "sharded-checkpoint", "gpu-memory"]
    command += [f"--json={target}", "--device=cpu"]
    done = subprocess.run(
        command, env=_environment(), capture_output=True, text=True, timeout=280, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    results = _results(target)
    assert {name: entry["status"] for name, entry in results.items()} == {
        "install": "passed",
        "device-math": "passed",
        "ddp": "passed",
        "sharded-checkpoint": "passed",
        "gpu-memory": "skipped",
    }
    # One process for the machine, and one for each rank.
    assert (results["install"]["processes"], results["device-math"]["processes"]) == (1, 2)
    assert done.stdout.count("PASS  ddp") == 1


@pytest.mark.workers
def test_two_machines(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    agents = []
    for node in range(2):
        command = _torchrun(
            "--nnodes=2",
            "--nproc-per-node=1",
            f"--node-rank={node}",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
        )
        command += ["collectives", "sharded-checkpoint", "--device=cpu"]
        command += [f"--json={tmp_path / f'node{node}.json'}"]
        agents.append(
            subprocess.Popen(
                command,
                env=_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    outputs = [agent.communicate(timeout=280)[0] for agent in agents]
    assert [agent.returncode for agent in agents] == [0, 0], "\n".join(outputs)
    results = _results(tmp_path / "node0.json")
    assert results["collectives"]["status"] == "passed"
    assert "that all machines share" in results["sharded-checkpoint"]["reason"]
    assert "2 processes on 2 machines" in outputs[0]
    # Only rank 0 writes and speaks.
    assert not (tmp_path / "node1.json").exists()
    assert "collectives" not in outputs[1]
