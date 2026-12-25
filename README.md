# pytorch-testing-suite

Find out whether PyTorch works correctly on a machine before you trust it with a training job.

`torch-suite` runs short tests with known answers: arithmetic, training, mixed precision, data
loading, checkpoints, repeatability, communication between processes, DDP and FSDP. Each test ends
in PASS, FAIL or SKIP. A failed test tells you what to look at next. It is made for people who set
up GPU machines, clusters and container images, or who change a driver or PyTorch version.

## Start

You need Linux and Python 3.11 or newer.

```bash
git clone https://github.com/smazigh/pytorch-testing-suite
cd pytorch-testing-suite
python3 -m venv .venv
source .venv/bin/activate
pip install .
torch-suite run
```

If PyTorch is not there yet, `pip` downloads it with its CUDA libraries, about 3.2 GB. To test an
environment that you already have, skip the two `venv` lines and install the suite there: it keeps
your PyTorch if that is 2.8 or newer. Are you reading this on a branch other than `main`? Then add
`--branch` and its name to the `git clone` line.

This is a run of all tests on a small machine without a GPU:

```console
$ torch-suite run --all --stress-seconds 5
PyTorch 2.16.0+cu132, Python 3.13.18, Linux x86_64, 2 CPU cores, no GPU
Running 13 tests.

PASS  install               2.7 s  cpu                      PyTorch install
PASS  device-math           3.5 s  cpu                      Correct arithmetic on one device
PASS  device-train          6.5 s  cpu                      Training on one device
PASS  amp                   7.5 s  cpu                      Mixed precision
PASS  determinism          18.0 s  cpu                      Same seed, same result
PASS  dataloader            6.8 s  cpu                      Data loading
PASS  checkpoint            9.1 s  cpu                      Checkpoint save and restore
PASS  collectives           3.5 s  cpu, 2 processes, gloo   Communication between processes
PASS  ddp                   7.9 s  cpu, 2 processes, gloo   Distributed data parallel (DDP)
PASS  fsdp                  9.4 s  cpu, 2 processes, gloo   Fully sharded data parallel (FSDP)
PASS  sharded-checkpoint   12.9 s  cpu, 2 processes, gloo   Sharded checkpoint save and restore
PASS  stress               12.8 s  cpu                      Repeated load
SKIP  gpu-memory            0.0 s  -                        GPU memory
      needs an NVIDIA GPU, and PyTorch sees none

12 passed, 0 failed, 1 skipped. OK: everything that ran passed.
```

## The tests

`torch-suite list` shows them. `torch-suite explain NAME` says what a test checks, what a pass
means and what to do when it fails.

| Name | A pass means |
|---|---|
| `install` | PyTorch fits this machine and sees every GPU that the system offers |
| `device-math` | The device calculates correctly, forward and backward |
| `device-train` | A small model learns its task |
| `amp` | Mixed precision learns like full precision, and an overflow does no damage |
| `determinism` | The same seed gives the same run, bit for bit |
| `dataloader` | Workers deliver every sample once, through shared memory |
| `checkpoint` | A stopped and resumed run ends exactly like one that never stopped |
| `collectives` | What processes send each other arrives intact |
| `ddp` | Several processes train the same model as one would |
| `fsdp` | The same is true when the weights are split over the processes (FSDP2) |
| `sharded-checkpoint` | A split model can be stopped and resumed exactly |
| `stress` | The same large product stays identical under load |
| `gpu-memory` | GPU memory gives back every byte as it was written |

`torch-suite run` runs the first ten, the quick set. The last three need `--all`, or their name.

```bash
torch-suite run ddp fsdp            # only these
torch-suite run --all               # everything
torch-suite run stress --stress-seconds 600
torch-suite run --json report.json --report report.md
```

With GPUs, the tests of one device run on every GPU at the same time, and the distributed tests use
one process for each GPU with NCCL. Without GPUs, or with only one, the distributed tests use two
processes on the CPU with gloo. The output always says which of these happened.

## Use it in scripts

| Exit code | Meaning |
|---:|---|
| 0 | Every test that ran passed. Some may have been skipped |
| 1 | At least one test failed |
| 2 | The command line was wrong |
| 3 | Nothing was checked: a required GPU is missing, or every test was skipped |

A test that needs missing hardware is skipped, and a skip is not a failure. So on a GPU machine
always say how many GPUs you expect:

```bash
torch-suite run --all --require-gpus 8
```

Without this a machine with a broken driver could pass on its CPU.

## Several machines, Slurm and Kubernetes

Start the suite with `torchrun` on each machine. Only `--node-rank` differs: 0 on the first machine,
1 on the second. The distributed tests then run over all of them, and the first machine prints the
results.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank=0 \
    --master-addr=FIRST_MACHINE --master-port=29500 \
    -m torch_suite run --all --require-gpus 8 --workdir /a/shared/folder
```

`torchrun` turns every exit code other than 0 into 1.

| Example | For |
|---|---|
| [`examples/slurm/one-node.sbatch`](examples/slurm/one-node.sbatch) | All GPUs of one node |
| [`examples/slurm/several-nodes.sbatch`](examples/slurm/several-nodes.sbatch) | Several nodes and the network between them |
| [`examples/kubernetes/one-node.yaml`](examples/kubernetes/one-node.yaml) | A Job on one node |
| [`examples/kubernetes/several-nodes.yaml`](examples/kubernetes/several-nodes.yaml) | An indexed Job on two nodes, without an operator |

**None of these four has been run on a real cluster yet.** Read them before you use them.

## What has been tried, and what has not

Tried on Linux with Python 3.13 and PyTorch 2.16.0, on the CPU with gloo:

- Every test that needs no GPU passes on a healthy machine.
- Every one of them fails when the matching part of the machine is broken on purpose.
- `torchrun` works with two processes on one machine, also when they play two machines.

Not tried: any GPU, NCCL, a real network between machines, PyTorch 2.8 to 2.15, AMD GPUs, macOS and
Windows. The GPU paths follow the PyTorch documentation, but nobody has run them yet. Expect to
find something, and please open an issue.

The speeds in the report are for information. They never decide between pass and fail.

## Work on it

```bash
pip install -e ".[dev]"
pytest                    # everything, some minutes
pytest -m "not workers"   # without real worker processes, a few seconds
ruff check . && ruff format --check . && mypy
```

A test is an entry in [`catalog.py`](src/torch_suite/catalog.py) and a function in
[`checks/`](src/torch_suite/checks). Every test also needs a fault in
[`tests/faults.py`](tests/faults.py): the machine is broken on purpose, and the test has to notice.

## Licence

There is no licence yet, so the usual copyright applies: you may read the code, but the author has
not given permission to reuse it. `python scripts/check_licenses.py` lists the licences of all
dependencies.

This project is not part of PyTorch and not endorsed by it.
