# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- The `torch-suite` command with `list`, `explain` and `run`.
- Thirteen tests with known answers: install, arithmetic, training, mixed precision, repeatability,
  data loading, checkpoints, collectives, DDP, FSDP2, sharded checkpoints, repeated load and GPU
  memory.
- Exit codes for CI, Slurm and Kubernetes: 0 passed, 1 failed, 2 wrong use, 3 nothing checked.
- Reports as JSON and Markdown.
- Runs over several machines when `torchrun` starts the suite.
- A fault test for every test: the machine is broken on purpose and the test has to notice.
- Examples for Slurm and Kubernetes.

### Removed

- The training scripts in `workloads/`, with `utils/`, `config/`, `requirements/` and
  `deployment/`. They trained on random data and printed speeds, but had no pass or fail: on a
  machine without a GPU, `gpu_burnin.py` and `mixed_precision.py` printed an error and still ended
  with exit code 0. The last commit that has them is `9da43a8`.
- A table of GPU speeds and a sample output for which no measurements exist.

### Fixed

- The Slurm script for several nodes gave every process rank 0, so a run could not start.
- The Kubernetes manifests mounted the code from a ConfigMap, which cannot hold subfolders, so the
  scripts were missing in the container.
