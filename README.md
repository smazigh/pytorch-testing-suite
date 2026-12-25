# pytorch-testing-suite

Find out whether PyTorch works correctly on a machine, before you trust it with a training job.

`torch-suite` runs short tests with known answers: arithmetic, training, mixed precision, data
loading, checkpoints, repeatability, communication between processes, DDP and FSDP. Each one ends
in PASS, FAIL or SKIP, and a failed test says what to look at next.

```bash
pip install git+https://github.com/smazigh/pytorch-testing-suite@claude/xb-21-cleanup
torch-suite run
```

This branch is work in progress.
