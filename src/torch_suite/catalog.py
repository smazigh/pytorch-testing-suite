"""The list of tests: what each one checks, and what to do when it fails.

This module must not import torch. ``torch-suite list`` and ``torch-suite explain`` have to work,
and answer at once, on a machine where torch is broken or missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["host", "device", "distributed"]


@dataclass(frozen=True)
class Spec:
    """One test.

    ``kind`` decides how many processes run it:

    * ``host``: one process.
    * ``device``: one process for each GPU, or one process on the CPU.
    * ``distributed``: several processes that talk to each other.
    """

    id: str
    title: str
    kind: Kind
    entry: str
    checks: str
    pass_means: str
    on_failure: tuple[str, ...]
    quick: bool = True
    needs_gpu: bool = False
    # Long enough for a busy machine. A hang is rare, a false alarm would cost trust.
    timeout_s: int = 300


SPECS: tuple[Spec, ...] = (
    Spec(
        id="install",
        title="PyTorch install",
        kind="host",
        entry="torch_suite.checks.install:run",
        checks=(
            "PyTorch imports and calculates, NumPy arrays convert both ways, and PyTorch sees the "
            "same number of NVIDIA GPUs as the operating system does."
        ),
        pass_means=(
            "The installed build fits this machine. If a GPU is present, PyTorch can use it, so a "
            "later 'skipped: no GPU' is true and not a broken driver."
        ),
        on_failure=(
            "PyTorch cannot be imported: install it again in a new virtual environment, and check "
            "with 'which python' that this is the one in use.",
            "PyTorch sees fewer GPUs than the system: you may have the CPU-only build. Compare "
            "'python -c \"import torch; print(torch.version.cuda)\"' with the CUDA version that "
            "'nvidia-smi' prints.",
            "In a container: was it started with GPU access ('--gpus all', or an 'nvidia.com/gpu' "
            "limit in Kubernetes)?",
            "Is CUDA_VISIBLE_DEVICES set to something you did not expect?",
        ),
    ),
    Spec(
        id="device-math",
        title="Correct arithmetic on one device",
        kind="device",
        entry="torch_suite.checks.device:run_math",
        checks=(
            "Matrix multiply, convolution, attention, softmax and gradients in full 32-bit "
            "precision are compared with a 64-bit reference that is calculated on the CPU. Sorting "
            "and copying must be exact."
        ),
        pass_means=(
            "The device returns right numbers, forward and backward, within normal rounding error."
        ),
        on_failure=(
            "Run it again. A result that changes between runs points to faulty memory or an "
            "unstable clock or power setting.",
            "On NVIDIA GPUs look for ECC errors with 'nvidia-smi -q -d ECC' and for Xid messages "
            "with 'dmesg | grep -i xid'.",
            "The same wrong result every time points to a library problem: reinstall PyTorch, or "
            "try another version.",
        ),
    ),
    Spec(
        id="device-train",
        title="Training on one device",
        kind="device",
        entry="torch_suite.checks.device:run_train",
        checks=(
            "A small transformer learns a task with a known answer. Every parameter must get a "
            "finite gradient, the loss must fall and the accuracy must reach the target."
        ),
        pass_means="Forward pass, backward pass and optimizer work together: a model can learn.",
        on_failure=(
            "'device-math' failed too: fix that first.",
            "'device-math' passes: run 'stress' to look for errors that only come under load.",
            "Out of memory: another process may hold the GPU. Look at 'nvidia-smi'.",
        ),
    ),
    Spec(
        id="amp",
        title="Mixed precision",
        kind="device",
        entry="torch_suite.checks.precision:run",
        checks=(
            "Under autocast, matrix products run in 16 bits and the loss stays in 32 bits. "
            "Training in mixed precision ends close to full precision. The gradient scaler skips "
            "a step whose gradients overflow, and lowers its scale."
        ),
        pass_means=(
            "Mixed-precision training is safe to use here: it learns like full precision and an "
            "overflow does not damage the weights."
        ),
        on_failure=(
            "Wrong data type: another library may have changed the autocast settings, or the "
            "PyTorch build is unusual.",
            "Only the training part fails: compare with 'device-train'. If that passes, the "
            "16-bit maths on this device is the suspect.",
            "bfloat16 needs an NVIDIA Ampere GPU or newer to be fast.",
        ),
    ),
    Spec(
        id="determinism",
        title="Same seed, same result",
        kind="device",
        entry="torch_suite.checks.determinism:run",
        checks=(
            "Two training runs with the same seed must give the same losses and weights, bit for "
            "bit. A run with another seed must differ."
        ),
        pass_means=(
            "With deterministic mode on, a run on this machine can be repeated exactly, so a "
            "changed result has a real cause."
        ),
        on_failure=(
            "On a GPU, CUBLAS_WORKSPACE_CONFIG must be ':4096:8' or ':16:8' before the first CUDA "
            "call. The suite sets it, so check that nothing overrides it.",
            "A result that changes from run to run although deterministic mode is on can mean "
            "faulty hardware. Run 'device-math' and 'stress'.",
        ),
    ),
    Spec(
        id="dataloader",
        title="Data loading",
        kind="host",
        entry="torch_suite.checks.data:run",
        checks=(
            "Worker processes deliver every sample exactly once, shuffling can be repeated, each "
            "worker has its own random numbers, shards for several ranks do not overlap, and 96 MB "
            "of batches fit through shared memory at the same time."
        ),
        pass_means=(
            "DataLoader workers start, pass data through shared memory and lose or repeat nothing."
        ),
        on_failure=(
            "'Bus error' or 'out of shared memory': /dev/shm is too small. Docker gives 64 MB by "
            "default: use '--shm-size=1g'. In Kubernetes mount an 'emptyDir' with 'medium: Memory' "
            "at /dev/shm.",
            "Workers die without a message: look for the out-of-memory killer with 'dmesg'.",
            "'Too many open files': raise 'ulimit -n'.",
        ),
    ),
    Spec(
        id="checkpoint",
        title="Checkpoint save and restore",
        kind="device",
        entry="torch_suite.checks.checkpoint:run",
        checks=(
            "Training is stopped half way, saved with model, optimizer, schedule and random state, "
            "and loaded into new objects. It must then end with exactly the weights of a run that "
            "was never stopped. A damaged file must be refused."
        ),
        pass_means="A job that is stopped and resumed on this machine gives the same model.",
        on_failure=(
            "Is the temporary folder full or read-only? Set TMPDIR to a disk with space.",
            "Resumed weights differ but 'determinism' passes: something in the checkpoint was not "
            "restored. Look at the first difference in the log.",
            "'determinism' fails too: fix that first.",
        ),
    ),
    Spec(
        id="collectives",
        title="Communication between processes",
        kind="distributed",
        entry="torch_suite.checks.distributed:run_collectives",
        checks=(
            "All-reduce, broadcast, all-gather, reduce-scatter, all-to-all, send and receive, and "
            "barrier return the right numbers on every process, for small and large tensors."
        ),
        pass_means="Processes can reach each other and what they exchange arrives intact.",
        on_failure=(
            "A time-out at the start: processes cannot reach each other. Check the firewall, "
            "MASTER_ADDR, and which network interface is used (GLOO_SOCKET_IFNAME or "
            "NCCL_SOCKET_IFNAME).",
            "On GPUs run again with NCCL_DEBUG=INFO, and compare with NCCL_P2P_DISABLE=1 and then "
            "NCCL_IB_DISABLE=1 to find the link that fails.",
            "'No space left on device' from NCCL: /dev/shm is too small, see 'dataloader'.",
            "Wrong numbers and no error point to faulty hardware on the path.",
        ),
    ),
    Spec(
        id="ddp",
        title="Distributed data parallel (DDP)",
        kind="distributed",
        entry="torch_suite.checks.distributed:run_ddp",
        checks=(
            "Gradients after a DDP backward pass equal those of one process that sees the whole "
            "batch. After several steps all processes hold the same weights as that one process, "
            "also with gradient accumulation."
        ),
        pass_means="DDP on several processes trains the same model as one process would.",
        on_failure=(
            "'collectives' fails too: fix that first.",
            "Weights differ between processes: look for a rank that uses another PyTorch version "
            "or another GPU type.",
            "It hangs: one process has probably crashed. Look at the log of every rank.",
        ),
    ),
    Spec(
        id="fsdp",
        title="Fully sharded data parallel (FSDP)",
        kind="distributed",
        entry="torch_suite.checks.distributed:run_fsdp",
        checks=(
            "With FSDP2 (fully_shard) each process holds only its share of the weights. Losses and "
            "final weights must equal those of one process without sharding."
        ),
        pass_means="Models that are split over several processes train correctly here.",
        on_failure=(
            "'collectives' fails too: fix that first. FSDP uses all-gather and reduce-scatter.",
            "Skipped: this PyTorch has no 'torch.distributed.fsdp.fully_shard'. Update PyTorch.",
        ),
    ),
    Spec(
        id="sharded-checkpoint",
        title="Sharded checkpoint save and restore",
        kind="distributed",
        entry="torch_suite.checks.distributed:run_sharded_checkpoint",
        checks=(
            "Every process saves its share of a sharded model and optimizer. New objects load it "
            "and continue training. They must end with the weights of a run that never stopped."
        ),
        pass_means="A sharded job can be stopped and resumed without a change in the result.",
        on_failure=(
            "On several nodes all processes must see the same folder: give a shared one with "
            "'--workdir'.",
            "'fsdp' fails too: fix that first.",
        ),
        quick=False,
    ),
    Spec(
        id="stress",
        title="Repeated load",
        kind="device",
        entry="torch_suite.checks.stress:run",
        checks=(
            "The same large matrix product is repeated for a fixed time (20 seconds by default). "
            "Every result must be identical to the first one, bit for bit."
        ),
        pass_means=(
            "The device gave no silent error under load for the time that you chose. Use a longer "
            "time to accept new hardware."
        ),
        on_failure=(
            "This is the sign of faulty or overheated hardware. Look at the temperature with "
            "'nvidia-smi -q -d TEMPERATURE,PERFORMANCE' and at ECC errors with "
            "'nvidia-smi -q -d ECC'.",
            "Run it alone with a longer time: 'torch-suite run stress --stress-seconds 600'.",
        ),
        quick=False,
    ),
    Spec(
        id="gpu-memory",
        title="GPU memory",
        kind="device",
        entry="torch_suite.checks.stress:run_memory",
        checks=(
            "Most of the free GPU memory is filled with several bit patterns and read back. Every "
            "byte must come back as it was written."
        ),
        pass_means="No stuck or unstable bits were found in the memory that was free.",
        on_failure=(
            "Look at 'nvidia-smi -q -d ECC,ROW_REMAPPER'. Rows that wait to be remapped need a GPU "
            "reset or a reboot.",
            "Out of memory: another process holds the GPU. Look at 'nvidia-smi'.",
        ),
        quick=False,
        needs_gpu=True,
    ),
)

BY_ID: dict[str, Spec] = {spec.id: spec for spec in SPECS}
