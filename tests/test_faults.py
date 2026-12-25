"""Every test must fail on a machine with the fault that it is made to find."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from torch_suite.catalog import BY_ID, SPECS, Spec
from torch_suite.runner import Options, run_one

FAULTS = [
    ("install", "gpu_without_driver", "the system offers 1 GPU"),
    ("device-math", "one_wrong_number", "convolution is wrong on cpu"),
    ("device-train", "optimizer_does_nothing", "the model did not learn"),
    ("amp", "overflow_is_applied", "a step with overflowing gradients"),
    ("determinism", "seed_is_ignored", "same seed, but the loss differs from step 1"),
    ("determinism", "every_seed_is_the_same", "the seed has no effect"),
    ("dataloader", "samples_are_repeated", "expected each of 1000 exactly once"),
    ("checkpoint", "random_state_is_not_restored", "the resumed run ends with other weights"),
    ("checkpoint", "optimizer_is_not_restored", "the resumed run ends with other weights"),
    ("collectives", "one_number_changes_on_the_way", "rank 1: all-reduce (sum) with 1,000,000"),
    ("ddp", "gradients_are_not_averaged", "gradients differ from those of one process"),
    ("fsdp", "one_rank_skips_its_step", "losses differ from those of one process"),
    ("sharded-checkpoint", "sharded_file_is_not_loaded", "ends with other weights"),
    ("stress", "one_bit_flips_under_load", "differs from the first one in 1 of 1,048,576"),
]


@pytest.mark.workers
@pytest.mark.parametrize(("test", "fault", "message"), FAULTS, ids=[f[1] for f in FAULTS])
def test_the_fault_is_found(
    make_spec: Callable[..., Spec], test: str, fault: str, message: str
) -> None:
    result = run_one(make_spec(f"faults:{fault}", BY_ID[test].kind), Options())
    assert result.status == "failed"
    assert message in (result.reason or ""), result.reason


def test_every_test_has_a_fault() -> None:
    # The memory test is covered in test_checks.py, because it only runs on a GPU.
    assert {fault[0] for fault in FAULTS} == {spec.id for spec in SPECS if not spec.needs_gpu}
