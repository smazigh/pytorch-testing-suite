"""Parts of the tests that can be tried without starting processes."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
import torch
from torch import Tensor

from torch_suite.checks import install, stress
from torch_suite.checks.models import VOCABULARY, largest_difference, token_loss

CPU = torch.device("cpu")


def test_gpus_are_counted_from_device_files(tmp_path: Path) -> None:
    for name in ("nvidia0", "nvidia1", "nvidia10", "nvidiactl", "nvidia-uvm", "null"):
        (tmp_path / name).touch()
    assert install.granted_gpus(tmp_path) == 3
    with mock.patch.object(install.os, "access", return_value=False):
        assert install.granted_gpus(tmp_path) == 0
    assert install.granted_gpus(tmp_path / "missing") == 0


@pytest.mark.parametrize(
    ("setting", "granted", "expected"),
    [
        (None, 8, 8),
        ("0,1", 8, 2),
        ("0,-1,2", 8, 1),
        ("", 8, 0),
        ("-1", 8, 0),
        ("NoDevFiles", 8, 0),
        ("0,1,2,3", 2, 2),
        ("GPU-1a2b", 8, 1),
    ],
)
def test_cuda_visible_devices(setting: str | None, granted: int, expected: int) -> None:
    assert install.visible_limit(setting, granted) == expected


def test_difference_is_relative_and_sees_nan() -> None:
    assert largest_difference(torch.tensor([100.0, 1.0]), torch.tensor([100.0, 2.0])) == 0.01
    assert largest_difference(torch.tensor([float("nan")]), torch.ones(1)) == float("inf")


def test_our_loss_equals_the_built_in_one() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 8, VOCABULARY, requires_grad=True)
    answer = torch.randint(0, VOCABULARY, (4, 8))
    ours = token_loss(logits, answer)
    built_in = torch.nn.functional.cross_entropy(logits.reshape(-1, VOCABULARY), answer.reshape(-1))
    assert torch.allclose(ours, built_in)
    assert torch.allclose(
        torch.autograd.grad(ours, logits)[0], torch.autograd.grad(built_in, logits)[0], atol=1e-7
    )


def test_checksum_finds_a_wrong_product() -> None:
    left, right = stress.exact_matrices(64, CPU)
    product = left @ right
    assert stress.agrees_with_checksum(left, right, product)
    # The test vector has zeros, so an error must show in at least one of two neighbours.
    product[3] += 1
    assert not stress.agrees_with_checksum(left, right, product)


def test_memory_test_accepts_good_memory() -> None:
    assert stress.find_bad_bytes(CPU, 8 * 2**20, 2**20) == (8 * 2**20, 0)


def test_memory_test_finds_a_stuck_bit() -> None:
    real = Tensor.fill_

    def stuck(self: Tensor, value: int) -> Tensor:
        """Bit 0 of one byte always reads as 1."""
        real(self, value)
        self[17] |= 1
        return self

    with mock.patch.object(Tensor, "fill_", stuck):
        tested, bad = stress.find_bad_bytes(CPU, 4 * 2**20, 2**20)
    # Two of the four patterns have a 0 in that bit, in each of the four chunks.
    assert (tested, bad) == (4 * 2**20, 8)
