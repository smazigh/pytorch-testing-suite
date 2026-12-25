"""Repeated load and a memory check: both look for hardware that is wrong only sometimes."""

from __future__ import annotations

import time

import torch
from torch import Tensor

from torch_suite.worker import Context

PATTERNS = (0x00, 0xFF, 0xAA, 0x55)


def exact_matrices(size: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Two matrices of small whole numbers.

    Every product and every partial sum is a whole number below 2**24, which 32-bit floats hold
    exactly. The order of the additions therefore cannot change the result: any difference at all
    is an error, on any library, on any number of threads.
    """
    assert 7 * 7 * size < 2**24
    generator = torch.Generator().manual_seed(0)
    left, right = (
        torch.randint(-7, 8, (size, size), dtype=torch.int8, generator=generator).to(
            device, torch.float32
        )
        for _ in range(2)
    )
    return left, right


def agrees_with_checksum(left: Tensor, right: Tensor, product: Tensor) -> bool:
    """Check a matrix product with Freivalds' method: compare both sides times a test vector."""
    generator = torch.Generator().manual_seed(1)
    vector = torch.randint(0, 2, (left.shape[0], 1), generator=generator).double()

    def times(matrix: Tensor, column: Tensor) -> Tensor:
        # On the CPU, and in slices, because a GPU can hold larger matrices than the host.
        return torch.cat([part.cpu().double() @ column for part in matrix.split(1024)])

    return torch.equal(times(product, vector), times(left, times(right, vector)))


def run(context: Context) -> None:
    size = 1024
    if context.device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(context.device)
        size = 16384 if free > 8e9 else 4096
    left, right = exact_matrices(size, context.device)
    expected = left @ right
    context.expect(
        agrees_with_checksum(left, right, expected),
        f"the first product of two {size} x {size} matrices is exactly right",
        f"the first product of two {size} x {size} matrices is wrong",
    )

    speeds: list[float] = []
    started = time.monotonic()
    while (elapsed := time.monotonic() - started) < context.stress_seconds:
        before = time.monotonic()
        product = left @ right
        same = torch.equal(product, expected)
        speeds.append(2 * size**3 / (time.monotonic() - before) / 1e9)
        if not same:
            wrong = int((product != expected).sum())
            context.fail(
                f"product number {len(speeds)} differs from the first one in {wrong} of "
                f"{size * size:,} values, {elapsed:.0f} seconds after the start"
            )
    context.expect(
        len(speeds) > 0,
        f"{len(speeds)} more products in {context.stress_seconds:g} seconds are all identical to "
        "the first",
        "no product was finished in the time given",
    )
    context.measure("average speed", sum(speeds) / len(speeds), "GFLOP/s")
    quarter = max(1, len(speeds) // 4)
    start, end = sum(speeds[:quarter]) / quarter, sum(speeds[-quarter:]) / quarter
    context.measure("speed at the end compared with the start", 100 * end / start, "%")


def find_bad_bytes(device: torch.device, total_bytes: int, chunk_bytes: int) -> tuple[int, int]:
    """Fill memory with patterns and read it back. Return bytes tested and bytes that changed."""
    chunks: list[Tensor] = []
    for _ in range(max(1, total_bytes // chunk_bytes)):
        chunks.append(torch.empty(chunk_bytes, dtype=torch.uint8, device=device))
    bad = 0
    for pattern in PATTERNS:
        # Write everything first and read afterwards: a write must not disturb its neighbours.
        for chunk in chunks:
            chunk.fill_(pattern)
        for chunk in chunks:
            bad += int((chunk != pattern).sum())
    return sum(chunk.numel() for chunk in chunks), bad


def run_memory(context: Context) -> None:
    if context.device.type != "cuda":
        context.skip("needs an NVIDIA GPU")
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(context.device)
    # Comparing needs room for one more chunk, and other programs may ask for a little too.
    chunk = min(2**30, free // 16)
    tested, bad = find_bad_bytes(context.device, int(free * 0.8), chunk)
    context.expect(
        bad == 0,
        f"{tested / 1e9:.1f} of {total / 1e9:.1f} GB held {len(PATTERNS)} patterns without a "
        "changed byte",
        f"{bad} bytes changed in {tested / 1e9:.1f} GB of GPU memory",
    )
