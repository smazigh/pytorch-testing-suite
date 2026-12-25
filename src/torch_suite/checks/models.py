"""A small transformer and a task with a known answer, shared by several tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

VOCABULARY = 16
LENGTH = 8


class Block(nn.Module):
    """One transformer block: attention and a two-layer network."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        parts = self.query_key_value(self.attention_norm(x))
        parts = parts.view(batch, length, 3, self.heads, width // self.heads)
        query, key, value = parts.permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(query, key, value)
        x = x + self.dropout(self.attention_out(mixed.transpose(1, 2).reshape(x.shape)))
        out: Tensor = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return out


class TinyTransformer(nn.Module):
    """Reads a short row of tokens and predicts one token for each position."""

    def __init__(self, width: int = 64, blocks: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        self.token = nn.Embedding(VOCABULARY, width)
        self.position = nn.Parameter(torch.randn(LENGTH, width))
        self.blocks = nn.ModuleList(Block(width, 4, dropout) for _ in range(blocks))
        self.head = nn.Linear(width, VOCABULARY)

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.token(tokens) + self.position
        for block in self.blocks:
            x = block(x)
        logits: Tensor = self.head(x)
        return logits


def reversal_batch(
    size: int, device: torch.device, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Random rows of tokens, and the same rows backwards as the right answer."""
    tokens = torch.randint(0, VOCABULARY, (size, LENGTH), generator=generator)
    return tokens.to(device), tokens.flip(1).to(device)


def token_loss(logits: Tensor, answer: Tensor) -> Tensor:
    """The mean cross entropy, always in 32 bits.

    The built-in loss is not used, because PyTorch documents that its CUDA version refuses to run
    in deterministic mode.
    """
    right = answer.unsqueeze(-1) == torch.arange(VOCABULARY, device=answer.device)
    return -(F.log_softmax(logits.float(), dim=-1) * right).sum(-1).mean()


def largest_difference(left: Tensor, right: Tensor) -> float:
    """Largest difference between two tensors, relative to the largest value on the right."""
    left, right = left.detach().cpu().double(), right.detach().cpu().double()
    if not torch.isfinite(left).all():
        return float("inf")
    scale = right.abs().max().clamp_min(1e-30)
    return ((left - right).abs().max() / scale).item()
