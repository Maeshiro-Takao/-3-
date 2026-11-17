"""Embedding + MLP → log(strength)"""
from __future__ import annotations

import torch
import torch.nn as nn


ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class RaceStrengthMLP(nn.Module):
    """
    各艇: cat embeddings + numeric → MLP → log(strength) 1値
    """

    def __init__(
        self,
        vocab_sizes: list[int],
        n_num: int,
        emb_dim: int = 8,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32]
        act_cls = ACTIVATIONS[activation]

        self.embeddings = nn.ModuleList(
            [nn.Embedding(v, emb_dim, padding_idx=0) for v in vocab_sizes]
        )
        in_dim = emb_dim * len(vocab_sizes) + n_num

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), act_cls(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, cat: torch.Tensor, num: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        cat:  (B, N, C)
        num:  (B, N, F)
        mask: (B, N)
        return log_strength (B, N)
        """
        emb = [e(cat[..., i]) for i, e in enumerate(self.embeddings)]
        x = torch.cat(emb + [num], dim=-1)
        z = self.mlp(x).squeeze(-1)
        return z.masked_fill(~mask, 0.0)
