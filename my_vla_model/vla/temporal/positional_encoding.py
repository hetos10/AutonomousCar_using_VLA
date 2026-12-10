"""Positional embeddings that let the temporal transformer tell future prediction steps apart."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, length: int) -> torch.Tensor:        # -> [1, length, d_model]
        return self.pe[:length].unsqueeze(0)


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

    def forward(self, length: int) -> torch.Tensor:
        return self.emb[:length].unsqueeze(0)


def build_positional_encoding(kind: str, d_model: int, max_len: int = 512) -> nn.Module:
    return {"learned": LearnedPositionalEncoding, "sinusoidal": SinusoidalPositionalEncoding}[kind](d_model, max_len)
