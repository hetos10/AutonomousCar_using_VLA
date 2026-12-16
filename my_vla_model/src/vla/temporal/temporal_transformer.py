"""GPT-style temporal action transformer (separate and much smaller than GPT-2 Medium).

Sequence = [ N_ctx fused context tokens ] + [ H future-step query tokens ]
Attention mask:
  * context tokens attend to all context tokens (bidirectional) and never to future queries;
  * future token k attends to ALL context tokens and causally to future tokens <= k  (GPT-style).
Output: future-step features [B, H, d_model] and updated context tokens [B, N_ctx, d_model].
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .positional_encoding import build_positional_encoding


def build_temporal_mask(n_ctx: int, horizon: int, device=None) -> torch.Tensor:
    """Bool [L, L], True = blocked (PyTorch convention)."""
    L = n_ctx + horizon
    blocked = torch.zeros(L, L, dtype=torch.bool, device=device)
    blocked[:n_ctx, n_ctx:] = True                                           # context cannot see the future queries
    blocked[n_ctx:, n_ctx:] = torch.triu(torch.ones(horizon, horizon, dtype=torch.bool, device=device), diagonal=1)
    return blocked


class TemporalTransformer(nn.Module):
    def __init__(self, d_model: int, tcfg: dict, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.pos = build_positional_encoding(tcfg.get("positional_encoding", "learned"), d_model, max_len=horizon)
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, int(tcfg["num_heads"]), int(tcfg["ff_mult"]) * d_model,
                                           dropout=float(tcfg["dropout"]), activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, int(tcfg["num_layers"]), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, n_ctx, _ = ctx.shape
        fut = self.query.expand(B, self.horizon, -1) + self.pos(self.horizon)
        mask = build_temporal_mask(n_ctx, self.horizon, ctx.device)
        h = self.norm(self.encoder(torch.cat([ctx, fut], 1), mask=mask))
        return h[:, n_ctx:], h[:, :n_ctx]
