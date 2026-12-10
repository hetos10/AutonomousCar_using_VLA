"""Glue between fusion and the CVAE / action head: runs the temporal transformer and builds the pooled
conditioning vector c used by the CVAE recognition network and conditional prior."""
from __future__ import annotations

import torch
import torch.nn as nn

from .temporal_transformer import TemporalTransformer


class ActionSequenceModel(nn.Module):
    def __init__(self, d_model: int, tcfg: dict, horizon: int, with_cond: bool = True):
        super().__init__()
        self.transformer = TemporalTransformer(d_model, tcfg, horizon)
        self.cond_norm = nn.LayerNorm(d_model) if with_cond else None      # only the CVAE needs c

    def forward(self, ctx: torch.Tensor) -> dict[str, torch.Tensor | None]:
        future, ctx_out = self.transformer(ctx)
        cond = None if self.cond_norm is None else self.cond_norm(future.mean(1) + ctx_out.mean(1))   # c: [B, d_model]
        return {"future": future, "cond": cond}
