"""Cross-attention multimodal fusion.

Per layer (residual, pre-norm):
  1. vision <- attends BEV/LiDAR      (camera tokens pick up geometry / obstacles)
  2. bev    <- attends vision         (LiDAR cells pick up appearance)
  3. vision, bev <- attend language   (instruction conditions both perception streams)
After the layers, ``num_context_queries`` learned query tokens (initialised with the vehicle-state token)
gather everything via two more cross-attention blocks over [vision, bev, language, state].

Output: context tokens [B, Nq, d_model] and a pooled context vector [B, d_model].
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .cross_attention import CrossAttentionBlock


class MultimodalFusion(nn.Module):
    def __init__(self, d_model: int, fcfg: dict):
        super().__init__()
        h, ff, dr = int(fcfg["num_heads"]), int(fcfg["ff_mult"]), float(fcfg["dropout"])
        L = int(fcfg["num_layers"])
        self.v_from_b = nn.ModuleList([CrossAttentionBlock(d_model, h, ff, dr) for _ in range(L)])
        self.b_from_v = nn.ModuleList([CrossAttentionBlock(d_model, h, ff, dr) for _ in range(L)])
        self.v_from_l = nn.ModuleList([CrossAttentionBlock(d_model, h, ff, dr) for _ in range(L)])
        self.b_from_l = nn.ModuleList([CrossAttentionBlock(d_model, h, ff, dr) for _ in range(L)])
        nq = int(fcfg["num_context_queries"])
        self.queries = nn.Parameter(torch.randn(nq, d_model) * 0.02)
        self.gather = nn.ModuleList([CrossAttentionBlock(d_model, h, ff, dr, self_attn=True) for _ in range(2)])
        self.out_norm = nn.LayerNorm(d_model)
        self.num_queries = nq

    def forward(self, tok: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        v, b, l, s = tok["vision"], tok["bev"], tok["language"], tok["state"]
        pad = ~tok["language_mask"]                                    # True = padding
        for vb, bv, vl, bl in zip(self.v_from_b, self.b_from_v, self.v_from_l, self.b_from_l):
            v_new = vb(v, b)
            b_new = bv(b, v)
            v, b = v_new, b_new
            v = vl(v, l, pad)
            b = bl(b, l, pad)
        B = v.shape[0]
        q = self.queries[None].expand(B, -1, -1) + s                   # state token conditions every query
        kv = torch.cat([v, b, l, s], 1)
        kv_pad = torch.cat([v.new_zeros(B, v.shape[1] + b.shape[1], dtype=torch.bool), pad,
                            v.new_zeros(B, 1, dtype=torch.bool)], 1)
        for g in self.gather:
            q = g(q, kv, kv_pad)
        ctx = self.out_norm(q)
        return ctx, ctx.mean(1)
