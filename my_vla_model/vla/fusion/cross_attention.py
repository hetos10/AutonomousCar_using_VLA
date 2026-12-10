"""Pre-norm cross-attention block: queries attend to a key/value set (optionally masked), then an FFN."""
from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_mult: int = 4, dropout: float = 0.0, self_attn: bool = False):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.self_attn = None
        if self_attn:
            self.norm_s = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_f = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_mult * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """kv_pad_mask: [B, Lkv] bool, True = this key is PADDING (ignored)."""
        h, kvn = self.norm_q(q), self.norm_kv(kv)
        q = q + self.drop(self.attn(h, kvn, kvn, key_padding_mask=kv_pad_mask, need_weights=False)[0])
        if self.self_attn is not None:
            s = self.norm_s(q)
            q = q + self.drop(self.self_attn(s, s, s, need_weights=False)[0])
        return q + self.drop(self.ff(self.norm_f(q)))
