"""Conditional decoder p(A | c, z): turns per-step temporal features + latent z into per-step decoder features.

The temporal transformer features [B, H, d] already encode the observation context; z is injected at every
step through concatenation + MLP with a residual path, so z=0 degrades gracefully to the deterministic model.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConditionalDecoder(nn.Module):
    def __init__(self, d_model: int, ccfg: dict):
        super().__init__()
        z, h = int(ccfg["latent_dim"]), int(ccfg["hidden_dim"])
        self.z_proj = nn.Linear(z, d_model)
        layers, d = [], 2 * d_model
        for _ in range(max(1, int(ccfg["decoder"]["num_layers"])) - 1):
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        layers.append(nn.Linear(d, d_model))
        self.net = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, future: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        zb = self.z_proj(z).unsqueeze(1).expand(-1, future.shape[1], -1)
        return self.norm(future + self.net(torch.cat([future, zb], -1)))
