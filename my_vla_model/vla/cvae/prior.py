"""Conditional prior p(z | c): estimated from the observation context only (used at inference)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import mlp


class ConditionalPrior(nn.Module):
    def __init__(self, d_model: int, ccfg: dict):
        super().__init__()
        self.net = mlp(d_model, int(ccfg["hidden_dim"]), 2 * int(ccfg["latent_dim"]), int(ccfg["prior"]["num_layers"]))
        self.clamp = tuple(ccfg["logvar_clamp"])

    def forward(self, cond: torch.Tensor):
        mu, logvar = self.net(cond).chunk(2, -1)
        return mu, logvar.clamp(*self.clamp)
