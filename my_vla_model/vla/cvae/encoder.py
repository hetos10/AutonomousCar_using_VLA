"""CVAE recognition network q(z | c, A). TRAINING ONLY - it sees the ground-truth future actions A."""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int) -> nn.Sequential:
    mods, d = [], in_dim
    for _ in range(max(1, layers) - 1):
        mods += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class RecognitionNetwork(nn.Module):
    def __init__(self, d_model: int, horizon: int, action_dim: int, ccfg: dict):
        super().__init__()
        h, z = int(ccfg["hidden_dim"]), int(ccfg["latent_dim"])
        self.action_embed = nn.Sequential(nn.Linear(horizon * action_dim, h), nn.GELU())
        self.net = mlp(d_model + h, h, 2 * z, int(ccfg["recognition"]["num_layers"]))
        self.clamp = tuple(ccfg["logvar_clamp"])

    def forward(self, cond: torch.Tensor, actions_norm: torch.Tensor):
        a = self.action_embed(actions_norm.flatten(1))
        mu, logvar = self.net(torch.cat([cond, a], -1)).chunk(2, -1)
        return mu, logvar.clamp(*self.clamp)
