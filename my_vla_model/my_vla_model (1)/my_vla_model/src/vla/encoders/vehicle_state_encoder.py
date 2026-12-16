"""Small MLP: normalised vehicle state [B, S] -> embedding [B, hidden]."""
from __future__ import annotations

import torch.nn as nn


class VehicleStateEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        s = cfg["state_encoder"]
        in_dim = len(cfg["vehicle_state"]["fields"])
        h, n = int(s["hidden_dim"]), int(s["num_layers"])
        layers, d = [], in_dim
        for _ in range(n):
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        self.net = nn.Sequential(*layers)
        self.out_dim = h

    def forward(self, state):
        return self.net(state)
