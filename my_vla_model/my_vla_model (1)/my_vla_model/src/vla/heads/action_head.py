"""Final action head: per-step features [B, H, d] -> [B, H, 2] = [steering, velocity].

The head works in NORMALISED space (tanh, range [-1, 1]); ``denormalize`` maps to physical units and
``clip_to_limits`` enforces the configured control limits. Predictions are never sent straight to a
vehicle: Module 3 owns command validation and safety filtering.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..data.action_preprocessor import ActionPreprocessor


class ActionHead(nn.Module):
    def __init__(self, d_model: int, cfg: dict):
        super().__init__()
        self.horizon = int(cfg["model"]["action_horizon"])
        self.action_dim = int(cfg["model"]["action_dim"])
        self.net = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.action_dim))
        self.proc = ActionPreprocessor(cfg)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out = torch.tanh(self.net(features))
        self.validate_shape(out)
        return out

    def validate_shape(self, x: torch.Tensor) -> None:
        if x.shape[-2:] != (self.horizon, self.action_dim):
            raise ValueError(f"action output must end with [{self.horizon}, {self.action_dim}], got {tuple(x.shape)}")

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.proc.denormalize(x)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.proc.normalize(x)

    def clip_to_limits(self, physical: torch.Tensor) -> torch.Tensor:
        return self.proc.clip(physical)
