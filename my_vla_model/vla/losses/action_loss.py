"""Regression loss on normalised action sequences, with separately measurable steering / velocity terms."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def action_loss(pred: torch.Tensor, target: torch.Tensor, lcfg: dict) -> dict[str, torch.Tensor]:
    """pred, target: [B, H, 2] normalised. Returns total / steering / velocity (+ optional smoothness)."""
    kind, delta = lcfg.get("kind", "huber"), float(lcfg.get("huber_delta", 1.0))

    def per_channel(p, t):
        if kind == "huber":
            return F.smooth_l1_loss(p, t, beta=delta)
        if kind == "l1":
            return F.l1_loss(p, t)
        if kind == "mse":
            return F.mse_loss(p, t)
        raise ValueError(f"unknown loss kind {kind!r}")

    steer = per_channel(pred[..., 0], target[..., 0])
    vel = per_channel(pred[..., 1], target[..., 1])
    total = float(lcfg.get("steering_weight", 1.0)) * steer + float(lcfg.get("velocity_weight", 1.0)) * vel
    out = {"steering": steer, "velocity": vel}
    sw = float(lcfg.get("smoothness_weight", 0.0))
    if sw > 0:
        smooth = (pred[:, 1:] - pred[:, :-1]).abs().mean()
        total = total + sw * smooth
        out["smoothness"] = smooth
    out["total"] = total
    return out
