"""Control-sequence error metrics in physical units. pred/gt: [B, H, 2] = (steering rad, velocity m/s)."""
from __future__ import annotations

import torch


def action_metrics(pred: torch.Tensor, gt: torch.Tensor, acfg: dict | None = None) -> dict[str, float]:
    e = pred - gt
    out = {"steering_mae": e[..., 0].abs().mean().item(), "steering_rmse": e[..., 0].pow(2).mean().sqrt().item(),
           "velocity_mae": e[..., 1].abs().mean().item(), "velocity_rmse": e[..., 1].pow(2).mean().sqrt().item()}
    if acfg:   # unit-free combination: errors divided by the control range
        s_rng = float(acfg["steering_limit_rad"]) * 2
        v_rng = float(acfg["velocity_max_mps"]) - float(acfg["velocity_min_mps"])
        out["combined_error"] = 0.5 * (e[..., 0].abs().mean().item() / s_rng + e[..., 1].abs().mean().item() / v_rng)
    return out
