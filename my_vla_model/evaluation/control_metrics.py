"""Control-behaviour metrics: smoothness, acceleration, jerk, constraint violations. actions [B,H,2] physical."""
from __future__ import annotations

import torch


def control_metrics(actions: torch.Tensor, dt: float, acfg: dict, prev_speed: torch.Tensor | None = None) -> dict[str, float]:
    steer, vel = actions[..., 0], actions[..., 1]
    d_steer = (steer[:, 1:] - steer[:, :-1]) / dt
    acc = (vel[:, 1:] - vel[:, :-1]) / dt
    jerk = (acc[:, 1:] - acc[:, :-1]) / dt
    viol = ((steer.abs() > float(acfg["steering_limit_rad"]) + 1e-6) | (vel < float(acfg["velocity_min_mps"]) - 1e-6) |
            (vel > float(acfg["velocity_max_mps"]) + 1e-6))[:, :].float().mean()
    step_viol = ((acc > float(acfg["max_accel_mps2"])) | (acc < -float(acfg["max_decel_mps2"])) |
                 (d_steer.abs() > float(acfg["max_steering_rate_radps"]))).float()     # a step violates if ANY limit is exceeded
    return {"steering_smoothness": d_steer.abs().mean().item(),          # mean |d delta/dt| (rad/s), lower = smoother
            "velocity_smoothness": acc.abs().mean().item(),
            "accel_mean": acc.abs().mean().item(), "accel_max": acc.abs().max().item(),
            "jerk_mean": jerk.abs().mean().item(), "jerk_max": jerk.abs().max().item(),
            "limit_violation_rate": viol.item(), "violation_rate": step_viol.mean().item()}
