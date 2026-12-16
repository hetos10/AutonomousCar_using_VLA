"""Kinematic bicycle (Ackermann) rollout, shared by evaluation and the Alpamayo benchmark.

State is the REAR-AXLE pose (x, y, yaw) in the ego frame at t0 (starts at the origin, yaw 0).
For step k with front-wheel steering delta_k and speed v_k:
    x   += v_k cos(yaw) dt
    y   += v_k sin(yaw) dt
    yaw += v_k / L * tan(delta_k) dt          (L = wheelbase)
Position uses the heading BEFORE the update (explicit Euler). The same function, wheelbase and dt must be
used for every model that is compared.
"""
from __future__ import annotations

import torch


def rollout_poses(actions: torch.Tensor, wheelbase: float | torch.Tensor, dt: float) -> torch.Tensor:
    """actions [..., H, 2] = (steering rad, speed m/s) -> poses [..., H, 3] = (x, y, yaw)."""
    delta, v = actions[..., 0], actions[..., 1]
    L = torch.as_tensor(wheelbase, dtype=actions.dtype, device=actions.device)
    if L.dim() == 1:                                   # per-sample wheelbase [B] -> [B, 1]
        L = L.unsqueeze(-1)
    yaw_rate = v / L * torch.tan(delta)
    yaw = torch.cumsum(yaw_rate * dt, dim=-1)
    yaw_prev = torch.cat([torch.zeros_like(yaw[..., :1]), yaw[..., :-1]], dim=-1)
    x = torch.cumsum(v * torch.cos(yaw_prev) * dt, dim=-1)
    y = torch.cumsum(v * torch.sin(yaw_prev) * dt, dim=-1)
    return torch.stack([x, y, yaw], dim=-1)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))
