"""Ground-truth future motion -> the model's action representation [64, 2] = [steering, velocity].

Fixed conventions (documented in README and configs/vehicle_state_config.yaml):
  * steering = FRONT-WHEEL angle in radians, positive = left (CCW), |delta| <= action.steering_limit_rad
  * velocity = longitudinal speed in m/s, forward positive, clipped to [velocity_min, velocity_max]
  * dt       = seconds between consecutive steps; step k (1-based) is the state at t0 + k*dt
  * ego frame: x forward, y left, z up, origin at the rear axle at t0

Steering is derived from the kinematic bicycle relation  delta = atan(wheelbase * curvature),
where curvature (1/m, positive = left) comes from the dataset's egomotion.
"""
from __future__ import annotations

import numpy as np
import torch


class ActionPreprocessor:
    def __init__(self, cfg: dict):
        a = cfg["action"]
        self.horizon = int(a["horizon"])
        self.dt = float(a["dt"])
        self.steer_limit = float(a["steering_limit_rad"])
        self.v_min = float(a["velocity_min_mps"])
        self.v_max = float(a["velocity_max_mps"])
        self.default_wheelbase = float(cfg["vehicle"]["wheelbase_m"])

    # ------------------------------------------------------------------ construction from motion
    def controls_from_motion(self, speed: np.ndarray, curvature: np.ndarray,
                             wheelbase: float | None = None) -> np.ndarray:
        """speed [H] (m/s), curvature [H] (1/m, left positive) -> actions [H, 2] (rad, m/s)."""
        wb = float(wheelbase) if wheelbase else self.default_wheelbase
        steer = np.arctan(wb * np.asarray(curvature, dtype=np.float64))
        vel = np.asarray(speed, dtype=np.float64)
        return self.clip(np.stack([steer, vel], axis=-1)).astype(np.float32)

    @staticmethod
    def relative_poses(positions: np.ndarray, rotations: np.ndarray,
                       pos0: np.ndarray, rot0: np.ndarray) -> np.ndarray:
        """World-frame poses -> ego frame at t0. positions [K,3], rotations [K,3,3] -> [K,3] (x, y, yaw)."""
        rel_pos = (positions - pos0[None]) @ rot0            # == R0^T (p - p0) for each row
        rel_rot = np.einsum("ij,kil->kjl", rot0, rotations)  # R0^T R_k
        yaw = np.arctan2(rel_rot[:, 1, 0], rel_rot[:, 0, 0])
        return np.stack([rel_pos[:, 0], rel_pos[:, 1], yaw], axis=-1).astype(np.float32)

    # ------------------------------------------------------------------ limits / normalisation
    def clip(self, actions):
        if isinstance(actions, torch.Tensor):
            s = actions[..., 0].clamp(-self.steer_limit, self.steer_limit)
            v = actions[..., 1].clamp(self.v_min, self.v_max)
            return torch.stack([s, v], dim=-1)
        s = np.clip(actions[..., 0], -self.steer_limit, self.steer_limit)
        v = np.clip(actions[..., 1], self.v_min, self.v_max)
        return np.stack([s, v], axis=-1)

    def normalize(self, actions):
        """Physical -> [-1, 1] (steering / limit; velocity affinely mapped from [v_min, v_max])."""
        s = actions[..., 0] / self.steer_limit
        v = 2.0 * (actions[..., 1] - self.v_min) / (self.v_max - self.v_min) - 1.0
        return torch.stack([s, v], dim=-1) if isinstance(actions, torch.Tensor) else np.stack([s, v], axis=-1)

    def denormalize(self, actions):
        s = actions[..., 0] * self.steer_limit
        v = (actions[..., 1] + 1.0) * 0.5 * (self.v_max - self.v_min) + self.v_min
        return torch.stack([s, v], dim=-1) if isinstance(actions, torch.Tensor) else np.stack([s, v], axis=-1)

    def validate(self, actions: np.ndarray) -> bool:
        return (actions.shape == (self.horizon, 2)) and bool(np.isfinite(actions).all())
