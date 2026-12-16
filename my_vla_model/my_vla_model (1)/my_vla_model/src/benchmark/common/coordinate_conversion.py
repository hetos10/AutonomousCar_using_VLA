"""Frame / unit helpers. Common benchmark frame: ego frame at t0, x forward, y left, yaw CCW (rad), metres, seconds."""
from __future__ import annotations

import numpy as np
import torch


def quat_to_yaw(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = (q_xyzw[..., i] for i in range(4))
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def world_to_ego(xy_world: np.ndarray, yaw_world: np.ndarray, xy0: np.ndarray, yaw0: float) -> np.ndarray:
    """World poses -> ego frame at the reference pose. xy [K,2], yaw [K] -> [K,3]."""
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    d = xy_world - xy0[None]
    x = c * d[:, 0] - s * d[:, 1]
    y = s * d[:, 0] + c * d[:, 1]
    yaw = np.arctan2(np.sin(yaw_world - yaw0), np.cos(yaw_world - yaw0))
    return np.stack([x, y, yaw], -1).astype(np.float32)


def resample_poses(poses: np.ndarray, src_dt: float, dst_dt: float, dst_len: int) -> np.ndarray:
    """Linear time-resample [K,3] poses (yaw unwrapped) to ``dst_len`` steps at ``dst_dt`` (step k at (k+1)*dt)."""
    k = poses.shape[0]
    t_src = (np.arange(k) + 1) * src_dt
    t_dst = (np.arange(dst_len) + 1) * dst_dt
    yaw = np.unwrap(poses[:, 2])
    cols = [np.interp(t_dst, t_src, poses[:, 0]), np.interp(t_dst, t_src, poses[:, 1]), np.interp(t_dst, t_src, yaw)]
    return np.stack(cols, -1).astype(np.float32)


def to_tensor(x, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype)
