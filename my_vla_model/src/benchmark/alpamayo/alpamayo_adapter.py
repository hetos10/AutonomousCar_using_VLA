"""Alpamayo predicts future POSES; convert them to the common [H, 3] (x, y, yaw) ego-frame representation.

ASSUMPTIONS to verify with a real run: xyz/rot are expressed in the ego frame at t0 (x forward, y left) and
have a time spacing ``src_dt`` (default 0.1 s). If the number of steps differs from the protocol horizon the
trajectory is time-resampled linearly.
"""
from __future__ import annotations

import numpy as np
import torch

from benchmark.common.coordinate_conversion import resample_poses


def _squeeze_to(a: np.ndarray, trailing: tuple[int, ...]) -> np.ndarray:
    while a.ndim > len(trailing) + 1:           # drop leading batch / set / sample dims (index 0)
        a = a[0]
    return a


def to_common_poses(xyz, rot, horizon: int = 64, dt: float = 0.1, src_dt: float = 0.1) -> np.ndarray:
    xyz = xyz.detach().float().cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz, np.float32)
    rot = rot.detach().float().cpu().numpy() if isinstance(rot, torch.Tensor) else np.asarray(rot, np.float32)
    xyz = _squeeze_to(xyz, (3,))                # [K, 3]
    if rot.shape[-2:] == (3, 3):
        rot = _squeeze_to(rot, (3, 3))
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    else:                                        # already yaw [K] / [K,1]
        yaw = _squeeze_to(rot.reshape(*rot.shape[:-1], -1) if rot.ndim > 1 else rot, ())
        yaw = yaw.reshape(-1)
    poses = np.stack([xyz[:, 0], xyz[:, 1], yaw[: len(xyz)]], -1).astype(np.float32)
    if len(poses) != horizon or abs(src_dt - dt) > 1e-9:
        poses = resample_poses(poses, src_dt, dt, horizon)
    return poses
