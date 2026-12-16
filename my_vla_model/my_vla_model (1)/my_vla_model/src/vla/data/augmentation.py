"""Training-time augmentation. Inputs only - action labels are never touched.

No horizontal flips on purpose: a faithful flip needs mirrored LiDAR, negated steering AND a
left<->right swapped instruction; that is easy to get subtly wrong, so it is left out of v1.
"""
from __future__ import annotations

import numpy as np
import torch


class Augmentation:
    def __init__(self, cfg: dict):
        a = (cfg.get("dataset", {}) or {}).get("augmentation", {}) or {}
        self.enabled = bool(a.get("enabled", False))
        self.brightness = float(a.get("brightness", 0.0))
        self.contrast = float(a.get("contrast", 0.0))
        self.noise_std = float(a.get("noise_std", 0.0))
        self.drop = float(a.get("lidar_point_drop", 0.0))
        self.jitter = float(a.get("lidar_jitter_m", 0.0))
        md = a.get("modality_dropout", {}) or {}
        self.p_image = float(md.get("image", 0.0))
        self.p_lidar = float(md.get("lidar", 0.0))
        self.p_text = float(md.get("text", 0.0))

    def image(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """x float [T, Ncam, 3, H, W] in [0, 1]. One photometric draw per sample (consistent across frames)."""
        if not self.enabled:
            return x
        x = x * (1.0 + rng.uniform(-self.brightness, self.brightness))
        m = x.mean()
        x = (x - m) * (1.0 + rng.uniform(-self.contrast, self.contrast)) + m
        if self.noise_std > 0:
            g = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
            x = x + torch.randn(x.shape, generator=g) * self.noise_std
        return x.clamp(0.0, 1.0)

    def points(self, pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.enabled or len(pts) == 0:
            return pts
        keep = rng.random(len(pts)) >= rng.uniform(0.0, self.drop)
        pts = pts[keep].copy()
        if self.jitter > 0:
            pts[:, :3] += rng.normal(0.0, self.jitter, size=(len(pts), 3)).astype(np.float32)
        return pts

    def modality_flags(self, rng: np.random.Generator) -> dict[str, bool]:
        if not self.enabled:
            return {"image": False, "lidar": False, "text": False}
        return {"image": rng.random() < self.p_image, "lidar": rng.random() < self.p_lidar,
                "text": rng.random() < self.p_text}
