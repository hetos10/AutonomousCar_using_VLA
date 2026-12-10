"""Vehicle-state vector: extraction, missing-value handling, normalisation."""
from __future__ import annotations

import numpy as np
import torch


class VehicleStatePreprocessor:
    def __init__(self, cfg: dict):
        v = cfg["vehicle_state"]
        self.fields = list(v["fields"])
        self.mean = np.asarray(v["mean"], np.float32)
        self.std = np.asarray(v["std"], np.float32)
        self.fill = float(v.get("fill_missing", 0.0))
        self.clip_sigma = float(v.get("clip_sigma", 6.0))
        if not (len(self.fields) == len(self.mean) == len(self.std)):
            raise ValueError("vehicle_state fields/mean/std lengths differ")

    @property
    def dim(self) -> int:
        return len(self.fields)

    def from_dict(self, values: dict) -> np.ndarray:
        """Build the raw vector in field order; absent/NaN entries become ``fill_missing``."""
        out = np.full(self.dim, self.fill, np.float32)
        for i, name in enumerate(self.fields):
            v = values.get(name)
            if v is not None and np.isfinite(v):
                out[i] = float(v)
        return out

    def normalize(self, raw: np.ndarray) -> torch.Tensor:
        raw = np.where(np.isfinite(raw), raw, self.fill).astype(np.float32)
        z = (raw - self.mean) / self.std
        return torch.from_numpy(np.clip(z, -self.clip_sigma, self.clip_sigma).astype(np.float32))

    def denormalize(self, z):
        return z * torch.as_tensor(self.std) + torch.as_tensor(self.mean)

    __call__ = normalize
