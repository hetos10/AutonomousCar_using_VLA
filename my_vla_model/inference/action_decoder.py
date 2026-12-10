"""Model output -> the agreed steering-angle / longitudinal-velocity representation (physical units)."""
from __future__ import annotations

import numpy as np
import torch


class ActionDecoder:
    def __init__(self, cfg: dict):
        a = cfg["action"]
        self.dt, self.horizon = float(a["dt"]), int(a["horizon"])

    def decode(self, candidates: torch.Tensor, selection: str = "median") -> dict:
        """candidates [K, H, 2] (rad, m/s) -> dict with all candidates and one selected sequence."""
        c = candidates.detach().float().cpu().numpy()
        idx = self.select(c, selection)
        sel = c.mean(0) if selection == "mean" else c[idx]
        return {"steering_angle_rad": sel[:, 0], "velocity_mps": sel[:, 1],
                "time_offsets_s": (np.arange(self.horizon) + 1) * self.dt,
                "selected_index": idx, "candidates": c, "units": {"steering": "rad (front wheel, +left)", "velocity": "m/s"},
                "note": "raw model output - must pass Module 3 validation / safety filtering before actuation"}

    @staticmethod
    def select(c: np.ndarray, selection: str) -> int:
        if selection == "first" or len(c) == 1:
            return 0
        if selection in ("median", "mean"):          # candidate closest to the candidate mean (medoid-like)
            return int(np.argmin(((c - c.mean(0, keepdims=True)) ** 2).sum((1, 2))))
        raise ValueError(f"unknown selection {selection!r}")
