"""LR schedules: linear warm-up + cosine decay (stepped per optimiser step) or reduce-on-plateau (per epoch)."""
from __future__ import annotations

import math

import torch


def build_scheduler(optimizer, scfg: dict, total_steps: int):
    name = scfg.get("name", "cosine")
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=float(scfg.get("plateau_factor", 0.5)),
            patience=int(scfg.get("plateau_patience", 2)))
    if name != "cosine":
        raise ValueError(f"unknown scheduler {name!r}")
    warm, floor = int(scfg.get("warmup_steps", 0)), float(scfg.get("min_lr_ratio", 0.0))
    total_steps = max(total_steps, warm + 1)

    def lam(step: int) -> float:
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total_steps - warm)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lam)


def steps_per_scheduler(name: str) -> str:
    return "epoch" if name == "plateau" else "step"
