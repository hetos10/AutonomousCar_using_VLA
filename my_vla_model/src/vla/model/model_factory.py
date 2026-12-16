"""Builds the VLA from configuration (keeps construction separate from training logic)."""
from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from .. import PROJECT_ROOT, load_configs
from .vla_model import VLAModel


def build_model(cfg: dict) -> VLAModel:
    m = cfg["model"]
    if m["backend"] not in ("pretrained", "tiny"):
        raise ValueError(f"model.backend must be 'pretrained' or 'tiny', got {m['backend']!r}")
    if int(m["action_horizon"]) != int(cfg["action"]["horizon"]) or int(m["action_horizon"]) != int(cfg["dataset"]["horizon_steps"]):
        raise ValueError("model.action_horizon, action.horizon and dataset.horizon_steps must all match")
    if m["d_model"] % cfg["fusion"]["num_heads"] or m["d_model"] % cfg["temporal"]["num_heads"]:
        raise ValueError("d_model must be divisible by fusion.num_heads and temporal.num_heads")
    return VLAModel(cfg)


def build_from_dir(config_dir: str | Path | None = None, profile: str = "full", overrides=None) -> VLAModel:
    return build_model(load_configs(config_dir or PROJECT_ROOT / "configs", profile, overrides))


def count_parameters(model: nn.Module) -> dict:
    """Total / trainable parameter counts overall and per top-level submodule."""
    by = {n: {"total": sum(p.numel() for p in c.parameters()),
              "trainable": sum(p.numel() for p in c.parameters() if p.requires_grad)}
          for n, c in model.named_children()}
    return {"total": sum(v["total"] for v in by.values()), "trainable": sum(v["trainable"] for v in by.values()),
            "by_module": by}
