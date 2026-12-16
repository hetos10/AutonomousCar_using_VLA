"""Inference settings."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InferenceConfig:
    checkpoint: str = "checkpoints/best.pt"
    device: str = "auto"                 # auto | cpu | cuda
    precision: str = "fp32"              # fp32 | bf16 | fp16
    batch_size: int = 1
    num_candidates: int = 6              # CVAE candidates (ignored by the deterministic model)
    candidate_mode: str = "prior"        # prior | prior_mean
    selection: str = "median"            # first | median | mean  - how to pick one sequence from the candidates
    prediction_hz: float = 10.0          # how often the caller intends to query the model
    seed: int | None = None
    profile_override: str | None = None  # force a config profile instead of the one stored in the checkpoint
