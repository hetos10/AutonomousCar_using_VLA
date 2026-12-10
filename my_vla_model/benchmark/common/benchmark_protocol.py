"""The shared evaluation protocol. Both models are scored with exactly these definitions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class BenchmarkProtocol:
    horizon_steps: int = 64
    dt: float = 0.1                                   # 6.4 s horizon
    frame: str = "ego frame at t0 (rear axle): x forward, y left, yaw CCW; metres, radians"
    wheelbase_m: float = 2.9                          # used to roll OUR controls out; per-sample value preferred
    dynamics: str = "kinematic bicycle, explicit Euler, see benchmark/common/ackermann_dynamics.py"
    ground_truth: str = "future ego poses from dataset egomotion (NOT a rollout of GT controls)"
    observation: dict = field(default_factory=lambda: {
        "cameras": "same clip/t0; each model uses its own camera set and preprocessing",
        "history": "same t0 for both models",
        "instruction": "same text instruction (derived intent in this repo; see README caveat)"})
    metrics: tuple = ("ADE", "FDE", "heading_error", "latency_ms", "gpu_peak_mem_mb")
    timing: str = ("model-only latency measured after warm-up with cuda synchronisation; preprocessing timed "
                   "separately; batch size 1")
    candidates: str = "ADE/FDE use the first candidate; minADE/minFDE over K candidates reported separately for CVAE"

    def to_dict(self) -> dict:
        return asdict(self)
