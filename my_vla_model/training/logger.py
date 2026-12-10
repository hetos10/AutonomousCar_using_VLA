"""Training logger: console + JSONL (+ optional TensorBoard). Tracks losses, KL, lr, GPU memory, durations."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import torch

log = logging.getLogger("vla.train")


class TrainingLogger:
    def __init__(self, log_dir: str | Path, use_tensorboard: bool = False, run_name: str | None = None):
        self.dir = Path(log_dir) / (run_name or time.strftime("run_%Y%m%d_%H%M%S"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = open(self.dir / "metrics.jsonl", "a")
        self.t0 = time.time()
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.dir / "tb"))
            except Exception as e:                       # tensorboard is optional
                log.warning("TensorBoard unavailable (%s); logging to JSONL only", e)

    @staticmethod
    def gpu_memory_mb() -> float | None:
        return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None

    def log(self, step: int, metrics: dict, prefix: str = "") -> None:
        flat = {f"{prefix}{k}": float(v) for k, v in metrics.items() if v is not None}
        rec = {"step": step, "time_s": round(time.time() - self.t0, 2), **flat}
        mem = self.gpu_memory_mb()
        if mem is not None:
            rec["gpu_mem_mb"] = round(mem, 1)
        self.jsonl.write(json.dumps(rec) + "\n")
        self.jsonl.flush()
        if self.writer is not None:
            for k, v in flat.items():
                self.writer.add_scalar(k, v, step)

    def save_json(self, name: str, obj) -> None:
        with open(self.dir / name, "w") as f:
            json.dump(obj, f, indent=2, default=str)

    def close(self) -> None:
        self.jsonl.close()
        if self.writer is not None:
            self.writer.close()
