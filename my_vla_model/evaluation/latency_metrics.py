"""Latency + GPU-memory measurement (cuda-synchronised, warm-up excluded)."""
from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from typing import Callable

import torch


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def timer(device="cpu"):
    box = {}
    _sync(device)
    t0 = time.perf_counter()
    yield box
    _sync(device)
    box["ms"] = (time.perf_counter() - t0) * 1000


def measure(fn: Callable[[], object], device="cpu", warmup: int = 5, iters: int = 30) -> dict[str, float | None]:
    dev = torch.device(device)
    for _ in range(warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for _ in range(iters):
        with timer(dev) as t:
            fn()
        times.append(t["ms"])
    srt = sorted(times)
    return {"mean_ms": statistics.fmean(times), "median_ms": statistics.median(times),
            "p95_ms": srt[min(len(srt) - 1, int(0.95 * len(srt)))], "min_ms": srt[0], "max_ms": srt[-1],
            "gpu_peak_mem_mb": torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None,
            "iters": iters}
