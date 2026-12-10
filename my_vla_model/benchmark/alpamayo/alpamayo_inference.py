"""Run Alpamayo 2 Edge on matched samples; record poses, latency, memory."""
from __future__ import annotations

import time

import numpy as np
import torch

from .alpamayo_adapter import to_common_poses
from .alpamayo_preprocessor import load_alpamayo_observation, prepare_inputs


def run_alpamayo(model, rows: list[dict], horizon: int, dt: float, device: str = "cuda", seed: int = 0,
                 diffusion_steps: int = 10, instructions: dict | None = None, instruction_key: str | None = None,
                 warmup: int = 1) -> dict:
    """rows: [{sample_id, clip_id, t0_us}]. Returns {"poses": {sample_id: [H,3]}, "latency_ms": [...], ...}."""
    out = {"poses": {}, "latency_ms": [], "preprocessing_ms": [], "instruction_injected": False,
           "config": {"model": "nvidia/Alpamayo2-Edge", "diffusion_steps": diffusion_steps, "seed": seed,
                      "num_traj_sets": 1, "num_traj_samples": 1}}
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        data, inj = load_alpamayo_observation(r["clip_id"], r["t0_us"], (instructions or {}).get(r["sample_id"]), instruction_key)
        prepared = prepare_inputs(data, model, device)
        pre_ms = (time.perf_counter() - t0) * 1000
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        with torch.inference_mode():
            xyz, rot, _, _ = model.sample_trajectories_from_data(
                prepared, num_traj_sets=1, num_traj_samples=1, max_generation_length=256,
                diffusion_kwargs={"inference_step": diffusion_steps})
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t1) * 1000
        out["instruction_injected"] |= inj
        out["poses"][r["sample_id"]] = to_common_poses(xyz, rot, horizon, dt)
        if i >= warmup:                                   # first call(s) include compilation / cache warm-up
            out["latency_ms"].append(ms)
        out["preprocessing_ms"].append(pre_ms)
    out["gpu_peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None
    return out
