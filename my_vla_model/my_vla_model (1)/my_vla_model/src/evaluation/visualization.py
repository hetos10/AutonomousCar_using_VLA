"""Plots: predicted vs ground-truth controls, reconstructed paths, error distributions, training curves."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmark.common.ackermann_dynamics import rollout_poses  # noqa: E402


def plot_controls(pred, gt, out_path, dt=0.1, index=0):
    """pred [B,K,H,2] or [B,H,2], gt [B,H,2]."""
    pred = pred if pred.dim() == 4 else pred.unsqueeze(1)
    t = (np.arange(gt.shape[1]) + 1) * dt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for c, (name, unit) in enumerate([("steering", "rad"), ("velocity", "m/s")]):
        for k in range(pred.shape[1]):
            ax[c].plot(t, pred[index, k, :, c], alpha=0.6, label="prediction" if k == 0 else None)
        ax[c].plot(t, gt[index, :, c], "k--", label="ground truth")
        ax[c].set_xlabel("time [s]"); ax[c].set_ylabel(f"{name} [{unit}]"); ax[c].legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_paths(pred, gt_poses, wheelbase, out_path, dt=0.1, n=6):
    pred = pred if pred.dim() == 4 else pred.unsqueeze(1)
    n = min(n, pred.shape[0])
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.2), squeeze=False)
    for i in range(n):
        a = axes[0, i]
        wb = float(wheelbase[i]) if hasattr(wheelbase, "__len__") else float(wheelbase)
        for k in range(pred.shape[1]):
            p = rollout_poses(pred[i, k], wb, dt)
            a.plot(p[:, 1], p[:, 0], alpha=0.6)
        a.plot(gt_poses[i, :, 1], gt_poses[i, :, 0], "k--")
        a.set_xlabel("y left [m]"); a.set_aspect("equal", "datalim"); a.set_title(f"sample {i}")
    axes[0, 0].set_ylabel("x forward [m]")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_error_hist(values: dict[str, np.ndarray], out_path):
    fig, axes = plt.subplots(1, len(values), figsize=(4 * len(values), 3), squeeze=False)
    for a, (k, v) in zip(axes[0], values.items()):
        a.hist(np.asarray(v), bins=30); a.set_title(k)
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_training_curves(history_json: str | Path, out_path):
    h = json.load(open(history_json))["history"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = [r["epoch"] for r in h]
    for key in ("train/total", "val/total", "val/action_loss_prior"):
        if key in h[0]:
            ax[0].plot(ep, [r[key] for r in h], label=key)
    ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_title("loss")
    for key in ("val/steering_mae_rad", "val/velocity_mae_mps"):
        if key in h[0]:
            ax[1].plot(ep, [r[key] for r in h], label=key)
    ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title("validation error")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
