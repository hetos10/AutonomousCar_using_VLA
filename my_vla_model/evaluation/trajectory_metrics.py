"""Pose-space metrics. Controls are rolled out with the SAME Ackermann model used in the benchmark."""
from __future__ import annotations

import torch

from benchmark.common.ackermann_dynamics import rollout_poses, wrap_angle


def pose_metrics(pred_poses: torch.Tensor, gt_poses: torch.Tensor) -> dict[str, torch.Tensor]:
    """[B,H,3] each -> per-sample ADE, FDE, heading error (mean |dyaw|), final-heading error, along/cross-track endpoint error."""
    d = pred_poses[..., :2] - gt_poses[..., :2]
    dist = d.norm(dim=-1)
    dyaw = wrap_angle(pred_poses[..., 2] - gt_poses[..., 2]).abs()
    yaw_end = gt_poses[:, -1, 2]
    c, s = torch.cos(yaw_end), torch.sin(yaw_end)
    de = d[:, -1]
    return {"ade": dist.mean(1), "fde": dist[:, -1], "heading_error": dyaw.mean(1), "final_heading_error": dyaw[:, -1],
            "endpoint_longitudinal": (c * de[:, 0] + s * de[:, 1]).abs(), "endpoint_lateral": (-s * de[:, 0] + c * de[:, 1]).abs()}


def trajectory_metrics(pred_actions: torch.Tensor, gt_poses: torch.Tensor, wheelbase, dt: float) -> dict[str, torch.Tensor]:
    """pred_actions [B,K,H,2] (or [B,H,2]); gt_poses [B,H,3]. Reports first-candidate metrics + min over K."""
    if pred_actions.dim() == 3:
        pred_actions = pred_actions.unsqueeze(1)
    B, K = pred_actions.shape[:2]
    wb = torch.as_tensor(wheelbase, dtype=pred_actions.dtype)
    wb = wb.expand(B) if wb.dim() == 0 else wb
    poses = torch.stack([rollout_poses(pred_actions[:, k], wb, dt) for k in range(K)], 1)     # [B,K,H,3]
    per_k = [pose_metrics(poses[:, k], gt_poses) for k in range(K)]
    out = {k: v for k, v in per_k[0].items()}
    out["min_ade"] = torch.stack([m["ade"] for m in per_k], 1).min(1).values
    out["min_fde"] = torch.stack([m["fde"] for m in per_k], 1).min(1).values
    out["pred_poses"] = poses[:, 0]
    return out
