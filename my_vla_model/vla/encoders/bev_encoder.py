"""BEV preparation. BEV is a spatial *representation*, not a pretrained encoder.

Turns the PointPillars feature map [B, C, nx', ny'] (dim2 = x forward, dim3 = y left) into a fixed grid of
tokens [B, G*G, C], optionally adding a learned embedding of every cell's ego-frame (x, y) centre so the
fusion transformer knows *where* each token is. Returns the token ego coordinates as well.

Camera->BEV lifting (BEVFusion-style, needs calibrated f-theta camera models) is NOT implemented in v1:
enabling ``bev.camera_alignment`` raises NotImplementedError instead of silently doing nothing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVEncoder(nn.Module):
    def __init__(self, cfg: dict, in_dim: int):
        super().__init__()
        b = cfg["bev"]
        if b.get("camera_alignment", False):
            raise NotImplementedError("camera->BEV alignment is not implemented in v1 (see README roadmap)")
        self.grid = int(b["token_grid"])
        self.out_dim = in_dim
        self.use_pos = bool(b.get("use_position_embedding", True))
        r = cfg["lidar"]["point_cloud_range"]
        xs = torch.linspace(r[0], r[3], self.grid + 1)
        ys = torch.linspace(r[1], r[4], self.grid + 1)
        cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
        gx, gy = torch.meshgrid(cx / max(abs(r[0]), abs(r[3])), cy / max(abs(r[1]), abs(r[4])), indexing="ij")
        self.register_buffer("cell_xy", torch.stack([gx, gy], -1).reshape(-1, 2), persistent=False)   # normalised
        self.pos = nn.Sequential(nn.Linear(2, in_dim), nn.GELU(), nn.Linear(in_dim, in_dim)) if self.use_pos else None

    def forward(self, bev: torch.Tensor) -> torch.Tensor:
        t = F.adaptive_avg_pool2d(bev, self.grid).flatten(2).transpose(1, 2)        # [B, G*G, C]
        if self.pos is not None:
            t = t + self.pos(self.cell_xy)[None]
        return t
