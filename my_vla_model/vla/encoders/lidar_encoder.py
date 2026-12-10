"""PointPillars feature extractor (Lang et al., CVPR 2019) in plain PyTorch - no custom CUDA ops.

pillars [B,P,N,4], coords [B,P,2], num_points [B,P]
  -> Pillar Feature Net (PointNet-style: Linear+LayerNorm+ReLU, max over points)
  -> scatter to a pseudo-image [B, C, nx, ny]
  -> 2D backbone (3 stride-2 blocks, multi-scale upsample + concat)
  -> BEV feature map [B, bev_out, nx/2, ny/2]

The original 3D detection head is intentionally omitted (an auxiliary head can be added later).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PillarFeatureNet(nn.Module):
    """Decorates each point with offsets to the pillar's point-mean and to the pillar centre (9 dims)."""

    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg["lidar"]
        self.rng = [float(v) for v in c["point_cloud_range"]]
        self.px, self.py = (float(v) for v in c["pillar_size"])
        self.out_dim = int(c["pillar_feat_dim"])
        in_dim = int(c["in_features"]) + 3 + 2
        self.linear = nn.Linear(in_dim, self.out_dim, bias=False)
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, pillars, coords, num_points):
        B, P, N, _ = pillars.shape
        valid = (torch.arange(N, device=pillars.device)[None, None] < num_points[..., None])      # [B,P,N]
        vf = valid.unsqueeze(-1).to(pillars.dtype)
        xyz = pillars[..., :3]
        mean = (xyz * vf).sum(2, keepdim=True) / num_points.clamp(min=1)[..., None, None].to(pillars.dtype)
        f_cluster = xyz - mean
        cx = coords[..., 0].to(pillars.dtype) * self.px + self.rng[0] + self.px / 2
        cy = coords[..., 1].to(pillars.dtype) * self.py + self.rng[1] + self.py / 2
        f_center = torch.stack([xyz[..., 0] - cx[..., None], xyz[..., 1] - cy[..., None]], -1)
        feat = torch.cat([pillars, f_cluster, f_center], -1) * vf                                  # [B,P,N,9]
        feat = F.relu(self.norm(self.linear(feat))) * vf
        return feat.max(dim=2).values                                                              # [B,P,C]


def _block(cin: int, cout: int, n_layers: int) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    for _ in range(n_layers - 1):
        layers += [nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class PointPillarsEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg["lidar"]
        rng, (px, py) = c["point_cloud_range"], c["pillar_size"]
        self.nx = int(round((rng[3] - rng[0]) / px))
        self.ny = int(round((rng[4] - rng[1]) / py))
        self.pfn = PillarFeatureNet(cfg)
        chans = [self.pfn.out_dim] + list(c["backbone_channels"])
        self.blocks = nn.ModuleList([_block(chans[i], chans[i + 1], int(c["backbone_layers"][i]))
                                     for i in range(len(chans) - 1)])
        up = int(c["upsample_channels"])
        self.laterals = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, up, 1, bias=False), nn.BatchNorm2d(up), nn.ReLU(inplace=True))
                                       for ch in chans[1:]])
        self.fuse = nn.Sequential(nn.Conv2d(up * len(self.laterals), int(c["bev_out_channels"]), 3, padding=1, bias=False),
                                  nn.BatchNorm2d(int(c["bev_out_channels"])), nn.ReLU(inplace=True))
        self.out_dim = int(c["bev_out_channels"])

    def scatter(self, feats: torch.Tensor, coords: torch.Tensor, num_points: torch.Tensor) -> torch.Tensor:
        B, P, C = feats.shape
        canvas = feats.new_zeros(B, C, self.nx * self.ny)
        idx = (coords[..., 0] * self.ny + coords[..., 1]).clamp(0, self.nx * self.ny - 1)
        feats = feats * (num_points > 0).unsqueeze(-1).to(feats.dtype)          # padded pillars add zeros
        canvas.scatter_add_(2, idx.unsqueeze(1).expand(-1, C, -1), feats.transpose(1, 2))
        return canvas.view(B, C, self.nx, self.ny)

    def forward(self, pillars, coords, num_points) -> torch.Tensor:
        x = self.scatter(self.pfn(pillars, coords, num_points), coords, num_points)
        outs = []
        for blk, lat in zip(self.blocks, self.laterals):
            x = blk(x)
            outs.append(lat(x))
        size = outs[0].shape[-2:]
        outs = [outs[0]] + [F.interpolate(o, size=size, mode="bilinear", align_corners=False) for o in outs[1:]]
        return self.fuse(torch.cat(outs, 1))                                    # [B, bev_out, nx/2, ny/2]
