"""DINOv2 ViT-B/14 camera encoder (facebook/dinov2-base).

images [B, T, Ncam, 3, H, W] -> tokens [B, T*Ncam*(G*G + 1), D]  (G = token_grid, +1 = CLS token)

DINOv2 patch tokens (H/14 x W/14 per image) are average-pooled to a G x G grid so the fusion stage sees a
bounded number of tokens. ``backend: tiny`` builds a small randomly-initialised Dinov2 from config (offline).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model


class VisionEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        v = cfg["vision"]
        self.backend = cfg["model"]["backend"]
        self.grid = int(v["token_grid"])
        self.use_cls = bool(v.get("use_cls_token", True))
        self.freeze = bool(v.get("freeze", True))
        if self.backend == "tiny":
            t = v["tiny"]
            conf = Dinov2Config(hidden_size=t["hidden_dim"], num_hidden_layers=t["num_layers"],
                                num_attention_heads=t["num_heads"], intermediate_size=t["intermediate_size"],
                                patch_size=t["patch_size"], image_size=int(cfg["camera"]["image_size"][0]))
            self.backbone = Dinov2Model(conf)
            self.out_dim = int(t["hidden_dim"])
        else:
            self.backbone = Dinov2Model.from_pretrained(v["checkpoint"])
            self.out_dim = int(self.backbone.config.hidden_size)
        self.patch = int(self.backbone.config.patch_size)
        if self.freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    @property
    def tokens_per_image(self) -> int:
        return self.grid * self.grid + (1 if self.use_cls else 0)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:                       # frozen backbone stays in eval mode (no dropout / drift)
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, T, C, ch, H, W = images.shape
        x = images.reshape(B * T * C, ch, H, W)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            hs = self.backbone(pixel_values=x).last_hidden_state          # [N, 1+P, D]
        cls, patches = hs[:, :1], hs[:, 1:]
        gh, gw = H // self.patch, W // self.patch
        patches = patches.transpose(1, 2).reshape(-1, self.out_dim, gh, gw)
        patches = F.adaptive_avg_pool2d(patches, self.grid).flatten(2).transpose(1, 2)   # [N, G*G, D]
        tokens = torch.cat([cls, patches], 1) if self.use_cls else patches
        return tokens.reshape(B, T * C * tokens.shape[1], self.out_dim)
