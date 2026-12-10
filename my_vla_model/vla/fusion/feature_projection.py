"""Map each modality's native width into the shared ``d_model`` space and tag tokens with their modality."""
from __future__ import annotations

import torch
import torch.nn as nn

MODALITIES = ("vision", "bev", "language", "state")


class FeatureProjection(nn.Module):
    """vision [B,Tv,Dv], bev [B,Tb,Db], language [B,Tl,Dl] (+mask), state [B,Ds] -> dict of [B,T,d_model] tokens."""

    def __init__(self, dims: dict[str, int], d_model: int, tokens_per_frame: int, num_frames_cams: int,
                 use_modality_emb: bool = True, use_frame_emb: bool = True, layer_norm: bool = True):
        super().__init__()
        self.proj = nn.ModuleDict({m: nn.Linear(dims[m], d_model) for m in MODALITIES})
        self.norm = nn.ModuleDict({m: (nn.LayerNorm(d_model) if layer_norm else nn.Identity()) for m in MODALITIES})
        self.modality_emb = nn.Parameter(torch.zeros(len(MODALITIES), d_model)) if use_modality_emb else None
        if self.modality_emb is not None:
            nn.init.normal_(self.modality_emb, std=0.02)
        self.tokens_per_frame = tokens_per_frame
        self.frame_emb = nn.Embedding(num_frames_cams, d_model) if use_frame_emb else None

    def forward(self, vision, bev, language, lang_mask, state) -> dict[str, torch.Tensor]:
        out = {"vision": self.norm["vision"](self.proj["vision"](vision)),
               "bev": self.norm["bev"](self.proj["bev"](bev)),
               "language": self.norm["language"](self.proj["language"](language)),
               "state": self.norm["state"](self.proj["state"](state)).unsqueeze(1)}
        if self.frame_emb is not None:                      # (frame, camera) index of each visual token
            n = out["vision"].shape[1] // self.tokens_per_frame
            idx = torch.arange(n, device=vision.device).repeat_interleave(self.tokens_per_frame)
            out["vision"] = out["vision"] + self.frame_emb(idx)[None]
        if self.modality_emb is not None:
            for i, m in enumerate(MODALITIES):
                out[m] = out[m] + self.modality_emb[i]
        out["language_mask"] = lang_mask.bool()
        return out
