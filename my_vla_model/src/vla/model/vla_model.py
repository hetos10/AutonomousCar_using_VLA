"""My VLA - complete model.

camera -> DINOv2 ---------------------------\
lidar  -> PointPillars -> BEV tokens --------+-> feature projection -> cross-attention fusion
text   -> GPT-2 Medium ----------------------/        (+ vehicle-state MLP token)
        -> temporal transformer -> [CVAE] -> action head -> [B, 64, 2] = (steering, velocity)

Batch keys used: images, pillars, pillar_coords, pillar_num_points, input_ids, attention_mask, state,
and (training only) actions [B,64,2] normalised.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..cvae import CVAE
from ..encoders import BEVEncoder, LanguageEncoder, PointPillarsEncoder, VehicleStateEncoder, VisionEncoder
from ..fusion import FeatureProjection, MultimodalFusion
from ..heads import ActionHead
from ..temporal import ActionSequenceModel


class VLAModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        m = cfg["model"]
        d, H = int(m["d_model"]), int(m["action_horizon"])
        self.horizon = H
        self.use_cvae = bool(m.get("use_cvae", False))

        self.vision = VisionEncoder(cfg)
        self.language = LanguageEncoder(cfg)
        self.lidar = PointPillarsEncoder(cfg)
        self.bev = BEVEncoder(cfg, self.lidar.out_dim)
        self.state_encoder = VehicleStateEncoder(cfg)

        f = cfg["fusion"]
        self.projection = FeatureProjection(
            {"vision": self.vision.out_dim, "bev": self.bev.out_dim, "language": self.language.out_dim,
             "state": self.state_encoder.out_dim}, d,
            tokens_per_frame=self.vision.tokens_per_image,
            num_frames_cams=int(cfg["camera"]["num_frames"]) * len(cfg["camera"]["cameras"]),
            use_modality_emb=bool(f.get("use_modality_embeddings", True)),
            use_frame_emb=bool(f.get("use_frame_embeddings", True)),
            layer_norm=bool(f.get("alignment", {}).get("layer_norm_after_projection", True)))
        self.fusion = MultimodalFusion(d, f)
        self.temporal = ActionSequenceModel(d, cfg["temporal"], H, with_cond=self.use_cvae)
        self.cvae = CVAE(d, H, int(m["action_dim"]), cfg["cvae"]) if self.use_cvae else None
        self.head = ActionHead(d, cfg)

    # ------------------------------------------------------------------------------------ helpers
    def frozen_prefixes(self) -> list[str]:
        out = []
        if self.vision.freeze:
            out.append("vision.backbone.")
        if self.language.freeze:
            out.append("language.backbone.")
        return out

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Sensors -> fused context tokens [B, Nq, d] and pooled context [B, d]."""
        vis = self.vision(batch["images"])
        bev_map = self.lidar(batch["pillars"], batch["pillar_coords"], batch["pillar_num_points"])
        bev_tok = self.bev(bev_map)
        lang, lmask = self.language(batch["input_ids"], batch["attention_mask"])
        st = self.state_encoder(batch["state"])
        tokens = self.projection(vis, bev_tok, lang, lmask, st)
        return self.fusion(tokens)

    def default_mode(self, batch: dict) -> str:
        if self.cvae is None:
            return "none"
        if self.training and "actions" in batch:
            return "posterior"
        return self.cvae.default_mode

    # ------------------------------------------------------------------------------------ forward
    def forward(self, batch: dict, mode: str | None = None, temperature: float | None = None,
                generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        ctx, _ = self.encode(batch)
        seq = self.temporal(ctx)
        out: dict[str, torch.Tensor] = {}
        if self.cvae is None:
            feats = seq["future"]
        else:
            mode = mode or self.default_mode(batch)
            c = self.cvae(seq["future"], seq["cond"], batch.get("actions"), mode, temperature, generator)
            feats = c.pop("features")
            out.update(c)
        out["pred"] = self.head(feats)                       # normalised [B, H, 2]
        return out

    @torch.no_grad()
    def predict(self, batch: dict, num_candidates: int = 1, mode: str | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """Physical, limit-clipped actions [B, K, H, 2] (rad, m/s). K = num_candidates for the CVAE, else 1."""
        was_training = self.training
        self.eval()
        try:
            ctx, _ = self.encode(batch)
            seq = self.temporal(ctx)
            if self.cvae is None:
                preds = [self.head(seq["future"])]
            else:
                mode = mode or self.cvae.default_mode
                preds = []
                for k in range(max(1, int(num_candidates))):
                    f = self.cvae(seq["future"], seq["cond"], None, mode, None, generator)["features"]
                    preds.append(self.head(f))
            out = torch.stack(preds, 1)
            return self.head.clip_to_limits(self.head.denormalize(out))
        finally:
            self.train(was_training)
