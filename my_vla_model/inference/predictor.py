"""Clean prediction interface used by scripts and (later) by Module 3."""
from __future__ import annotations

import torch

from training.checkpoint import load_model_weights
from vla import load_configs, resolve_path
from vla.model import build_model

from .action_decoder import ActionDecoder
from .inference_config import InferenceConfig
from .observation_adapter import ObservationAdapter


class Predictor:
    def __init__(self, model, cfg: dict, icfg: InferenceConfig):
        self.cfg, self.icfg = cfg, icfg
        dev = "cuda" if icfg.device == "auto" and torch.cuda.is_available() else ("cpu" if icfg.device == "auto" else icfg.device)
        self.device = torch.device(dev)
        self.model = model.to(self.device).eval()
        self.adapter = ObservationAdapter(cfg, model.language.get_tokenizer())
        self.decoder = ActionDecoder(cfg)
        self.generator = None
        if icfg.seed is not None:
            self.generator = torch.Generator(device="cpu").manual_seed(icfg.seed)

    @classmethod
    def from_checkpoint(cls, icfg: InferenceConfig | str, **overrides) -> "Predictor":
        icfg = InferenceConfig(checkpoint=icfg) if isinstance(icfg, str) else icfg
        for k, v in overrides.items():
            setattr(icfg, k, v)
        ck = torch.load(resolve_path(icfg.checkpoint), map_location="cpu", weights_only=False)
        cfg = ck.get("config")
        if cfg is None:
            cfg = load_configs(resolve_path("configs"), icfg.profile_override or "full")
        model = build_model(cfg)
        load_model_weights(model, ck["model"])
        return cls(model, cfg, icfg)

    @torch.no_grad()
    def predict(self, observation: dict) -> dict:
        batch = self.adapter(observation, self.device)
        use_amp = self.icfg.precision in ("bf16", "fp16") and self.device.type == "cuda"
        dtype = torch.bfloat16 if self.icfg.precision == "bf16" else torch.float16
        with torch.autocast(self.device.type, dtype=dtype, enabled=use_amp):
            K = self.icfg.num_candidates if self.model.cvae is not None else 1
            out = self.model.predict(batch, num_candidates=K, mode=self.icfg.candidate_mode if self.model.cvae else None,
                                     generator=self.generator)
        return self.decoder.decode(out[0], self.icfg.selection)
