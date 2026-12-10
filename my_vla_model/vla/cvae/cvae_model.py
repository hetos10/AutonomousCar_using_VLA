"""Complete CVAE forward pass for training and inference.

Training : z ~ q(z | c, A)  -> decoder -> features; returns (mu_q, logvar_q, mu_p, logvar_p) for the KL term.
Inference: z ~ p(z | c)     -> decoder (A is never used).  ``mode='prior_mean'`` uses z = mu_p.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import ConditionalDecoder
from .encoder import RecognitionNetwork
from .latent_sampler import sample_latent
from .prior import ConditionalPrior


class CVAE(nn.Module):
    def __init__(self, d_model: int, horizon: int, action_dim: int, ccfg: dict):
        super().__init__()
        self.latent_dim = int(ccfg["latent_dim"])
        self.recognition = RecognitionNetwork(d_model, horizon, action_dim, ccfg)
        self.prior = ConditionalPrior(d_model, ccfg)
        self.decoder = ConditionalDecoder(d_model, ccfg)
        self.default_temperature = float(ccfg["sampling"]["temperature"])
        self.default_mode = ccfg["sampling"]["mode"]

    def forward(self, future: torch.Tensor, cond: torch.Tensor, actions_norm: torch.Tensor | None = None,
                mode: str | None = None, temperature: float | None = None,
                generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        """mode: 'posterior' (needs actions_norm) | 'prior' | 'prior_mean'."""
        mode = mode or self.default_mode
        temp = self.default_temperature if temperature is None else temperature
        mu_p, lv_p = self.prior(cond)
        out: dict[str, torch.Tensor] = {"mu_p": mu_p, "logvar_p": lv_p}
        if mode == "posterior":
            if actions_norm is None:
                raise ValueError("posterior mode requires ground-truth actions")
            mu_q, lv_q = self.recognition(cond, actions_norm)
            out.update(mu_q=mu_q, logvar_q=lv_q)
            z = sample_latent(mu_q, lv_q, 1.0, generator)
        elif mode == "prior":
            z = sample_latent(mu_p, lv_p, temp, generator)
        elif mode == "prior_mean":
            z = mu_p
        else:
            raise ValueError(f"unknown CVAE mode {mode!r}")
        out["z"] = z
        out["features"] = self.decoder(future, z)
        return out
