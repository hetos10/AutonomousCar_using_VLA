"""KL( q(z | c, A) || p(z | c) ) between diagonal Gaussians, with optional free bits."""
from __future__ import annotations

import torch


def kl_divergence(mu_q, logvar_q, mu_p, logvar_p, free_bits: float = 0.0) -> torch.Tensor:
    """Mean over the batch of the per-sample KL summed over latent dims (in nats)."""
    kl = 0.5 * (logvar_p - logvar_q + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp() - 1.0)   # [B, Z]
    if free_bits > 0:
        kl = torch.clamp(kl.mean(0), min=free_bits).sum()
        return kl
    return kl.sum(-1).mean()
