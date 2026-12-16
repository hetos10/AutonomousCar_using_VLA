"""Reparameterisation trick: z = mu + temperature * sigma * eps."""
from __future__ import annotations

import torch


def sample_latent(mu: torch.Tensor, logvar: torch.Tensor, temperature: float = 1.0,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    if generator is not None:
        eps = torch.randn(mu.shape, generator=generator, device=generator.device, dtype=mu.dtype).to(mu.device)
    else:
        eps = torch.randn_like(mu)
    return mu + temperature * torch.exp(0.5 * logvar) * eps
