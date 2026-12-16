"""L_total = L_action + beta * L_KL, with a linear beta warm-up."""
from __future__ import annotations

import torch

from .action_loss import action_loss
from .kl_loss import kl_divergence


def kl_beta(ccfg: dict, step: int) -> float:
    warm = int(ccfg.get("kl_warmup_steps", 0))
    beta = float(ccfg["kl_weight"])
    return beta if warm <= 0 else beta * min(1.0, step / warm)


def total_loss(outputs: dict, target_norm: torch.Tensor, lcfg: dict, ccfg: dict | None, step: int = 0,
               beta_override: float | None = None) -> dict[str, torch.Tensor]:
    a = action_loss(outputs["pred"], target_norm, lcfg)
    losses = {"action_loss": a["total"], "steering_loss": a["steering"], "velocity_loss": a["velocity"]}
    total = a["total"]
    if "mu_q" in outputs and ccfg is not None:
        kl = kl_divergence(outputs["mu_q"], outputs["logvar_q"], outputs["mu_p"], outputs["logvar_p"],
                           float(ccfg.get("free_bits", 0.0)))
        beta = kl_beta(ccfg, step) if beta_override is None else beta_override
        total = total + beta * kl
        losses.update(kl_loss=kl.detach(), beta=torch.tensor(beta))
    losses["total"] = total
    return losses
