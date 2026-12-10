"""AdamW with separate parameter groups: new modules, unfrozen pretrained backbones (lower lr), no decay on norms/biases."""
from __future__ import annotations

import torch

_PRETRAINED_PREFIXES = ("vision.backbone.", "language.backbone.")


def build_optimizer(model: torch.nn.Module, ocfg: dict) -> torch.optim.Optimizer:
    lr, wd = float(ocfg["lr"]), float(ocfg["weight_decay"])
    mult = float(ocfg.get("pretrained_lr_mult", 0.1))
    groups: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pretrained = name.startswith(_PRETRAINED_PREFIXES)
        no_decay = p.ndim <= 1 or name.endswith(".bias")
        groups.setdefault((pretrained, no_decay), []).append(p)
    param_groups = [{"params": ps, "lr": lr * (mult if pre else 1.0), "weight_decay": 0.0 if nd else wd,
                     "name": f"{'pretrained' if pre else 'new'}{'_nodecay' if nd else ''}"}
                    for (pre, nd), ps in groups.items()]
    if not param_groups:
        raise ValueError("no trainable parameters")
    name = ocfg.get("name", "adamw").lower()
    if name != "adamw":
        raise ValueError(f"unsupported optimizer {name!r}")
    return torch.optim.AdamW(param_groups, lr=lr, betas=tuple(ocfg.get("betas", (0.9, 0.999))))
