"""Checkpoint save / load / resume.

Checkpoints store the full merged config so inference can rebuild the exact architecture. With
``exclude_frozen`` (default) the frozen DINOv2 / GPT-2 weights are NOT stored - they are re-created from
their Hugging Face checkpoints, which keeps files small (tens of MB instead of ~1.7 GB).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import torch

log = logging.getLogger(__name__)


def model_state(model: torch.nn.Module, exclude_frozen: bool = True) -> dict:
    sd = model.state_dict()
    prefixes = tuple(getattr(model, "frozen_prefixes", lambda: [])()) if exclude_frozen else ()
    return {k: v for k, v in sd.items() if not (prefixes and k.startswith(prefixes))}


def save_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, epoch: int = 0, step: int = 0,
                    best_metric: float | None = None, cfg: dict | None = None, extra: dict | None = None,
                    exclude_frozen: bool = True, scaler=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_state(model, exclude_frozen), "epoch": epoch, "step": step, "best_metric": best_metric,
               "config": cfg, "exclude_frozen": exclude_frozen, "extra": extra or {},
               "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "scheduler": scheduler.state_dict() if scheduler is not None else None,
               "scaler": scaler.state_dict() if scaler is not None else None}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_model_weights(model: torch.nn.Module, state: dict, strict_missing: bool = True) -> None:
    """Load a (possibly frozen-excluded) state dict. Missing keys are only allowed under frozen prefixes."""
    res = model.load_state_dict(state, strict=False)
    prefixes = tuple(getattr(model, "frozen_prefixes", lambda: [])())
    bad_missing = [k for k in res.missing_keys if not k.startswith(prefixes)] if prefixes else list(res.missing_keys)
    if res.unexpected_keys:
        raise RuntimeError(f"unexpected keys in checkpoint: {res.unexpected_keys[:5]} ...")
    if bad_missing and strict_missing:
        raise RuntimeError(f"checkpoint is missing trainable weights: {bad_missing[:5]} ...")


def load_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu") -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    load_model_weights(model, ck["model"])
    if optimizer is not None and ck.get("optimizer"):
        optimizer.load_state_dict(ck["optimizer"])
    if scheduler is not None and ck.get("scheduler"):
        scheduler.load_state_dict(ck["scheduler"])
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    return ck


def init_from_pretrained(model, path: str | Path, map_location="cpu") -> dict:
    """Warm-start (e.g. CVAE model from the deterministic baseline): load every key that exists and matches."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    own = model.state_dict()
    ok = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(ck["model"]) - set(ok))
    model.load_state_dict(ok, strict=False)
    log.info("init_from_pretrained: loaded %d tensors, skipped %d", len(ok), len(skipped))
    return {"loaded": len(ok), "skipped": skipped}


def prune_checkpoints(directory: str | Path, keep_last: int, pattern: str = "epoch_*.pt") -> None:
    files = sorted(Path(directory).glob(pattern), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    for p in files[:-keep_last] if keep_last > 0 else []:
        p.unlink(missing_ok=True)


def find_latest(directory: str | Path, pattern: str = "epoch_*.pt") -> Path | None:
    files = sorted(Path(directory).glob(pattern), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    return files[-1] if files else None
