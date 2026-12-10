"""Main training loop: AMP, gradient accumulation, validation (posterior AND prior), checkpoints, early stopping."""
from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vla import resolve_path
from vla.data.collate import move_batch_to_device, vla_collate
from vla.losses import action_loss, total_loss
from vla.model import count_parameters

from .checkpoint import (find_latest, init_from_pretrained, load_checkpoint, prune_checkpoints,
                         save_checkpoint)
from .early_stopping import EarlyStopping
from .logger import TrainingLogger
from .optimizer import build_optimizer
from .scheduler import build_scheduler, steps_per_scheduler

log = logging.getLogger("vla.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class Trainer:
    def __init__(self, model, cfg: dict, train_ds, val_ds=None, run_name: str | None = None,
                 resume: str | bool | None = None, init_from: str | None = None, device: str | None = None):
        self.cfg, self.tc = cfg, cfg["training"]
        set_seed(int(self.tc["seed"]))
        self.device = resolve_device(device or self.tc["device"])
        self.model = model.to(self.device)
        self.train_ds, self.val_ds = train_ds, val_ds
        self.run_name = run_name or time.strftime("run_%Y%m%d_%H%M%S")
        self.ccfg = cfg["cvae"] if getattr(model, "cvae", None) is not None else None

        nw = self.tc.get("num_workers")
        nw = cfg["dataset"]["num_workers"] if nw is None else nw
        pin = self.device.type == "cuda" and bool(cfg["dataset"].get("pin_memory", True))
        self.train_dl = DataLoader(train_ds, batch_size=int(self.tc["batch_size"]), shuffle=True, num_workers=nw,
                                   collate_fn=vla_collate, pin_memory=pin, drop_last=len(train_ds) > int(self.tc["batch_size"]))
        self.val_dl = None if val_ds is None else DataLoader(
            val_ds, batch_size=int(self.tc["eval_batch_size"]), shuffle=False, num_workers=nw,
            collate_fn=vla_collate, pin_memory=pin)

        self.accum = max(1, int(self.tc["grad_accum_steps"]))
        self.epochs = int(self.tc["epochs"])
        steps_per_epoch = max(1, math.ceil(len(self.train_dl) / self.accum))
        self.optimizer = build_optimizer(self.model, self.tc["optimizer"])
        self.scheduler = build_scheduler(self.optimizer, self.tc["scheduler"], self.epochs * steps_per_epoch)
        self.sched_mode = steps_per_scheduler(self.tc["scheduler"].get("name", "cosine"))

        amp = self.tc["amp"]
        self.amp_on = bool(amp["enabled"]) and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if amp.get("dtype", "bfloat16") == "bfloat16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_on and self.amp_dtype == torch.float16)

        es = self.tc["early_stopping"]
        self.monitor, self.es = es["metric"], EarlyStopping(int(es["patience"]), float(es["min_delta"]),
                                                            es["mode"], bool(es["enabled"]))
        lg = self.tc["logging"]
        self.logger = TrainingLogger(resolve_path(lg["dir"]), bool(lg["tensorboard"]), self.run_name)
        self.ckpt_dir = resolve_path(self.tc["checkpoint"]["dir"]) / self.run_name
        self.step, self.start_epoch, self.history = 0, 1, []
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]

        if init_from:
            info = init_from_pretrained(self.model, init_from)
            log.info("warm-started from %s (%d tensors)", init_from, info["loaded"])
        if resume:
            self._resume(None if resume is True else Path(resume))
        self.logger.save_json("config.json", cfg)
        self.logger.save_json("param_counts.json", count_parameters(self.model))

    # ------------------------------------------------------------------------------------------ resume
    def _resume(self, path: Path | None) -> None:
        path = path or find_latest(self.ckpt_dir)
        if path is None or not Path(path).exists():
            log.warning("resume requested but no checkpoint found - starting fresh")
            return
        ck = load_checkpoint(path, self.model, self.optimizer, self.scheduler, self.scaler, map_location=self.device)
        self.step, self.start_epoch = int(ck["step"]), int(ck["epoch"]) + 1
        ex = ck.get("extra", {})
        if "early_stopping" in ex:
            self.es.load_state_dict(ex["early_stopping"])
        self.history = ex.get("history", [])
        log.info("resumed from %s at epoch %d", path, ck["epoch"])

    # ------------------------------------------------------------------------------------------ steps
    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_on)

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        if hasattr(self.train_ds, "set_epoch"):
            self.train_ds.set_epoch(epoch)
        sums: dict[str, float] = {}
        n_batches = 0
        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(self.train_dl):
            batch = move_batch_to_device(batch, self.device)
            with self._autocast():
                out = self.model(batch)
                losses = total_loss(out, batch["actions"], self.tc["loss"], self.ccfg, self.step)
            self.scaler.scale(losses["total"] / self.accum).backward()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n_batches += 1
            if (i + 1) % self.accum == 0 or (i + 1) == len(self.train_dl):
                self.scaler.unscale_(self.optimizer)
                gn = torch.nn.utils.clip_grad_norm_(self.trainable, float(self.tc["max_grad_norm"]))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None and self.sched_mode == "step":
                    self.scheduler.step()
                self.step += 1
                if self.step % int(self.tc["logging"]["log_every_steps"]) == 0:
                    self.logger.log(self.step, {**{k: float(v.detach()) for k, v in losses.items()},
                                                "lr": self.optimizer.param_groups[0]["lr"], "grad_norm": float(gn)}, "train/")
        return {k: v / max(1, n_batches) for k, v in sums.items()}

    @torch.no_grad()
    def validate(self) -> dict:
        if self.val_dl is None:
            return {}
        self.model.eval()
        has_cvae = self.model.cvae is not None
        acc: dict[str, float] = {}
        n, steer_ae, vel_ae = 0, 0.0, 0.0
        for batch in self.val_dl:
            batch = move_batch_to_device(batch, self.device)
            bs = batch["actions"].shape[0]
            with self._autocast():
                prior = self.model(batch, mode="prior_mean") if has_cvae else self.model(batch)
                lp = action_loss(prior["pred"].float(), batch["actions"], self.tc["loss"])
                add = {"val/action_loss_prior": lp["total"], "val/steering_loss_prior": lp["steering"],
                       "val/velocity_loss_prior": lp["velocity"]}
                if has_cvae:
                    post = self.model(batch, mode="posterior")
                    lt = total_loss({**post, "pred": post["pred"].float()}, batch["actions"], self.tc["loss"],
                                    self.ccfg, self.step, beta_override=float(self.ccfg["kl_weight"]))
                    add.update({"val/total": lt["total"], "val/action_loss_posterior": lt["action_loss"],
                                "val/kl_loss": lt["kl_loss"]})
            for k, v in add.items():
                acc[k] = acc.get(k, 0.0) + float(v) * bs
            phys = self.model.head.denormalize(prior["pred"].float())
            gt = batch["actions_raw"]
            steer_ae += float((phys[..., 0] - gt[..., 0]).abs().mean(1).sum())
            vel_ae += float((phys[..., 1] - gt[..., 1]).abs().mean(1).sum())
            n += bs
        out = {k: v / n for k, v in acc.items()}
        out["val/steering_mae_rad"], out["val/velocity_mae_mps"] = steer_ae / n, vel_ae / n
        if not has_cvae:
            out["val/total"] = out["val/action_loss_prior"]
        return out

    # ------------------------------------------------------------------------------------------ fit
    def fit(self) -> list[dict]:
        ck = self.tc["checkpoint"]
        t_start = time.time()
        best_path = None
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            tr = self.train_epoch(epoch)
            rec = {"epoch": epoch, "step": self.step, "epoch_time_s": round(time.time() - t0, 2),
                   **{f"train/{k}": v for k, v in tr.items()}}
            do_val = self.val_dl is not None and epoch % int(self.tc["validation"]["every_epochs"]) == 0
            is_best = False
            if do_val:
                rec.update(self.validate())
                metric = rec.get(self.monitor)
                if metric is not None:
                    is_best = self.es.step(metric)
                    if self.scheduler is not None and self.sched_mode == "epoch":
                        self.scheduler.step(metric)
            self.history.append(rec)
            self.logger.log(self.step, {k: v for k, v in rec.items() if k not in ("epoch", "step")}, "epoch/")
            log.info("epoch %d/%d | %s", epoch, self.epochs,
                     " ".join(f"{k}={v:.4f}" for k, v in rec.items() if isinstance(v, float) and "time" not in k))
            extra = {"early_stopping": self.es.state_dict(), "history": self.history}
            kw = dict(optimizer=self.optimizer, scheduler=self.scheduler, epoch=epoch, step=self.step,
                      best_metric=self.es.best, cfg=self.cfg, extra=extra,
                      exclude_frozen=bool(ck["exclude_frozen"]), scaler=self.scaler)
            if epoch % int(ck["save_every_epochs"]) == 0 or epoch == self.epochs:
                save_checkpoint(self.ckpt_dir / f"epoch_{epoch:03d}.pt", self.model, **kw)
                prune_checkpoints(self.ckpt_dir, int(ck["keep_last"]))
            if is_best:
                best_path = save_checkpoint(self.ckpt_dir / "best.pt", self.model, **kw)
            if self.es.should_stop:
                log.info("early stopping at epoch %d (best %s=%.5f)", epoch, self.monitor, self.es.best)
                break
        self.logger.save_json("history.json", {"run": self.run_name, "total_time_s": round(time.time() - t_start, 1),
                                               "best_metric": {self.monitor: self.es.best},
                                               "best_checkpoint": str(best_path) if best_path else None,
                                               "history": self.history})
        self.logger.close()
        return self.history
