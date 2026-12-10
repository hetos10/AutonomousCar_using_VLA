"""Runs the full evaluation of a trained model on a split and aggregates every metric family."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vla import resolve_path
from vla.data.collate import move_batch_to_device, vla_collate

from .action_metrics import action_metrics
from .control_metrics import control_metrics
from .latency_metrics import measure, timer
from .trajectory_metrics import trajectory_metrics


class EvaluationRunner:
    def __init__(self, model, cfg: dict, dataset, device: str | torch.device = "cpu"):
        self.model, self.cfg, self.ds = model.to(device).eval(), cfg, dataset
        self.ec, self.device = cfg["evaluation"], torch.device(device)
        self.dt, self.acfg = float(cfg["action"]["dt"]), cfg["action"]

    @torch.no_grad()
    def run(self, max_samples: int | None = None) -> dict:
        ec = self.ec
        torch.manual_seed(int(ec["seed"]))
        if max_samples or ec.get("max_samples"):
            n = int(max_samples or ec["max_samples"])
            self.ds.ids = self.ds.ids[:n]
        nw = ec.get("num_workers")
        dl = DataLoader(self.ds, batch_size=int(ec["batch_size"]), shuffle=False, collate_fn=vla_collate,
                        num_workers=self.cfg["dataset"]["num_workers"] if nw is None else nw)
        K = int(ec["num_candidates"]) if self.model.cvae is not None else 1
        rows: dict[str, list] = {}
        preds_all, ids = [], []
        gts = []
        for batch in dl:
            batch = move_batch_to_device(batch, self.device)
            pred = self.model.predict(batch, num_candidates=K, mode=ec.get("candidate_mode") if self.model.cvae else None)
            gt = batch["actions_raw"]
            tm = trajectory_metrics(pred, batch["future_poses"], batch["wheelbase"], self.dt)
            for k, v in tm.items():
                if k != "pred_poses":
                    rows.setdefault(k, []).append(v.cpu())
            preds_all.append(pred.cpu()); gts.append(gt.cpu()); ids += batch["sample_id"]
        pred = torch.cat(preds_all); gt = torch.cat(gts)
        metrics = {"num_samples": len(ids), "num_candidates": K}
        metrics.update(action_metrics(pred[:, 0], gt, self.acfg))
        metrics.update({k: torch.cat(v).mean().item() for k, v in rows.items()})
        metrics.update(control_metrics(pred[:, 0], self.dt, self.acfg))
        if K > 1:     # best-of-K action error
            err = (pred - gt[:, None]).abs().mean((-1, -2))
            metrics["best_of_k_action_mae"] = err.min(1).values.mean().item()
        return {"metrics": metrics, "sample_ids": ids, "predictions": pred, "ground_truth": gt}

    @torch.no_grad()
    def measure_latency(self) -> dict:
        lc = self.ec["latency"]
        bs = int(lc.get("batch_size", 1))
        item = [self.ds[i % len(self.ds)] for i in range(bs)]
        batch = move_batch_to_device(vla_collate(item), self.device)
        K = int(self.ec["num_candidates"]) if self.model.cvae is not None else 1
        out = {"model": measure(lambda: self.model.predict(batch, num_candidates=K), self.device,
                                int(lc["warmup_iters"]), int(lc["measure_iters"])), "batch_size": bs}
        if lc.get("measure_preprocessing", True):
            ids = self.ds.ids
            t = []
            for i in range(int(lc["warmup_iters"]) + int(lc["measure_iters"])):
                with timer("cpu") as tm:
                    self.ds[i % len(ids)]
                t.append(tm["ms"])
            t = t[int(lc["warmup_iters"]):]
            out["preprocessing_ms_per_sample"] = float(np.mean(t))
        return out

    def save(self, result: dict, name: str = "evaluation") -> Path:
        out = resolve_path(self.ec["output_dir"]) / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metrics.json", "w") as f:
            json.dump(result["metrics"] | ({"latency": result["latency"]} if "latency" in result else {}), f, indent=2)
        torch.save({"sample_ids": result["sample_ids"], "predictions": result["predictions"],
                    "ground_truth": result["ground_truth"]}, out / "predictions.pt")
        return out
