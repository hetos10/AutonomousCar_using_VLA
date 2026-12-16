"""Run our VLA and Alpamayo 2 Edge on the SAME held-out samples and collect predictions + measurements.

  python -m benchmark.run_benchmark --checkpoint checkpoints/<run>/best.pt            # both models (GPU + dataset access)
  python -m benchmark.run_benchmark --checkpoint ... --skip-alpamayo                    # ours only
  python -m benchmark.run_benchmark --checkpoint ... --alpamayo-predictions preds.npz  # reuse saved Alpamayo poses
Only measured numbers are written; a model that was not run is recorded as such, never estimated.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmark.common import BenchmarkProtocol, assert_same_samples, matched_samples, rollout_poses
from evaluation.latency_metrics import timer
from evaluation.trajectory_metrics import pose_metrics
from training.checkpoint import load_model_weights
from vla import load_configs, resolve_path
from vla.data import VLADataset
from vla.data.collate import move_batch_to_device, vla_collate
from vla.model import build_model


def summarize(per_sample: dict[str, np.ndarray]) -> dict:
    return {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
            for k, v in per_sample.items()}


def run_ours(ck_path, rows, cfg, protocol, device) -> dict:
    ck = torch.load(resolve_path(ck_path), map_location="cpu", weights_only=False)
    cfg = ck.get("config") or cfg
    model = build_model(cfg)
    load_model_weights(model, ck["model"])
    model.to(device).eval()
    ids = [r["sample_id"] for r in rows]
    ds = VLADataset(cfg, ids, train=False, tokenizer=model.language.get_tokenizer())
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    K = int(cfg["evaluation"]["num_candidates"]) if model.cvae is not None else 1
    poses, gts, lat, pre = {}, [], [], []
    for i, r in enumerate(rows):
        with timer("cpu") as tp:
            item = ds[i]
        batch = move_batch_to_device(vla_collate([item]), dev)
        with timer(dev) as tm:
            pred = model.predict(batch, num_candidates=K)
        if i >= 1:                                                    # skip first (warm-up)
            lat.append(tm["ms"])
        pre.append(tp["ms"])
        poses[r["sample_id"]] = rollout_poses(pred[0, 0], r["wheelbase"], protocol.dt).cpu().numpy()
        gts.append(item["future_poses"].numpy())
    return {"poses": poses, "gt": np.stack(gts), "latency_ms": lat, "preprocessing_ms": pre,
            "gpu_peak_mem_mb": torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None,
            "params": sum(p.numel() for p in model.parameters()), "cvae": model.cvae is not None}


def score(poses: dict, ids: list[str], gt: np.ndarray) -> dict:
    p = torch.from_numpy(np.stack([poses[i] for i in ids])).float()
    m = pose_metrics(p, torch.from_numpy(gt).float())
    return summarize({"ADE": m["ade"].numpy(), "FDE": m["fde"].numpy(), "heading_error": m["heading_error"].numpy()})


def latency_block(r: dict) -> dict:
    lat = r["latency_ms"]
    return {"latency_ms": summarize({"model": np.asarray(lat)})["model"] if lat else None,
            "preprocessing_ms_mean": float(np.mean(r["preprocessing_ms"])) if r["preprocessing_ms"] else None,
            "gpu_peak_mem_mb": r.get("gpu_peak_mem_mb")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-alpamayo", action="store_true")
    ap.add_argument("--alpamayo-predictions", default=None, help=".npz with one [H,3] pose array per sample_id")
    ap.add_argument("--instruction-key", default=None, help="key of the navigation text in Alpamayo's data dict")
    ap.add_argument("--diffusion-steps", type=int, default=10)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    cfg = load_configs(resolve_path(a.config_dir), a.profile)
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    protocol = BenchmarkProtocol(horizon_steps=int(cfg["action"]["horizon"]), dt=float(cfg["action"]["dt"]),
                                 wheelbase_m=float(cfg["vehicle"]["wheelbase_m"]))
    ck_cfg = torch.load(resolve_path(a.checkpoint), map_location="cpu", weights_only=False).get("config") or cfg
    rows = matched_samples(resolve_path(ck_cfg["dataset"]["splits_dir"]) / f"{a.split}.json",
                           resolve_path(ck_cfg["dataset"]["processed_dir"]), a.max_samples)
    ids = [r["sample_id"] for r in rows]
    ours = run_ours(a.checkpoint, rows, cfg, protocol, device)

    result = {"protocol": protocol.to_dict(), "split": a.split, "num_samples": len(ids), "sample_ids": ids,
              "device": device, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
              "ours": {"params": ours["params"], "cvae": ours["cvae"], "metrics": score(ours["poses"], ids, ours["gt"]),
                       **latency_block(ours)}, "alpamayo": None, "alpamayo_status": "not run"}
    per_sample = {"gt": ours["gt"], "ours": np.stack([ours["poses"][i] for i in ids])}

    alp = None
    if a.alpamayo_predictions:
        z = np.load(a.alpamayo_predictions)
        alp = {"poses": {k: z[k] for k in z.files}, "latency_ms": [], "preprocessing_ms": [], "gpu_peak_mem_mb": None,
               "config": {"source": "precomputed", "file": a.alpamayo_predictions}}
        result["alpamayo_status"] = "scored from precomputed predictions (latency/memory not measured here)"
    elif not a.skip_alpamayo:
        from benchmark.alpamayo.alpamayo_inference import run_alpamayo
        from benchmark.alpamayo.alpamayo_loader import load_alpamayo
        model = load_alpamayo(device=device)
        texts = None
        alp = run_alpamayo(model, rows, protocol.horizon_steps, protocol.dt, device, diffusion_steps=a.diffusion_steps,
                           instruction_key=a.instruction_key)
        result["alpamayo_status"] = "measured"
    if alp is not None:
        assert_same_samples(ids, [i for i in ids if i in alp["poses"]])
        result["alpamayo"] = {"metrics": score(alp["poses"], ids, ours["gt"]), "config": alp.get("config"),
                              "instruction_injected": alp.get("instruction_injected", False), **latency_block(alp)}
        per_sample["alpamayo"] = np.stack([alp["poses"][i] for i in ids])

    out = Path(a.out_dir) if a.out_dir else resolve_path("results/benchmark") / time.strftime("bench_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(out / "results.json", "w"), indent=2)
    np.savez(out / "per_sample.npz", sample_ids=np.array(ids), **per_sample)
    print(json.dumps({k: result[k] for k in ("num_samples", "ours", "alpamayo_status")}, indent=2))
    print("saved:", out)
    return out


if __name__ == "__main__":
    main()
