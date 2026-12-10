#!/usr/bin/env python
"""Evaluate a trained checkpoint on a split: action, trajectory, control and latency metrics + plots."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from evaluation import EvaluationRunner  # noqa: E402
from evaluation.visualization import plot_controls, plot_error_hist, plot_paths, plot_training_curves  # noqa: E402
from training.checkpoint import load_model_weights  # noqa: E402
from vla import load_configs, resolve_path  # noqa: E402
from vla.data import VLADataset, read_split  # noqa: E402
from vla.model import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default=None, help="default: profile stored in the checkpoint config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--split", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-latency", action="store_true")
    args = ap.parse_args()

    ck = torch.load(resolve_path(args.checkpoint), map_location="cpu", weights_only=False)
    cfg = ck.get("config") or load_configs(resolve_path(args.config_dir), args.profile or "full")
    from vla import apply_overrides
    apply_overrides(cfg, args.set)
    model = build_model(cfg)
    load_model_weights(model, ck["model"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    split = args.split or cfg["evaluation"]["split"]
    ids = read_split(resolve_path(cfg["dataset"]["splits_dir"]) / f"{'validation' if split.startswith('val') else split}.json")
    ds = VLADataset(cfg, ids, train=False, tokenizer=model.language.get_tokenizer())
    runner = EvaluationRunner(model, cfg, ds, device)
    result = runner.run(args.max_samples)
    if not args.no_latency:
        result["latency"] = runner.measure_latency()
    out = runner.save(result, f"eval_{split}")
    vis = resolve_path("results/visualizations") / out.name
    vis.mkdir(parents=True, exist_ok=True)
    batch = [ds[i] for i in range(min(6, len(ds)))]
    gt_poses = torch.stack([b["future_poses"] for b in batch]); wb = [b["wheelbase"] for b in batch]
    pred = result["predictions"][: len(batch)]
    plot_controls(pred, result["ground_truth"], vis / "controls.png", float(cfg["action"]["dt"]))
    plot_paths(pred, gt_poses, wb, vis / "paths.png", float(cfg["action"]["dt"]))
    print(json.dumps(result["metrics"] | ({"latency": result["latency"]} if "latency" in result else {}), indent=2))
    print("saved:", out, "| plots:", vis)


if __name__ == "__main__":
    main()
