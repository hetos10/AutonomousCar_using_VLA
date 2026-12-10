#!/usr/bin/env python
"""Run a trained model on one processed sample (by id) or the first N samples of a split."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from inference import InferenceConfig, Predictor  # noqa: E402
from vla import resolve_path  # noqa: E402
from vla.data import ProcessedSampleStore, read_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save", default=None, help="write the decoded sequence(s) to this .npz")
    args = ap.parse_args()

    pred = Predictor.from_checkpoint(InferenceConfig(checkpoint=args.checkpoint, device=args.device,
                                                     num_candidates=args.candidates))
    store = ProcessedSampleStore(resolve_path(pred.cfg["dataset"]["processed_dir"]))
    ids = [args.sample_id] if args.sample_id else read_split(
        resolve_path(pred.cfg["dataset"]["splits_dir"]) / f"{args.split}.json")[: args.n]
    saved = {}
    for sid in ids:
        s = store.load(sid)
        obs = {"images": s["images"], "lidar": s["lidar"], "instruction": s["text"],
               "state": s["state_raw"]}
        out = pred.predict(obs)
        gt = s["actions"]
        print(f"{sid}: '{s['text']}'  steer[0,32,63]={out['steering_angle_rad'][[0, 32, 63]].round(3)} rad  "
              f"vel[0,32,63]={out['velocity_mps'][[0, 32, 63]].round(2)} m/s | GT steer={gt[[0, 32, 63], 0].round(3)} "
              f"vel={gt[[0, 32, 63], 1].round(2)}")
        saved[sid] = out["candidates"]
    if args.save:
        np.savez(args.save, **saved)


if __name__ == "__main__":
    main()
