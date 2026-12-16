#!/usr/bin/env python
"""Run the complete preprocessing pipeline: raw samples -> synchronised, model-ready .npz files + manifest.

  python scripts/prepare_dataset.py --source physicalai --max-clips 50      # real data (after download)
  python scripts/prepare_dataset.py --source synthetic --profile tiny        # pipeline smoke test (NOT real data)
  python scripts/prepare_dataset.py --stats                                  # print vehicle-state mean/std of processed data
"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from vla import load_configs, resolve_path  # noqa: E402
from vla.data import (PhysicalAISampleSource, ProcessedSampleStore, SyntheticSampleSource,  # noqa: E402
                      prepare_samples, write_json)

PREPROCESSING_VERSION = "1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. dataset.max_clips=10")
    ap.add_argument("--source", choices=["physicalai", "synthetic"], default="physicalai")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--out-dir", default=None, help="processed dir (default: dataset.processed_dir)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--stats", action="store_true", help="only compute vehicle-state statistics of processed data")
    args = ap.parse_args()

    cfg = load_configs(resolve_path(args.config_dir), args.profile, args.set)
    d = cfg["dataset"]
    out_dir = resolve_path(args.out_dir or d["processed_dir"])
    store = ProcessedSampleStore(out_dir)

    if args.stats:
        ids = store.list_ids()
        if not ids:
            sys.exit(f"no processed samples in {out_dir}")
        st = np.stack([store.load(i)["state_raw"] for i in ids])
        print("# paste into configs/vehicle_state_config.yaml")
        print("mean:", [round(float(x), 4) for x in np.nanmean(st, 0)])
        print("std: ", [round(float(max(x, 1e-3)), 4) for x in np.nanstd(st, 0)])
        return

    if args.source == "synthetic":
        source = SyntheticSampleSource(cfg)
        meta_extra = {"synthetic": True, "note": "procedurally generated toy data - NOT driving data"}
    else:
        token = os.environ.get("HF_TOKEN") or None
        src = PhysicalAISampleSource(cfg, token=token)
        source = src.iter_samples(args.max_clips or int(d["max_clips"]), seed=int(d["split"]["seed"]))
        meta_extra = {"synthetic": False}

    records, stats = prepare_samples(source, cfg, store, overwrite=args.overwrite)
    manifest_path = resolve_path(args.manifest or d["manifest_path"])
    manifest = {
        "dataset_id": d["hf_id"] if args.source == "physicalai" else "synthetic",
        "dataset_revision": d.get("revision"),
        "download_date": dt.date.today().isoformat(),
        "selected_split": None,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing": {"image_size": cfg["camera"]["image_size"], "cameras": cfg["camera"]["cameras"],
                          "num_frames": cfg["camera"]["num_frames"], "lidar_range": cfg["lidar"]["point_cloud_range"],
                          "horizon": d["horizon_steps"], "dt": d["dt"], "timestamp_unit": d["timestamp_unit"],
                          "profile": args.profile},
        "sensor_availability": {"cameras": True, "lidar": True, "egomotion": True},
        "processed_dir": str(out_dir),
        "num_samples": len(records), "num_clips": len({r["clip_id"] for r in records}),
        "samples": records, **meta_extra,
    }
    write_json(manifest_path, manifest)
    print(f"processed: {stats} -> {len(records)} samples in {out_dir}\nmanifest: {manifest_path}")


if __name__ == "__main__":
    main()
