#!/usr/bin/env python
"""Generate reproducible train / validation / test splits from the manifest (split BY CLIP to avoid leakage)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla import load_configs, resolve_path  # noqa: E402
from vla.data import make_splits, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_configs(resolve_path(args.config_dir), args.profile, args.set)
    d = cfg["dataset"]
    split_cfg = dict(d["split"])
    if args.seed is not None:
        split_cfg["seed"] = args.seed
    manifest = json.load(open(resolve_path(args.manifest or d["manifest_path"])))
    splits = make_splits(manifest["samples"], split_cfg)
    out_dir = resolve_path(args.out_dir or d["splits_dir"])
    for name, obj in splits.items():
        write_json(out_dir / f"{name}.json", obj)
        print(f"{name:10s}: {obj['num_clips']:4d} clips, {len(obj['sample_ids']):6d} samples")
    print(f"seed={split_cfg['seed']} -> {out_dir}")


if __name__ == "__main__":
    main()
