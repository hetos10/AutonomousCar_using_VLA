#!/usr/bin/env python
"""Download selected clips of nvidia/PhysicalAI-Autonomous-Vehicles with NVIDIA's physical_ai_av kit.

Prerequisites (see data/README.md): HF account, dataset license accepted on the dataset page, token in HF_TOKEN
(or `huggingface-cli login`), `pip install physical_ai_av`. Data is stored OUTSIDE git (dataset.local_dir).

  python scripts/download_dataset.py --max-clips 20
  python scripts/download_dataset.py --clip-ids <id> <id>
  python scripts/download_dataset.py --max-clips 20 --verify          # only check that files are present
Downloads are chunk based (one chunk holds many clips) so a few clips can still pull GBs; the kit asks for
confirmation above ``--confirm-gb``.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla import load_configs, resolve_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--clip-ids", nargs="*", default=None)
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--confirm-gb", type=float, default=10.0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    try:
        from physical_ai_av import PhysicalAIAVDatasetInterface
    except ImportError:
        sys.exit("physical_ai_av is not installed: pip install physical_ai_av")
    cfg = load_configs(resolve_path(args.config_dir), args.profile, args.set)
    d = cfg["dataset"]
    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path(args.local_dir or d["local_dir"]).expanduser()
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        ds = PhysicalAIAVDatasetInterface(revision=d.get("revision"), token=token, local_dir=local_dir,
                                          confirm_download_threshold_gb=args.confirm_gb)
    except Exception as e:                      # gated dataset / auth problems are the common failure
        sys.exit(f"Could not open the dataset ({type(e).__name__}: {e}).\n"
                 "Did you accept the license at https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles "
                 "and set HF_TOKEN?")
    feats = [*cfg["camera"]["cameras"], cfg["lidar"]["feature"], "egomotion", "sensor_extrinsics",
             "camera_intrinsics", "vehicle_dimensions"]
    clip_ids = args.clip_ids
    if not clip_ids:
        fp = ds.feature_presence
        cols = [c for c in [*cfg["camera"]["cameras"], cfg["lidar"]["feature"], "egomotion"] if c in fp.columns]
        ok = fp[cols].all(axis=1)
        clip_ids = list(fp.index[ok])[: args.max_clips or int(d["max_clips"])]
    print(f"{len(clip_ids)} clips, features: {feats}")
    missing = []
    for i, cid in enumerate(clip_ids, 1):
        if args.verify:
            chunk = ds.get_clip_chunk(cid)
            for f in feats:
                name = ds.features.get_chunk_feature_filename(chunk, f)
                if not ds.is_file_cached(name):
                    missing.append((cid, f))
        else:
            print(f"[{i}/{len(clip_ids)}] {cid}")
            ds.download_clip_features(cid, feats)
    manifest = {"dataset_id": d["hf_id"], "revision": d.get("revision"), "local_dir": str(local_dir),
                "clip_ids": clip_ids, "features": feats}
    (local_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.verify:
        print("complete" if not missing else f"MISSING {len(missing)} files, e.g. {missing[:3]}")
        sys.exit(1 if missing else 0)
    print("done ->", local_dir)


if __name__ == "__main__":
    main()
