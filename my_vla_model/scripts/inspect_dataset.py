#!/usr/bin/env python
"""Understand the dataset BEFORE training. Prints what is really in a clip and checks every assumption the
preprocessing code makes (timestamp unit, curvature sign, LiDAR layout and frame, camera names).

  python scripts/inspect_dataset.py                       # first suitable clip of the real dataset
  python scripts/inspect_dataset.py --clip-id <uuid>
  python scripts/inspect_dataset.py --processed           # inspect data/processed instead (works offline)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from vla import load_configs, resolve_path  # noqa: E402


def inspect_processed(cfg):
    from vla.data import ProcessedSampleStore
    store = ProcessedSampleStore(resolve_path(cfg["dataset"]["processed_dir"]))
    ids = store.list_ids()
    print(f"{len(ids)} processed samples in {store.root}")
    for sid in ids[:3]:
        s = store.load(sid)
        print(f"\n{sid} clip={s['clip_id']} t0_us={s['t0_us']}\n  images {s['images'].shape} {s['images'].dtype}"
              f"\n  lidar {s['lidar'].shape} range x[{s['lidar'][:,0].min():.1f},{s['lidar'][:,0].max():.1f}]"
              f"\n  text: {s['text']!r}\n  state: {np.round(s['state_raw'], 3)}"
              f"\n  actions steer[{s['actions'][:,0].min():.3f},{s['actions'][:,0].max():.3f}] "
              f"vel[{s['actions'][:,1].min():.2f},{s['actions'][:,1].max():.2f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--clip-id", default=None)
    ap.add_argument("--processed", action="store_true")
    args = ap.parse_args()
    cfg = load_configs(resolve_path(args.config_dir), args.profile, args.set)
    if args.processed:
        return inspect_processed(cfg)

    from vla.data.sample_loader import PhysicalAISampleSource
    src = PhysicalAISampleSource(cfg, token=os.environ.get("HF_TOKEN") or None)
    ds = src.ds
    print("== features.csv ==")
    print(ds.features.features_df.drop(columns=["clip_files_in_zip"], errors="ignore").to_string())
    print("\n== feature presence (fraction of clips) ==")
    print(ds.feature_presence.mean().round(3).to_string())
    clip = args.clip_id or (src.candidate_clip_ids(1) or [None])[0]
    if clip is None:
        sys.exit("no clip has all required modalities")
    print(f"\n== clip {clip} ==")
    ds.download_clip_features(clip, src.required_features())

    ego = ds.get_clip_feature(clip, "egomotion")
    t_lo, t_hi = ego.time_range
    print(f"egomotion time range: {t_lo} .. {t_hi}  (span {(t_hi - t_lo)})  -> if span ~ 2e7 the unit is microseconds "
          f"(config dataset.timestamp_unit = {cfg['dataset']['timestamp_unit']})")
    ts = np.linspace(t_lo, t_hi, 200).astype(np.int64)
    st = ego(ts)
    pos = np.asarray(st.pose.translation); speed = np.linalg.norm(np.asarray(st.velocity), axis=1)
    curv = np.asarray(st.curvature).reshape(-1)
    yaw = np.unwrap(np.arctan2(np.asarray(st.pose.rotation.as_matrix())[:, 1, 0], np.asarray(st.pose.rotation.as_matrix())[:, 0, 0]))
    dt_s = (ts[1] - ts[0]) / src.ts_per_s
    yaw_rate_obs = np.gradient(yaw, dt_s)
    pred = speed * curv
    m = speed > 2.0
    corr = np.corrcoef(yaw_rate_obs[m], pred[m])[0, 1] if m.sum() > 5 else float("nan")
    print(f"speed [{speed.min():.2f}, {speed.max():.2f}] m/s | curvature [{curv.min():.3f}, {curv.max():.3f}] 1/m")
    print(f"curvature sign check: corr(yaw_rate from poses, speed*curvature) = {corr:.3f}  "
          f"(+1 => curvature>0 means LEFT as assumed; -1 => flip the sign in ActionPreprocessor)")
    try:
        print("vehicle dimensions:", ds.get_clip_feature(clip, "vehicle_dimensions"))
    except Exception as e:
        print("vehicle_dimensions unavailable:", e)
    extr = ds.get_clip_feature(clip, "sensor_extrinsics")
    print("sensors with extrinsics:", sorted(extr.sensor_poses))
    for cam in cfg["camera"]["cameras"]:
        r = ds.get_clip_feature(clip, cam)
        img, _ = r.decode_images_from_timestamps(np.array([ts[len(ts) // 2]]))
        print(f"{cam}: {len(r.timestamps)} frames, frame shape {img.shape[1:]}, fps ~ "
              f"{src.ts_per_s / np.median(np.diff(r.timestamps)):.1f}")
    lid = ds.get_clip_feature(clip, cfg["lidar"]["feature"])
    print("\n== lidar object ==", type(lid))
    items = lid.items() if isinstance(lid, dict) else [("df", lid)]
    for k, v in items:
        if hasattr(v, "columns"):
            print(f"[{k}] DataFrame {v.shape} columns={list(v.columns)}\n{v.head(3).to_string()[:1200]}")
        else:
            print(f"[{k}] {type(v)}")
    try:
        pts = src._points_from_lidar(lid, int(ts[len(ts) // 2]), extr)
        print(f"\nparsed lidar spin: {pts.shape}, ego-frame x[{pts[:,0].min():.1f},{pts[:,0].max():.1f}] "
              f"y[{pts[:,1].min():.1f},{pts[:,1].max():.1f}] z[{pts[:,2].min():.1f},{pts[:,2].max():.1f}]")
        print("sanity: ground should sit near z ~ -(sensor height) in ego frame; if the cloud looks tilted/offset, "
              "set lidar.source_frame accordingly (sensor|ego).")
    except Exception as e:
        print("\nLIDAR PARSE FAILED:", e, "\n-> adapt PhysicalAISampleSource._points_from_lidar to the layout above.")
    print("\nnext: python scripts/prepare_dataset.py --source physicalai")


if __name__ == "__main__":
    main()
