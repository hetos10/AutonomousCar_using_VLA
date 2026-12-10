"""Raw dataset access, separated from model-specific preprocessing.

Three pieces live here:

* ``ProcessedSampleStore``     - read/write the model-ready ``.npz`` samples in ``data/processed``.
* ``SyntheticSampleSource``    - procedurally generated toy driving scenes. ONLY for exercising the
                                 pipeline end-to-end (tests, smoke training). It is not driving data.
* ``PhysicalAISampleSource``   - reads the real NVIDIA PhysicalAI-Autonomous-Vehicles dataset through
                                 NVIDIA's ``physical_ai_av`` developer kit.

A *raw sample* is a dict with:
    sample_id, clip_id (str); t0_us (int); images uint8 [T, Ncam, H, W, 3]; lidar float32 [N, >=3] (ego frame);
    text str | None; state_raw float32 [S]; actions float32 [H, 2] (steer rad, speed m/s);
    future_poses float32 [H, 3] (x, y, yaw in the ego frame at t0); wheelbase float
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

import numpy as np

from .action_preprocessor import ActionPreprocessor
from .camera_preprocessor import CameraPreprocessor
from .lidar_preprocessor import LidarPreprocessor
from .language_preprocessor import generate_instruction

log = logging.getLogger(__name__)


# ======================================================================================= store
class ProcessedSampleStore:
    """One compressed ``.npz`` per sample: images, lidar, text, state(raw), actions(raw), future_poses, meta."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, sample_id: str) -> Path:
        return self.root / f"{sample_id}.npz"

    def exists(self, sample_id: str) -> bool:
        return self.path(sample_id).exists()

    def list_ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.npz"))

    def save(self, s: dict) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(s["sample_id"])
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, images=s["images"], lidar=np.asarray(s["lidar"], np.float32), text=np.array(s["text"]),
            state=np.asarray(s["state_raw"], np.float32), actions=np.asarray(s["actions"], np.float32),
            future_poses=np.asarray(s["future_poses"], np.float32), clip_id=np.array(s["clip_id"]),
            t0_us=np.array(int(s["t0_us"]), np.int64), wheelbase=np.array(float(s["wheelbase"]), np.float32))
        tmp.replace(p)
        return p

    def load(self, sample_id: str) -> dict:
        with np.load(self.path(sample_id), allow_pickle=False) as z:
            return {"sample_id": sample_id, "images": z["images"], "lidar": z["lidar"], "text": str(z["text"]),
                    "state_raw": z["state"], "actions": z["actions"], "future_poses": z["future_poses"],
                    "clip_id": str(z["clip_id"]), "t0_us": int(z["t0_us"]), "wheelbase": float(z["wheelbase"])}


# ===================================================================================== synthetic
def _rollout_np(actions: np.ndarray, wheelbase: float, dt: float) -> np.ndarray:
    """Kinematic bicycle rollout (rear axle). actions [H,2] -> poses [H,3]; same model as benchmark/common."""
    x = y = th = 0.0
    out = np.zeros((len(actions), 3), np.float32)
    for k, (delta, v) in enumerate(actions):
        x += v * np.cos(th) * dt
        y += v * np.sin(th) * dt
        th += v / wheelbase * np.tan(delta) * dt
        out[k] = (x, y, th)
    return out


class SyntheticSampleSource:
    """Toy scenes where text, image, LiDAR and state are all (noisily) consistent with the future controls."""
    MANEUVERS = ("straight", "left", "right", "stop", "slow")

    def __init__(self, cfg: dict, num_clips: int | None = None, samples_per_clip: int | None = None,
                 seed: int | None = None, image_hw: tuple[int, int] | None = None, num_lidar_points: int = 3000):
        d = cfg["dataset"]
        syn = d.get("synthetic", {})
        self.num_clips = int(num_clips or syn.get("num_clips", 8))
        self.samples_per_clip = int(samples_per_clip or syn.get("samples_per_clip", 8))
        self.seed = int(syn.get("seed", 0) if seed is None else seed)
        self.horizon = int(d["horizon_steps"])
        self.dt = float(d["dt"])
        self.hw = tuple(image_hw or cfg["camera"]["image_size"])
        self.num_frames = int(cfg["camera"]["num_frames"])
        self.num_cams = len(cfg["camera"]["cameras"])
        self.n_lidar = int(num_lidar_points)
        self.actions = ActionPreprocessor(cfg)
        self.wheelbase = float(cfg["vehicle"]["wheelbase_m"])
        self.state_dim = len(cfg["vehicle_state"]["fields"])

    def clip_ids(self) -> list[str]:
        return [f"syn_clip_{i:04d}" for i in range(self.num_clips)]

    def __iter__(self) -> Iterator[dict]:
        for ci in range(self.num_clips):
            for k in range(self.samples_per_clip):
                yield self.make_sample(ci, k)

    # ------------------------------------------------------------------------------------
    def make_sample(self, clip_idx: int, k: int) -> dict:
        rng = np.random.default_rng(self.seed * 1_000_003 + clip_idx * 1009 + k)
        H, dt = self.horizon, self.dt
        m = self.MANEUVERS[int(rng.integers(len(self.MANEUVERS)))]
        v0 = float(rng.uniform(4.0, 15.0))
        steps = np.arange(1, H + 1, dtype=np.float32)
        steer = rng.normal(0.0, 0.004, H).astype(np.float32)
        speed = np.full(H, v0, np.float32) + rng.normal(0, 0.05, H).astype(np.float32)
        peak = 0.0
        if m in ("left", "right"):
            peak = float(rng.uniform(0.12, 0.3)) * (1 if m == "left" else -1)
            u = np.clip((steps - 10) / 24.0, 0, 1)
            steer += peak * (u * u * (3 - 2 * u)).astype(np.float32)
            speed *= 0.8
        elif m == "stop":
            speed = np.maximum(0.0, v0 * (1 - steps / rng.uniform(30, 50))).astype(np.float32)
        elif m == "slow":
            speed = (v0 * (1 - 0.5 * steps / H)).astype(np.float32)
        actions = self.actions.clip(np.stack([steer, speed], -1)).astype(np.float32)
        poses = _rollout_np(actions, self.wheelbase, dt)
        text = generate_instruction(poses, actions[:, 1], v0, variant=int(rng.integers(0, 3)))
        delta0 = float(actions[0, 0])
        state = np.zeros(self.state_dim, np.float32)
        state[:6] = [v0, delta0, v0 * np.tan(delta0) / self.wheelbase, rng.normal(0, 0.3), delta0, v0][: self.state_dim]
        return {"sample_id": f"syn_{clip_idx:04d}_{k:03d}", "clip_id": f"syn_clip_{clip_idx:04d}",
                "t0_us": int((k + 20) * 1_000_000), "images": self._render(rng, m, peak, v0),
                "lidar": self._lidar(rng, m), "text": text, "state_raw": state,
                "actions": actions, "future_poses": poses, "wheelbase": self.wheelbase}

    def _render(self, rng, maneuver: str, peak: float, v0: float) -> np.ndarray:
        h, w = self.hw
        frames = np.zeros((self.num_frames, self.num_cams, h, w, 3), np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        horizon_y = int(h * 0.45)
        for t in range(self.num_frames):
            for c in range(self.num_cams):
                img = np.zeros((h, w, 3), np.float32)
                img[:horizon_y] = (150, 180, 220)                     # sky
                img[horizon_y:] = (70, 110, 60)                       # grass
                vx = w / 2 + np.clip(peak, -0.35, 0.35) * w * 1.2     # vanishing point shifts toward the turn
                depth = np.clip((yy - horizon_y) / max(1, h - horizon_y), 0, 1)
                centre = vx + (w / 2 - vx) * depth
                half = (0.08 + 0.45 * depth) * w * 0.5
                road = (yy >= horizon_y) & (np.abs(xx - centre) <= half)
                img[road] = (60, 60, 65)
                lane = road & (np.abs(xx - centre) <= np.maximum(1, half * 0.03)) & ((yy // 4 + t) % 2 == 0)
                img[lane] = (230, 230, 120)
                if maneuver in ("stop", "slow"):                      # obstacle ahead
                    size = 0.12 if maneuver == "stop" else 0.07
                    cy = horizon_y + int((0.25 + 0.15 * t) * (h - horizon_y) * (1.4 if maneuver == "stop" else 0.8))
                    bw, bh = int(size * w), int(size * h * 1.2)
                    x0 = int(np.clip(w / 2 - bw / 2, 0, w - 1)); y0 = int(np.clip(cy - bh, 0, h - 1))
                    img[y0:min(h, y0 + bh), x0:min(w, x0 + bw)] = (200, 40, 40)
                img *= rng.uniform(0.85, 1.15)
                img += rng.normal(0, 4.0, img.shape)
                frames[t, c] = np.clip(img, 0, 255).astype(np.uint8)
        return frames

    def _lidar(self, rng, maneuver: str) -> np.ndarray:
        n = self.n_lidar
        r = np.sqrt(rng.uniform(1.0, 1.0, n) * rng.uniform(0, 1, n)) * 24.0
        a = rng.uniform(-np.pi, np.pi, n)
        pts = np.stack([r * np.cos(a), r * np.sin(a), rng.normal(-1.7, 0.03, n), rng.uniform(0, 1, n)], 1)
        if maneuver in ("stop", "slow"):
            d = rng.uniform(8, 14) if maneuver == "stop" else rng.uniform(14, 22)
            k = 250
            obs = np.stack([d + rng.normal(0, 0.4, k), rng.normal(0, 0.6, k), rng.uniform(-1.6, 0.2, k),
                            rng.uniform(0.5, 1, k)], 1)
            pts = np.concatenate([pts, obs], 0)
        return pts.astype(np.float32)


# ======================================================================================= real PAI
class LidarFormatError(RuntimeError):
    pass


class PhysicalAISampleSource:
    """Builds raw samples from NVIDIA PhysicalAI-Autonomous-Vehicles via ``physical_ai_av``.

    UNVERIFIED AGAINST THE LIVE DATASET: the dataset is license-gated and was not accessible while this
    code was written. Egomotion/camera/calibration access follows the physical_ai_av 0.2.2 API; the LiDAR
    column layout is handled heuristically (see ``_points_from_lidar``). Run ``scripts/inspect_dataset.py``
    first and adjust ``_points_from_lidar`` / the timestamp unit if it reports something different.
    """
    TS_PER_SEC = {"us": 1e6, "ns": 1e9, "s": 1.0}

    def __init__(self, cfg: dict, token: str | bool | None = None, local_dir: str | None = None):
        from physical_ai_av import PhysicalAIAVDatasetInterface  # lazy: optional dependency
        d = cfg["dataset"]
        self.cfg = cfg
        self.ds = PhysicalAIAVDatasetInterface(
            revision=d.get("revision"), token=token,
            local_dir=Path(local_dir or d["local_dir"]).expanduser())
        self.ts_per_s = self.TS_PER_SEC[d.get("timestamp_unit", "us")]
        self.cameras = list(cfg["camera"]["cameras"])
        self.lidar_feature = cfg["lidar"]["feature"]
        self.actions = ActionPreprocessor(cfg)
        self.cam_pre = CameraPreprocessor(cfg)
        self.horizon, self.dt = int(d["horizon_steps"]), float(d["dt"])
        self.history_s = float(d["history_s"])
        self.n_frames = int(cfg["camera"]["num_frames"])
        self.frame_interval_s = float(cfg["camera"]["frame_interval_s"])
        self.samples_per_clip = int(d["samples_per_clip"])
        self.flt = d.get("filters", {})
        self.state_fields = list(cfg["vehicle_state"]["fields"])

    # ----------------------------------------------------------------------------- selection
    def required_features(self) -> list[str]:
        return [*self.cameras, self.lidar_feature, "egomotion", "sensor_extrinsics",
                "camera_intrinsics", "vehicle_dimensions"]

    def candidate_clip_ids(self, max_clips: int, seed: int = 0) -> list[str]:
        fp = self.ds.feature_presence
        cols = [c for c in [*self.cameras, self.lidar_feature, "egomotion"] if c in fp.columns]
        ok = fp[cols].all(axis=1) if cols else fp.iloc[:, 0].astype(bool)
        ids = list(fp.index[ok])
        np.random.default_rng(seed).shuffle(ids)
        return ids[:max_clips]

    def iter_samples(self, max_clips: int, seed: int = 0) -> Iterator[dict]:
        for clip_id in self.candidate_clip_ids(max_clips, seed):
            yield from self.iter_clip_samples(clip_id)

    # ----------------------------------------------------------------------------- per clip
    def iter_clip_samples(self, clip_id: str) -> Iterator[dict]:
        ds = self.ds
        ds.download_clip_features(clip_id, self.required_features())
        ego = ds.get_clip_feature(clip_id, "egomotion")
        extr = ds.get_clip_feature(clip_id, "sensor_extrinsics")
        try:
            wheelbase = float(ds.get_clip_feature(clip_id, "vehicle_dimensions").wheelbase)
        except Exception:                                     # fall back to the configured wheelbase
            wheelbase = float(self.cfg["vehicle"]["wheelbase_m"])
        readers = {c: ds.get_clip_feature(clip_id, c) for c in self.cameras}
        lidar_obj = ds.get_clip_feature(clip_id, self.lidar_feature)

        t_lo, t_hi = (int(v) for v in ego.time_range)
        step = int(self.dt * self.ts_per_s)
        margin_lo = int(max(self.history_s, (self.n_frames - 1) * self.frame_interval_s) * self.ts_per_s)
        start, stop = t_lo + margin_lo, t_hi - (self.horizon + 1) * step
        if stop <= start:
            return
        t0s = np.linspace(start, stop, self.samples_per_clip).astype(np.int64)
        for j, t0 in enumerate(t0s):
            try:
                s = self._build(clip_id, j, int(t0), ego, extr, wheelbase, readers, lidar_obj, step)
            except LidarFormatError:
                raise
            except Exception as e:                           # skip bad windows, keep going
                log.warning("skip %s t0=%s: %s", clip_id, t0, e)
                continue
            if s is not None:
                yield s
        for r in readers.values():
            getattr(r, "close", lambda: None)()

    def _build(self, clip_id, j, t0, ego, extr, wheelbase, readers, lidar_obj, step) -> dict | None:
        H = self.horizon
        ts = t0 + step * np.arange(0, H + 1)                  # t0 .. t0+H*dt
        st = ego(ts)
        pos = np.asarray(st.pose.translation, np.float64)
        rot = np.asarray(st.pose.rotation.as_matrix(), np.float64)
        vel = np.asarray(st.velocity, np.float64)
        speed = np.linalg.norm(vel, axis=-1)
        curv = np.asarray(st.curvature, np.float64).reshape(-1)
        acc = np.asarray(st.acceleration, np.float64)
        future = slice(1, H + 1)
        actions = self.actions.controls_from_motion(speed[future], curv[future], wheelbase)
        poses = self.actions.relative_poses(pos[future], rot[future], pos[0], rot[0])
        if not self.actions.validate(actions) or not np.isfinite(poses).all():
            return None
        if np.abs(curv[future]).max() > float(self.flt.get("max_abs_curvature", 1e9)):
            return None
        if speed[future].max() < float(self.flt.get("min_future_speed_mps", 0.0)):
            return None

        # state at t0 (+ previous command at t0 - dt)
        prev = ego(np.array([t0 - step]))
        prev_speed = float(np.linalg.norm(np.asarray(prev.velocity)[0]))
        prev_steer = float(np.arctan(wheelbase * np.asarray(prev.curvature).reshape(-1)[0]))
        v0 = float(speed[0]); d0 = float(np.arctan(wheelbase * curv[0]))
        a_long = float(acc[0] @ vel[0] / max(v0, 1e-3)) if v0 > 0.1 else 0.0
        state = {"speed": v0, "steering_angle": d0, "yaw_rate": v0 * curv[0], "longitudinal_accel": a_long,
                 "prev_steering_cmd": prev_steer, "prev_velocity_cmd": prev_speed}
        state_raw = np.asarray([state.get(f, np.nan) for f in self.state_fields], np.float32)

        # cameras: oldest -> newest
        frame_ts = np.array([t0 - int((self.n_frames - 1 - i) * self.frame_interval_s * self.ts_per_s)
                             for i in range(self.n_frames)], np.int64)
        per_cam = [readers[c].decode_images_from_timestamps(frame_ts)[0] for c in self.cameras]  # [Ncam][T,H,W,3]
        images = self.cam_pre.prepare_stored(
            [[per_cam[c][t] for c in range(len(self.cameras))] for t in range(self.n_frames)])

        points = self._points_from_lidar(lidar_obj, t0, extr)
        if len(points) < int(self.flt.get("min_lidar_points", 0)):
            return None
        s = {"sample_id": f"{clip_id}_{j:03d}", "clip_id": clip_id, "t0_us": int(t0), "images": images,
             "lidar": points, "text": generate_instruction(poses, actions[:, 1], v0, variant=j),
             "state_raw": state_raw, "actions": actions, "future_poses": poses, "wheelbase": wheelbase}
        return s

    # ----------------------------------------------------------------------------- lidar adapter
    def _points_from_lidar(self, lidar_obj, t0: int, extr) -> np.ndarray:
        """Return float32 [N, 4] (x, y, z, intensity) in the EGO frame for the spin closest to (<=) t0.

        >>> ADAPTER POINT <<< The raw layout of ``lidar_top_360fov`` was not verifiable here. Supported:
        (a) point-per-row DataFrame with x,y,z[,intensity] and a timestamp column (rows grouped into spins),
        (b) one-row-per-spin DataFrame whose cells hold arrays (columns x/y/z or points/xyz).
        Anything else raises ``LidarFormatError`` listing the columns so you can extend this function.
        """
        import pandas as pd
        df = None
        if isinstance(lidar_obj, pd.DataFrame):
            df = lidar_obj
        elif isinstance(lidar_obj, dict):
            df = next((v for v in lidar_obj.values() if isinstance(v, pd.DataFrame)), None)
        if df is None:
            raise LidarFormatError(f"Unsupported lidar object type: {type(lidar_obj)}")
        cols = set(df.columns)
        ts_col = next((c for c in ("reference_timestamp", "timestamp", "spin_timestamp", "start_timestamp")
                       if c in cols), None)
        if {"x", "y", "z"} <= cols:
            if ts_col is None:
                pts = df[["x", "y", "z"]].to_numpy(np.float32)
            else:
                tvals = df[ts_col].to_numpy()
                uniq = np.unique(tvals)
                cand = uniq[uniq <= t0]
                chosen = cand[-1] if len(cand) else uniq[0]
                pts = df.loc[tvals == chosen, ["x", "y", "z"]].to_numpy(np.float32)
                df = df.loc[tvals == chosen]
            inten = df["intensity"].to_numpy(np.float32)[:, None] if "intensity" in df.columns else None
        else:
            if ts_col is None:
                raise LidarFormatError(f"No timestamp column in lidar frame; columns={sorted(cols)}")
            tvals = df[ts_col].to_numpy()
            cand = np.where(tvals <= t0)[0]
            row = df.iloc[int(cand[-1]) if len(cand) else 0]
            if {"x", "y", "z"} <= cols:
                pts = np.stack([np.asarray(row[c], np.float32) for c in "xyz"], 1)
            else:
                key = next((c for c in ("points", "xyz", "point_cloud") if c in cols), None)
                if key is None:
                    raise LidarFormatError(f"Unknown lidar layout; columns={sorted(cols)}")
                pts = np.asarray(row[key], np.float32).reshape(-1, 3)
            inten = None
        pts = pts[np.isfinite(pts).all(axis=1)]
        out = np.concatenate([pts, inten[: len(pts)] if inten is not None else np.zeros((len(pts), 1), np.float32)], 1)
        if self.cfg["lidar"].get("source_frame", "sensor") == "sensor":
            T = extr.sensor_poses[self.lidar_feature]
            out = LidarPreprocessor.transform_points(out, T.rotation.as_matrix(), np.asarray(T.translation))
        return out.astype(np.float32)


def prepare_samples(source, cfg: dict, store: ProcessedSampleStore, overwrite: bool = False,
                    limit: int | None = None) -> tuple[list[dict], dict]:
    """Raw samples -> processed ``.npz`` store. Returns (records, stats). ``source`` yields raw sample dicts."""
    from .language_preprocessor import clean_text
    cam, lid = CameraPreprocessor(cfg), LidarPreprocessor(cfg)
    min_pts = int(cfg["dataset"].get("filters", {}).get("min_lidar_points", 0))
    records, stats = [], {"saved": 0, "reused": 0, "skipped_lidar": 0}
    rng = np.random.default_rng(0)
    for s in source:
        if limit is not None and len(records) >= limit:
            break
        sid = s["sample_id"]
        if store.exists(sid) and not overwrite:
            s = store.load(sid)
            stats["reused"] += 1
        else:
            imgs = np.asarray(s["images"])
            if imgs.shape[2:4] != (cam.height, cam.width):
                imgs = cam.prepare_stored([[imgs[t, c] for c in range(imgs.shape[1])] for t in range(imgs.shape[0])])
            s = {**s, "images": imgs, "lidar": lid.prepare_stored(s["lidar"], rng), "text": clean_text(s.get("text"))}
            if len(s["lidar"]) < min_pts:
                stats["skipped_lidar"] += 1
                continue
            store.save(s)
            stats["saved"] += 1
        records.append({"sample_id": sid, "clip_id": s["clip_id"], "t0_us": int(s["t0_us"]),
                        "num_lidar_points": int(len(s["lidar"])), "num_frames": int(s["images"].shape[0]),
                        "num_cameras": int(s["images"].shape[1]), "max_future_speed": float(np.max(s["actions"][:, 1])),
                        "valid": True})
    return records, stats


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
