"""LiDAR point clouds -> PointPillars inputs.

Stored format : float32 [N, 4] (x, y, z, intensity) in the EGO frame (filtered + subsampled).
Model format  : pillars [P, Npts, 4], coords [P, 2] = (ix, iy), num_points [P]  (num_points == 0 -> padding)

Grid convention: ix indexes x (forward), iy indexes y (left). BEV canvas = [C, nx, ny].
"""
from __future__ import annotations

import numpy as np


class LidarPreprocessor:
    def __init__(self, cfg: dict):
        c = cfg["lidar"]
        self.range = np.asarray(c["point_cloud_range"], dtype=np.float32)
        self.pillar_size = np.asarray(c["pillar_size"], dtype=np.float32)
        self.max_points = int(c["max_points_per_pillar"])
        self.max_pillars = int(c["max_pillars"])
        self.max_raw = int(c["max_raw_points"])
        self.ego_box = c.get("remove_ego_box")
        self.source_frame = c.get("source_frame", "ego")
        self.nx = int(round((self.range[3] - self.range[0]) / self.pillar_size[0]))
        self.ny = int(round((self.range[4] - self.range[1]) / self.pillar_size[1]))

    @property
    def grid_shape(self) -> tuple[int, int]:
        return self.nx, self.ny

    # ---------------------------------------------------------------- raw -> stored
    @staticmethod
    def transform_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
        """Apply p' = R p + t to the xyz columns (e.g. sensor -> ego using the extrinsics)."""
        out = points.copy()
        out[:, :3] = points[:, :3] @ np.asarray(rotation).T + np.asarray(translation)[None]
        return out

    def prepare_stored(self, points: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Remove invalid points, the ego vehicle, out-of-range points; subsample; return float32 [N, 4]."""
        pts = np.asarray(points, dtype=np.float32)
        if pts.shape[1] == 3:
            pts = np.concatenate([pts, np.zeros((len(pts), 1), np.float32)], axis=1)
        pts = pts[:, :4]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if self.ego_box is not None and len(pts):
            x0, y0, x1, y1 = self.ego_box
            inside = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
            pts = pts[~inside]
        pts = self.crop(pts)
        if len(pts) > self.max_raw:
            rng = rng or np.random.default_rng(0)
            pts = pts[rng.choice(len(pts), self.max_raw, replace=False)]
        return pts.astype(np.float32)

    def crop(self, pts: np.ndarray) -> np.ndarray:
        r = self.range
        m = ((pts[:, 0] >= r[0]) & (pts[:, 0] < r[3]) & (pts[:, 1] >= r[1]) & (pts[:, 1] < r[4]) &
             (pts[:, 2] >= r[2]) & (pts[:, 2] < r[5]))
        return pts[m]

    # ---------------------------------------------------------------- stored -> pillars
    def pillarize(self, points: np.ndarray, training: bool = False,
                  rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        P, N = self.max_pillars, self.max_points
        pillars = np.zeros((P, N, 4), np.float32)
        coords = np.zeros((P, 2), np.int64)
        num_points = np.zeros((P,), np.int64)
        pts = self.crop(np.asarray(points, np.float32).reshape(-1, 4)) if len(points) else np.zeros((0, 4), np.float32)
        if len(pts) == 0:
            return {"pillars": pillars, "coords": coords, "num_points": num_points}
        rng = rng or np.random.default_rng(0)
        if training:                                    # random in-pillar point selection when > N
            pts = pts[rng.permutation(len(pts))]
        ix = np.floor((pts[:, 0] - self.range[0]) / self.pillar_size[0]).astype(np.int64)
        iy = np.floor((pts[:, 1] - self.range[1]) / self.pillar_size[1]).astype(np.int64)
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        pts, ix, iy = pts[valid], ix[valid], iy[valid]
        if len(pts) == 0:
            return {"pillars": pillars, "coords": coords, "num_points": num_points}
        keys = ix * self.ny + iy
        uniq, inv = np.unique(keys, return_inverse=True)
        n_u = len(uniq)
        if n_u > P:                                     # keep nearest P pillars (random subset in training)
            if training:
                sel = rng.choice(n_u, P, replace=False)
            else:
                ux = (uniq // self.ny) * self.pillar_size[0] + self.range[0]
                uy = (uniq % self.ny) * self.pillar_size[1] + self.range[1]
                sel = np.argsort(ux ** 2 + uy ** 2, kind="stable")[:P]
            pid_of_uniq = -np.ones(n_u, np.int64)
            pid_of_uniq[sel] = np.arange(len(sel))
            sel_keys = uniq[sel]
        else:
            pid_of_uniq = np.arange(n_u, dtype=np.int64)
            sel_keys = uniq
        pid = pid_of_uniq[inv]
        m = pid >= 0
        pts, pid = pts[m], pid[m]
        order = np.argsort(pid, kind="stable")
        pts, pid = pts[order], pid[order]
        n_sel = len(sel_keys)
        first = np.searchsorted(pid, np.arange(n_sel))
        rank = np.arange(len(pid)) - first[pid]
        keep = rank < N
        pillars[pid[keep], rank[keep]] = pts[keep]
        num_points[:n_sel] = np.bincount(pid[keep], minlength=n_sel)
        coords[:n_sel, 0] = sel_keys // self.ny
        coords[:n_sel, 1] = sel_keys % self.ny
        return {"pillars": pillars, "coords": coords, "num_points": num_points}
