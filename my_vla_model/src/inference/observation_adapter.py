"""Raw observation -> model batch, using exactly the same preprocessors as training.

observation = {
  "images": ndarray uint8 [T, Ncam, H, W, 3]  (or nested list [T][Ncam] of HxWx3 arrays; any size),
  "lidar": ndarray float [N, 3|4] in the EGO frame (x fwd, y left, z up),
  "instruction": str,
  "state": {"speed": m/s, "steering_angle": rad, "yaw_rate": rad/s, "longitudinal_accel": m/s^2,
            "prev_steering_cmd": rad, "prev_velocity_cmd": m/s}   # or a raw ndarray in field order
}
"""
from __future__ import annotations

import numpy as np
import torch

from vla.data.camera_preprocessor import CameraPreprocessor
from vla.data.language_preprocessor import LanguagePreprocessor
from vla.data.lidar_preprocessor import LidarPreprocessor
from vla.data.vehicle_state_preprocessor import VehicleStatePreprocessor


class ObservationAdapter:
    def __init__(self, cfg: dict, tokenizer=None):
        self.cam, self.lidar = CameraPreprocessor(cfg), LidarPreprocessor(cfg)
        self.lang, self.state = LanguagePreprocessor(cfg, tokenizer), VehicleStatePreprocessor(cfg)

    def __call__(self, obs: dict, device="cpu") -> dict:
        imgs = obs["images"]
        if not isinstance(imgs, np.ndarray):
            imgs = self.cam.prepare_stored(imgs)
        if imgs.shape[0] != self.cam.num_frames or imgs.shape[1] != len(self.cam.cameras):
            raise ValueError(f"expected images [T={self.cam.num_frames}, Ncam={len(self.cam.cameras)}, H, W, 3], got {imgs.shape}")
        pts = self.lidar.prepare_stored(np.asarray(obs["lidar"], np.float32))
        pil = self.lidar.pillarize(pts, training=False)
        ids, mask = self.lang(obs.get("instruction", ""))
        st = obs["state"]
        raw = self.state.from_dict(st) if isinstance(st, dict) else np.asarray(st, np.float32)
        batch = {"images": self.cam(imgs)[None], "pillars": torch.from_numpy(pil["pillars"])[None],
                 "pillar_coords": torch.from_numpy(pil["coords"])[None],
                 "pillar_num_points": torch.from_numpy(pil["num_points"])[None],
                 "input_ids": torch.from_numpy(ids)[None], "attention_mask": torch.from_numpy(mask)[None],
                 "state": self.state.normalize(raw)[None]}
        return {k: v.to(device) for k, v in batch.items()}
