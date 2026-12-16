"""Camera frames -> normalised tensors for DINOv2.

Storage format (processed .npz): uint8 [T, Ncam, H, W, 3] already resized to ``camera.image_size``.
Model format: float32 [T, Ncam, 3, H, W], ImageNet-normalised.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class CameraPreprocessor:
    def __init__(self, cfg: dict):
        c = cfg["camera"]
        self.cameras = list(c["cameras"])
        self.num_frames = int(c["num_frames"])
        self.frame_interval_s = float(c["frame_interval_s"])
        self.height, self.width = (int(v) for v in c["image_size"])
        if self.height % 14 or self.width % 14:
            raise ValueError(f"image_size {c['image_size']} must be multiples of 14 (DINOv2 patch size)")
        self.mean = torch.tensor(c["mean"], dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(c["std"], dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.resample = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
                         "area": Image.BOX}.get(c.get("resize_interpolation", "bilinear"), Image.BILINEAR)

    @property
    def shape(self) -> tuple:
        return (self.num_frames, len(self.cameras), 3, self.height, self.width)

    def resize_frame(self, frame: np.ndarray) -> np.ndarray:
        """uint8 HxWx3 -> uint8 [self.height, self.width, 3]."""
        if frame.shape[0] == self.height and frame.shape[1] == self.width:
            return frame
        img = Image.fromarray(frame).resize((self.width, self.height), self.resample)
        return np.asarray(img, dtype=np.uint8)

    def prepare_stored(self, frames) -> np.ndarray:
        """frames: nested [T][Ncam] of HxWx3 uint8 (any size) -> uint8 [T, Ncam, H, W, 3]."""
        out = np.zeros((len(frames), len(frames[0]), self.height, self.width, 3), dtype=np.uint8)
        for t, row in enumerate(frames):
            for c, f in enumerate(row):
                out[t, c] = self.resize_frame(np.asarray(f, dtype=np.uint8))
        return out

    # ---------------------------------------------------------------- tensor conversion
    def to_unit_float(self, images: np.ndarray) -> torch.Tensor:
        """uint8 [T, Ncam, H, W, 3] -> float [T, Ncam, 3, H, W] in [0, 1] (resizing if needed)."""
        if images.shape[2] != self.height or images.shape[3] != self.width:
            images = self.prepare_stored([[images[t, c] for c in range(images.shape[1])]
                                          for t in range(images.shape[0])])
        x = torch.from_numpy(np.ascontiguousarray(images)).float() / 255.0
        return x.permute(0, 1, 4, 2, 3).contiguous()

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def __call__(self, images: np.ndarray) -> torch.Tensor:
        return self.normalize(self.to_unit_float(images))
