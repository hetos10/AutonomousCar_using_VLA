"""PyTorch Dataset over processed samples.

Each item is a dict of tensors (see ``collate.py`` for the batched layout):
    images [T,Ncam,3,H,W]  pillars [P,N,4]  pillar_coords [P,2]  pillar_num_points [P]
    input_ids [L]  attention_mask [L]  state [S]
    actions [H,2] (normalised, training target)  actions_raw [H,2] (rad, m/s)  future_poses [H,3]
plus metadata: sample_id, clip_id, t0_us, wheelbase.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import resolve_path
from .action_preprocessor import ActionPreprocessor
from .augmentation import Augmentation
from .camera_preprocessor import CameraPreprocessor
from .language_preprocessor import LanguagePreprocessor
from .lidar_preprocessor import LidarPreprocessor
from .sample_loader import ProcessedSampleStore
from .vehicle_state_preprocessor import VehicleStatePreprocessor

log = logging.getLogger(__name__)
_NO_INSTRUCTION = "no instruction."


def read_split(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_dataset.py then scripts/generate_splits.py.")
    with open(path) as f:
        return list(json.load(f)["sample_ids"])


class VLADataset(Dataset):
    def __init__(self, cfg: dict, sample_ids: list[str], train: bool = False,
                 processed_dir: str | Path | None = None, tokenizer=None, seed: int = 0):
        d = cfg["dataset"]
        self.ids = list(sample_ids)
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.max_retries = int(d.get("max_load_retries", 5))
        self.store = ProcessedSampleStore(processed_dir or resolve_path(d["processed_dir"]))
        self.cam = CameraPreprocessor(cfg)
        self.lidar = LidarPreprocessor(cfg)
        self.lang = LanguagePreprocessor(cfg, tokenizer)
        self.state = VehicleStatePreprocessor(cfg)
        self.act = ActionPreprocessor(cfg)
        self.aug = Augmentation(cfg) if train else Augmentation({})

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        last_err = None
        for attempt in range(self.max_retries):
            j = (idx + attempt) % len(self.ids)
            try:
                return self._get(j)
            except Exception as e:                       # corrupt/missing sample: log and try the next one
                last_err = e
                log.warning("failed to load sample %s: %s", self.ids[j], e)
        raise RuntimeError(f"{self.max_retries} consecutive samples failed to load") from last_err

    def _get(self, idx: int) -> dict:
        s = self.store.load(self.ids[idx])
        if not self.act.validate(s["actions"]):
            raise ValueError("invalid action target (shape or NaN)")
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        flags = self.aug.modality_flags(rng) if self.train else {"image": False, "lidar": False, "text": False}

        img = self.cam.to_unit_float(s["images"])
        img = self.cam.normalize(self.aug.image(img, rng) if self.train else img)
        if flags["image"]:
            img = torch.zeros_like(img)

        pts = s["lidar"]
        if self.train:
            pts = self.aug.points(pts, rng)
        if flags["lidar"]:
            pts = pts[:0]
        pil = self.lidar.pillarize(pts, training=self.train, rng=rng)

        ids, mask = self.lang(_NO_INSTRUCTION if flags["text"] else s["text"])
        return {
            "images": img,
            "pillars": torch.from_numpy(pil["pillars"]),
            "pillar_coords": torch.from_numpy(pil["coords"]),
            "pillar_num_points": torch.from_numpy(pil["num_points"]),
            "input_ids": torch.from_numpy(ids),
            "attention_mask": torch.from_numpy(mask),
            "state": self.state.normalize(s["state_raw"]),
            "actions": self.act.normalize(torch.from_numpy(s["actions"])),
            "actions_raw": torch.from_numpy(s["actions"]),
            "future_poses": torch.from_numpy(s["future_poses"]),
            "sample_id": s["sample_id"], "clip_id": s["clip_id"], "t0_us": s["t0_us"],
            "wheelbase": s["wheelbase"],
        }


def build_datasets(cfg: dict, splits=("train", "validation"), tokenizer=None) -> dict[str, VLADataset]:
    d = cfg["dataset"]
    out = {}
    for name in splits:
        ids = read_split(resolve_path(d["splits_dir"]) / f"{name}.json")
        out[name] = VLADataset(cfg, ids, train=(name == "train"), tokenizer=tokenizer, seed=int(d["split"]["seed"]))
    return out


def make_splits(records: list[dict], split_cfg: dict) -> dict[str, dict]:
    """Leakage-free split: whole CLIPS are assigned to train / validation / test (never individual samples)."""
    valid = [r for r in records if r.get("valid", True)]
    by_clip: dict[str, list[str]] = {}
    for r in valid:
        by_clip.setdefault(r["clip_id"], []).append(r["sample_id"])
    clips = sorted(by_clip)
    rng = np.random.default_rng(int(split_cfg["seed"]))
    rng.shuffle(clips)
    n = len(clips)
    if n < 3:
        raise ValueError(f"need at least 3 clips to make train/validation/test splits, got {n}")
    n_val = max(1, int(round(n * float(split_cfg["validation"]))))
    n_test = max(1, int(round(n * float(split_cfg["test"]))))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("split ratios leave no training clips")
    assign = {"train": clips[:n_train], "validation": clips[n_train:n_train + n_val], "test": clips[n_train + n_val:]}
    out = {}
    for name, cl in assign.items():
        out[name] = {"split": name, "seed": int(split_cfg["seed"]), "ratios": {k: split_cfg[k] for k in ("train", "validation", "test")},
                     "num_clips": len(cl), "clip_ids": sorted(cl),
                     "sample_ids": sorted(sid for c in cl for sid in by_clip[c])}
    seen = [set(v["clip_ids"]) for v in out.values()]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), "clip leakage between splits"
    return out
