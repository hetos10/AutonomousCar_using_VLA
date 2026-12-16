"""Batching. Tensors are stacked (point clouds are padded to the largest pillar count in the batch);
string/int metadata become python lists."""
from __future__ import annotations

import torch

_PAD_KEYS = {"pillars": 0.0, "pillar_coords": 0, "pillar_num_points": 0}


def vla_collate(items: list[dict]) -> dict:
    batch: dict = {}
    for key in items[0]:
        vals = [it[key] for it in items]
        if isinstance(vals[0], torch.Tensor):
            if key in _PAD_KEYS:
                n = max(v.shape[0] for v in vals)
                padded = []
                for v in vals:
                    if v.shape[0] < n:
                        pad = v.new_full((n - v.shape[0], *v.shape[1:]), _PAD_KEYS[key])
                        v = torch.cat([v, pad], 0)
                    padded.append(v)
                vals = padded
            batch[key] = torch.stack(vals, 0)
        elif key == "wheelbase":
            batch[key] = torch.tensor(vals, dtype=torch.float32)
        else:
            batch[key] = vals
    return batch


def move_batch_to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
