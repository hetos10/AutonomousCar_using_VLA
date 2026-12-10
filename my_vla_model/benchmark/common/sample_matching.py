"""Guarantee both models are evaluated on exactly the same held-out samples."""
from __future__ import annotations

import json
from pathlib import Path

from vla.data.sample_loader import ProcessedSampleStore


def matched_samples(test_split: str | Path, processed_dir: str | Path, max_samples: int | None = None) -> list[dict]:
    """Rows {sample_id, clip_id, t0_us} for every test sample, sorted by sample_id (deterministic)."""
    ids = sorted(json.load(open(test_split))["sample_ids"])
    store = ProcessedSampleStore(processed_dir)
    rows = []
    for sid in ids[: max_samples or None]:
        s = store.load(sid)
        rows.append({"sample_id": sid, "clip_id": s["clip_id"], "t0_us": int(s["t0_us"]),
                     "wheelbase": float(s["wheelbase"])})
    return rows


def assert_same_samples(ours: list[str], theirs: list[str]) -> None:
    if list(ours) != list(theirs):
        missing = sorted(set(ours) ^ set(theirs))
        raise ValueError(f"models were not evaluated on identical samples; differing ids: {missing[:5]} ...")
