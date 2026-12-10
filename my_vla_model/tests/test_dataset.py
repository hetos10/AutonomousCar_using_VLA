import numpy as np
import pytest
import torch

from vla.data import VLADataset, make_splits, vla_collate


def test_samples_saved_and_valid(synth):
    assert synth["stats"]["saved"] == len(synth["records"]) > 20
    s = synth["store"].load(synth["records"][0]["sample_id"])
    assert s["actions"].shape == (64, 2) and s["future_poses"].shape == (64, 3)
    assert s["images"].dtype == np.uint8 and np.isfinite(s["lidar"]).all()


def test_splits_do_not_leak_clips(synth):
    sp = synth["splits"]
    clips = [set(sp[k]["clip_ids"]) for k in ("train", "validation", "test")]
    assert not (clips[0] & clips[1]) and not (clips[0] & clips[2]) and not (clips[1] & clips[2])
    total = sum(len(sp[k]["sample_ids"]) for k in sp)
    assert total == len(synth["records"])


def test_splits_reproducible(synth, cfg):
    again = make_splits(synth["records"], cfg["dataset"]["split"])
    assert again["train"]["sample_ids"] == synth["splits"]["train"]["sample_ids"]


def test_item_and_batch_shapes(dataset):
    b = vla_collate([dataset[0], dataset[1]])
    assert b["images"].shape == (2, 2, 1, 3, 56, 98)
    assert b["pillars"].shape[0] == 2 and b["pillars"].shape[-1] == 4
    assert b["actions"].shape == (2, 64, 2) and b["actions"].abs().max() <= 1.0 + 1e-6
    assert b["state"].shape == (2, 6) and b["input_ids"].shape == b["attention_mask"].shape
    assert isinstance(b["sample_id"], list)


def test_corrupt_sample_is_skipped(cfg, synth, tmp_path):
    ids = synth["splits"]["train"]["sample_ids"][:3]
    bad = tmp_path / "bad"
    bad.mkdir()
    for sid in ids[1:]:
        (bad / f"{sid}.npz").write_bytes((synth["store"].root / f"{sid}.npz").read_bytes())
    (bad / f"{ids[0]}.npz").write_bytes(b"not an npz")
    ds = VLADataset(cfg, ids, processed_dir=bad)
    item = ds[0]                                  # falls through to the next valid sample
    assert item["sample_id"] == ids[1]


def test_all_failures_raise(cfg, tmp_path):
    ds = VLADataset(cfg, ["missing_a", "missing_b"], processed_dir=tmp_path)
    with pytest.raises(RuntimeError):
        ds[0]


def test_train_augmentation_changes_input_not_labels(cfg, synth):
    ids = synth["splits"]["train"]["sample_ids"][:2]
    a = VLADataset(cfg, ids, train=False, processed_dir=synth["store"].root)[0]
    b = VLADataset(cfg, ids, train=True, processed_dir=synth["store"].root)[0]
    assert torch.equal(a["actions"], b["actions"])
    assert not torch.equal(a["images"], b["images"])
