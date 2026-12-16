"""Shared fixtures. Everything runs on CPU with the offline ``tiny`` profile (no downloads, no dataset)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla import load_configs  # noqa: E402
from vla.data import (ProcessedSampleStore, SyntheticSampleSource, VLADataset, make_splits,  # noqa: E402
                      prepare_samples, vla_collate)


@pytest.fixture(scope="session")
def cfg():
    return load_configs(Path(__file__).resolve().parents[1] / "configs", "tiny")


@pytest.fixture(scope="session")
def cfg_cvae():
    return load_configs(Path(__file__).resolve().parents[1] / "configs", "tiny", ["model.use_cvae=true"])


@pytest.fixture(scope="session")
def synth(cfg, tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    store = ProcessedSampleStore(root / "processed")
    records, stats = prepare_samples(SyntheticSampleSource(cfg), cfg, store)
    return {"root": root, "store": store, "records": records, "stats": stats,
            "splits": make_splits(records, cfg["dataset"]["split"])}


@pytest.fixture(scope="session")
def dataset(cfg, synth):
    return VLADataset(cfg, synth["splits"]["train"]["sample_ids"], train=False, processed_dir=synth["store"].root)


@pytest.fixture()
def batch(dataset):
    return vla_collate([dataset[i] for i in range(4)])


@pytest.fixture()
def random_batch(cfg):
    B = 3
    return dict(images=torch.randn(B, 2, 1, 3, 56, 98), pillars=torch.randn(B, 400, 8, 4),
                pillar_coords=torch.randint(0, 32, (B, 400, 2)), pillar_num_points=torch.randint(0, 8, (B, 400)),
                input_ids=torch.randint(0, 4096, (B, 16)), attention_mask=torch.ones(B, 16, dtype=torch.long),
                state=torch.randn(B, 6), actions=torch.rand(B, 64, 2) * 2 - 1)
