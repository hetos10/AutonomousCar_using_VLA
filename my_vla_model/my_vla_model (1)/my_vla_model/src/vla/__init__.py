"""My VLA - prototype multimodal Vision-Language-Action model for autonomous driving.

Besides the version string this module hosts the small configuration helpers used by every
script, so that all entry points load YAML files the same way:

    cfg = load_configs("configs", profile="tiny", overrides=["training.epochs=2"])

The nine files in ``configs/`` each own distinct top-level keys; they are merged into one dict.
A ``profiles.<name>`` block inside a file is deep-merged over that file's own keys when the
profile is selected (``full`` = no overrides, ``tiny`` = CPU smoke-test sizes).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

__version__ = "0.1.0"

# Project root = directory containing configs/, data/, checkpoints/ ... (override with MY_VLA_ROOT).
PROJECT_ROOT = Path(os.environ.get("MY_VLA_ROOT", Path(__file__).resolve().parents[1]))


def resolve_path(p: str | Path) -> Path:
    """Expand ``~`` and resolve relative paths against PROJECT_ROOT (so scripts work from any cwd)."""
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p

CONFIG_FILES = (
    "dataset_config.yaml",
    "camera_config.yaml",
    "lidar_config.yaml",
    "vehicle_state_config.yaml",
    "model_config.yaml",
    "fusion_config.yaml",
    "cvae_config.yaml",
    "training_config.yaml",
    "evaluation_config.yaml",
)


def deep_update(base: dict, update: dict) -> dict:
    """Recursively merge ``update`` into ``base`` (in place) and return ``base``."""
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Apply ``dotted.key=value`` overrides (value parsed as YAML) to ``cfg`` in place."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like a.b.c=value, got: {item!r}")
        dotted, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        parts = dotted.strip().split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return cfg


def load_configs(config_dir: str | Path = "configs", profile: str = "full",
                 overrides: Iterable[str] | None = None) -> dict[str, Any]:
    """Load and merge all YAML configs. Returns a single dict keyed by section name."""
    config_dir = Path(config_dir)
    merged: dict[str, Any] = {}
    for fname in CONFIG_FILES:
        path = config_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing config file: {path}")
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        profiles = data.pop("profiles", {}) or {}
        if profile != "full" and profile in profiles:
            deep_update(data, profiles[profile])
        clash = set(data) & set(merged)
        if clash:
            raise ValueError(f"Config key(s) {sorted(clash)} defined in more than one file ({fname})")
        merged.update(data)
    merged["_profile"] = profile
    # container convenience: point the raw-dataset location at a mounted volume without editing YAML
    if os.environ.get("MY_VLA_DATASET_DIR"):
        merged["dataset"]["local_dir"] = os.environ["MY_VLA_DATASET_DIR"]
    apply_overrides(merged, overrides)
    return merged
