#!/usr/bin/env python
"""Train My VLA.

  python scripts/train.py                                   # full model, real data (needs splits)
  python scripts/train.py --set model.use_cvae=true --init-from checkpoints/<baseline>/best.pt   # Stage 11
  python scripts/train.py --profile tiny --synthetic        # CPU smoke test on toy data (no downloads)
"""
import argparse
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla import load_configs, resolve_path  # noqa: E402
from vla.data import (ProcessedSampleStore, SyntheticSampleSource, build_datasets, make_splits,  # noqa: E402
                      prepare_samples, write_json)
from vla.model import build_model, count_parameters  # noqa: E402
from training import Trainer  # noqa: E402


def make_synthetic(cfg: dict, root: Path) -> dict:
    """Generate toy data + splits under ``root`` and point the config at them."""
    store = ProcessedSampleStore(root / "processed")
    records, stats = prepare_samples(SyntheticSampleSource(cfg), cfg, store)
    splits = make_splits(records, cfg["dataset"]["split"])
    for name, obj in splits.items():
        write_json(root / "splits" / f"{name}.json", obj)
    cfg["dataset"]["processed_dir"] = str(root / "processed")
    cfg["dataset"]["splits_dir"] = str(root / "splits")
    print(f"[synthetic] {stats}; clips/split: " + ", ".join(f"{k}={v['num_clips']}" for k, v in splits.items()))
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs")
    ap.add_argument("--profile", default="full")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. training.epochs=5")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", nargs="?", const=True, default=None, help="resume latest checkpoint of --run-name (or a path)")
    ap.add_argument("--init-from", default=None, help="warm-start weights from a checkpoint (e.g. deterministic baseline)")
    ap.add_argument("--synthetic", action="store_true", help="train on generated toy data (smoke test only)")
    ap.add_argument("--synthetic-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_configs(resolve_path(args.config_dir), args.profile, args.set)
    if args.synthetic:
        root = Path(args.synthetic_dir) if args.synthetic_dir else Path(tempfile.mkdtemp(prefix="vla_synth_"))
        cfg = make_synthetic(cfg, root)
    model = build_model(cfg)
    pc = count_parameters(model)
    print(f"parameters: total={pc['total']/1e6:.2f}M trainable={pc['trainable']/1e6:.2f}M  cvae={cfg['model']['use_cvae']}")
    tokenizer = model.language.get_tokenizer()
    ds = build_datasets(cfg, ("train", "validation"), tokenizer=tokenizer)
    trainer = Trainer(model, cfg, ds["train"], ds["validation"], run_name=args.run_name,
                      resume=args.resume, init_from=args.init_from, device=args.device)
    trainer.fit()
    print(f"done. checkpoints: {trainer.ckpt_dir}  logs: {trainer.logger.dir}")


if __name__ == "__main__":
    main()
