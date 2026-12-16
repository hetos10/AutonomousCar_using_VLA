#!/usr/bin/env bash
# Container entry point: maps short commands to the project scripts. Anything unknown is exec'd as-is.
set -euo pipefail
cd /workspace/my_vla_model

usage() {
cat <<'USAGE'
My VLA container - usage:  docker compose run --rm gpu <command> [args...]

  test                 run the unit/integration test-suite (offline, CPU)
  smoke                train the tiny model on generated toy data (pipeline check, no dataset needed)
  gpu-check            print torch / CUDA information
  download   [args]    scripts/download_dataset.py   (needs HF_TOKEN + accepted dataset license)
  inspect    [args]    scripts/inspect_dataset.py
  prepare    [args]    scripts/prepare_dataset.py
  splits     [args]    scripts/generate_splits.py
  train      [args]    scripts/train.py              e.g.  train --run-name baseline
  evaluate   [args]    scripts/evaluate.py --checkpoint checkpoints/<run>/best.pt
  infer      [args]    scripts/run_inference.py --checkpoint ...
  benchmark  [args]    scripts/benchmark.py --checkpoint ...
  tensorboard          serve results/training on :6006
  shell                interactive bash
  <anything else>      executed as a command (e.g. python -c "...")
USAGE
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  help|-h|--help) usage ;;
  test)       exec python -m pytest "$@" ;;
  smoke)      exec python scripts/train.py --profile tiny --synthetic --run-name smoke "$@" ;;
  gpu-check)  exec python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu:", p.name, f"{p.total_memory/2**30:.1f} GiB", "| bf16:", torch.cuda.is_bf16_supported())
PY
  ;;
  download)   exec python scripts/download_dataset.py "$@" ;;
  inspect)    exec python scripts/inspect_dataset.py "$@" ;;
  prepare)    exec python scripts/prepare_dataset.py "$@" ;;
  splits)     exec python scripts/generate_splits.py "$@" ;;
  train)      exec python scripts/train.py "$@" ;;
  evaluate)   exec python scripts/evaluate.py "$@" ;;
  infer)      exec python scripts/run_inference.py "$@" ;;
  benchmark)  exec python scripts/benchmark.py "$@" ;;
  tensorboard) exec tensorboard --logdir results/training --host 0.0.0.0 --port 6006 "$@" ;;
  shell)      exec bash ;;
  *)          exec "$cmd" "$@" ;;
esac
