# Benchmark: My VLA vs NVIDIA Alpamayo 2 Edge

**Purpose.** Compare our prototype with `nvidia/Alpamayo2-Edge` (2B-parameter reasoning VLA, diffusion action expert) on
identical held-out samples. This is a reference comparison, not a claim of reproducing Alpamayo.

## Why a common representation
Our model outputs steering + speed; Alpamayo outputs future **poses** (its action expert predicts acceleration and curvature
and integrates them). So both are scored in pose space in a common frame:

* ours: controls -> `benchmark/common/ackermann_dynamics.py` (kinematic bicycle, per-sample wheelbase from the dataset) -> poses
* Alpamayo: poses -> `alpamayo_adapter.py` (yaw from rotation, time-resample if the step differs)
* ground truth: future egomotion poses (`future_poses` in each processed sample), ego frame at t0

## Protocol (`benchmark/common/benchmark_protocol.py`)
64 steps x 0.1 s; ego frame at t0 (x fwd, y left); metrics ADE, FDE, mean heading error; latency = model-only, batch 1, warm-up
excluded, cuda-synchronised; preprocessing timed separately; GPU peak memory per model. `sample_matching.py` enforces the same
`(clip_id, t0_us)` list for both models.

## Running
```bash
# ours only (works anywhere, e.g. CPU)
python scripts/benchmark.py --checkpoint checkpoints/<run>/best.pt --skip-alpamayo
# both (GPU with enough memory, dataset access, Alpamayo repo installed)
pip install -e <path-to>/Alpamayo            # provides the alpamayo2_edge package; follow NVIDIA's README
python scripts/benchmark.py --checkpoint checkpoints/<run>/best.pt --split test
# score previously saved Alpamayo poses (npz: one [64,3] array per sample_id)
python scripts/benchmark.py --checkpoint ... --alpamayo-predictions alpamayo_poses.npz
```
Output: `results/benchmark/<run>/{results.json, per_sample.npz, report.md, paths.png}`.

## Known limitations - read before quoting numbers
1. **Alpamayo code path is unverified.** The import paths and call signature (`alpamayo2_edge.checkpoint.load_model`,
   `load_physical_aiavdataset`, `prepare_model_inputs`, `model.sample_trajectories_from_data(...)`) come from NVIDIA's published
   example; the model could not be run while this package was written. Compare with the inference script in NVIDIA's repo and
   fix `benchmark/alpamayo/*` if anything differs (output frame, key of the navigation text, tensor shapes).
2. **Inputs are not identical in content**: each model uses its own camera set/resolution/history; Alpamayo also consumes
   ego-motion history and navigation text. Pass `--instruction-key` once you know the key so the same text is used; otherwise the
   report says the instruction was not confirmed identical.
3. Our instructions are derived from future motion (see `data/README.md`), which flatters offline error.
4. Pose error offline != closed-loop safety. Collision rate needs closed-loop simulation (AlpaSim / Isaac Sim), not implemented here.
5. A model that is not run is reported as "not measured" - never estimated.
6. Compare the deterministic and CVAE versions of our own model too (train both, run the benchmark twice).
