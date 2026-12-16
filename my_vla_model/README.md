# My VLA - Module 1

Prototype multimodal **Vision-Language-Action** model for autonomous driving. It fuses cameras, LiDAR, a navigation
instruction and vehicle state, and predicts **64 future (steering angle, longitudinal velocity)** pairs - tensor `[B, 64, 2]`.
This is our own small architecture built from pretrained encoders; it is **not** a reproduction of NVIDIA Alpamayo, which is
used only as an external benchmark reference.

```
 cameras ---> DINOv2 ViT-B/14 -----------+
 LiDAR ----> PointPillars -> BEV tokens --+--> projection --> cross-attention fusion
 text ------> GPT-2 Medium ---------------+         ^
 vehicle state --> MLP ----------------------------+
                                                     v
                         temporal transformer --> CVAE --> action head --> [B, 64, 2]
```

## Status (what has and has not been verified)
| Part | Status |
|---|---|
| Model, losses, training loop, evaluation, inference, benchmark harness | Implemented; **64 unit/integration tests pass** on CPU with the offline `tiny` profile |
| Training end-to-end | Verified on **synthetic toy data** (loss decreases, checkpoints/resume/early-stopping work) |
| Real DINOv2 / GPT-2 Medium weights | Loaded through `transformers` from the HF hub - **not downloaded or run during development** (no hub access); the code path is the standard `from_pretrained` |
| Real PhysicalAI-AV data | Access follows NVIDIA's `physical_ai_av` API, but the dataset is gated and was **not accessed**. Timestamp unit, curvature sign and the **LiDAR column layout are assumptions** - run `scripts/inspect_dataset.py` first |
| Alpamayo 2 Edge benchmark | Harness + metrics tested; the Alpamayo calls are written from NVIDIA's published example and **have not been executed** (see `docs/BENCHMARK.md`) |
| Model quality | **No performance claims.** No result on real data exists yet |

## Quick start
```bash
pip install -e ".[dataset,logging,dev]"        # or: docker build -t my-vla .
export MY_VLA_ROOT=$(pwd)                       # code lives in src/, so tell it where configs/ is (the Docker image sets this itself)
pytest                                          # offline, CPU, ~10 s

# 1) smoke test of the whole pipeline on generated toy data (no downloads, CPU)
python scripts/train.py --profile tiny --synthetic

# 2) real data
export HF_TOKEN=hf_...                          # after accepting the dataset license (docs/DATA.md)
python scripts/download_dataset.py --max-clips 20
python scripts/inspect_dataset.py               # CHECK its output before going on
python scripts/prepare_dataset.py --source physicalai --max-clips 20
python scripts/generate_splits.py

# 3) train: Stage 10 deterministic baseline, then Stage 11 CVAE warm-started from it
python scripts/train.py --run-name baseline
python scripts/train.py --run-name cvae --set model.use_cvae=true --init-from checkpoints/baseline/best.pt

# 4) evaluate, infer, benchmark
python scripts/evaluate.py --checkpoint checkpoints/cvae/best.pt
python scripts/run_inference.py --checkpoint checkpoints/cvae/best.pt --n 3
python scripts/benchmark.py --checkpoint checkpoints/cvae/best.pt            # see docs/BENCHMARK.md
```
Any config value can be overridden: `--set training.batch_size=4 camera.cameras="[camera_front_wide_120fov, camera_cross_left_120fov]"`
(camera names must exist in the dataset's `features.csv`; changing cameras/image size needs `prepare_dataset.py --overwrite`).

## Docker
Everything runs in one image (`Dockerfile`, `docker-compose.yml`, `docker/entrypoint.sh`). Data, checkpoints, results, the raw dataset
and the Hugging Face cache are **mounted volumes**, never baked into the image.
```bash
mkdir -p raw_dataset                       # raw dataset folder on the host (or set DATASET_DIR=/big/disk/physicalai_av)
export UID GID=$(id -g) HF_TOKEN=hf_...    # keep file ownership on mounted folders; token only for download / gated models
docker compose build gpu                   # GPU needs the NVIDIA Container Toolkit; use `cpu` instead on a machine without a GPU
docker compose run --rm gpu gpu-check      # confirms CUDA is visible inside the container
docker compose run --rm gpu test           # test-suite
docker compose run --rm gpu smoke          # tiny model on toy data, no dataset needed
docker compose run --rm gpu download --max-clips 20
docker compose run --rm gpu inspect
docker compose run --rm gpu prepare --source physicalai --max-clips 20
docker compose run --rm gpu splits
docker compose run --rm gpu train --run-name baseline
docker compose run --rm gpu train --run-name cvae --set model.use_cvae=true --init-from checkpoints/baseline/best.pt
docker compose run --rm gpu evaluate --checkpoint checkpoints/cvae/best.pt
docker compose run --rm --service-ports gpu tensorboard      # http://localhost:6006
docker compose run --rm dev                                  # source mounted live, interactive shell
```
`make test`, `make smoke`, `make train ARGS="--run-name baseline"`, `make SERVICE=cpu test` wrap the same commands.
The Docker files were written without a Docker daemon available, so they are **unbuilt**: syntax, compose YAML and the entrypoint
dispatch were checked locally, but the first `docker compose build` is the real test (most likely fix: the `BASE_IMAGE` tag).

## Colab T4 training + publishing workflow
Colab cannot run Docker, so training there uses `notebooks/colab_train_t4.ipynb` (same `requirements.txt`, same scripts, same branch;
fp16 because the T4 has no native bf16). The Docker image is built and pushed from your Ubuntu machine.
```bash
git checkout -b module1/vla-container            # work on the Module 1 branch
git add -A && git commit -m "Module 1: containerised VLA"; git push -u origin module1/vla-container
# -> run notebooks/colab_train_t4.ipynb on Colab (train baseline + cvae, evaluate), copy best.pt + results back
docker compose build cpu && docker compose run --rm cpu test
docker login && docker/publish.sh <dockerhub-user> v0.1.0 --with-checkpoint checkpoints/cvae/best.pt
git add docs/ && git commit -m "Module 1: trained + evaluated"; git tag v0.1.0; git push --follow-tags
```

## Architecture in detail
| Stage | File | Notes |
|---|---|---|
| Vision | `src/vla/encoders/vision_encoder.py` | `facebook/dinov2-base`, frozen. Patch tokens pooled to an 8x8 grid + CLS per frame/camera |
| Language | `src/vla/encoders/language_encoder.py` | `openai-community/gpt2-medium`, frozen; encodes the instruction only, never emits controls |
| LiDAR | `src/vla/encoders/lidar_encoder.py` | PointPillars (pillar feature net -> scatter -> 3-block 2D backbone) in pure PyTorch, trained from scratch |
| BEV | `src/vla/encoders/bev_encoder.py` | BEV is a *representation*: pooled to an 8x8 token grid with learned (x, y) position embedding. Camera->BEV lifting is **not implemented** (flag raises) |
| State | `src/vla/encoders/vehicle_state_encoder.py` | MLP over 6 values |
| Fusion | `src/vla/fusion/` | projection to `d_model` + modality/frame embeddings -> vision<->BEV and ->language cross-attention -> 16 learned context queries |
| Temporal | `src/vla/temporal/` | separate small GPT-style transformer: context tokens + 64 future-step tokens, causal over future steps |
| CVAE | `src/vla/cvae/` | recognition `q(z|c,A)` (training only), conditional prior `p(z|c)` (inference), decoder; KL warm-up and free bits |
| Head | `src/vla/heads/action_head.py` | tanh in normalised space -> denormalise -> clip to limits |
| Loss | `src/vla/losses/` | `L = L_action (Huber, steering/velocity separate) + beta * KL` |

Approximate size (full config): ~50 M trainable parameters (fusion ~34 M, temporal ~13 M, LiDAR ~2 M, CVAE ~2 M) plus ~440 M
frozen backbone parameters (DINOv2-B ~86 M, GPT-2 Medium ~355 M). Measure GPU memory yourself before enabling fine-tuning; the fusion
block is the first thing to shrink (`fusion.num_layers`, `model.d_model`) if memory is tight.

## Action representation (fixed before training)
* steering = **front-wheel angle, radians, positive = left**, limit 0.6 rad; derived as `atan(wheelbase * curvature)` from egomotion
* velocity = longitudinal speed in m/s, 0..40
* step k = state at `t0 + k*0.1 s`, 64 steps = 6.4 s; ego frame = rear axle at t0, x forward, y left
* model works in normalised [-1, 1] space; `ActionHead.denormalize` + `clip_to_limits` give physical units
* raw outputs must go through Module 3 validation / safety filtering before any actuation

## Repository map
```
my_vla_model/
|-- src/                 all code (installed as packages by `pip install -e .`)
|   |-- vla/             model + data code (cvae, data, encoders, fusion, heads, losses, model, temporal)
|   |-- training/        loop, optimiser, scheduler, checkpoints
|   |-- evaluation/      metrics + plots
|   |-- inference/       predictor for Module 3
|   `-- benchmark/       Alpamayo comparison
|-- scripts/             entry points (train, evaluate, benchmark, download/prepare dataset, ...)
|-- configs/             all hyper-parameters (profiles: `full`, `tiny`)
|-- tests/
|-- data/ checkpoints/ results/ raw_dataset/   empty on purpose (only .gitkeep): filled at run time, mounted into the container
|-- docs/                DATA.md, PROCESSED_DATA.md, CHECKPOINTS.md, RESULTS.md, BENCHMARK.md
|-- docker/              entrypoint.sh, publish.sh
|-- notebooks/           Colab T4 training notebook
`-- Dockerfile  docker-compose.yml  Makefile  pyproject.toml  requirements.txt
```
**Empty runtime folders:** `data/` (processed samples, splits, manifest), `checkpoints/`, `results/` and `raw_dataset/` exist so the
structure is visible, but their contents are git-ignored and docker-ignored. Share them through `docs/DATA.md`,
`docs/CHECKPOINTS.md` and `docs/RESULTS.md` instead of committing them. Ignore files: `Dockerfile.dockerignore` is a normal visible file (Docker reads it because it is named after the Dockerfile).
Git only accepts the hidden name `.gitignore`, so `gitignore` is a visible shortcut (symlink) to that same file - edit either one.
`.vscode/settings.json` makes the editor resolve `src/` imports and sets `MY_VLA_ROOT` in VS Code terminals.

Because the code moved from the project root into `src/`, the project root is no longer derivable from the package location:
`MY_VLA_ROOT` must point at this folder (Dockerfile, compose, Makefile and the Colab notebook already set it; for a local run use
`export MY_VLA_ROOT=$(pwd)`).

Small additions beyond the planned tree: `tests/conftest.py`, `__init__.py` in `benchmark/`, `benchmark/alpamayo/`, `benchmark/common/`
(needed for imports), and config helpers (`load_configs`, `resolve_path`) in `vla/__init__.py`.

## Design decisions worth knowing
1. **Frozen encoders first**; checkpoints omit frozen weights (`training.checkpoint.exclude_frozen`).
2. **Baseline before CVAE.** Early stopping and model selection use `val/action_loss_prior` - reconstruction through the *prior*,
   which is what inference does - not the posterior loss that sees the ground truth.
3. **Splits are by clip**, so overlapping windows of one clip never straddle train/test.
4. **Same Ackermann model** in evaluation and benchmark; per-sample wheelbase from `vehicle_dimensions` when available.
5. **Synthetic data** (`SyntheticSampleSource`) exists only to exercise the pipeline; never report its numbers as driving results.

## Known limitations / to do
* Instruction text is rule-generated from future motion (label leakage); real route/instruction data is better.
* Camera->BEV alignment, an auxiliary detection head, mirror augmentation, multi-camera surround view: not implemented.
* No closed-loop evaluation (collision rate); no Isaac Sim integration (Module 3).
* Hyper-parameters in `configs/` are sensible starting points, not tuned values. Pin dependency versions after testing your GPU stack.
* DINOv2 + GPT-2 + data loading of video frames will make real training I/O-bound; consider caching frozen features later.
* Dataset license: internal AV/ADAS development only - check it applies to your use.

## References
DINOv2 <https://arxiv.org/abs/2304.07193> - GPT-2 (Radford et al. 2019) - PointPillars <https://openaccess.thecvf.com/content_CVPR_2019/papers/Lang_PointPillars_Fast_Encoders_for_Object_Detection_From_Point_Clouds_CVPR_2019_paper.pdf>
- BEVFusion <https://arxiv.org/abs/2205.13542> - Attention Is All You Need <https://arxiv.org/abs/1706.03762> - CVAE (Sohn et al. 2015)
<https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf> - Dataset <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles>
(kit: `physical_ai_av` on PyPI) - Alpamayo 2 Edge <https://huggingface.co/nvidia/Alpamayo2-Edge>, <https://github.com/NVIDIA/Alpamayo>
Pretrained checkpoints: `facebook/dinov2-base`, `openai-community/gpt2-medium`.
