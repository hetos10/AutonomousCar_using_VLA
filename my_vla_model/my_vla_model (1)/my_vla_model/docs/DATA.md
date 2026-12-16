# Data

The real dataset and all processed tensors stay **outside git**. Everything the scripts generate goes to `data/` (created locally, git-ignored).

## 1. Get access to NVIDIA PhysicalAI-Autonomous-Vehicles
1. Create a Hugging Face account.
2. Open <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles> and **accept the NVIDIA Autonomous Vehicle
   Dataset License** (use is restricted to internal AV / ADAS development - read it).
3. Create a read token (Settings -> Access Tokens) and export it: `export HF_TOKEN=hf_...`
4. `pip install physical_ai_av` (NVIDIA's developer kit; pulls in PyAV for the mp4 cameras).

## 2. Download a small subset first
```bash
python scripts/download_dataset.py --max-clips 20        # stored under dataset.local_dir (default ~/datasets/physicalai_av)
python scripts/download_dataset.py --max-clips 20 --verify
```
The dataset is stored in chunks (many 20 s clips per zip), so even a few clips can mean several GB.

## 3. Inspect BEFORE trusting the preprocessing
```bash
python scripts/inspect_dataset.py
```
It prints the feature table, timestamp range (checks `dataset.timestamp_unit`), egomotion fields, a
**curvature-sign check** (steering sign convention), camera names/fps, calibration, and the **raw LiDAR layout**.
The LiDAR parser in `src/vla/data/sample_loader.py::PhysicalAISampleSource._points_from_lidar` is heuristic - if the script
reports `LIDAR PARSE FAILED`, adapt that one function.

## 4. Preprocess and split
```bash
python scripts/prepare_dataset.py --source physicalai --max-clips 20
python scripts/generate_splits.py
python scripts/prepare_dataset.py --stats        # optional: recompute vehicle-state mean/std for vehicle_state_config.yaml
```

## Layout
```
data/                                  (NOT in git: created by the scripts / mounted into the container)
  manifests/dataset_manifest.json      dataset id, revision, date, preprocessing version, every sample id (written by prepare_dataset.py)
  splits/{train,validation,test}.json  sample ids, split BY CLIP (no episode leakage), seed recorded
  processed/                           one <sample_id>.npz per observation window
```
Paths are set in `configs/dataset_config.yaml`.

## Raw data actually used (as documented by NVIDIA)
7 cameras (mp4 + frame timestamps), one top 360 deg LiDAR, egomotion (pose, velocity, acceleration, curvature),
per-sensor calibration, vehicle dimensions. 20 s clips. This project starts with `camera_front_wide_120fov` + `lidar_top_360fov`.

## No navigation text in the dataset
PhysicalAI-AV has no per-clip navigation instruction. `generate_instruction()` creates a coarse intent
("turn left", "slow down and stop", ...) from the **future** ego motion. This is a convenient conditioning signal but it
leaks information about the label; treat offline scores accordingly or replace it with real route data.
