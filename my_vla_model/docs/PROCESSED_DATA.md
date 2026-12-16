# Processed samples (`data/processed/`, git-ignored)

One compressed `.npz` per observation window, named `<sample_id>.npz`:

| key | dtype / shape | meaning |
|---|---|---|
| `images` | uint8 `[T, Ncam, H, W, 3]` | frames, oldest -> newest, resized to `camera.image_size` |
| `lidar` | float32 `[N, 4]` | x, y, z, intensity in the **ego frame**, range-cropped, ego-box removed, <= `max_raw_points` |
| `text` | str | navigation instruction |
| `state` | float32 `[6]` | RAW (un-normalised) speed, steering, yaw rate, long. accel, prev steering, prev speed |
| `actions` | float32 `[64, 2]` | RAW targets: steering (rad, front wheel, +left), speed (m/s); step k = t0 + k*dt |
| `future_poses` | float32 `[64, 3]` | ground-truth x, y, yaw in the ego frame at t0 (benchmark ground truth) |
| `clip_id`, `t0_us`, `wheelbase` | str / int64 / float32 | provenance; `clip_id`+`t0_us` let the Alpamayo side load the same window |

Normalisation, pillarisation, tokenisation and augmentation are applied at load time (`src/vla/data/dataset.py`), so the
stored format does not change when you tune those settings. Changing `image_size`, cameras, frames or lidar range
requires re-running `prepare_dataset.py --overwrite`.
