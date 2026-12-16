# Checkpoints (`checkpoints/` is created at run time and git-ignored)

`scripts/train.py` writes `checkpoints/<run_name>/{epoch_XXX.pt, best.pt}`.

Each file holds: model weights, optimizer / scheduler / scaler state, epoch, step, best metric, **the full merged config**
and early-stopping state. With `training.checkpoint.exclude_frozen: true` (default) the frozen DINOv2 and GPT-2 Medium
weights are *not* stored; they are re-downloaded from Hugging Face when the model is rebuilt, which keeps checkpoints small.
(Set it to `false`, or unfreeze the backbones, to store everything.)

```python
from inference import Predictor, InferenceConfig
pred = Predictor.from_checkpoint(InferenceConfig(checkpoint="checkpoints/<run>/best.pt", num_candidates=6))
out = pred.predict({"images": imgs, "lidar": pts, "instruction": "Turn left ahead.", "state": {"speed": 8.0}})
```
Resume: `python scripts/train.py --run-name <run> --resume`. Warm start the CVAE from a baseline:
`python scripts/train.py --set model.use_cvae=true --init-from checkpoints/<baseline>/best.pt`.
Do not commit checkpoints; record where they live (and their config hash) in your experiment notes.
