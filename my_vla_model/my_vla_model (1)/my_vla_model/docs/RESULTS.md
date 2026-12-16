# Results (`results/` is created at run time and git-ignored)

```
results/
  training/<run>/       metrics.jsonl, history.json, config.json, param_counts.json, tb/ (TensorBoard)
  evaluation/<run>/     metrics.json, predictions.pt        (scripts/evaluate.py)
  benchmark/<run>/      results.json, per_sample.npz, report.md, paths.png   (scripts/benchmark.py)
  visualizations/<run>/ controls.png, paths.png
```
Everything here is produced by the scripts from measured runs. Reports never contain estimated numbers:
a model that was not run shows as "not measured".
