"""Turn a benchmark run into a Markdown report + plots. Uses ONLY values present in results.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _fmt(v, nd=3):
    return "not measured" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def build_report(run_dir: str | Path) -> Path:
    run = Path(run_dir)
    res = json.load(open(run / "results.json"))
    models = [("My VLA", res["ours"]), ("Alpamayo 2 Edge", res.get("alpamayo"))]
    lines = [f"# Benchmark report - {run.name}", "",
             f"* split: `{res['split']}`, samples: {res['num_samples']}, device: `{res['device']}`, date: {res['date']}",
             f"* Alpamayo status: **{res['alpamayo_status']}**",
             f"* ground truth: {res['protocol']['ground_truth']}",
             f"* our controls -> poses via: {res['protocol']['dynamics']}", "",
             "## Pose error (metres / radians; mean [median])", "",
             "| Model | ADE | FDE | Heading error |", "|---|---|---|---|"]
    for name, m in models:
        if m is None:
            lines.append(f"| {name} | not measured | not measured | not measured |")
            continue
        mm = m["metrics"]
        lines.append(f"| {name} | " + " | ".join(f"{mm[k]['mean']:.3f} [{mm[k]['median']:.3f}]" for k in ("ADE", "FDE", "heading_error")) + " |")
    lines += ["", "## Latency and memory (batch size 1)", "", "| Model | model latency mean / p90 (ms) | preprocessing (ms) | GPU peak memory (MB) |", "|---|---|---|---|"]
    for name, m in models:
        if m is None or not m.get("latency_ms"):
            lines.append(f"| {name} | not measured | not measured | not measured |")
            continue
        l = m["latency_ms"]
        lines.append(f"| {name} | {l['mean']:.1f} / {l['p90']:.1f} | {_fmt(m.get('preprocessing_ms_mean'), 1)} | {_fmt(m.get('gpu_peak_mem_mb'), 0)} |")
    lines += ["", "## Caveats", "",
              "* Instructions given to our model are derived from future motion (see README); Alpamayo's navigation text was "
              f"{'matched' if (res.get('alpamayo') or {}).get('instruction_injected') else 'NOT confirmed identical'}.",
              "* Offline pose error does not measure closed-loop driving safety.", ""]
    ps = np.load(run / "per_sample.npz", allow_pickle=False)
    fig, ax = plt.subplots(1, min(4, len(ps["sample_ids"])), figsize=(12, 3.2), squeeze=False)
    for i, a in enumerate(ax[0]):
        a.plot(ps["gt"][i, :, 1], ps["gt"][i, :, 0], "k--", label="ground truth")
        a.plot(ps["ours"][i, :, 1], ps["ours"][i, :, 0], label="My VLA")
        if "alpamayo" in ps.files:
            a.plot(ps["alpamayo"][i, :, 1], ps["alpamayo"][i, :, 0], label="Alpamayo 2 Edge")
        a.set_aspect("equal", "datalim"); a.set_xlabel("y left [m]")
    ax[0, 0].set_ylabel("x forward [m]"); ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(run / "paths.png", dpi=120); plt.close(fig)
    lines.append("![paths](paths.png)")
    out = run / "report.md"
    out.write_text("\n".join(lines))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    print(build_report(ap.parse_args().run_dir))
