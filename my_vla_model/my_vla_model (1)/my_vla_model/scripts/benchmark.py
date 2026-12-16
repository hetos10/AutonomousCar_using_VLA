#!/usr/bin/env python
"""Compare My VLA with NVIDIA Alpamayo 2 Edge under the common protocol (thin wrapper, see benchmark/README.md)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.generate_report import build_report  # noqa: E402
from benchmark.run_benchmark import main  # noqa: E402

if __name__ == "__main__":
    out = main()
    print("report:", build_report(out))
