"""Load the pretrained NVIDIA Alpamayo 2 Edge model (nvidia/Alpamayo2-Edge).

Requires NVIDIA's own code (``pip install`` / clone https://github.com/NVIDIA/Alpamayo) which provides the
``alpamayo2_edge`` package, plus a GPU (the model card reports testing on an H100 80GB; BF16 weights) and
acceptance of the weight license. The import paths below follow the example published in NVIDIA's
Alpamayo 2 Edge blog post; they could NOT be executed here - verify against the repo's inference script.
"""
from __future__ import annotations

import torch

MODEL_ID = "nvidia/Alpamayo2-Edge"


def load_alpamayo(model_id: str = MODEL_ID, device: str = "cuda", dtype: torch.dtype | None = torch.bfloat16):
    try:
        from alpamayo2_edge.checkpoint import load_model
    except ImportError as e:
        raise ImportError("alpamayo2_edge is not installed. Install NVIDIA's Alpamayo repo "
                          "(https://github.com/NVIDIA/Alpamayo) and see benchmark/README.md.") from e
    try:
        model = load_model(model_id)
    except TypeError:                                   # signature differences between releases
        model = load_model()
    if dtype is not None:
        model = model.to(dtype=dtype)
    return model.to(device).eval()
