"""Prepare Alpamayo inputs for a (clip_id, t0) pair using NVIDIA's own data helpers.

Alpamayo has its own camera set / resizing / ego-history format, so we do NOT feed it our processed
tensors: we hand it the clip id and t0 and let NVIDIA's loader build the observation. The only thing we
control is the time t0 (identical to ours) and, if the API exposes it, the navigation text.
"""
from __future__ import annotations


def load_alpamayo_observation(clip_id: str, t0_us: int, instruction: str | None = None,
                              instruction_key: str | None = None):
    """Returns (data, instruction_injected). ``instruction_key`` is the key of the navigation text in
    Alpamayo's ``data`` dict - find it in NVIDIA's ``load_physical_aiavdataset``; leave None if unsure."""
    from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
    data = load_physical_aiavdataset(clip_id, t0_us=t0_us)           # signature per NVIDIA example; verify
    injected = False
    if instruction and instruction_key and isinstance(data, dict):
        data[instruction_key] = instruction
        injected = True
    return data, injected


def prepare_inputs(data, model, device: str = "cuda"):
    from alpamayo2_edge.helper import prepare_model_inputs, to_device
    prepared = prepare_model_inputs(data, model.config, model.tokenizer)
    return to_device(prepared, device=device)
