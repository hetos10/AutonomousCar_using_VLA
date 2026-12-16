import torch

from vla.temporal import ActionSequenceModel, TemporalTransformer, build_temporal_mask


def test_mask_structure():
    m = build_temporal_mask(4, 6)
    assert m.shape == (10, 10)
    assert not m[:4, :4].any() and m[:4, 4:].all()               # context: sees context, not future
    assert not m[4:, :4].any()                                   # future sees all context
    assert m[4, 5] and not m[5, 4] and not m[5, 5]               # causal among future steps


def test_output_shapes(cfg):
    d = cfg["model"]["d_model"]
    seq = ActionSequenceModel(d, cfg["temporal"], 64)
    out = seq(torch.randn(2, 4, d))
    assert out["future"].shape == (2, 64, d) and out["cond"].shape == (2, d)


def test_future_steps_depend_on_context(cfg):
    d = cfg["model"]["d_model"]
    t = TemporalTransformer(d, cfg["temporal"], 64).eval()
    c = torch.randn(1, 4, d)
    assert not torch.allclose(t(c)[0], t(c + 1.0)[0])


def test_causality_future_token_ignores_later_tokens(cfg):
    """Perturb the query embedding of step 40 only: steps < 40 must be unchanged, steps >= 40 may change."""
    d = cfg["model"]["d_model"]
    t = TemporalTransformer(d, cfg["temporal"], 64).eval()
    c = torch.randn(1, 4, d)
    base = t(c)[0]
    orig = t.pos.emb.data.clone() if hasattr(t.pos, "emb") else None
    t.pos.emb.data[40] += 5.0
    pert = t(c)[0]
    t.pos.emb.data.copy_(orig)
    assert torch.allclose(base[:, :40], pert[:, :40], atol=1e-5)
    assert not torch.allclose(base[:, 40:], pert[:, 40:])
