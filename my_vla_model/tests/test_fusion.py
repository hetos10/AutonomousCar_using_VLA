import torch

from vla.fusion import FeatureProjection, MultimodalFusion


def _tokens(cfg, B=2, d=None):
    d = d or cfg["model"]["d_model"]
    proj = FeatureProjection({"vision": 64, "bev": 32, "language": 64, "state": 32}, d, tokens_per_frame=17, num_frames_cams=2)
    mask = torch.ones(B, 16, dtype=torch.long); mask[:, 10:] = 0
    return proj, proj(torch.randn(B, 34, 64), torch.randn(B, 16, 32), torch.randn(B, 16, 64), mask, torch.randn(B, 32))


def test_projection_dims(cfg):
    _, t = _tokens(cfg)
    d = cfg["model"]["d_model"]
    assert t["vision"].shape == (2, 34, d) and t["bev"].shape == (2, 16, d) and t["state"].shape == (2, 1, d)


def test_fusion_output_shapes(cfg):
    _, t = _tokens(cfg)
    fusion = MultimodalFusion(cfg["model"]["d_model"], cfg["fusion"])
    ctx, pooled = fusion(t)
    assert ctx.shape == (2, cfg["fusion"]["num_context_queries"], cfg["model"]["d_model"]) and pooled.shape == (2, cfg["model"]["d_model"])


def test_language_padding_is_ignored(cfg):
    _, t = _tokens(cfg)
    fusion = MultimodalFusion(cfg["model"]["d_model"], cfg["fusion"]).eval()
    a, _ = fusion(t)
    t2 = dict(t); lang = t["language"].clone(); lang[:, 10:] += 100.0; t2["language"] = lang   # perturb padded slots
    b, _ = fusion(t2)
    assert torch.allclose(a, b, atol=1e-4)


def test_vision_content_affects_context(cfg):
    _, t = _tokens(cfg)
    fusion = MultimodalFusion(cfg["model"]["d_model"], cfg["fusion"]).eval()
    a, _ = fusion(t)
    t2 = dict(t); t2["vision"] = t["vision"] + 1.0
    assert not torch.allclose(a, fusion(t2)[0])
