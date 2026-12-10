import torch

from vla.encoders import VisionEncoder


def test_shapes_and_token_count(cfg):
    enc = VisionEncoder(cfg)
    x = torch.randn(2, 2, 1, 3, 56, 98)
    t = enc(x)
    assert t.shape == (2, 2 * 1 * enc.tokens_per_image, enc.out_dim)
    assert enc.tokens_per_image == cfg["vision"]["token_grid"] ** 2 + 1


def test_frozen_backbone_has_no_grad_and_stays_eval(cfg):
    enc = VisionEncoder(cfg)
    enc.train()
    assert all(not p.requires_grad for p in enc.backbone.parameters())
    assert not enc.backbone.training
    out = enc(torch.randn(1, 1, 1, 3, 56, 98).requires_grad_())
    assert all(p.grad is None for p in enc.parameters())


def test_deterministic_in_eval(cfg):
    enc = VisionEncoder(cfg).eval()
    x = torch.randn(1, 1, 1, 3, 56, 98)
    assert torch.allclose(enc(x), enc(x))
