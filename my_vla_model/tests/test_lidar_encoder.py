import torch

from vla.encoders import BEVEncoder, PointPillarsEncoder


def _inputs(B=2, P=400, N=8):
    return torch.randn(B, P, N, 4), torch.randint(0, 32, (B, P, 2)), torch.randint(0, N + 1, (B, P))


def test_bev_map_and_tokens(cfg):
    enc = PointPillarsEncoder(cfg)
    bev = enc(*_inputs())
    assert bev.shape == (2, enc.out_dim, enc.nx // 2, enc.ny // 2)
    tok = BEVEncoder(cfg, enc.out_dim)(bev)
    assert tok.shape == (2, cfg["bev"]["token_grid"] ** 2, enc.out_dim)


def test_scatter_places_features_at_coords_and_ignores_padding(cfg):
    enc = PointPillarsEncoder(cfg)
    feats = torch.ones(1, 3, enc.pfn.out_dim)
    coords = torch.tensor([[[2, 5], [7, 1], [0, 0]]])
    n = torch.tensor([[4, 4, 0]])                               # third pillar is padding
    canvas = enc.scatter(feats, coords, n)
    assert canvas[0, 0, 2, 5] == 1 and canvas[0, 0, 7, 1] == 1 and canvas[0, 0, 0, 0] == 0
    assert canvas.sum() == 2 * enc.pfn.out_dim


def test_empty_cloud_is_finite(cfg):
    enc = PointPillarsEncoder(cfg).eval()
    p, c, _ = _inputs(1)
    out = enc(p, c, torch.zeros(1, 400, dtype=torch.long))
    assert torch.isfinite(out).all()


def test_gradients_flow(cfg):
    enc = PointPillarsEncoder(cfg)
    enc(*_inputs()).mean().backward()
    assert all(p.grad is not None for p in enc.pfn.parameters())


def test_camera_alignment_is_explicitly_unsupported(cfg):
    import copy, pytest
    c = copy.deepcopy(cfg); c["bev"]["camera_alignment"] = True
    with pytest.raises(NotImplementedError):
        BEVEncoder(c, 8)
