import numpy as np
import torch

from vla.data import (ActionPreprocessor, CameraPreprocessor, LanguagePreprocessor, LidarPreprocessor,
                      VehicleStatePreprocessor, generate_instruction)


def test_camera_shapes_and_norm(cfg):
    cam = CameraPreprocessor(cfg)
    x = cam(np.full((2, 1, 56, 98, 3), 128, np.uint8))
    assert x.shape == (2, 1, 3, 56, 98) and x.abs().max() < 3
    big = cam(np.zeros((2, 1, 120, 200, 3), np.uint8))          # automatic resize
    assert big.shape == x.shape


def test_pillarize_limits_and_padding(cfg):
    lp = LidarPreprocessor(cfg)
    pts = np.random.default_rng(0).normal(0, 8, (5000, 4)).astype(np.float32)
    out = lp.pillarize(lp.prepare_stored(pts))
    P, N = int(cfg["lidar"]["max_pillars"]), int(cfg["lidar"]["max_points_per_pillar"])
    assert out["pillars"].shape == (P, N, 4) and out["coords"].shape == (P, 2)
    n = out["num_points"]
    assert n.max() <= N and (n > 0).sum() > 10
    nx, ny = lp.grid_shape
    live = out["coords"][n > 0]
    assert live[:, 0].max() < nx and live[:, 1].max() < ny and live.min() >= 0
    assert (out["pillars"][n == 0] == 0).all()                  # padding stays zero


def test_pillarize_empty(cfg):
    out = LidarPreprocessor(cfg).pillarize(np.zeros((0, 4), np.float32))
    assert out["num_points"].sum() == 0


def test_pillar_point_belongs_to_its_cell(cfg):
    lp = LidarPreprocessor(cfg)
    out = lp.pillarize(np.array([[3.3, -4.1, 0.0, 1.0]], np.float32))
    ix, iy = out["coords"][0]
    px, py = cfg["lidar"]["pillar_size"]
    r = cfg["lidar"]["point_cloud_range"]
    assert r[0] + ix * px <= 3.3 < r[0] + (ix + 1) * px and r[1] + iy * py <= -4.1 < r[1] + (iy + 1) * py


def test_tokenizer_deterministic_and_padded(cfg):
    lang = LanguagePreprocessor(cfg)
    a, m = lang("Turn left at the next intersection.")
    b, _ = lang("Turn left at the next intersection.")
    assert (a == b).all() and len(a) == cfg["language"]["max_length"] and m.sum() < len(m)
    assert a.max() < cfg["language"]["tiny"]["vocab_size"]


def test_state_normalisation_handles_nan(cfg):
    sp = VehicleStatePreprocessor(cfg)
    z = sp.normalize(np.array([np.nan, 0, 0, 0, 0, 0], np.float32))
    assert torch.isfinite(z).all() and z.shape == (6,)
    assert sp.from_dict({"speed": 5.0})[0] == 5.0


def test_action_normalisation_roundtrip_and_limits(cfg):
    ap = ActionPreprocessor(cfg)
    a = torch.tensor([[[0.3, 20.0], [-0.6, 0.0]]])
    assert torch.allclose(ap.denormalize(ap.normalize(a)), a, atol=1e-5)
    clipped = ap.clip(torch.tensor([[1.0, 99.0]]))
    assert clipped[0, 0] == 0.6 and clipped[0, 1] == 40.0


def test_controls_from_motion_sign_convention(cfg):
    ap = ActionPreprocessor(cfg)
    a = ap.controls_from_motion(np.full(64, 10.0), np.full(64, 0.05), wheelbase=2.9)   # left curvature
    assert (a[:, 0] > 0).all() and np.isclose(a[0, 0], np.arctan(2.9 * 0.05), atol=1e-5)


def test_relative_poses_identity_and_translation():
    pos = np.array([[1.0, 0, 0], [2.0, 0, 0]]); rot = np.stack([np.eye(3)] * 2)
    out = ActionPreprocessor.relative_poses(pos, rot, np.zeros(3), np.eye(3))
    assert np.allclose(out[:, 0], [1, 2]) and np.allclose(out[:, 2], 0)
    th = np.pi / 2                                              # ego rotated 90 deg: world +y is ego forward
    R0 = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    out = ActionPreprocessor.relative_poses(np.array([[0, 3.0, 0]]), R0[None], np.zeros(3), R0)
    assert np.allclose(out[0, :2], [3, 0], atol=1e-6)


def test_instruction_rules():
    poses = np.zeros((64, 3), np.float32); poses[-1, 2] = 0.8
    assert "left" in generate_instruction(poses, np.full(64, 10.0), 10.0).lower()
    poses[-1, 2] = -0.8
    assert "right" in generate_instruction(poses, np.full(64, 10.0), 10.0).lower()
