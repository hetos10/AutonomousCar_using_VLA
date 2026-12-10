import numpy as np
import pytest
import torch

from benchmark.alpamayo.alpamayo_adapter import to_common_poses
from benchmark.common import rollout_poses
from evaluation import action_metrics, control_metrics, trajectory_metrics
from vla.heads import ActionHead
from vla.losses import action_loss


def test_head_output_shape_and_range(cfg):
    head = ActionHead(cfg["model"]["d_model"], cfg)
    out = head(torch.randn(3, 64, cfg["model"]["d_model"]))
    assert out.shape == (3, 64, 2) and out.abs().max() <= 1.0
    with pytest.raises(ValueError):
        head.validate_shape(torch.zeros(3, 10, 2))


def test_denormalised_actions_respect_limits(cfg):
    head = ActionHead(cfg["model"]["d_model"], cfg)
    phys = head.clip_to_limits(head.denormalize(head(torch.randn(8, 64, cfg["model"]["d_model"]) * 10)))
    a = cfg["action"]
    assert phys[..., 0].abs().max() <= a["steering_limit_rad"] + 1e-6
    assert phys[..., 1].min() >= a["velocity_min_mps"] - 1e-6 and phys[..., 1].max() <= a["velocity_max_mps"] + 1e-6


def test_rollout_straight_and_turn():
    a = torch.zeros(1, 64, 2); a[..., 1] = 10.0
    p = rollout_poses(a, 2.9, 0.1)
    assert torch.allclose(p[0, -1], torch.tensor([64.0, 0.0, 0.0]), atol=1e-4)
    a[..., 0] = 0.1                                              # left steer -> +y, +yaw
    p = rollout_poses(a, 2.9, 0.1)
    assert p[0, -1, 1] > 0 and p[0, -1, 2] > 0
    assert torch.allclose(p[0, -1, 2], torch.tensor(10 / 2.9 * np.tan(0.1) * 6.4, dtype=torch.float32), atol=1e-4)


def test_per_sample_wheelbase_changes_result():
    a = torch.zeros(2, 64, 2); a[..., 1] = 10; a[..., 0] = 0.1
    p = rollout_poses(a, torch.tensor([2.5, 3.5]), 0.1)
    assert p[0, -1, 2] > p[1, -1, 2]


def test_metrics_zero_for_perfect_prediction(cfg):
    a = torch.zeros(2, 64, 2); a[..., 1] = 8.0; a[..., 0] = 0.05
    gt_poses = rollout_poses(a, 2.9, 0.1)
    tm = trajectory_metrics(a, gt_poses, 2.9, 0.1)
    assert tm["ade"].max() < 1e-4 and tm["fde"].max() < 1e-4 and tm["heading_error"].max() < 1e-5
    am = action_metrics(a, a, cfg["action"])
    assert am["steering_mae"] == 0 and am["combined_error"] == 0


def test_min_over_candidates(cfg):
    gt = torch.zeros(1, 64, 2); gt[..., 1] = 8.0
    gt_poses = rollout_poses(gt, 2.9, 0.1)
    bad = gt.clone(); bad[..., 0] = 0.3
    tm = trajectory_metrics(torch.stack([bad, gt], 1), gt_poses, 2.9, 0.1)       # first candidate bad, second perfect
    assert tm["ade"][0] > 1 and tm["min_ade"][0] < 1e-4


def test_control_metrics_flag_violations(cfg):
    a = torch.zeros(1, 64, 2); a[:, ::2, 1] = 30.0                   # saw-tooth speed -> huge accel
    m = control_metrics(a, 0.1, cfg["action"])
    assert m["violation_rate"] > 0.5 and m["jerk_mean"] > 0
    smooth = torch.zeros(1, 64, 2); smooth[..., 1] = 5.0
    assert control_metrics(smooth, 0.1, cfg["action"])["violation_rate"] == 0


def test_loss_components_separate(cfg):
    p, t = torch.zeros(2, 64, 2), torch.zeros(2, 64, 2); p[..., 1] = 0.5
    l = action_loss(p, t, cfg["training"]["loss"])
    assert l["steering"] == 0 and l["velocity"] > 0 and torch.isclose(l["total"], l["velocity"])


def test_alpamayo_adapter_shapes():
    xyz = torch.zeros(1, 1, 1, 64, 3); xyz[..., 0] = torch.arange(64.0)
    rot = torch.eye(3).expand(1, 1, 1, 64, 3, 3)
    p = to_common_poses(xyz, rot, 64, 0.1)
    assert p.shape == (64, 3) and np.allclose(p[:, 0], np.arange(64)) and np.allclose(p[:, 2], 0)
    p2 = to_common_poses(xyz[..., :32, :], rot[..., :32, :, :], 64, 0.1, src_dt=0.2)       # resampled
    assert p2.shape == (64, 3)
