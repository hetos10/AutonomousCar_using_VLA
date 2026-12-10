import pytest
import torch

from vla.cvae import CVAE
from vla.losses import kl_divergence
from vla.losses.total_loss import kl_beta


def _cvae(cfg):
    return CVAE(cfg["model"]["d_model"], 64, 2, cfg["cvae"]).eval()


def test_posterior_requires_actions(cfg):
    d = cfg["model"]["d_model"]
    with pytest.raises(ValueError):
        _cvae(cfg)(torch.randn(2, 64, d), torch.randn(2, d), None, "posterior")


def test_training_and_inference_paths(cfg):
    d, B = cfg["model"]["d_model"], 3
    m, fut, cond = _cvae(cfg), torch.randn(B, 64, d), torch.randn(B, d)
    post = m(fut, cond, torch.rand(B, 64, 2), "posterior")
    assert {"mu_q", "logvar_q", "mu_p", "logvar_p", "z", "features"} <= set(post)
    prior = m(fut, cond, None, "prior")
    assert "mu_q" not in prior and prior["features"].shape == (B, 64, d)


def test_prior_mean_deterministic_prior_sampling_stochastic(cfg):
    d = cfg["model"]["d_model"]
    m, fut, cond = _cvae(cfg), torch.randn(2, 64, d), torch.randn(2, d)
    a, b = m(fut, cond, None, "prior_mean")["features"], m(fut, cond, None, "prior_mean")["features"]
    assert torch.allclose(a, b)
    s1, s2 = m(fut, cond, None, "prior")["features"], m(fut, cond, None, "prior")["features"]
    assert not torch.allclose(s1, s2)


def test_seeded_generator_reproducible(cfg):
    d = cfg["model"]["d_model"]
    m, fut, cond = _cvae(cfg), torch.randn(2, 64, d), torch.randn(2, d)
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.allclose(m(fut, cond, None, "prior", generator=g1)["z"], m(fut, cond, None, "prior", generator=g2)["z"])


def test_kl_properties():
    mu, lv = torch.randn(4, 8), torch.randn(4, 8) * 0.1
    assert kl_divergence(mu, lv, mu, lv).abs() < 1e-6
    assert kl_divergence(mu, lv, mu + 1, lv) > 0
    ref = torch.distributions.kl_divergence(torch.distributions.Normal(mu, (0.5 * lv).exp()),
                                            torch.distributions.Normal(mu * 0, torch.ones_like(mu))).sum(-1).mean()
    assert torch.allclose(kl_divergence(mu, lv, torch.zeros_like(mu), torch.zeros_like(lv)), ref, atol=1e-5)


def test_kl_warmup(cfg_cvae):
    c = cfg_cvae["cvae"]
    assert kl_beta(c, 0) == 0 and kl_beta(c, c["kl_warmup_steps"]) == c["kl_weight"]
