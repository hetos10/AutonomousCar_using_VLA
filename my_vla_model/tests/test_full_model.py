import copy

import pytest
import torch

from inference import ActionDecoder, InferenceConfig, ObservationAdapter, Predictor
from training import Trainer, load_model_weights, save_checkpoint
from vla.data import vla_collate
from vla.model import build_model, count_parameters


@pytest.mark.parametrize("use_cvae", [False, True])
def test_forward_backward(cfg, random_batch, use_cvae):
    c = copy.deepcopy(cfg); c["model"]["use_cvae"] = use_cvae
    m = build_model(c).train()
    out = m(random_batch)
    assert out["pred"].shape == (3, 64, 2) and torch.isfinite(out["pred"]).all()
    assert ("mu_q" in out) == use_cvae
    from vla.losses import total_loss
    loss = total_loss(out, random_batch["actions"], c["training"]["loss"], c["cvae"] if use_cvae else None, step=100)["total"]
    loss.backward()
    grads = [p.grad is not None for p in m.parameters() if p.requires_grad]
    assert all(grads)


def test_frozen_backbones_receive_no_updates(cfg, random_batch):
    m = build_model(cfg).train()
    before = {n: p.clone() for n, p in m.named_parameters() if n.startswith(tuple(m.frozen_prefixes()))}
    assert before
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        m(random_batch)["pred"].mean().backward(); opt.step(); opt.zero_grad()
    assert all(torch.equal(before[n], dict(m.named_parameters())[n]) for n in before)


def test_predict_shapes_and_limits(cfg_cvae, random_batch):
    m = build_model(cfg_cvae)
    out = m.predict(random_batch, num_candidates=4)
    assert out.shape == (3, 4, 64, 2)
    a = cfg_cvae["action"]
    assert out[..., 0].abs().max() <= a["steering_limit_rad"] + 1e-6
    assert not torch.allclose(out[:, 0], out[:, 1])                  # candidates differ (prior sampling)


def test_predict_restores_training_mode(cfg, random_batch):
    m = build_model(cfg).train()
    m.predict(random_batch)
    assert m.training


def test_checkpoint_roundtrip_excludes_frozen(cfg_cvae, random_batch, tmp_path):
    m = build_model(cfg_cvae)
    p = save_checkpoint(tmp_path / "c.pt", m, cfg=cfg_cvae, exclude_frozen=True)
    saved = torch.load(p, weights_only=False)["model"]
    assert not any(k.startswith(tuple(m.frozen_prefixes())) for k in saved)
    m2 = build_model(cfg_cvae)
    # the tiny backend re-initialises backbones randomly, so copy them over to compare outputs
    m2.vision.load_state_dict(m.vision.state_dict()); m2.language.load_state_dict(m.language.state_dict())
    load_model_weights(m2, saved)
    a = m.predict(random_batch, 1, mode="prior_mean"); b = m2.predict(random_batch, 1, mode="prior_mean")
    assert torch.allclose(a, b, atol=1e-5)


def test_missing_trainable_weights_detected(cfg, tmp_path):
    m = build_model(cfg)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("head.")}
    with pytest.raises(RuntimeError):
        load_model_weights(build_model(cfg), sd)


def test_parameter_report(cfg):
    pc = count_parameters(build_model(cfg))
    assert pc["trainable"] < pc["total"] and set(pc["by_module"]) >= {"vision", "language", "lidar", "fusion", "head"}


def test_trainer_reduces_loss_and_writes_checkpoints(cfg_cvae, synth, tmp_path):
    from vla.data import VLADataset
    c = copy.deepcopy(cfg_cvae)
    c["training"].update(epochs=4, batch_size=8)
    c["training"]["logging"]["dir"] = str(tmp_path / "logs"); c["training"]["checkpoint"]["dir"] = str(tmp_path / "ck")
    model = build_model(c)
    tok = model.language.get_tokenizer()
    mk = lambda k, tr: VLADataset(c, synth["splits"][k]["sample_ids"], train=tr, processed_dir=synth["store"].root, tokenizer=tok)
    tr = Trainer(model, c, mk("train", True), mk("validation", False), run_name="t", device="cpu")
    hist = tr.fit()
    assert len(hist) == 4 and hist[-1]["train/action_loss"] < hist[0]["train/action_loss"]
    assert (tmp_path / "ck" / "t" / "best.pt").exists() and "val/kl_loss" in hist[-1]
    assert (tmp_path / "logs" / "t" / "history.json").exists()


def test_trainer_resume(cfg, synth, tmp_path):
    from vla.data import VLADataset
    c = copy.deepcopy(cfg)
    c["training"].update(epochs=2, batch_size=8)
    c["training"]["logging"]["dir"] = str(tmp_path / "logs"); c["training"]["checkpoint"]["dir"] = str(tmp_path / "ck")
    def run(epochs, resume):
        c["training"]["epochs"] = epochs
        m = build_model(c)
        ds = VLADataset(c, synth["splits"]["train"]["sample_ids"], train=True, processed_dir=synth["store"].root, tokenizer=m.language.get_tokenizer())
        t = Trainer(m, c, ds, None, run_name="r", resume=resume, device="cpu")
        return t.fit(), t
    h1, _ = run(2, None)
    h2, t2 = run(3, True)
    assert [r["epoch"] for r in h2] == [1, 2, 3] and t2.start_epoch == 3


def test_predictor_end_to_end(cfg_cvae, synth, tmp_path):
    m = build_model(cfg_cvae)
    ck = save_checkpoint(tmp_path / "p.pt", m, cfg=cfg_cvae)
    # tiny backend backbones are random per build; Predictor rebuilds them, which is fine for a shape/limits check
    pred = Predictor.from_checkpoint(InferenceConfig(checkpoint=str(ck), device="cpu", num_candidates=3, seed=0))
    s = synth["store"].load(synth["records"][0]["sample_id"])
    out = pred.predict({"images": s["images"], "lidar": s["lidar"], "instruction": s["text"], "state": s["state_raw"]})
    assert out["candidates"].shape == (3, 64, 2) and out["steering_angle_rad"].shape == (64,)
    assert out["time_offsets_s"][-1] == pytest.approx(6.4)
    assert abs(out["steering_angle_rad"]).max() <= cfg_cvae["action"]["steering_limit_rad"] + 1e-6


def test_observation_adapter_rejects_wrong_frames(cfg):
    import numpy as np
    ad = ObservationAdapter(cfg)
    with pytest.raises(ValueError):
        ad({"images": np.zeros((1, 1, 56, 98, 3), np.uint8), "lidar": np.zeros((10, 3)), "state": {}})


def test_action_decoder_selection():
    import numpy as np
    c = np.zeros((5, 64, 2), np.float32); c[0, :, 0] = 5.0           # outlier candidate
    assert ActionDecoder.select(c, "median") != 0 and ActionDecoder.select(c, "first") == 0
