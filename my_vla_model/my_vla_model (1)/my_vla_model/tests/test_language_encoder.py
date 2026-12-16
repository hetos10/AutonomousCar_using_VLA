import torch

from vla.data import LanguagePreprocessor
from vla.encoders import LanguageEncoder


def test_encoding_shapes(cfg):
    enc = LanguageEncoder(cfg)
    lang = LanguagePreprocessor(cfg, enc.get_tokenizer())
    ids, mask = lang("Stop before the traffic signal.")
    out, m = enc(torch.from_numpy(ids)[None], torch.from_numpy(mask)[None])
    assert out.shape == (1, cfg["language"]["max_length"], enc.out_dim) and m.shape == (1, cfg["language"]["max_length"])


def test_padding_does_not_change_real_tokens(cfg):
    enc = LanguageEncoder(cfg).eval()
    ids = torch.randint(2, 4000, (1, 16)); mask = torch.zeros(1, 16, dtype=torch.long); mask[:, :5] = 1
    a, _ = enc(ids, mask)
    ids2 = ids.clone(); ids2[:, 8:] = 7                         # change padded positions only
    b, _ = enc(ids2, mask)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-5)


def test_different_instructions_differ(cfg):
    enc = LanguageEncoder(cfg).eval()
    lang = LanguagePreprocessor(cfg, enc.get_tokenizer())
    outs = []
    for t in ("turn left", "stop now"):
        i, m = lang(t)
        outs.append(enc(torch.from_numpy(i)[None], torch.from_numpy(m)[None])[0])
    assert not torch.allclose(outs[0], outs[1])
