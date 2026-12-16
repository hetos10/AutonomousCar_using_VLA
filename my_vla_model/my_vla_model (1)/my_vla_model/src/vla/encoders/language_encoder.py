"""GPT-2 Medium language encoder (openai-community/gpt2-medium).

Encodes navigation instructions into contextual token features. It never produces controls.
input_ids [B, L], attention_mask [B, L] -> features [B, L, D], mask [B, L]
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model

from ..data.language_preprocessor import build_tokenizer


class LanguageEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        l = cfg["language"]
        self.cfg = cfg
        self.backend = cfg["model"]["backend"]
        self.freeze = bool(l.get("freeze", True))
        if self.backend == "tiny":
            t = l["tiny"]
            conf = GPT2Config(vocab_size=t["vocab_size"], n_positions=t["max_positions"], n_embd=t["hidden_dim"],
                              n_layer=t["num_layers"], n_head=t["num_heads"], resid_pdrop=0.0, embd_pdrop=0.0, bos_token_id=0, eos_token_id=1,
                              attn_pdrop=0.0)
            self.backbone = GPT2Model(conf)
            self.out_dim = int(t["hidden_dim"])
        else:
            self.backbone = GPT2Model.from_pretrained(l["checkpoint"])
            self.out_dim = int(self.backbone.config.n_embd)
        if self.freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    def get_tokenizer(self):
        return build_tokenizer(self.cfg)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return out, attention_mask
