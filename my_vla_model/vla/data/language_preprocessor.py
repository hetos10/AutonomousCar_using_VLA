"""Navigation instruction handling: text generation (for data without instructions), cleaning, tokenisation.

IMPORTANT: PhysicalAI-AV ships no navigation-instruction field. ``generate_instruction`` derives a coarse
high-level intent ("turn left", "slow down and stop", ...) from the FUTURE ego motion. That makes the
text a weak hint about the label (it is intent conditioning, not an independent signal), so offline
metrics will look better than a deployed system that gets instructions from a planner. Report this when
you present results, or swap in real route/instruction data.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

_WS = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9']+|[.,!?]")


def clean_text(text: str | None) -> str:
    text = (text or "").strip()
    return _WS.sub(" ", text) if text else "continue straight along the road."


class HashTokenizer:
    """Deterministic offline tokenizer (crc32 word hashing) used by the ``tiny`` backend and tests."""
    pad_id, eos_id = 0, 1

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = int(vocab_size)

    def __call__(self, text: str, max_length: int) -> tuple[list[int], list[int]]:
        words = _WORD.findall(clean_text(text).lower())[: max_length - 1]
        ids = [2 + zlib.crc32(w.encode()) % (self.vocab_size - 2) for w in words] + [self.eos_id]
        mask = [1] * len(ids)
        pad = max_length - len(ids)
        return ids + [self.pad_id] * pad, mask + [0] * pad


class HFTokenizerWrapper:
    def __init__(self, checkpoint: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def __call__(self, text: str, max_length: int) -> tuple[list[int], list[int]]:
        out = self.tok(clean_text(text), max_length=max_length, truncation=True, padding="max_length")
        return list(out["input_ids"]), list(out["attention_mask"])


def build_tokenizer(cfg: dict):
    if cfg["model"]["backend"] == "tiny":
        return HashTokenizer(cfg["language"]["tiny"]["vocab_size"])
    return HFTokenizerWrapper(cfg["language"]["checkpoint"])


class LanguagePreprocessor:
    def __init__(self, cfg: dict, tokenizer=None):
        self.max_length = int(cfg["language"]["max_length"])
        self.tokenizer = tokenizer or build_tokenizer(cfg)

    def __call__(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        ids, mask = self.tokenizer(text, self.max_length)
        return np.asarray(ids, np.int64), np.asarray(mask, np.int64)


_TEMPLATES = {
    "left": ["Turn left at the next intersection.", "Take the next left turn.", "Turn left ahead."],
    "right": ["Turn right at the next intersection.", "Take the next right turn.", "Turn right ahead."],
    "stop": ["Stop ahead.", "Slow down and stop before the obstacle.", "Come to a stop."],
    "slow": ["Reduce speed.", "Slow down and keep a safe distance.", "Ease off the throttle."],
    "straight": ["Continue straight along the road.", "Drive straight ahead.", "Keep going straight."],
    "stay": ["Stay stopped.", "Wait here."],
    "lane_left": ["Move into the left lane.", "Change lanes to the left."],
    "lane_right": ["Move into the right lane.", "Change lanes to the right."],
}


def generate_instruction(future_poses: np.ndarray, future_speed: np.ndarray, current_speed: float,
                         variant: int = 0) -> str:
    """Rule-based high-level instruction from future ego-frame poses [H,3] (x,y,yaw) and speeds [H]."""
    yaw_end = float(future_poses[-1, 2])
    y_end = float(future_poses[-1, 1])
    v_end = float(future_speed[-1])
    v_max = float(np.max(future_speed))
    if current_speed < 0.5 and v_max < 0.5:
        key = "stay"
    elif current_speed > 2.0 and v_end < 0.25 * current_speed:
        key = "stop"
    elif yaw_end > 0.35:
        key = "left"
    elif yaw_end < -0.35:
        key = "right"
    elif abs(y_end) > 1.5 and abs(yaw_end) < 0.2:
        key = "lane_left" if y_end > 0 else "lane_right"
    elif current_speed > 2.0 and v_end < 0.7 * current_speed:
        key = "slow"
    else:
        key = "straight"
    options = _TEMPLATES[key]
    return options[variant % len(options)]
