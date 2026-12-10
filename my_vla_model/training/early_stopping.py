"""Stop when the monitored validation metric has not improved for ``patience`` evaluations."""
from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 1e-4, mode: str = "min", enabled: bool = True):
        self.patience, self.min_delta, self.mode, self.enabled = patience, min_delta, mode, enabled
        self.best: float | None = None
        self.bad_epochs = 0
        self.should_stop = False

    def improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta

    def step(self, value: float) -> bool:
        """Returns True if ``value`` is a new best."""
        if self.improved(value):
            self.best, self.bad_epochs = value, 0
            return True
        self.bad_epochs += 1
        if self.enabled and self.bad_epochs >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> dict:
        return {"best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, d: dict) -> None:
        self.best, self.bad_epochs = d["best"], d["bad_epochs"]
