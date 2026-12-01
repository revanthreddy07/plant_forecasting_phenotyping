"""Sliding-window construction and leakage-free scaling."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WindowSet:
    X: np.ndarray          # (n, w, D) input windows
    Y: np.ndarray          # (n, D)    target x_{t+h}
    scored: np.ndarray     # (n, D)    bool: target cell was really measured
    entity: np.ndarray     # (n,)      entity index into the panel
    t_target: np.ndarray   # (n,)      time index of the target day

    def __len__(self) -> int:
        return len(self.Y)

    @property
    def last(self) -> np.ndarray:
        return self.X[:, -1, :]


def make_windows(values: np.ndarray, observed: np.ndarray, entities: np.ndarray,
                 window: int, horizon: int) -> WindowSet:
    """Rolling windows: days [t-w+1 .. t] -> day t+h, for each listed entity.

    A window is kept only if every input day and the target day are complete
    (no NaN after short-gap interpolation). ``scored`` additionally marks which
    target cells were real measurements, so interpolated targets are never scored.
    """
    Xs, Ys, Ss, Es, Ts = [], [], [], [], []
    T = values.shape[1]
    for e in entities:
        v = values[e]
        complete = ~np.isnan(v).any(axis=1)
        for t in range(window - 1, T - horizon):
            tgt = t + horizon
            if complete[t - window + 1:t + 1].all() and complete[tgt]:
                Xs.append(v[t - window + 1:t + 1])
                Ys.append(v[tgt])
                Ss.append(observed[e, tgt])
                Es.append(e)
                Ts.append(tgt)
    D = values.shape[2]
    if not Xs:
        return WindowSet(np.empty((0, window, D)), np.empty((0, D)), np.empty((0, D), bool),
                         np.empty(0, int), np.empty(0, int))
    return WindowSet(np.stack(Xs), np.stack(Ys), np.stack(Ss), np.array(Es), np.array(Ts))


class PanelScaler:
    """Per-trait z-scoring fitted on training entities only (NaN-aware)."""

    def fit(self, values: np.ndarray) -> "PanelScaler":
        flat = values.reshape(-1, values.shape[-1])
        self.mean_ = np.nanmean(flat, axis=0)
        sd = np.nanstd(flat, axis=0)
        self.scale_ = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.scale_

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.scale_ + self.mean_
