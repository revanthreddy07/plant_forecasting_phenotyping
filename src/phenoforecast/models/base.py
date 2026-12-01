"""Common forecaster interface.

All models work in z-scored space and receive windows ``X`` of shape (n, w, D).
They forecast the target ``x_{t+h}`` for all D traits jointly. Internally every
model predicts the *change* from the last observed day, so that "no change"
(persistence) is the natural zero point.
"""
from __future__ import annotations

import numpy as np

Z90 = 1.6448536269514722   # two-sided 90 % Gaussian interval


class Forecaster:
    name: str = "base"
    label: str = "Base"

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
            sequences: list[np.ndarray] | None = None, horizon: int = 1) -> "Forecaster":
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_std(self, X: np.ndarray) -> np.ndarray | None:
        """Predictive standard deviation per trait (n, D) or None if not supported."""
        return None
