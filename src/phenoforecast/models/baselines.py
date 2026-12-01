"""Reference models: persistence and ridge linear regression."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from .base import Forecaster


class Persistence(Forecaster):
    """Naive forecast x_{t+h} = x_t. Every skill score is measured against it."""
    name, label = "persistence", "Persistence"

    def fit(self, X, Y, groups, sequences=None, horizon=1):
        return self

    def predict(self, X):
        return X[:, -1, :].copy()


class LinearBaseline(Forecaster):
    """Ridge regression of the change x_{t+h} - x_t on the flattened window (all traits)."""
    name, label = "linear", "Linear regression"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, Y, groups, sequences=None, horizon=1):
        self.model_ = Ridge(alpha=self.alpha).fit(X.reshape(len(X), -1), Y - X[:, -1, :])
        resid = (Y - X[:, -1, :]) - self.model_.predict(X.reshape(len(X), -1))
        self.resid_sd_ = resid.std(axis=0)
        return self

    def predict(self, X):
        return X[:, -1, :] + self.model_.predict(X.reshape(len(X), -1))

    def predict_std(self, X):
        return np.broadcast_to(self.resid_sd_, (len(X), len(self.resid_sd_))).copy()
