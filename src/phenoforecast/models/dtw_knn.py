"""DTW + k-nearest-neighbour (analogue) forecasting."""
from __future__ import annotations

import numpy as np

from ..dtw import dtw_batch
from .base import Forecaster


class DTWKNN(Forecaster):
    """Find the k training windows most similar to the query under multivariate DTW
    and apply their (distance-weighted) average change to the query's last day.

    Search is exact DTW inside a Sakoe-Chiba band, run on a Euclidean pre-selection
    of ``prefilter`` candidates to keep it fast on thousands of windows.
    """
    name, label = "dtw_knn", "DTW-kNN"

    def __init__(self, k: int = 5, band: int | None = 2, prefilter: int = 200,
                 weighted: bool = True, chunk: int = 16):
        self.k, self.band, self.prefilter, self.weighted, self.chunk = k, band, prefilter, weighted, chunk

    def fit(self, X, Y, groups, sequences=None, horizon=1):
        self.lib_X_ = X.astype(np.float64)
        self.lib_dY_ = (Y - X[:, -1, :]).astype(np.float64)
        self.lib_flat_ = self.lib_X_.reshape(len(X), -1)
        self.lib_sq_ = (self.lib_flat_ ** 2).sum(axis=1)
        return self

    def neighbours(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Indices (n, k) into the training library and their DTW distances."""
        n = len(X)
        P = min(self.prefilter, len(self.lib_X_))
        k = min(self.k, P)
        idx_out = np.empty((n, k), dtype=int)
        dist_out = np.empty((n, k))
        for s in range(0, n, self.chunk):
            q = X[s:s + self.chunk].astype(np.float64)
            qf = q.reshape(len(q), -1)
            d2 = (qf ** 2).sum(1)[:, None] + self.lib_sq_[None, :] - 2 * qf @ self.lib_flat_.T
            cand = np.argpartition(d2, P - 1, axis=1)[:, :P]
            d = dtw_batch(q, self.lib_X_[cand], self.band)
            order = np.argsort(d, axis=1)[:, :k]
            idx_out[s:s + len(q)] = np.take_along_axis(cand, order, axis=1)
            dist_out[s:s + len(q)] = np.take_along_axis(d, order, axis=1)
        return idx_out, dist_out

    def predict(self, X):
        idx, dist = self.neighbours(X)
        dY = self.lib_dY_[idx]                                # (n, k, D)
        w = 1.0 / (dist + 1e-6) if self.weighted else np.ones_like(dist)
        w = w / w.sum(axis=1, keepdims=True)
        return X[:, -1, :] + np.einsum("nk,nkD->nD", w, dY)
