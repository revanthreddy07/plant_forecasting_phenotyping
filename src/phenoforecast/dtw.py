"""Dynamic time warping: reference implementations and a batched version for kNN."""
from __future__ import annotations

import numpy as np


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[:, None] if x.ndim == 1 else x


def dtw_cost_matrix(x: np.ndarray, y: np.ndarray, band: int | None = None) -> np.ndarray:
    """Accumulated-cost matrix for (multivariate) DTW with Euclidean local cost."""
    x, y = _as_2d(x), _as_2d(y)
    n, m = len(x), len(y)
    local = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = 1, m
        if band is not None:
            lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            acc[i, j] = local[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return acc


def dtw_distance(x: np.ndarray, y: np.ndarray, band: int | None = None) -> float:
    return float(dtw_cost_matrix(x, y, band)[-1, -1])


def dtw_path(x: np.ndarray, y: np.ndarray, band: int | None = None) -> np.ndarray:
    """Optimal warping path as an (L, 2) array of (index_in_x, index_in_y)."""
    acc = dtw_cost_matrix(x, y, band)
    i, j = acc.shape[0] - 1, acc.shape[1] - 1
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        steps = [(acc[i - 1, j - 1], i - 1, j - 1), (acc[i - 1, j], i - 1, j), (acc[i, j - 1], i, j - 1)]
        _, i, j = min(steps, key=lambda s: s[0])
        path.append((i - 1, j - 1))
    return np.array(path[::-1])


def dtw_batch(q: np.ndarray, cand: np.ndarray, band: int | None = None) -> np.ndarray:
    """DTW distances between n queries and P candidates each.

    q: (n, w, D), cand: (n, P, w, D) -> (n, P).  Vectorised over (n, P).
    """
    qq = np.einsum("niD,niD->ni", q, q)                       # (n, w)
    cc = np.einsum("npjD,npjD->npj", cand, cand)             # (n, P, w)
    cross = np.einsum("niD,npjD->npij", q, cand)             # (n, P, w, w)
    local = np.sqrt(np.maximum(qq[:, None, :, None] + cc[:, :, None, :] - 2 * cross, 0.0))
    n, P, w, _ = local.shape
    acc = np.full((n, P, w + 1, w + 1), np.inf)
    acc[:, :, 0, 0] = 0.0
    for i in range(1, w + 1):
        lo, hi = (1, w) if band is None else (max(1, i - band), min(w, i + band))
        for j in range(lo, hi + 1):
            best = np.minimum(np.minimum(acc[:, :, i - 1, j], acc[:, :, i, j - 1]), acc[:, :, i - 1, j - 1])
            acc[:, :, i, j] = local[:, :, i - 1, j - 1] + best
    return acc[:, :, w, w]
