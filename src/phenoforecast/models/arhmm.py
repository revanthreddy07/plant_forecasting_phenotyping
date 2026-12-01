"""Autoregressive hidden Markov model (AR-HMM), fitted with EM.

Each hidden state s has its own linear AR(1) dynamics on all D traits:

    x_t = A_s x_{t-1} + b_s + e_t,   e_t ~ N(0, Sigma_s)

States switch according to a Markov chain with transition matrix T. The ridge
penalty shrinks A_s towards the identity (i.e. towards "no change"), which keeps
the 17x17 matrices stable when the genotype-level data are small.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from .base import Forecaster

LOG2PI = np.log(2 * np.pi)


def _segments(seq: np.ndarray, min_len: int = 3) -> list[tuple[int, np.ndarray]]:
    """Split a (T, D) array at incomplete rows; return (start_index, segment) pairs."""
    ok = ~np.isnan(seq).any(axis=1)
    out, t = [], 0
    while t < len(seq):
        if ok[t]:
            s = t
            while t < len(seq) and ok[t]:
                t += 1
            if t - s >= min_len:
                out.append((s, seq[s:t]))
        else:
            t += 1
    return out


class ARHMM(Forecaster):
    name, label = "arhmm", "AR-HMM"

    def __init__(self, n_states: int = 3, n_iter: int = 30, ridge: float = 1.0,
                 cov_floor: float = 1e-3, sticky: float = 5.0, seed: int = 0, tol: float = 1e-4):
        self.S, self.n_iter, self.ridge = n_states, n_iter, ridge
        self.cov_floor, self.sticky, self.seed, self.tol = cov_floor, sticky, seed, tol

    # ------------------------------------------------------------------ emissions
    def _loglik(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        """U: (..., D+1), V: (..., D) -> (..., S) Gaussian log densities."""
        out = np.empty(U.shape[:-1] + (self.S,))
        D = V.shape[-1]
        for s in range(self.S):
            r = V - U @ self.W_[s]
            sol = solve_triangular(self.chol_[s], r.reshape(-1, D).T, lower=True)
            maha = (sol ** 2).sum(axis=0).reshape(U.shape[:-1])
            out[..., s] = -0.5 * (D * LOG2PI + self.logdet_[s] + maha)
        return out

    def _set_cov(self, Sigma: np.ndarray) -> None:
        self.Sigma_ = Sigma
        self.chol_ = np.linalg.cholesky(Sigma)
        self.logdet_ = np.array([2 * np.log(np.diag(L)).sum() for L in self.chol_])

    # ------------------------------------------------------------------ E-step
    def _forward_backward(self, ll: np.ndarray):
        Tn = len(ll)
        logT = np.log(self.T_)
        la = np.empty_like(ll)
        la[0] = np.log(self.pi_) + ll[0]
        for t in range(1, Tn):
            la[t] = logsumexp(la[t - 1][:, None] + logT, axis=0) + ll[t]
        lb = np.zeros_like(ll)
        for t in range(Tn - 2, -1, -1):
            lb[t] = logsumexp(logT + (ll[t + 1] + lb[t + 1])[None, :], axis=1)
        loglik = logsumexp(la[-1])
        gamma = np.exp(la + lb - loglik)
        xi = np.zeros((self.S, self.S))
        for t in range(Tn - 1):
            xi += np.exp(la[t][:, None] + logT + (ll[t + 1] + lb[t + 1])[None, :] - loglik)
        return gamma, xi, loglik

    # ------------------------------------------------------------------ M-step
    def _m_step(self, U, V, G):
        D = V.shape[1]
        P = np.diag(np.r_[np.ones(D), 1e-6]) * self.ridge
        W0 = np.vstack([np.eye(D), np.zeros((1, D))])
        W, Sig = np.empty((self.S, D + 1, D)), np.empty((self.S, D, D))
        for s in range(self.S):
            g = G[:, s] + 1e-12
            Ug = U * g[:, None]
            W[s] = np.linalg.solve(U.T @ Ug + P, Ug.T @ V + P @ W0)
            R = V - U @ W[s]
            Sig[s] = (R * g[:, None]).T @ R / g.sum() + self.cov_floor * np.eye(D)
        self.W_ = W
        self._set_cov(Sig)

    # ------------------------------------------------------------------ fit
    def fit(self, X, Y, groups, sequences=None, horizon=1):
        if not sequences:
            raise ValueError("ARHMM needs the training sequences")
        segs = [seg for sq in sequences for _, seg in _segments(sq)]
        Us = [np.hstack([s[:-1], np.ones((len(s) - 1, 1))]) for s in segs]
        Vs = [s[1:] for s in segs]
        U, V = np.vstack(Us), np.vstack(Vs)
        D = V.shape[1]

        # Initialise with k-means on the day-to-day changes.
        km = KMeans(self.S, n_init=5, random_state=self.seed).fit(V - U[:, :D])
        G = np.eye(self.S)[km.labels_] * 0.9 + 0.1 / self.S
        self.pi_ = np.full(self.S, 1.0 / self.S)
        self.T_ = np.full((self.S, self.S), 0.1 / (self.S - 1)) if self.S > 1 else np.ones((1, 1))
        np.fill_diagonal(self.T_, 0.9 if self.S > 1 else 1.0)
        self._m_step(U, V, G)

        self.loglik_history_ = []
        for _ in range(self.n_iter):
            Gs, xi_sum, pi_acc, total = [], np.zeros((self.S, self.S)), np.zeros(self.S), 0.0
            for u, v in zip(Us, Vs):
                gamma, xi, ll = self._forward_backward(self._loglik(u, v))
                Gs.append(gamma)
                xi_sum += xi
                pi_acc += gamma[0]
                total += ll
            self.loglik_history_.append(total / len(V))
            G = np.vstack(Gs)
            self._m_step(U, V, G)
            Tn = xi_sum + self.sticky * np.eye(self.S) + 1e-3
            self.T_ = Tn / Tn.sum(axis=1, keepdims=True)
            self.pi_ = (pi_acc + 1.0) / (pi_acc + 1.0).sum()
            if len(self.loglik_history_) > 1 and abs(self.loglik_history_[-1] - self.loglik_history_[-2]) < self.tol:
                break

        # Order states by the average change they imply for the first trait (slow -> fast).
        rate = np.array([(G[:, s] * (U @ self.W_[s] - U[:, :D])[:, 0]).sum() / G[:, s].sum()
                         for s in range(self.S)])
        order = np.argsort(rate)
        self.W_, self.pi_ = self.W_[order], self.pi_[order]
        self.T_ = self.T_[np.ix_(order, order)]
        self._set_cov(self.Sigma_[order])
        self.state_rate_ = rate[order]
        self.horizon_ = horizon
        return self

    # ------------------------------------------------------------------ inference
    def filter_last(self, X: np.ndarray) -> np.ndarray:
        """p(z_t | window) for each window, (n, S)."""
        U = np.concatenate([X[:, :-1], np.ones(X.shape[:2] + (1,))[:, :-1]], axis=2)
        ll = self._loglik(U, X[:, 1:])                       # (n, w-1, S)
        logT = np.log(self.T_)
        la = np.log(self.pi_)[None, :] + ll[:, 0]
        la -= logsumexp(la, axis=1, keepdims=True)
        for t in range(1, ll.shape[1]):
            la = logsumexp(la[:, :, None] + logT[None], axis=1) + ll[:, t]
            la -= logsumexp(la, axis=1, keepdims=True)
        return np.exp(la)

    def _forecast(self, X: np.ndarray):
        p = self.filter_last(X)
        x = X[:, -1, :]
        for _ in range(self.horizon_):
            p = p @ self.T_
            Ux = np.hstack([x, np.ones((len(x), 1))])
            mu = np.einsum("nk,skD->nsD", Ux, self.W_)           # (n, S, D)
            x = np.einsum("ns,nsD->nD", p, mu)
        diag = np.stack([np.diag(S_) for S_ in self.Sigma_])     # (S, D)
        var = np.einsum("ns,nsD->nD", p, diag[None] + mu ** 2) - x ** 2
        return x, np.sqrt(np.maximum(var, 1e-12))

    def predict(self, X):
        return self._forecast(X)[0]

    def predict_std(self, X):
        # Exact one step ahead; for h > 1 the one-step mixture spread is a lower bound.
        return self._forecast(X)[1] if self.horizon_ == 1 else None

    def posterior_states(self, seq: np.ndarray) -> np.ndarray:
        """Smoothed state probabilities for every day of a (T, D) sequence (NaN where unknown)."""
        out = np.full((len(seq), self.S), np.nan)
        for start, seg in _segments(seq):
            u = np.hstack([seg[:-1], np.ones((len(seg) - 1, 1))])
            gamma, _, _ = self._forward_backward(self._loglik(u, seg[1:]))
            out[start + 1:start + len(seg)] = gamma
        return out
