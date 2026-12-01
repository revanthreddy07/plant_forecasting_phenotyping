"""Vanilla RNN and LSTM forecasters (PyTorch)."""
from __future__ import annotations

import copy
import os

import numpy as np
import torch
from torch import nn

from .base import Forecaster

torch.set_num_threads(max(1, os.cpu_count() or 1))


class _SeqNet(nn.Module):
    def __init__(self, cell: str, d: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
        self.in_drop = nn.Dropout(dropout)
        self.rnn = rnn_cls(d, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0, **kw)
        self.out_drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, d)

    def forward(self, x):
        h, _ = self.rnn(self.in_drop(x))
        return self.head(self.out_drop(h[:, -1]))     # predicted change for every trait


class RecurrentForecaster(Forecaster):
    cell = "rnn"

    def __init__(self, hidden=32, layers=1, dropout=0.1, lr=1e-3, weight_decay=1e-4,
                 batch_size=128, max_epochs=80, patience=8, val_fraction=0.15,
                 mc_samples=30, seed=0):
        self.hidden, self.layers, self.dropout = hidden, layers, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.max_epochs, self.patience, self.val_fraction = max_epochs, patience, val_fraction
        self.mc_samples, self.seed = mc_samples, seed

    def fit(self, X, Y, groups, sequences=None, horizon=1):
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        # Early-stopping split by entity, so validation windows come from unseen series.
        ug = np.unique(groups)
        n_val = max(1, int(round(len(ug) * self.val_fraction))) if len(ug) > 2 else 0
        val_groups = set(rng.choice(ug, n_val, replace=False)) if n_val else set()
        is_val = np.isin(groups, list(val_groups))
        if not is_val.any() or is_val.all():
            is_val = rng.random(len(X)) < self.val_fraction

        Xt = torch.tensor(X, dtype=torch.float32)
        dY = torch.tensor(Y - X[:, -1, :], dtype=torch.float32)
        tr, va = np.where(~is_val)[0], np.where(is_val)[0]

        self.net_ = _SeqNet(self.cell, X.shape[2], self.hidden, self.layers, self.dropout)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        best, best_state, wait = np.inf, None, 0
        self.history_ = {"train": [], "val": []}
        for _ in range(self.max_epochs):
            self.net_.train()
            perm = rng.permutation(tr)
            tot = 0.0
            for s in range(0, len(perm), self.batch_size):
                b = perm[s:s + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[b]), dY[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(b)
            self.net_.eval()
            with torch.no_grad():
                vl = loss_fn(self.net_(Xt[va]), dY[va]).item()
            self.history_["train"].append(tot / len(tr))
            self.history_["val"].append(vl)
            if vl < best - 1e-6:
                best, best_state, wait = vl, copy.deepcopy(self.net_.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.net_.eval()
        with torch.no_grad():
            r = (self.net_(Xt[va]) - dY[va]).numpy()
        self.val_resid_sd_ = r.std(axis=0)
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            d = self.net_(torch.tensor(X, dtype=torch.float32)).numpy()
        return X[:, -1, :] + d

    def predict_std(self, X):
        """MC dropout (model uncertainty) combined with validation residual spread (noise)."""
        if self.mc_samples <= 1 or self.dropout <= 0:
            return np.broadcast_to(self.val_resid_sd_, (len(X), X.shape[2])).copy()
        xt = torch.tensor(X, dtype=torch.float32)
        self.net_.train()                       # activates dropout only; no gradient step
        with torch.no_grad():
            draws = np.stack([self.net_(xt).numpy() for _ in range(self.mc_samples)])
        self.net_.eval()
        return np.sqrt(draws.var(axis=0) + self.val_resid_sd_ ** 2)


class VanillaRNN(RecurrentForecaster):
    name, label, cell = "rnn", "Vanilla RNN", "rnn"


class LSTMForecaster(RecurrentForecaster):
    name, label, cell = "lstm", "LSTM", "lstm"
