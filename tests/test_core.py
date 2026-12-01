"""Unit tests on small synthetic inputs (no private data needed)."""
import numpy as np
import pytest

from phenoforecast.dtw import dtw_batch, dtw_distance, dtw_path
from phenoforecast.models import build_model
from phenoforecast.windows import PanelScaler, make_windows


# ----------------------------------------------------------------------------- DTW
def test_dtw_identical_is_zero():
    x = np.sin(np.linspace(0, 3, 20))
    assert dtw_distance(x, x) == pytest.approx(0.0)


def test_dtw_handles_time_shift_better_than_euclid():
    t = np.linspace(0, 6, 40)
    a, b = np.sin(t), np.sin(t - 0.5)
    assert dtw_distance(a, b) < np.abs(a - b).sum()


def test_dtw_path_is_monotone_and_complete():
    a, b = np.random.default_rng(0).normal(size=(2, 15))
    p = dtw_path(a, b)
    assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (14, 14)
    assert (np.diff(p, axis=0) >= 0).all()


def test_dtw_batch_matches_reference():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(3, 8, 4))
    cand = rng.normal(size=(3, 5, 8, 4))
    got = dtw_batch(q, cand, band=None)
    want = np.array([[dtw_distance(q[i], cand[i, j]) for j in range(5)] for i in range(3)])
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_dtw_batch_band():
    rng = np.random.default_rng(2)
    q, c = rng.normal(size=(1, 10, 3)), rng.normal(size=(1, 2, 10, 3))
    np.testing.assert_allclose(dtw_batch(q, c, band=2)[0, 1], dtw_distance(q[0], c[0, 1], band=2))


# ----------------------------------------------------------------------------- windows
def test_windows_skip_gaps_and_mark_scored():
    v = np.arange(30, dtype=float).reshape(1, 15, 2)
    obs = np.ones_like(v, dtype=bool)
    v[0, 7] = np.nan
    obs[0, 13, 0] = False                       # interpolated target cell
    ws = make_windows(v, obs, np.array([0]), window=3, horizon=1)
    for x, y in zip(ws.X, ws.Y):
        assert not np.isnan(x).any() and not np.isnan(y).any()
    assert ws.t_target.tolist() == [3, 4, 5, 6, 11, 12, 13, 14]
    assert not ws.scored[ws.t_target == 13][0, 0]


def test_scaler_roundtrip():
    rng = np.random.default_rng(0)
    v = rng.normal(5, 3, size=(4, 10, 3))
    v[0, 0, 0] = np.nan
    s = PanelScaler().fit(v)
    np.testing.assert_allclose(s.inverse(s.transform(v)), v)


# ----------------------------------------------------------------------------- models
def _ar_data(n_series=12, T=40, D=3, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array([[0.9, 0.05, 0], [0, 0.8, 0.1], [0.05, 0, 0.85]])[:D, :D]
    seqs = []
    for _ in range(n_series):
        x = np.zeros((T, D))
        x[0] = rng.normal(size=D)
        for t in range(1, T):
            x[t] = x[t - 1] @ A.T + 0.1 + 0.05 * rng.normal(size=D)
        seqs.append(x)
    vals = np.stack(seqs)
    return vals, np.ones_like(vals, dtype=bool)


@pytest.mark.parametrize("name", ["persistence", "linear", "dtw_knn", "arhmm", "rnn", "lstm"])
def test_models_fit_predict_shapes(name):
    vals, obs = _ar_data()
    tr = make_windows(vals, obs, np.arange(9), 5, 1)
    te = make_windows(vals, obs, np.arange(9, 12), 5, 1)
    params = {"rnn": {"max_epochs": 3, "mc_samples": 3}, "lstm": {"max_epochs": 3, "mc_samples": 3},
              "arhmm": {"n_states": 2, "n_iter": 3}}.get(name, {})
    m = build_model(name, params).fit(tr.X, tr.Y, groups=tr.entity,
                                      sequences=[vals[e] for e in range(9)], horizon=1)
    pred = m.predict(te.X)
    assert pred.shape == te.Y.shape and np.isfinite(pred).all()
    std = m.predict_std(te.X)
    if std is not None:
        assert std.shape == te.Y.shape and (std > 0).all()


def test_linear_beats_persistence_on_ar_process():
    vals, obs = _ar_data(n_series=20)
    tr = make_windows(vals, obs, np.arange(15), 5, 1)
    te = make_windows(vals, obs, np.arange(15, 20), 5, 1)
    err = {}
    for name in ["persistence", "linear", "arhmm"]:
        m = build_model(name, {"n_states": 2, "n_iter": 10} if name == "arhmm" else {})
        m.fit(tr.X, tr.Y, tr.entity, [vals[e] for e in range(15)], 1)
        err[name] = np.sqrt(((m.predict(te.X) - te.Y) ** 2).mean())
    assert err["linear"] < err["persistence"]
    assert err["arhmm"] < err["persistence"]
