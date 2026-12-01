"""Cross-validated rolling-window evaluation and metrics.

Protocol (per aggregation level x treatment x horizon):

1. Entities (plants or genotypes) are split into K folds. Plant folds are stratified
   by genotype. A model never sees any day of a test entity during training.
2. The z-scaler is fitted on the training entities of that fold only.
3. Every model is trained on all rolling windows of the training entities and then
   forecasts every rolling window of the test entities: days [t-9..t] -> day t+h.
   The day index itself is never given to a model.
4. Scores are computed in original trait units on real (not interpolated) targets.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from .data import Panel
from .models import build_model
from .models.base import Z90
from .windows import PanelScaler, make_windows


def entity_folds(panel: Panel, k: int, seed: int) -> list[np.ndarray]:
    """List of test-entity index arrays."""
    E = len(panel.entities)
    k = min(k, E)
    idx = np.arange(E)
    if panel.level == "plant":
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return [te for _, te in splitter.split(idx, panel.genotypes)]
    return [te for _, te in KFold(n_splits=k, shuffle=True, random_state=seed).split(idx)]


def run_panel(panel: Panel, cfg: dict, horizon: int, model_names: list[str],
              log: Callable[[str], None] = print) -> tuple[pd.DataFrame, list[dict], dict]:
    """Cross-validate all models on one panel. Returns long predictions, timings, extras."""
    exp = cfg["experiment"]
    w, seed = int(exp["window"]), int(exp["seed"])
    folds = entity_folds(panel, int(exp["cv_folds"][panel.level]), seed)
    D = len(panel.traits)
    rows, timings, extras = [], [], {"histories": {}}

    for f, test_e in enumerate(folds):
        train_e = np.setdiff1d(np.arange(len(panel.entities)), test_e)
        scaler = PanelScaler().fit(panel.values[train_e])
        z = scaler.transform(panel.values)
        tr = make_windows(z, panel.observed, train_e, w, horizon)
        te = make_windows(z, panel.observed, test_e, w, horizon)
        if len(tr) == 0 or len(te) == 0:
            log(f"    fold {f}: no windows, skipped")
            continue
        seqs = [z[e] for e in train_e]
        actual = scaler.inverse(te.Y)
        last = scaler.inverse(te.last)
        log(f"    fold {f + 1}/{len(folds)}: {len(tr)} train / {len(te)} test windows")

        for name in model_names:
            model = build_model(name, cfg["models"].get(name), seed=seed + f)
            t0 = time.perf_counter()
            model.fit(tr.X, tr.Y, groups=tr.entity, sequences=seqs, horizon=horizon)
            t1 = time.perf_counter()
            pred_z = model.predict(te.X)
            t2 = time.perf_counter()
            std_z = model.predict_std(te.X)
            pred = scaler.inverse(pred_z)
            std = std_z * scaler.scale_ if std_z is not None else np.full_like(pred, np.nan)
            timings.append({"level": panel.level, "treatment": panel.treatment, "horizon": horizon,
                            "model": name, "fold": f, "fit_s": t1 - t0, "predict_s": t2 - t1,
                            "n_train": len(tr), "n_test": len(te)})
            if f == 0:
                if hasattr(model, "history_"):
                    extras["histories"][name] = model.history_
                if hasattr(model, "loglik_history_"):
                    extras["histories"][name] = {"loglik": model.loglik_history_}
            rows.append(pd.DataFrame({
                "model": name, "fold": f,
                "entity": np.repeat(np.array(panel.entities, dtype=object)[te.entity], D),
                "genotype": np.repeat(np.array(panel.genotypes, dtype=object)[te.entity], D),
                "day": np.repeat(panel.days[te.t_target], D),
                "trait": np.tile(panel.traits, len(te)),
                "actual": actual.ravel(), "pred": pred.ravel(), "last": last.ravel(),
                "std": std.ravel(), "scored": te.scored.ravel(),
            }))
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "horizon", horizon)
    df.insert(0, "treatment", panel.treatment)
    df.insert(0, "level", panel.level)
    return df, timings, extras


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
KEYS = ["level", "treatment", "horizon"]


def _trait_sigma(pred: pd.DataFrame) -> pd.Series:
    ref = pred[pred["model"] == pred["model"].iloc[0]]
    return ref.groupby(KEYS + ["trait"])["actual"].std().rename("sigma")


def metrics_per_trait(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred[pred["scored"]].copy()
    p = p.join(_trait_sigma(p), on=KEYS + ["trait"])
    p["err"] = p["pred"] - p["actual"]
    p["d_act"] = p["actual"] - p["last"]
    p["covered"] = np.where(p["std"].notna(), (p["err"].abs() <= Z90 * p["std"]).astype(float), np.nan)
    p["width"] = 2 * Z90 * p["std"] / p["sigma"]

    def agg(g: pd.DataFrame) -> pd.Series:
        sse = (g["err"] ** 2).sum()
        sst = ((g["actual"] - g["actual"].mean()) ** 2).sum()
        sst_d = ((g["d_act"] - g["d_act"].mean()) ** 2).sum()
        rmse = np.sqrt(sse / len(g))
        return pd.Series({
            "n": len(g), "rmse": rmse, "mae": g["err"].abs().mean(),
            "nrmse": rmse / g["sigma"].iloc[0], "nmae": g["err"].abs().mean() / g["sigma"].iloc[0],
            "r2": 1 - sse / sst if sst > 0 else np.nan,
            "r2_change": 1 - sse / sst_d if sst_d > 0 else np.nan,
            "bias": g["err"].mean(),
            "coverage90": g["covered"].mean(), "width90": g["width"].mean(),
        })

    m = p.groupby(KEYS + ["model", "trait"]).apply(agg, include_groups=False).reset_index()
    ref = m[m["model"] == "persistence"].set_index(KEYS + ["trait"])["rmse"].rename("rmse_persist")
    m = m.join(ref, on=KEYS + ["trait"])
    m["skill"] = 1 - m["rmse"] / m["rmse_persist"]
    return m.drop(columns="rmse_persist")


def metrics_summary(per_trait: pd.DataFrame, timings: pd.DataFrame) -> pd.DataFrame:
    s = (per_trait.groupby(KEYS + ["model"])
         .agg(nRMSE=("nrmse", "mean"), nMAE=("nmae", "mean"), R2=("r2", "mean"),
              R2_median=("r2", "median"), R2_change=("r2_change", "mean"),
              skill_vs_persistence=("skill", "mean"), coverage90=("coverage90", "mean"),
              width90=("width90", "mean"))
         .reset_index())
    t = (timings.groupby(KEYS + ["model"])
         .agg(fit_s=("fit_s", "sum"), predict_s=("predict_s", "sum"), n_test=("n_test", "sum"))
         .reset_index())
    t["predict_ms_per_window"] = 1000 * t["predict_s"] / t["n_test"]
    return s.merge(t.drop(columns="n_test"), on=KEYS + ["model"], how="left")


def metrics_per_day(pred: pd.DataFrame) -> pd.DataFrame:
    """Error by forecast day, pooled over entities and traits in sigma units."""
    p = pred[pred["scored"]].copy()
    p = p.join(_trait_sigma(p), on=KEYS + ["trait"])
    p["ez"] = (p["pred"] - p["actual"]) / p["sigma"]
    p["az"] = p["actual"] / p["sigma"]
    p["sz"] = p["az"] - p.groupby(KEYS + ["model", "day", "trait"])["az"].transform("mean")

    def agg(g):
        return pd.Series({"nRMSE": np.sqrt((g["ez"] ** 2).mean()),
                          "R2_across_entities": 1 - (g["ez"] ** 2).sum() / (g["sz"] ** 2).sum()
                          if (g["sz"] ** 2).sum() > 0 else np.nan,
                          "n": len(g)})
    return p.groupby(KEYS + ["model", "day"]).apply(agg, include_groups=False).reset_index()
