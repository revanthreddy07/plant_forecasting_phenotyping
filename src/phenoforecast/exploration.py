"""Exploratory analysis: correlations, PCA and DTW alignment to the reference genotype.

PCA here is descriptive only (it is fitted on all data); the forecasting models
work directly on the 17 traits with fold-wise scaling.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import plotting as P
from .data import Panel, short_trait_name
from .dtw import dtw_path


def pca_table(plant_panels: dict[str, Panel], n_components: int = 4):
    """Stack all plant-days, z-score over the whole table, run PCA."""
    rows, X = [], []
    for tr, p in plant_panels.items():
        for e, (ent, g) in enumerate(zip(p.entities, p.genotypes)):
            ok = p.observed[e].all(axis=1)
            for t in np.where(ok)[0]:
                rows.append((ent, g, tr, int(p.days[t])))
                X.append(p.values[e, t])
    meta = pd.DataFrame(rows, columns=["PlantID", "Genotype", "Treatment", "Day"])
    X = np.asarray(X)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / np.where(sd > 0, sd, 1)
    pca = PCA().fit(Z)
    scores = pca.transform(Z)[:, :n_components]
    traits = next(iter(plant_panels.values())).traits
    out = pd.concat([meta, pd.DataFrame(scores, columns=[f"PC{i + 1}" for i in range(n_components)])], axis=1)
    loadings = pd.DataFrame(pca.components_[:n_components].T, index=traits,
                            columns=[f"PC{i + 1}" for i in range(n_components)])
    corr = pd.DataFrame(np.corrcoef(Z.T), index=traits, columns=traits)
    return out, pca.explained_variance_ratio_, loadings, corr


def genotype_means(scores: pd.DataFrame, feature: str, days: np.ndarray) -> dict:
    out = {}
    for tr, g in scores.groupby("Treatment"):
        m = g.groupby(["Genotype", "Day"])[feature].mean().unstack("Genotype").reindex(days)
        m = m.interpolate(limit_direction="both")
        out[tr] = {c: m[c].to_numpy() for c in m.columns}
    return out


def dtw_alignment(series: dict, reference: str) -> tuple[dict, pd.DataFrame]:
    """Warping paths of every genotype against the reference, per treatment, plus mean lag."""
    paths, rows = {}, []
    for tr, d in series.items():
        ref = d[reference]
        paths[tr] = {}
        for g, s in d.items():
            if g == reference:
                continue
            p = dtw_path(ref, s)
            paths[tr][g] = p
            rows.append({"treatment": tr, "genotype": g,
                         "mean_lag_days": float(np.mean(p[:, 1] - p[:, 0])),
                         "max_abs_lag_days": float(np.max(np.abs(p[:, 1] - p[:, 0])))})
    return paths, pd.DataFrame(rows)


def run_exploration(panels: dict, tidy: pd.DataFrame, cfg: dict, out: Path, log=print) -> dict:
    fig_dir, tab_dir = out / "figures" / "exploration", out / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg["output"]["dpi"])
    sd = cfg["experiment"].get("stress_onset_day")
    ref = cfg["data"]["reference_genotype"]
    plant_panels = {tr: p for (lv, tr), p in panels.items() if lv == "plant"}
    days = next(iter(plant_panels.values())).days

    P.plot_coverage(tidy, fig_dir / "01_imaging_coverage.png", dpi, sd)
    P.plot_trait_trajectories(plant_panels, fig_dir / "02_trait_trajectories.png", dpi, sd)

    scores, expl, loadings, corr = pca_table(plant_panels)
    scores.to_csv(tab_dir / "pca_scores.csv", index=False)
    loadings.to_csv(tab_dir / "pca_loadings.csv")
    pd.DataFrame({"PC": np.arange(1, len(expl) + 1), "explained": expl,
                  "cumulative": np.cumsum(expl)}).to_csv(tab_dir / "pca_variance.csv", index=False)
    P.plot_correlation(corr, fig_dir / "03_trait_correlation.png", dpi)
    P.plot_pca_scree(expl, fig_dir / "04_pca_scree.png", dpi)
    P.plot_pca_scores(scores, expl, fig_dir / "05_pca_scores.png", dpi)
    P.plot_pca_loadings(loadings, fig_dir / "06_pca_loadings.png", dpi)
    log(f"  PCA: PC1 {expl[0]:.1%}, PC2 {expl[1]:.1%}, PC1-4 cumulative {np.cumsum(expl)[3]:.1%}")

    # Genotype trajectories and DTW alignment to the reference, separately per treatment.
    traits = next(iter(plant_panels.values())).traits
    area_idx = traits.index("Area_vis_side_avg") if "Area_vis_side_avg" in traits else 0
    area_name = short_trait_name(traits[area_idx])
    area_rows = []
    for tr, p in plant_panels.items():
        for e, ent in enumerate(p.entities):
            for t in range(len(days)):
                area_rows.append((ent, tr, int(days[t]), p.values[e, t, area_idx]))
    area = pd.DataFrame(area_rows, columns=["PlantID", "Treatment", "Day", "area"])
    scores = scores.merge(area, on=["PlantID", "Treatment", "Day"], how="left")
    scores["area_z"] = (scores["area"] - scores["area"].mean()) / scores["area"].std()

    lag_tables = []
    features = [("PC1", "PC1 score"), ("PC2", "PC2 score"), ("area_z", f"{area_name} (z)")]
    for k, (feat, label) in enumerate(features):
        series = genotype_means(scores, feat, days)
        if ref not in next(iter(series.values())):
            log(f"  reference genotype {ref!r} not found - DTW alignment skipped")
            break
        P.plot_genotype_small_multiples(series, days, label, f"Genotype mean trajectories - {label}",
                                        fig_dir / f"{7 + 2 * k:02d}_genotype_trajectories_{feat}.png",
                                        dpi, sd, reference=ref)
        paths, lag = dtw_alignment(series, ref)
        lag["feature"] = label
        lag_tables.append(lag)
        P.plot_dtw_paths(paths, days, ref, label, fig_dir / f"{8 + 2 * k:02d}_dtw_vs_{ref}_{feat}.png",
                         dpi, sd)
    if lag_tables:
        lag = pd.concat(lag_tables, ignore_index=True)
        lag.to_csv(tab_dir / f"dtw_timing_vs_{ref}.csv", index=False)
        P.plot_dtw_lag(lag, ref, fig_dir / f"13_dtw_timing_shift_vs_{ref}.png", dpi)
    return {"explained_variance": expl.tolist()}
