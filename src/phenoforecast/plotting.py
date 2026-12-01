"""Thesis-quality figures (print-friendly: thick lines, large text, colour-blind-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import short_trait_name  # noqa: E402

# ----------------------------------------------------------------------------- style
TREAT_COLOR = {"control": "#257de0", "stress": "#f47230"}
MODEL_ORDER = ["persistence", "linear", "dtw_knn", "arhmm", "rnn", "lstm"]
MODEL_LABEL = {"persistence": "Persistence", "linear": "Linear regression", "dtw_knn": "DTW-kNN",
               "arhmm": "AR-HMM", "rnn": "Vanilla RNN", "lstm": "LSTM"}
MODEL_COLOR = {"persistence": "#8c8c8c", "linear": "#00b894", "dtw_knn": "#f2a600",
               "arhmm": "#ee7fac", "rnn": "#008a17", "lstm": "#6a4ce2"}
MODEL_STYLE = {"persistence": (0, (4, 2)), "linear": "-", "dtw_knn": "-", "arhmm": "-",
               "rnn": "-", "lstm": "-"}
MODEL_MARKER = {"persistence": "", "linear": "o", "dtw_knn": "s", "arhmm": "^", "rnn": "D", "lstm": "v"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b8292a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
DAY_LABEL = "Day after sowing (DAS)"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2.2, "lines.markersize": 6,
    })


def stress_line(ax, day: float | None, label: bool = True) -> None:
    if day is None:
        return
    ax.axvline(day, color=TEXT, lw=1.4, ls=(0, (5, 3)), zorder=1)
    if label:
        ax.annotate("stress", xy=(day, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=9.5, color=TEXT)


def save(fig, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _models_present(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if m in set(df["model"])]


# ============================================================================= exploration
def plot_coverage(tidy: pd.DataFrame, path: Path, dpi: int, stress_day=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    for tr, g in tidy.groupby("Treatment"):
        n = g.groupby("Day")["PlantID"].nunique()
        ax.plot(n.index, n.values, color=TREAT_COLOR.get(tr, MUTED), label=tr.capitalize())
    stress_line(ax, stress_day)
    ax.set(xlabel=DAY_LABEL, ylabel="Plants imaged", title="Imaging coverage per day")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left")
    return save(fig, path, dpi)


def plot_trait_trajectories(plant_panels: dict, path: Path, dpi: int, stress_day=None):
    """Mean +/- SD across plants for every trait, control vs stress."""
    any_panel = next(iter(plant_panels.values()))
    traits, days = any_panel.traits, any_panel.days
    n = len(traits)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), sharex=True)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        for tr, p in plant_panels.items():
            v = p.values[:, :, k]
            m, s = np.nanmean(v, axis=0), np.nanstd(v, axis=0)
            c = TREAT_COLOR.get(tr, MUTED)
            ax.fill_between(days, m - s, m + s, color=c, alpha=0.18, lw=0)
            ax.plot(days, m, color=c, label=tr.capitalize())
        stress_line(ax, stress_day, label=(k == 0))
        ax.set_title(short_trait_name(traits[k]), fontsize=11.5)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4))
        if k % ncol == 0:
            ax.set_ylabel("Trait value")
        if k >= n - ncol:
            ax.set_xlabel(DAY_LABEL)
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("Trait trajectories (plant mean ± SD)", fontweight="bold", fontsize=15)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_correlation(corr: pd.DataFrame, path: Path, dpi: int):
    labels = [short_trait_name(t) for t in corr.columns]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.7 else TEXT)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation between the 17 traits (standardised)")
    return save(fig, path, dpi)


def plot_pca_scree(explained: np.ndarray, path: Path, dpi: int):
    k = np.arange(1, len(explained) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(k, explained * 100, color="#84b9f3", width=0.7, label="Per component")
    ax.plot(k, np.cumsum(explained) * 100, color="#1757ac", marker="o", label="Cumulative")
    for thr in (70, 90):
        ax.axhline(thr, color=MUTED, lw=1, ls=":")
    ax.set(xlabel="Principal component", ylabel="Explained variance (%)", title="PCA explained variance",
           xticks=k)
    ax.set_ylim(0, 102)
    ax.legend(loc="center right")
    return save(fig, path, dpi)


def plot_pca_scores(scores: pd.DataFrame, explained: np.ndarray, path: Path, dpi: int):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharex=True, sharey=True)
    for tr, g in scores.groupby("Treatment"):
        axes[0].scatter(g["PC1"], g["PC2"], s=5, alpha=0.35, color=TREAT_COLOR.get(tr, MUTED),
                        label=tr.capitalize(), rasterized=True)
    axes[0].legend(markerscale=3, loc="best")
    axes[0].set_title("Coloured by treatment")
    sc = axes[1].scatter(scores["PC1"], scores["PC2"], c=scores["Day"], cmap=SEQUENTIAL, s=5,
                         alpha=0.6, rasterized=True)
    fig.colorbar(sc, ax=axes[1], label=DAY_LABEL)
    axes[1].set_title("Coloured by day")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({explained[0] * 100:.0f} %)")
    axes[0].set_ylabel(f"PC2 ({explained[1] * 100:.0f} %)")
    fig.suptitle("PCA scores of all plant-days (exploratory)", fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_pca_loadings(loadings: pd.DataFrame, path: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(6.5, 8))
    lim = np.abs(loadings.values).max()
    im = ax.imshow(loadings.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(loadings)), [short_trait_name(t) for t in loadings.index])
    ax.set_xticks(range(loadings.shape[1]), loadings.columns)
    ax.grid(False)
    for i in range(loadings.shape[0]):
        for j in range(loadings.shape[1]):
            ax.text(j, i, f"{loadings.values[i, j]:.2f}", ha="center", va="center", fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Loading")
    ax.set_title("PCA loadings")
    return save(fig, path, dpi)


def plot_genotype_small_multiples(series: dict, days: np.ndarray, ylabel: str, title: str,
                                  path: Path, dpi: int, stress_day=None, reference: str | None = None):
    """series: {treatment: {genotype: (T,) array}} -> one panel per genotype."""
    genos = sorted(next(iter(series.values())).keys(), key=lambda g: (g != reference, g))
    ncol = 4
    nrow = int(np.ceil(len(genos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 2.9 * nrow), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        if k >= len(genos):
            ax.axis("off")
            continue
        g = genos[k]
        for tr, d in series.items():
            ax.plot(days, d[g], color=TREAT_COLOR.get(tr, MUTED), label=tr.capitalize())
        stress_line(ax, stress_day, label=(k == 0))
        ax.set_title(g + (" (reference)" if g == reference else ""), fontsize=11.5)
        if k % ncol == 0:
            ax.set_ylabel(ylabel)
        if k >= len(genos) - ncol:
            ax.set_xlabel(DAY_LABEL)
    axes.flat[0].legend(loc="best")
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_dtw_paths(paths: dict, days: np.ndarray, reference: str, feature: str,
                   path: Path, dpi: int, stress_day=None):
    """paths: {treatment: {genotype: (L,2) path}}; one panel per genotype, both treatments overlaid."""
    genos = sorted(next(iter(paths.values())).keys())
    ncol = 4
    nrow = int(np.ceil(len(genos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 3.7 * nrow), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        if k >= len(genos):
            ax.axis("off")
            continue
        g = genos[k]
        ax.plot(days, days, color=TEXT, lw=1.2, ls=(0, (4, 3)), label="Same timing")
        for tr, d in paths.items():
            p = d[g]
            ax.plot(days[p[:, 0]], days[p[:, 1]], color=TREAT_COLOR.get(tr, MUTED), label=tr.capitalize())
        if stress_day is not None:
            ax.axvline(stress_day, color=MUTED, lw=1, ls=":")
            ax.axhline(stress_day, color=MUTED, lw=1, ls=":")
        ax.set_title(g, fontsize=11.5)
        ax.set_aspect("equal")
        if k % ncol == 0:
            ax.set_ylabel("Genotype day (DAS)")
        if k >= len(genos) - ncol:
            ax.set_xlabel(f"{reference} day (DAS)")
    axes.flat[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"DTW alignment to {reference} - {feature}\n"
                 "above the diagonal: genotype reaches the same state later (delayed)",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_dtw_lag(lag: pd.DataFrame, reference: str, path: Path, dpi: int):
    """lag: columns genotype, treatment, feature, mean_lag_days."""
    feats = list(lag["feature"].unique())
    fig, axes = plt.subplots(1, len(feats), figsize=(5.2 * len(feats), 5), sharey=True)
    axes = np.atleast_1d(axes)
    genos = sorted(lag["genotype"].unique())
    y = np.arange(len(genos))
    trs = list(lag["treatment"].unique())
    h = 0.38
    for ax, f in zip(axes, feats):
        sub = lag[lag["feature"] == f]
        for i, tr in enumerate(trs):
            v = sub[sub["treatment"] == tr].set_index("genotype").reindex(genos)["mean_lag_days"]
            ax.barh(y + (i - 0.5) * h, v.values, height=h - 0.04, color=TREAT_COLOR.get(tr, MUTED),
                    label=tr.capitalize())
        ax.axvline(0, color=TEXT, lw=1)
        ax.set_title(f)
        ax.set_xlabel(f"Mean timing shift vs {reference} (days)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, genos)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(trs), bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Developmental timing relative to the reference (positive = delayed)",
                 fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save(fig, path, dpi)


# ============================================================================= results
def plot_model_summary(summary: pd.DataFrame, path: Path, dpi: int):
    models = _models_present(summary)
    levels = [lv for lv in ["genotype", "plant"] if lv in set(summary["level"])]
    metrics = [("nRMSE", "nRMSE (RMSE / trait SD)\nlower is better"),
               ("skill_vs_persistence", "Skill vs persistence\nhigher is better"),
               ("R2_change", "R² of day-to-day change\nhigher is better")]
    fig, axes = plt.subplots(len(levels), len(metrics), figsize=(5.4 * len(metrics), 4.2 * len(levels)),
                             squeeze=False)
    x = np.arange(len(models))
    trs = sorted(summary["treatment"].unique())
    w = 0.8 / len(trs)
    for r, lv in enumerate(levels):
        for c, (m, lab) in enumerate(metrics):
            ax = axes[r, c]
            for i, tr in enumerate(trs):
                v = (summary[(summary["level"] == lv) & (summary["treatment"] == tr)]
                     .set_index("model").reindex(models)[m])
                ax.bar(x + (i - (len(trs) - 1) / 2) * w, v.values, width=w - 0.03,
                       color=TREAT_COLOR.get(tr, MUTED), label=tr.capitalize())
            ax.axhline(0, color=TEXT, lw=0.8)
            ax.set_xticks(x, [MODEL_LABEL[mm] for mm in models], rotation=30, ha="right")
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(lab, fontsize=12)
            if c == 0:
                ax.set_ylabel(f"{lv.capitalize()} level", fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(trs), bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Next-day forecasting performance (cross-validated, all 17 traits)",
                 fontweight="bold", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, path, dpi)


def plot_metric_by_day(per_day: pd.DataFrame, metric: str, ylabel: str, title: str,
                       path: Path, dpi: int, stress_day=None, models: list[str] | None = None):
    models = models or _models_present(per_day)
    levels = [lv for lv in ["genotype", "plant"] if lv in set(per_day["level"])]
    trs = sorted(per_day["treatment"].unique())
    fig, axes = plt.subplots(len(levels), len(trs), figsize=(7 * len(trs), 4.2 * len(levels)),
                             squeeze=False, sharex=True)
    for r, lv in enumerate(levels):
        for c, tr in enumerate(trs):
            ax = axes[r, c]
            sub = per_day[(per_day["level"] == lv) & (per_day["treatment"] == tr)]
            for m in models:
                s = sub[sub["model"] == m].sort_values("day")
                ax.plot(s["day"], s[metric], color=MODEL_COLOR[m], ls=MODEL_STYLE[m],
                        lw=2.6 if m == "lstm" else 2.0, label=MODEL_LABEL[m])
            stress_line(ax, stress_day)
            ax.set_title(f"{lv.capitalize()} level - {tr}")
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == len(levels) - 1:
                ax.set_xlabel("Forecast day (DAS)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, path, dpi)


def plot_skill_heatmap(per_trait: pd.DataFrame, path: Path, dpi: int):
    models = [m for m in _models_present(per_trait) if m != "persistence"]
    combos = [(lv, tr) for lv in ["genotype", "plant"] for tr in sorted(per_trait["treatment"].unique())
              if ((per_trait["level"] == lv) & (per_trait["treatment"] == tr)).any()]
    traits = list(dict.fromkeys(per_trait["trait"]))
    fig, axes = plt.subplots(1, len(combos), figsize=(3.6 * len(combos) + 2.5, 8.5), sharey=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, (lv, tr) in zip(axes, combos):
        sub = per_trait[(per_trait["level"] == lv) & (per_trait["treatment"] == tr)]
        M = sub.pivot(index="trait", columns="model", values="skill").reindex(index=traits, columns=models)
        im = ax.imshow(M.values, cmap=DIVERGING.reversed(), vmin=-0.6, vmax=0.6, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(models)), [MODEL_LABEL[m] for m in models], rotation=45, ha="right")
        ax.set_title(f"{lv.capitalize()} - {tr}", fontsize=12)
        ax.grid(False)
    axes[0].set_yticks(range(len(traits)), [short_trait_name(t) for t in traits])
    fig.colorbar(im, ax=axes, shrink=0.6, label="Skill vs persistence (1 - RMSE/RMSE_persistence)")
    fig.suptitle("Where each model beats 'tomorrow = today' (blue) or loses (red)",
                 fontweight="bold", fontsize=14)
    return save(fig, path, dpi)


def plot_example_forecasts(pred: pd.DataFrame, level: str, entity_by_treatment: dict, traits: list[str],
                           path: Path, dpi: int, stress_day=None):
    models = [m for m in _models_present(pred) if m != "persistence"]
    trs = list(entity_by_treatment)
    fig, axes = plt.subplots(len(traits), len(trs), figsize=(7.2 * len(trs), 3.3 * len(traits)),
                             squeeze=False, sharex=True)
    for c, tr in enumerate(trs):
        ent = entity_by_treatment[tr]
        sub = pred[(pred["level"] == level) & (pred["treatment"] == tr) & (pred["entity"] == ent)]
        for r, t in enumerate(traits):
            ax = axes[r, c]
            st = sub[sub["trait"] == t]
            act = st[st["model"] == models[0]].sort_values("day")
            ax.plot(act["day"], act["actual"], color=TEXT, lw=0, marker="o", ms=5.5, label="Measured",
                    zorder=5)
            for m in models:
                s = st[st["model"] == m].sort_values("day")
                ax.plot(s["day"], s["pred"], color=MODEL_COLOR[m], lw=2.0, label=MODEL_LABEL[m])
            stress_line(ax, stress_day, label=(r == 0))
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4))
            if r == 0:
                ax.set_title(f"{ent} - {tr}")
            if c == 0:
                ax.set_ylabel(short_trait_name(t))
            if r == len(traits) - 1:
                ax.set_xlabel("Forecast day (DAS)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Next-day forecasts on held-out data - {level} level", fontweight="bold", fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, path, dpi)


def plot_change_scatter(pred: pd.DataFrame, trait: str, path: Path, dpi: int):
    """Predicted vs measured day-to-day change - the hard part of the forecast."""
    models = [m for m in _models_present(pred) if m != "persistence"]
    levels = [lv for lv in ["genotype", "plant"] if lv in set(pred["level"])]
    p = pred[(pred["trait"] == trait) & pred["scored"]]
    fig, axes = plt.subplots(len(levels), len(models), figsize=(3.4 * len(models), 3.6 * len(levels)),
                             squeeze=False)
    for r, lv in enumerate(levels):
        sub = p[p["level"] == lv]
        lim = np.nanpercentile(np.abs(sub["actual"] - sub["last"]), 99.5)
        for c, m in enumerate(models):
            ax = axes[r, c]
            s = sub[sub["model"] == m]
            for tr, g in s.groupby("treatment"):
                ax.scatter(g["actual"] - g["last"], g["pred"] - g["last"], s=6 if lv == "plant" else 14,
                           alpha=0.35 if lv == "plant" else 0.7, color=TREAT_COLOR.get(tr, MUTED),
                           label=tr.capitalize(), rasterized=True, lw=0)
            ax.plot([-lim, lim], [-lim, lim], color=TEXT, lw=1, ls=(0, (4, 3)))
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.ticklabel_format(style="sci", scilimits=(-2, 4))
            if r == 0:
                ax.set_title(MODEL_LABEL[m])
            if c == 0:
                ax.set_ylabel(f"{lv.capitalize()}: predicted change")
            if r == len(levels) - 1:
                ax.set_xlabel("Measured change")
    axes[0, 0].legend(markerscale=2.5, loc="upper left", fontsize=9)
    fig.suptitle(f"Day-to-day change of {short_trait_name(trait)}: predicted vs measured",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_runtime(summary: pd.DataFrame, path: Path, dpi: int):
    models = [m for m in _models_present(summary) if m != "persistence"]
    s = summary[summary["model"].isin(models)].groupby(["level", "model"])[["fit_s", "predict_ms_per_window"]].mean()
    levels = [lv for lv in ["genotype", "plant"] if lv in s.index.get_level_values(0)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(models))
    w = 0.8 / len(levels)
    shades = {"genotype": "#84b9f3", "plant": "#1757ac"}
    for i, lv in enumerate(levels):
        v = s.loc[lv].reindex(models)
        axes[0].bar(x + (i - (len(levels) - 1) / 2) * w, v["fit_s"], width=w - 0.03, color=shades[lv],
                    label=f"{lv.capitalize()} level")
        axes[1].bar(x + (i - (len(levels) - 1) / 2) * w, v["predict_ms_per_window"], width=w - 0.03,
                    color=shades[lv], label=f"{lv.capitalize()} level")
    for ax, t in zip(axes, ["Training time, all folds (s)", "Prediction time per window (ms)"]):
        ax.set_yscale("log")
        ax.set_xticks(x, [MODEL_LABEL[m] for m in models], rotation=25, ha="right")
        ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    fig.suptitle("Computational cost (CPU, log scale)", fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_coverage_intervals(summary: pd.DataFrame, path: Path, dpi: int):
    s = summary.dropna(subset=["coverage90"])
    models = _models_present(s)
    combos = [(lv, tr) for lv in ["genotype", "plant"] for tr in sorted(s["treatment"].unique())
              if ((s["level"] == lv) & (s["treatment"] == tr)).any()]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(combos))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        v = [s[(s["level"] == lv) & (s["treatment"] == tr) & (s["model"] == m)]["coverage90"].mean()
             for lv, tr in combos]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, np.array(v) * 100, width=w - 0.02,
               color=MODEL_COLOR[m], label=MODEL_LABEL[m])
    ax.axhline(90, color=TEXT, lw=1.4, ls=(0, (5, 3)))
    ax.annotate("nominal 90 %", xy=(1, 90), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                textcoords="offset points", ha="right", fontsize=9.5)
    ax.set_xticks(x, [f"{lv.capitalize()}\n{tr}" for lv, tr in combos])
    ax.set(ylabel="Measured values inside interval (%)", title="Calibration of 90 % prediction intervals")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", ncol=2)
    return save(fig, path, dpi)


def plot_arhmm_states(state_share: dict, trans: dict, rates: dict, path: Path, dpi: int, stress_day=None):
    """state_share: {treatment: DataFrame(day x state share)}, trans: {treatment: SxS}."""
    trs = list(state_share)
    S = next(iter(trans.values())).shape[0]
    cols = [SEQUENTIAL(v) for v in np.linspace(0.15, 1.0, S)]
    fig, axes = plt.subplots(2, len(trs), figsize=(7 * len(trs), 8.4),
                             gridspec_kw={"height_ratios": [1.3, 1]}, squeeze=False)
    for c, tr in enumerate(trs):
        ax = axes[0, c]
        sh = state_share[tr]
        ax.stackplot(sh.index, sh.values.T * 100, colors=cols, edgecolor="white", linewidth=1.0,
                     labels=[f"State {s + 1}" for s in range(S)])
        stress_line(ax, stress_day)
        ax.set(xlabel=DAY_LABEL, ylabel="Plants in state (%)", title=f"Most likely hidden state - {tr}")
        ax.set_ylim(0, 100)
        ax.set_xlim(sh.index.min(), sh.index.max())
        ax.grid(False)
        ax2 = axes[1, c]
        T = trans[tr]
        ax2.imshow(T, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(S):
            for j in range(S):
                ax2.text(j, i, f"{T[i, j]:.2f}", ha="center", va="center",
                         color="white" if T[i, j] > 0.55 else TEXT, fontsize=12)
        ax2.set_xticks(range(S), [f"to {s + 1}" for s in range(S)])
        ax2.set_yticks(range(S), [f"from {s + 1}" for s in range(S)])
        ax2.set_title(f"Transition matrix - {tr}")
        ax2.grid(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    rate_txt = "; ".join(f"state {s + 1}: {r:+.2f}" for s, r in enumerate(next(iter(rates.values()))))
    fig.legend(handles, labels, loc="upper center", ncol=S, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("AR-HMM regimes (states ordered by growth rate of side area)", y=1.04,
                 fontweight="bold", fontsize=14)
    fig.text(0.5, -0.01, "One model fitted on control and stress together. "
             f"Mean daily change of side area (z units): {rate_txt}",
             ha="center", fontsize=10, color=MUTED)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_learning_curves(histories: dict, path: Path, dpi: int):
    """histories: {(level, treatment): {model: history}}"""
    keys = list(histories)
    fig, axes = plt.subplots(2, len(keys), figsize=(4.6 * len(keys), 7.2), squeeze=False)
    for c, key in enumerate(keys):
        h = histories[key]
        ax = axes[0, c]
        for m in ["rnn", "lstm"]:
            if m in h:
                ax.plot(h[m]["train"], color=MODEL_COLOR[m], ls=(0, (3, 2)), lw=1.6,
                        label=f"{MODEL_LABEL[m]} train")
                ax.plot(h[m]["val"], color=MODEL_COLOR[m], label=f"{MODEL_LABEL[m]} validation")
        ax.set_yscale("log")
        ax.set(title=f"{key[0].capitalize()} - {key[1]}", xlabel="Epoch")
        if c == 0:
            ax.set_ylabel("MSE of daily change (z²)")
        ax2 = axes[1, c]
        if "arhmm" in h:
            ax2.plot(np.arange(1, len(h["arhmm"]["loglik"]) + 1), h["arhmm"]["loglik"],
                     color=MODEL_COLOR["arhmm"], marker="o", ms=4)
        ax2.set(xlabel="EM iteration")
        if c == 0:
            ax2.set_ylabel("AR-HMM log-likelihood / step")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Training curves (first CV fold)", fontweight="bold", fontsize=14)
    fig.tight_layout()
    return save(fig, path, dpi)


def plot_horizon(summary: pd.DataFrame, path: Path, dpi: int):
    models = _models_present(summary)
    combos = [(lv, tr) for lv in ["genotype", "plant"] for tr in sorted(summary["treatment"].unique())
              if ((summary["level"] == lv) & (summary["treatment"] == tr)).any()]
    fig, axes = plt.subplots(1, len(combos), figsize=(4.6 * len(combos), 4.4), sharey=True, squeeze=False)
    for ax, (lv, tr) in zip(axes[0], combos):
        sub = summary[(summary["level"] == lv) & (summary["treatment"] == tr)]
        for m in models:
            s = sub[sub["model"] == m].sort_values("horizon")
            ax.plot(s["horizon"], s["nRMSE"], color=MODEL_COLOR[m], ls=MODEL_STYLE[m],
                    marker=MODEL_MARKER[m] or "o", label=MODEL_LABEL[m])
        ax.set(title=f"{lv.capitalize()} - {tr}", xlabel="Forecast horizon (days ahead)",
               xticks=sorted(summary["horizon"].unique()))
    axes[0, 0].set_ylabel("nRMSE (RMSE / trait SD)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Error grows with the forecast horizon", fontweight="bold", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, path, dpi)
