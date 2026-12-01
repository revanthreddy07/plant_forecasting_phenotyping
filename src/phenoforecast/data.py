"""Loading, cleaning and reshaping of the phenotyping table.

The central object is a :class:`Panel`: a dense ``(entities, days, traits)`` cube for one
treatment at one aggregation level (individual plants or genotype means). Missing
values stay ``NaN``; ``observed`` records which cells were really measured so that
forecasts are only *scored* on real measurements, never on interpolated ones.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Panel:
    level: str                      # "plant" or "genotype"
    treatment: str
    entities: list[str]             # plant IDs or genotype names
    genotypes: list[str]            # genotype of each entity (same as entities at genotype level)
    days: np.ndarray                # (T,) days after sowing
    traits: list[str]
    values: np.ndarray              # (E, T, D) float, NaN where unavailable
    observed: np.ndarray            # (E, T, D) bool, True where actually measured
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.values.shape

    def entity_index(self, name: str) -> int:
        return self.entities.index(name)


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def load_raw(cfg: dict) -> pd.DataFrame:
    """Read only the needed columns and rename them to short canonical names."""
    d = cfg["data"]
    cols = [d["id_col"], d["day_col"], d["genotype_col"], d["treatment_col"]] + list(d["traits"])
    df = pd.read_csv(d["csv_path"], usecols=lambda c: c in set(cols), low_memory=False)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from {d['csv_path']}: {missing}")
    df = df.rename(columns={d["id_col"]: "PlantID", d["day_col"]: "Day",
                            d["genotype_col"]: "Genotype", d["treatment_col"]: "Treatment"})
    return df


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Return a tidy plant-day table (one row per plant and day) plus a cleaning report."""
    traits = list(cfg["data"]["traits"])
    treatments = [t.lower() for t in cfg["data"]["treatments"]]
    report: dict = {"rows_raw": int(len(df)), "plants_raw": int(df["PlantID"].nunique())}

    df = df.copy()
    df["Treatment"] = df["Treatment"].astype(str).str.strip().str.lower()
    df = df[df["Treatment"].isin(treatments)]
    report["rows_after_treatment_filter"] = int(len(df))

    # Some rows lack the genotype label; recover it from the plant's other rows.
    geno_map = (df.dropna(subset=["Genotype"]).groupby("PlantID")["Genotype"]
                .agg(lambda s: s.mode().iloc[0]))
    n_missing_geno = int(df["Genotype"].isna().sum())
    df["Genotype"] = df["Genotype"].fillna(df["PlantID"].map(geno_map))
    report["genotype_labels_recovered"] = n_missing_geno - int(df["Genotype"].isna().sum())
    df = df.dropna(subset=["PlantID", "Day", "Genotype"])

    df["Day"] = pd.to_numeric(df["Day"], errors="coerce")
    df = df.dropna(subset=["Day"])
    df["Day"] = df["Day"].astype(int)
    for t in traits:
        df[t] = pd.to_numeric(df[t], errors="coerce")

    # A plant imaged twice on one day -> average the two records.
    report["duplicate_plant_days"] = int(df.duplicated(["PlantID", "Day"]).sum())
    df = (df.groupby(["PlantID", "Day"], as_index=False)
            .agg({"Genotype": "first", "Treatment": "first", **{t: "mean" for t in traits}}))

    # Robust outlier screen: compare each plant with its peers on the same day.
    thr = float(cfg["cleaning"]["robust_z"])
    grp = df.groupby(["Treatment", "Genotype", "Day"])[traits]
    med = grp.transform("median")
    mad = grp.transform(lambda s: (s - s.median()).abs().median())
    z = (df[traits] - med) / (1.4826 * mad.replace(0, np.nan))
    flags = z.abs() > thr
    report["outlier_cells_removed"] = int(flags.values.sum())
    report["outlier_cells_by_trait"] = {t: int(flags[t].sum()) for t in traits}
    df[traits] = df[traits].mask(flags)

    report["rows_clean"] = int(len(df))
    return df.reset_index(drop=True), report


# -----------------------------------------------------------------------------
# Panel construction
# -----------------------------------------------------------------------------
def _fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate interior NaN runs of length <= max_gap in a 1-D array."""
    x = x.copy()
    isn = np.isnan(x)
    if not isn.any() or isn.all():
        return x
    idx = np.arange(len(x))
    valid = idx[~isn]
    i = 0
    while i < len(x):
        if isn[i]:
            j = i
            while j < len(x) and isn[j]:
                j += 1
            interior = i > 0 and j < len(x)
            if interior and (j - i) <= max_gap:
                x[i:j] = np.interp(idx[i:j], valid, x[~isn])
            i = j
        else:
            i += 1
    return x


def build_plant_panels(tidy: pd.DataFrame, cfg: dict) -> tuple[dict[str, Panel], dict]:
    """One plant-level Panel per treatment."""
    traits = list(cfg["data"]["traits"])
    max_gap = int(cfg["cleaning"]["max_gap_days"])
    min_cov = float(cfg["cleaning"]["min_coverage"])
    days = np.arange(int(tidy["Day"].min()), int(tidy["Day"].max()) + 1)
    panels, report = {}, {}

    for tr in [t.lower() for t in cfg["data"]["treatments"]]:
        sub = tidy[tidy["Treatment"] == tr]
        plants = sorted(sub["PlantID"].unique().tolist())
        E, T, D = len(plants), len(days), len(traits)
        vals = np.full((E, T, D), np.nan)
        pos = {p: i for i, p in enumerate(plants)}
        e_idx = sub["PlantID"].map(pos).to_numpy()
        t_idx = (sub["Day"].to_numpy() - days[0]).astype(int)
        vals[e_idx, t_idx, :] = sub[traits].to_numpy(dtype=float)
        imaged = np.zeros((E, T), dtype=bool)
        imaged[e_idx, t_idx] = True
        observed = ~np.isnan(vals)

        # Coverage = share of days the plant was imaged (outlier-masked cells are refilled below).
        coverage = imaged.mean(axis=1)
        keep = coverage >= min_cov
        for e in range(E):
            for k in range(D):
                vals[e, :, k] = _fill_short_gaps(vals[e, :, k], max_gap)

        geno = sub.groupby("PlantID")["Genotype"].first()
        kept = [p for p, k in zip(plants, keep) if k]
        panels[tr] = Panel(
            level="plant", treatment=tr, entities=kept,
            genotypes=[geno[p] for p in kept], days=days, traits=traits,
            values=vals[keep], observed=observed[keep],
        )
        report[tr] = {"plants": E, "plants_kept": int(keep.sum()),
                      "median_coverage": float(np.median(coverage))}
    return panels, report


def build_genotype_panel(plant_panel: Panel) -> Panel:
    """Average plants of the same genotype day by day (NaN-aware)."""
    genos = sorted(set(plant_panel.genotypes))
    E, T, D = len(genos), len(plant_panel.days), len(plant_panel.traits)
    vals = np.full((E, T, D), np.nan)
    obs = np.zeros((E, T, D), dtype=bool)
    g_arr = np.array(plant_panel.genotypes)
    for i, g in enumerate(genos):
        m = g_arr == g
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN day -> NaN, expected
            vals[i] = np.nanmean(plant_panel.values[m], axis=0)
        obs[i] = plant_panel.observed[m].any(axis=0)
    return Panel(level="genotype", treatment=plant_panel.treatment, entities=genos,
                 genotypes=genos, days=plant_panel.days, traits=plant_panel.traits,
                 values=vals, observed=obs)


def build_panels(cfg: dict) -> tuple[dict[tuple[str, str], Panel], pd.DataFrame, dict]:
    """Full data pipeline. Returns {(level, treatment): Panel}, tidy table, report."""
    raw = load_raw(cfg)
    tidy, report = clean(raw, cfg)
    plant_panels, plant_report = build_plant_panels(tidy, cfg)
    report["panels"] = plant_report
    panels: dict[tuple[str, str], Panel] = {}
    for tr, pp in plant_panels.items():
        panels[("plant", tr)] = pp
        panels[("genotype", tr)] = build_genotype_panel(pp)
    return panels, tidy, report


def short_trait_name(t: str) -> str:
    """Readable trait labels for figures."""
    names = {
        "Area_vis_side_avg": "Side area (VIS)",
        "BBX_Width_vis_side_avg": "Width (side)",
        "BBX_Height_vis_side_avg": "Height (side)",
        "mean_rgb_color_R_vis_side_avg": "Red (RGB)",
        "mean_rgb_color_G_vis_side_avg": "Green (RGB)",
        "mean_rgb_color_B_vis_side_avg": "Blue (RGB)",
        "mean_rgb_color_R_normalized_vis_side_avg": "Red (norm.)",
        "mean_rgb_color_G_normalized_vis_side_avg": "Green (norm.)",
        "mean_rgb_color_B_normalized_vis_side_avg": "Blue (norm.)",
        "mean_hsv_color_H_vis_side_avg": "Hue",
        "mean_hsv_color_S_vis_side_avg": "Saturation",
        "mean_hsv_color_V_vis_side_avg": "Value (HSV)",
        "hsv_color_ratio_yellow2green_vis_side_avg": "Yellow/green",
        "hsv_color_ratio_red2green_vis_side_avg": "Red/green",
        "hsv_color_ratio_brownw2green_vis_side_avg": "Brown/green",
        "Area_flu_side_avg": "Side area (FLU)",
        "Area_vis_top": "Top area (VIS)",
    }
    return names.get(t, t)
