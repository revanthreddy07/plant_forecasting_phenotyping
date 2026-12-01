"""End-to-end pipeline: data -> exploration -> cross-validated forecasting -> tables and figures."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plotting as P
from .data import build_panels
from .evaluation import metrics_per_day, metrics_per_trait, metrics_summary, run_panel
from .exploration import run_exploration
from .models import REGISTRY
from .models.arhmm import ARHMM
from .windows import PanelScaler

EXAMPLE_TRAITS = ["Area_vis_side_avg", "BBX_Height_vis_side_avg",
                  "hsv_color_ratio_yellow2green_vis_side_avg", "Area_flu_side_avg"]


def _log_factory(logfile: Path):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    fh = open(logfile, "w", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()
    return log


def arhmm_regimes(panels: dict, cfg: dict, out: Path, log) -> None:
    """Fit one AR-HMM on control + stress plants together so states mean the same thing,
    then compare how often plants of each treatment occupy each state, day by day."""
    plant = {tr: p for (lv, tr), p in panels.items() if lv == "plant"}
    if not plant:
        return
    allv = np.concatenate([p.values for p in plant.values()])
    scaler = PanelScaler().fit(allv)
    params = dict(cfg["models"]["arhmm"])
    model = ARHMM(**params, seed=int(cfg["experiment"]["seed"]))
    seqs = [scaler.transform(p.values[e]) for p in plant.values() for e in range(len(p.entities))]
    model.fit(None, None, None, sequences=seqs)
    share, trans, rows = {}, {}, []
    S = model.S
    for tr, p in plant.items():
        days = p.days
        lab = np.full((len(p.entities), len(days)), -1)
        for e in range(len(p.entities)):
            post = model.posterior_states(scaler.transform(p.values[e]))
            ok = ~np.isnan(post).any(axis=1)
            lab[e, ok] = post[ok].argmax(axis=1)
        counts = np.stack([(lab == s).sum(axis=0) for s in range(S)], axis=1).astype(float)
        tot = counts.sum(axis=1, keepdims=True)
        valid = tot[:, 0] > 0
        share[tr] = pd.DataFrame(counts[valid] / tot[valid], index=days[valid],
                                 columns=[f"state_{s + 1}" for s in range(S)])
        C = np.zeros((S, S))
        for e in range(len(p.entities)):
            for t in range(len(days) - 1):
                a, b = lab[e, t], lab[e, t + 1]
                if a >= 0 and b >= 0:
                    C[a, b] += 1
        trans[tr] = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
        share[tr].assign(treatment=tr).to_csv(out / "tables" / f"arhmm_state_share_{tr}.csv",
                                              index_label="day")
        for i in range(S):
            for j in range(S):
                rows.append({"treatment": tr, "from_state": i + 1, "to_state": j + 1, "p": trans[tr][i, j]})
    pd.DataFrame(rows).to_csv(out / "tables" / "arhmm_empirical_transitions.csv", index=False)
    pd.DataFrame(model.T_, index=[f"from_{s + 1}" for s in range(S)],
                 columns=[f"to_{s + 1}" for s in range(S)]).to_csv(out / "tables" / "arhmm_fitted_transitions.csv")
    rates = {"pooled": [float(r) for r in model.state_rate_]}
    P.plot_arhmm_states(share, trans, rates, out / "figures" / "results" / "18_arhmm_regimes.png",
                        int(cfg["output"]["dpi"]), cfg["experiment"].get("stress_onset_day"))
    log("  AR-HMM regime analysis saved")


def write_markdown(summary: pd.DataFrame, path: Path) -> None:
    lines = ["# Results summary", "",
             "Cross-validated next-day forecasts of all 17 traits; held-out plants/genotypes only.",
             "nRMSE = RMSE / trait SD (lower is better). Skill = 1 - RMSE / RMSE(persistence).",
             "R² change = R² of the predicted day-to-day change. Cov90 = share of measurements inside "
             "the 90 % prediction interval.", ""]
    for (lv, tr, h), g in summary.groupby(["level", "treatment", "horizon"]):
        lines += [f"## {lv.capitalize()} level - {tr} - horizon {h} day(s)", "",
                  "| Model | nRMSE | nMAE | R² | R² change | Skill | Cov90 | Train s |",
                  "|---|---|---|---|---|---|---|---|"]
        g = g.set_index("model").reindex([m for m in P.MODEL_ORDER if m in set(g["model"])])
        best = g["nRMSE"].idxmin()
        for m, r in g.iterrows():
            name = f"**{P.MODEL_LABEL[m]}**" if m == best else P.MODEL_LABEL[m]
            cov = "-" if pd.isna(r["coverage90"]) else f"{r['coverage90']:.2f}"
            lines.append(f"| {name} | {r['nRMSE']:.3f} | {r['nMAE']:.3f} | {r['R2']:.3f} | "
                         f"{r['R2_change']:.3f} | {r['skill_vs_persistence']:.3f} | {cov} | {r['fit_s']:.1f} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run(cfg: dict, levels=None, models=None, horizons=None, explore: bool = True) -> dict:
    out = Path(cfg["output"]["dir"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures" / "results"
    log = _log_factory(out / "run.log")
    dpi = int(cfg["output"]["dpi"])
    exp = cfg["experiment"]
    sd = exp.get("stress_onset_day")
    levels = levels or exp["levels"]
    horizons = horizons or exp["horizons"]
    models = models or [m for m in REGISTRY if m in cfg["models"]]
    if "persistence" not in models:
        models = ["persistence"] + list(models)
    P.set_style()

    log("Loading and cleaning data")
    panels, tidy, report = build_panels(cfg)
    (out / "tables" / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    for k, p in panels.items():
        log(f"  {k[0]:>8} / {k[1]:<7}: {p.shape[0]} entities x {p.shape[1]} days x {p.shape[2]} traits")

    if explore:
        log("Exploration (PCA, DTW alignment)")
        run_exploration(panels, tidy, cfg, out, log)

    all_pred, all_time, histories = [], [], {}
    for h in horizons:
        for lv in levels:
            for tr in [t.lower() for t in cfg["data"]["treatments"]]:
                if (lv, tr) not in panels:
                    continue
                log(f"Forecasting: level={lv} treatment={tr} horizon={h}")
                pred, tim, extras = run_panel(panels[(lv, tr)], cfg, h, models, log)
                all_pred.append(pred)
                all_time += tim
                if h == horizons[0]:
                    histories[(lv, tr)] = extras["histories"]
    pred = pd.concat(all_pred, ignore_index=True)
    timings = pd.DataFrame(all_time)

    log("Computing metrics")
    per_trait = metrics_per_trait(pred)
    summary = metrics_summary(per_trait, timings)
    per_day = metrics_per_day(pred)
    tdir = out / "tables"
    pred.to_csv(tdir / "predictions.csv.gz", index=False, compression="gzip")
    per_trait.to_csv(tdir / "metrics_per_trait.csv", index=False)
    summary.to_csv(tdir / "metrics_summary.csv", index=False)
    per_day.to_csv(tdir / "metrics_per_day.csv", index=False)
    timings.to_csv(tdir / "timings.csv", index=False)
    write_markdown(summary, out / "results_summary.md")

    log("Plotting results")
    h0 = horizons[0]
    s0, d0, t0, p0 = (x[x["horizon"] == h0] for x in (summary, per_day, per_trait, pred))
    P.plot_model_summary(s0, fig_dir / "10_model_summary.png", dpi)
    P.plot_metric_by_day(d0, "nRMSE", "nRMSE (RMSE / trait SD)",
                         "Forecast error through the experiment", fig_dir / "11_error_by_day.png", dpi, sd)
    P.plot_metric_by_day(d0, "R2_across_entities", "R² across entities",
                         "How well genotype/plant differences are predicted on each day",
                         fig_dir / "12_r2_across_entities_by_day.png", dpi, sd)
    P.plot_skill_heatmap(t0, fig_dir / "13_skill_per_trait.png", dpi)
    traits_avail = list(dict.fromkeys(p0["trait"]))
    ex_traits = [t for t in EXAMPLE_TRAITS if t in traits_avail] or traits_avail[:4]
    ref = cfg["data"]["reference_genotype"]
    trs = sorted(p0["treatment"].unique())
    if "genotype" in levels:
        ents = {tr: ref if ref in set(p0[(p0["level"] == "genotype") & (p0["treatment"] == tr)]["entity"])
                else p0[(p0["level"] == "genotype") & (p0["treatment"] == tr)]["entity"].iloc[0] for tr in trs}
        P.plot_example_forecasts(p0, "genotype", ents, ex_traits, fig_dir / "14_example_forecasts_genotype.png",
                                 dpi, sd)
    if "plant" in levels:
        ents = {}
        for tr in trs:
            sub = p0[(p0["level"] == "plant") & (p0["treatment"] == tr) & (p0["model"] == "persistence")]
            cand = sub[sub["genotype"] == ref] if (sub["genotype"] == ref).any() else sub
            ents[tr] = cand.groupby("entity")["day"].nunique().idxmax()
        P.plot_example_forecasts(p0, "plant", ents, ex_traits, fig_dir / "15_example_forecasts_plant.png", dpi, sd)
    P.plot_change_scatter(p0, ex_traits[0], fig_dir / "16_change_scatter.png", dpi)
    P.plot_runtime(s0, fig_dir / "17_runtime.png", dpi)
    if s0["coverage90"].notna().any():
        P.plot_coverage_intervals(s0, fig_dir / "19_interval_calibration.png", dpi)
    if histories:
        P.plot_learning_curves(histories, fig_dir / "20_training_curves.png", dpi)
    if len(horizons) > 1:
        P.plot_horizon(summary, fig_dir / "21_error_vs_horizon.png", dpi)
    if "arhmm" in models and "plant" in levels:
        arhmm_regimes(panels, cfg, out, log)
    log(f"Done. Outputs in {out.resolve()}")
    return {"summary": summary, "per_trait": per_trait, "per_day": per_day}
