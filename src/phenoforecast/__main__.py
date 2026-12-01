"""Command-line interface.

    python -m phenoforecast run      --config configs/default.yaml
    python -m phenoforecast run      --quick                  # fast smoke run
    python -m phenoforecast demo                              # synthetic data, no private data needed
    python -m phenoforecast explore  --config configs/default.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config


def _quick(cfg: dict) -> None:
    for m in ("rnn", "lstm"):
        cfg["models"][m] = dict(cfg["models"][m], max_epochs=12, patience=4, mc_samples=10)
    cfg["models"]["arhmm"] = dict(cfg["models"]["arhmm"], n_iter=8)
    cfg["output"]["dpi"] = 150


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="phenoforecast", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "demo", "explore"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--csv", help="override data.csv_path")
    ap.add_argument("--out", help="override output.dir")
    ap.add_argument("--levels", nargs="+", choices=["genotype", "plant"])
    ap.add_argument("--models", nargs="+",
                    choices=["persistence", "linear", "dtw_knn", "arhmm", "rnn", "lstm"])
    ap.add_argument("--horizons", nargs="+", type=int)
    ap.add_argument("--window", type=int)
    ap.add_argument("--quick", action="store_true", help="few epochs / EM iterations")
    ap.add_argument("--no-explore", action="store_true")
    a = ap.parse_args(argv)

    overrides = {}
    if a.csv:
        overrides["data.csv_path"] = a.csv
    if a.out:
        overrides["output.dir"] = a.out
    if a.window:
        overrides["experiment.window"] = a.window
    cfg = load_config(a.config, overrides)

    if a.command == "demo":
        from .synthetic import make_synthetic
        path = Path(cfg["output"]["dir"] if a.out else "outputs_demo")
        path.mkdir(parents=True, exist_ok=True)
        csv = path / "synthetic_phenotypes.csv"
        make_synthetic(cfg["data"]["traits"], stress_day=cfg["experiment"]["stress_onset_day"]).to_csv(csv, index=False)
        cfg["data"]["csv_path"] = str(csv)
        cfg["data"]["reference_genotype"] = "Barke"
        cfg["output"]["dir"] = str(path)
        _quick(cfg)
    elif a.quick:
        _quick(cfg)

    if a.command == "explore":
        from . import plotting as P
        from .data import build_panels
        from .exploration import run_exploration
        P.set_style()
        panels, tidy, _ = build_panels(cfg)
        run_exploration(panels, tidy, cfg, Path(cfg["output"]["dir"]))
        return

    from .pipeline import run
    run(cfg, levels=a.levels, models=a.models, horizons=a.horizons, explore=not a.no_explore)


if __name__ == "__main__":
    main()
