"""End-to-end smoke test of the pipeline on synthetic data."""
from pathlib import Path

import pandas as pd

from phenoforecast.config import load_config
from phenoforecast.pipeline import run
from phenoforecast.synthetic import make_synthetic

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_end_to_end(tmp_path):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    traits = cfg["data"]["traits"][:5]
    csv = tmp_path / "syn.csv"
    make_synthetic(traits, n_genotypes=4, plants_per_group=5, day_end=40, stress_day=28).to_csv(csv, index=False)
    cfg["data"].update(csv_path=str(csv), traits=traits)
    cfg["experiment"].update(stress_onset_day=28, window=5, cv_folds={"genotype": 2, "plant": 3})
    for m in ("rnn", "lstm"):
        cfg["models"][m] = dict(cfg["models"][m], max_epochs=2, mc_samples=2)
    cfg["models"]["arhmm"] = dict(cfg["models"]["arhmm"], n_iter=2, n_states=2)
    cfg["output"].update(dir=str(tmp_path / "out"), dpi=60)

    res = run(cfg)
    s = res["summary"]
    assert set(s["model"]) == {"persistence", "linear", "dtw_knn", "arhmm", "rnn", "lstm"}
    assert set(s["level"]) == {"genotype", "plant"} and set(s["treatment"]) == {"control", "stress"}
    assert s["nRMSE"].notna().all()
    out = tmp_path / "out"
    assert (out / "results_summary.md").exists()
    assert len(list((out / "figures" / "results").glob("*.png"))) >= 8
    assert len(list((out / "figures" / "exploration").glob("*.png"))) >= 8
    pred = pd.read_csv(out / "tables" / "predictions.csv.gz")
    # No test entity may appear in training: each entity has exactly one fold.
    assert (pred.groupby(["level", "treatment", "entity"])["fold"].nunique() == 1).all()
