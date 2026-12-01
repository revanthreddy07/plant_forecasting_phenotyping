# Forecasting barley growth from phenotyping images

[![tests](https://github.com/revanthreddy07/plant_forecasting_phenotyping/actions/workflows/tests.yml/badge.svg)](https://github.com/revanthreddy07/plant_forecasting_phenotyping/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Can tomorrow's plant be predicted from the last ten days of images?**
This repository benchmarks five time-series forecasting methods on 17 image-derived
traits of barley plants (several genotypes, control vs drought stress) imaged daily on a
LemnaTec high-throughput phenotyping platform.

Master's thesis project, M.Sc. Scientific Instrumentation, Ernst-Abbe-Hochschule Jena,
in collaboration with IPK Gatersleben.

| | |
|---|---|
| **Task** | next-day (and k-day) forecasting of all 17 traits jointly |
| **Models** | linear regression (baseline), DTW + k-nearest neighbours, autoregressive HMM, vanilla RNN, LSTM, plus a naive "tomorrow = today" reference |
| **Protocol** | rolling 10-day window, cross-validation over held-out plants / genotypes, control and stress analysed separately |
| **Metrics** | nRMSE, nMAE, R², R² of the daily change, skill vs persistence, 90 % interval coverage, runtime |

## Example output

> The experimental data and the results of the thesis are not yet published and are
> therefore **not part of this repository**. The figures below were produced by the same
> pipeline on **synthetic plants** (`python -m phenoforecast demo`), to show what the
> analysis delivers. Their numbers say nothing about the real experiment.

**Forecast error on every day of the experiment, per model (stress applied on day 40)**
<p align="center"><img src="docs/figures/synthetic_error_by_day.png" width="900"></p>

**Model comparison: error, skill against the naive forecast, and R² of the daily change**
<p align="center"><img src="docs/figures/synthetic_model_summary.png" width="900"></p>

<details>
<summary>More figures (synthetic data)</summary>

**Next-day forecasts on held-out data**
<img src="docs/figures/synthetic_example_forecasts.png" width="900">

**DTW alignment of each genotype to the reference cultivar, control vs stress**
<img src="docs/figures/synthetic_dtw_alignment.png" width="900">
</details>

## Method

### Data and cleaning (`data.py`)
* 17 traits per plant and day: side/top visible area, height, width, fluorescence area,
  RGB and HSV colour statistics, and yellow/red/brown-to-green ratios.
* Rows with treatment labels other than `control`/`stress` are dropped; a plant imaged twice
  on one day is averaged.
* **Outliers** are screened per cell against the plant's peers (same treatment, genotype
  and day) with a robust z-score (median/MAD, |z| > 5) and set to missing.
* Gaps of up to 3 days are linearly interpolated; plants imaged on fewer than 70 % of the
  56 days are dropped. Interpolated values may be used as model *input* but are never
  *scored* as targets.
* Genotype-level series are the daily mean over that genotype's plants.

### Forecasting protocol (`windows.py`, `evaluation.py`)
```
days t-9 ... t   (10 days, 17 traits)  ──►  model  ──►  forecast of day t+1 (17 traits)
```
* The window slides one day at a time through the whole experiment, so a forecast is
  issued for every day from day 18 on: "predict tomorrow from everything seen up to today".
* **No leakage.** Plants (or genotypes) are split into folds; plant folds are stratified by
  genotype. A model never sees any day of a test plant during training, and the z-scaler is
  fitted on training plants only. The day number is never a model input, so a model
  cannot "know" when stress starts.
* Control and stress plants get separate models, as in the experimental design.
* Every model predicts the day-to-day *change*, which makes persistence the natural zero
  point and keeps all models comparable.

### Models (`models/`)
| Model | Idea | Uncertainty |
|---|---|---|
| Persistence | x̂ₜ₊₁ = xₜ; the reference every skill score is relative to | - |
| Linear regression | ridge regression of the change on the flattened 10 × 17 window | residual SD |
| DTW-kNN | multivariate DTW (Sakoe-Chiba band 2) to all training windows, average the change that followed the 5 closest | - |
| AR-HMM | 3 hidden regimes, each with its own AR(1) dynamics on all 17 traits; EM with ridge shrinkage to identity; forecast = state-weighted mixture | mixture variance |
| Vanilla RNN | 1 layer, 32 tanh units, Adam, early stopping on held-out plants | MC dropout + residual |
| LSTM | same as the RNN with gated LSTM cells | MC dropout + residual |

### Exploration (`exploration.py`)
PCA of all plant-days (descriptive only), genotype trajectories of PC1/PC2/side area for
control and stress, and DTW alignment of every genotype to the sequenced reference
cultivar **Barke**, done separately for control and stress, with a mean timing shift in days.

## Repository layout
```
configs/default.yaml        every setting of the experiment
src/phenoforecast/
    data.py                 loading, cleaning, plant & genotype panels
    windows.py              rolling windows, fold-wise scaling
    dtw.py                  DTW distance / path / batched DTW
    models/                 persistence, linear, dtw_knn, arhmm, neural (RNN, LSTM)
    evaluation.py           cross-validation loop and metrics
    exploration.py          PCA, genotype trajectories, DTW vs Barke
    plotting.py             print-ready figures
    pipeline.py             end-to-end run
    synthetic.py            synthetic plants for demo and tests
notebooks/barley_forecasting.ipynb   the whole analysis as one self-contained notebook
tests/                      unit tests + end-to-end test (synthetic data)
data/README.md              where to put the (not distributed) data
```

## Quick start
```bash
git clone https://github.com/revanthreddy07/plant_forecasting_phenotyping.git
cd plant_forecasting_phenotyping
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m phenoforecast demo          # synthetic plants, ~2 min, no data needed
pytest -q                             # tests
```

With the real data in `data/KP_results_with_metadata.csv`:
```bash
python -m phenoforecast run                              # everything, about 15 min on a 2-core CPU
python -m phenoforecast run --quick                      # fewer epochs, for a fast check
python -m phenoforecast run --levels genotype            # genotype level only
python -m phenoforecast run --horizons 1 3 7             # horizon study
python -m phenoforecast run --window 7 --out outputs_w7  # other window length
python -m phenoforecast explore                          # PCA + DTW figures only
```

**Jupyter notebook.** `notebooks/barley_forecasting.ipynb` contains the complete pipeline
(all code, explained step by step, figures inline) and does not need the package installed:
```bash
pip install jupyter
jupyter notebook notebooks/barley_forecasting.ipynb     # set CSV_PATH in the first cell
```

Outputs (`outputs/`):
```
results_summary.md           metric tables (markdown)
tables/metrics_summary.csv   one row per level x treatment x horizon x model
tables/metrics_per_trait.csv per trait
tables/metrics_per_day.csv   error on every forecast day
tables/predictions.csv.gz    every held-out forecast with its interval
tables/dtw_timing_vs_Barke.csv, pca_*.csv, arhmm_*.csv, cleaning_report.json
figures/exploration/*.png    data, PCA, DTW
figures/results/*.png        model comparison, error by day, examples, calibration, ...
```

## Limitations
* One experiment: results need confirmation on independent experiments.
* Genotype-level evaluation has only 12 series per treatment (4 folds of 3 genotypes).
* Hyper-parameters were set once and not tuned, to keep the comparison fair and simple.
* Environmental sensor data (temperature, light, humidity) are not yet used as inputs.

## Acknowledgements
Data: LemnaTec phenotyping facility, IPK Gatersleben. Supervision: Prof. Dr. Michael Pfaff
(EAH Jena) and Dr. Jedrzej Jakub Szymanski (IPK Gatersleben).

## License
Code: MIT (see `LICENSE`). The phenotyping data are not part of this repository.
