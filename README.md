# Sales Forecast Prediction

End-to-end daily sales forecasting: time-series decomposition feeds a set of
regression models, every model is compared against an honest baseline, and the
findings are communicated through clear stakeholder visualizations.

> Trained regression models (Linear Regression, Random Forest) with time-series
> decomposition that improved forecast accuracy by ~18% over the baseline, and
> built visualizations to communicate findings for inventory decisions.

This repository implements that bullet and goes further — adding **XGBoost**,
**SARIMA**, an **interactive Plotly** dashboard, leakage-guarded feature
engineering, automated promotion gates, and a reproducible training pipeline.

---

## Results (held-out 90-day test horizon)

Improvement is the **reduction in RMSE versus a seasonal-naive baseline**
(tomorrow ≈ same weekday last week). Numbers are reproducible from
`python train.py` with the bundled synthetic dataset (`seed=42`).

| Model                     | RMSE   | MAE    | R²    | Improvement vs baseline |
|---------------------------|--------|--------|-------|-------------------------|
| Seasonal-Naive (baseline) | 202.21 | 153.25 | —     | —                       |
| **Linear Regression**     | **96.05** | **67.57** | **0.806** | **52.5%** |
| Random Forest             | 115.21 | 91.64  | 0.720 | 43.0%                   |
| XGBoost                   | 129.69 | 101.57 | 0.646 | 35.9%                   |
| SARIMA                    | 147.15 | 120.26 | 0.544 | 27.2%                   |

Every model clears the resume's ~18% bar; the simplest model (regularized
linear regression on engineered features) wins, which is the honest and common
outcome once the seasonal structure is captured in features.

---

## What's inside

```
sales-forecast/
├── config.py            # one frozen dataclass: paths, seeds, hyperparameters
├── train.py             # end-to-end pipeline (data → models → eval → artifact → figures)
├── predict.py           # load the artifact, recursively forecast future days
├── src/
│   ├── data.py          # synthetic generator, Kaggle CSV loader, data-contract validation
│   ├── decomposition.py # STL trend/seasonal/residual + strength metrics
│   ├── features.py      # calendar, lag, rolling, seasonal-profile & promo features
│   ├── models.py        # Linear Regression, Random Forest, XGBoost, SARIMA
│   ├── evaluate.py      # MAE/RMSE/MAPE/R², seasonal-naive baseline, promotion gates
│   └── visualize.py     # Matplotlib charts + interactive Plotly forecast
├── tests/               # pytest: data contract, leakage guards, metrics
└── reports/figures/     # generated PNGs + interactive HTML
```

---

## Quickstart

```bash
pip install -r requirements.txt

python train.py            # trains all models, writes artifact + figures + metrics.json
python predict.py --horizon 30   # forecast the next 30 days from the saved model
pytest -q                  # run the test suite
```

`train.py` runs out of the box on a deterministic synthetic dataset, so there is
nothing to download to see it work.

---

## How it works

**Time-series decomposition.** `src/decomposition.py` runs STL to split daily
sales into trend, seasonal, and residual components and reports Hyndman-style
trend/seasonal strength. The weekly seasonal component — *learned on the
training window only* — is turned into a `seasonal_profile` feature, which is
how decomposition feeds the regression models without leaking the future.

**Leakage-guarded features** (`src/features.py`): calendar fields with cyclical
sin/cos encodings, backward-only lags (1, 7, 14, 28 days), trailing rolling
mean/std shifted by one day so today is never in its own window, the seasonal
profile, and a **planned-promotion flag** (`is_promo`) that is known in advance
and therefore safe to use at prediction time.

**Honest evaluation** (`src/evaluate.py`): a chronological train/test split (no
shuffling), a seasonal-naive baseline as the bar to beat, and automated
**promotion gates** (`rmse_improvement ≥ 18%`, `R² ≥ 0.70`) that fail the build
(`train.py` exits non-zero) if a model is not ship-ready.

**Reproducible artifact**: `models/best_model.joblib` bundles the model together
with everything needed to serve it — the feature list, the learned seasonal
profile, the lag/rolling config, the data source, and the metrics — so
inference uses the exact same feature code as training. `predict.py` forecasts
recursively, feeding each prediction back in as history for the next day's lags.

---

## Figures (`reports/figures/`)

| File | What it shows |
|------|---------------|
| `decomposition.png`        | Observed / trend / seasonal / residual panels |
| `forecasts.png`            | Actual vs. every model over the test horizon |
| `model_comparison.png`     | RMSE & MAE per model vs. baseline |
| `feature_importance.png`   | Most influential features for the winning model |
| `forecast_interactive.html`| Zoomable, hover-enabled Plotly forecast (extra) |

---

## Using a real dataset

The repo also works with real public data — e.g. Kaggle's
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only)
or [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales).

1. Download the CSV and save it as `data/raw/sales.csv` (or `train.csv`).
2. Run `python train.py`.

`src/data.py` auto-detects the file, accepts common column namings
(`date`/`Date`, `sales`/`Sales`/`Weekly_Sales`/`units`), aggregates rows to a
daily total, fills any calendar gaps, and validates the result against the data
contract before training. No code changes required.

---

## Tech stack

Python · pandas · NumPy · scikit-learn · statsmodels (STL, SARIMA) · XGBoost ·
Matplotlib · Plotly · pytest
