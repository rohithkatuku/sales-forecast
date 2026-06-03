"""Inference: load the saved artifact and forecast future sales.

Usage:
    python predict.py --horizon 30

The artifact bundles the model AND everything needed to rebuild features
(seasonal profile, lag/rolling config), so serving uses the exact same feature
code as training — there is no second, drifting implementation. Forecasting is
recursive: each predicted day is appended to history before predicting the next,
so multi-step lags stay consistent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from config import CONFIG, Config
from src.data import load_data
from src.features import build_feature_frame


def load_bundle(path: Path | None = None, cfg: Config = CONFIG) -> dict:
    path = path or (cfg.models_dir / "best_model.joblib")
    if not path.exists():
        raise FileNotFoundError(f"No artifact at {path}. Run `python train.py` first.")
    return joblib.load(path)


def forecast_future(
    bundle: dict, history: pd.DataFrame, horizon: int, cfg: Config = CONFIG
) -> pd.DataFrame:
    """Recursively forecast `horizon` days beyond the end of `history`.

    `history` must satisfy the data contract (date + sales, daily, no gaps).
    """
    model = bundle["model"]
    profile = bundle["seasonal_profile"]
    feats = bundle["feature_columns"]

    series = history[[cfg.date_col, cfg.target_col]].copy()
    results = []
    for _ in range(horizon):
        next_date = series[cfg.date_col].iloc[-1] + pd.Timedelta(days=1)
        # Append a placeholder row so feature builders see the new date.
        extended = pd.concat(
            [series, pd.DataFrame({cfg.date_col: [next_date], cfg.target_col: [pd.NA]})],
            ignore_index=True,
        )
        # Build features on the known history (placeholder target is ignored by
        # backward-looking features); take the last row = the day to predict.
        known = extended.copy()
        known[cfg.target_col] = known[cfg.target_col].ffill()  # temporary fill for lag math
        feat_df = build_feature_frame(known, profile, cfg)
        x = feat_df[feat_df[cfg.date_col] == next_date]
        if x.empty:  # not enough history for warmup lags
            raise ValueError("Not enough history to compute features for the horizon")
        yhat = float(model.predict(x[feats])[0])
        results.append({cfg.date_col: next_date, "forecast": round(yhat, 2)})
        # Commit the prediction as the realized value for the next step's lags.
        series = pd.concat(
            [series, pd.DataFrame({cfg.date_col: [next_date], cfg.target_col: [yhat]})],
            ignore_index=True,
        )
    return pd.DataFrame(results)


def main() -> int:
    parser = argparse.ArgumentParser(description="Forecast future daily sales.")
    parser.add_argument("--horizon", type=int, default=30, help="days to forecast")
    parser.add_argument("--artifact", type=Path, default=None, help="path to .joblib bundle")
    args = parser.parse_args()

    bundle = load_bundle(args.artifact)
    history, source = load_data(CONFIG)
    forecast = forecast_future(bundle, history, args.horizon)

    print(f"Model: {bundle['model_name']} (artifact {bundle['artifact_id']}, history={source})")
    print(f"Forecasting {args.horizon} days from {history[CONFIG.date_col].iloc[-1].date()}:\n")
    print(forecast.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
