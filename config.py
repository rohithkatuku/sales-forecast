"""Central, immutable configuration for the sales-forecast pipeline.

Keeping every path, seed, and hyperparameter in one frozen dataclass makes
training reproducible: another engineer can read this file and know exactly
what produced an artifact. Nothing in the pipeline reads loose globals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    # --- Paths -------------------------------------------------------------
    root: Path = ROOT
    data_raw: Path = ROOT / "data" / "raw"
    data_processed: Path = ROOT / "data" / "processed"
    models_dir: Path = ROOT / "models"
    figures_dir: Path = ROOT / "reports" / "figures"
    report_path: Path = ROOT / "reports" / "metrics.json"

    # --- Reproducibility ---------------------------------------------------
    seed: int = 42

    # --- Synthetic dataset shape ------------------------------------------
    start_date: str = "2021-01-01"
    n_days: int = 1461  # 4 years of daily data (incl. one leap day)
    base_sales: float = 1200.0

    # --- Data contract -----------------------------------------------------
    date_col: str = "date"
    target_col: str = "sales"
    # Optional known-in-advance promotion flag. Present in synthetic data and
    # any CSV that supplies it; defaulted to 0 (no promo) otherwise.
    promo_col: str = "is_promo"

    # --- Feature engineering ----------------------------------------------
    lags: tuple[int, ...] = (1, 7, 14, 28)
    rolling_windows: tuple[int, ...] = (7, 14, 28)
    # STL seasonal period (weekly seasonality on daily data).
    seasonal_period: int = 7

    # --- Split -------------------------------------------------------------
    # Last `test_days` are held out chronologically. Never shuffle a time series.
    test_days: int = 90

    # --- Model hyperparameters --------------------------------------------
    rf_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 3,
            "n_jobs": -1,
        }
    )
    xgb_params: dict = field(
        default_factory=lambda: {
            "n_estimators": 400,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        }
    )
    # SARIMA(p,d,q)(P,D,Q,s) — weekly seasonality.
    sarima_order: tuple[int, int, int] = (2, 1, 2)
    sarima_seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 7)

    def ensure_dirs(self) -> None:
        for p in (
            self.data_raw,
            self.data_processed,
            self.models_dir,
            self.figures_dir,
            self.report_path.parent,
        ):
            p.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
