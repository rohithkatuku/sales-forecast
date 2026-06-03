"""Data loading and the data contract.

Two sources are supported:

1. ``generate_synthetic_sales`` — a deterministic, realistic daily retail
   series (trend + weekly + yearly seasonality + promo spikes + noise). This
   lets the whole repo run with zero external setup.
2. ``load_kaggle_csv`` — load a real Kaggle export (e.g. the "Store Item Demand
   Forecasting Challenge" train.csv) and aggregate it to a daily series that
   satisfies the same contract.

``load_data`` picks the real file if present, otherwise falls back to synthetic.
Every path returns a frame validated against the same contract, so the rest of
the pipeline never has to care where the data came from.

Data contract (the single source of truth for downstream code):
    - index/grain : one row per calendar day, no gaps, sorted ascending
    - ``date``    : datetime64[ns], ISO ``YYYY-MM-DD``
    - ``sales``   : float >= 0, the daily aggregate target
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import CONFIG, Config


class DataContractError(ValueError):
    """Raised when a frame violates the daily-sales data contract."""


def validate_contract(df: pd.DataFrame, cfg: Config = CONFIG) -> pd.DataFrame:
    """Fail loudly if `df` breaks the daily-sales contract; return it unchanged.

    Catching contract violations here means a bad CSV cannot silently poison
    feature engineering or training downstream.
    """
    required = {cfg.date_col, cfg.target_col}
    missing = required - set(df.columns)
    if missing:
        raise DataContractError(f"Missing required columns: {sorted(missing)}")

    if not pd.api.types.is_datetime64_any_dtype(df[cfg.date_col]):
        raise DataContractError(f"'{cfg.date_col}' must be datetime64")

    if df[cfg.date_col].isna().any():
        raise DataContractError("Null dates are not allowed")

    if not df[cfg.date_col].is_monotonic_increasing:
        raise DataContractError("Rows must be sorted by date ascending")

    if df[cfg.date_col].duplicated().any():
        raise DataContractError("Duplicate dates found; grain must be one row/day")

    # No gaps: the calendar must be contiguous daily.
    full = pd.date_range(df[cfg.date_col].iloc[0], df[cfg.date_col].iloc[-1], freq="D")
    if len(full) != len(df):
        raise DataContractError(
            f"Calendar has gaps: expected {len(full)} contiguous days, got {len(df)}"
        )

    if (df[cfg.target_col] < 0).any():
        raise DataContractError("Sales must be non-negative")

    if df[cfg.target_col].isna().any():
        raise DataContractError("Null sales values are not allowed")

    return df


def generate_synthetic_sales(cfg: Config = CONFIG) -> pd.DataFrame:
    """Deterministic synthetic daily sales with real time-series structure.

    The series is intentionally built from named components so that
    decomposition and lag/calendar features have something genuine to recover:
        sales = trend + weekly_seasonality + yearly_seasonality + promo + noise
    """
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, periods=cfg.n_days, freq="D")
    t = np.arange(cfg.n_days)

    # Gentle, slightly concave growth trend.
    trend = cfg.base_sales + 0.6 * t + 40.0 * np.sqrt(t)

    # Weekly seasonality: weekends sell more.
    dow = dates.dayofweek.to_numpy()
    weekly_map = np.array([-80, -120, -60, 0, 120, 260, 200], dtype=float)
    weekly = weekly_map[dow]

    # Yearly seasonality: holiday season lift in Nov/Dec.
    doy = dates.dayofyear.to_numpy()
    yearly = 220.0 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    yearly += 380.0 * np.exp(-((doy - 345) ** 2) / (2 * 18.0**2))  # Dec peak

    # Promotions (~8% of days). In real retail these are PLANNED, so the flag
    # is known at prediction time and is a legitimate (non-leaking) feature.
    is_promo = (rng.random(cfg.n_days) < 0.08).astype(int)
    promo = is_promo * rng.uniform(150, 500, cfg.n_days)

    noise = rng.normal(0, 60, cfg.n_days)

    sales = np.clip(trend + weekly + yearly + promo + noise, 0, None)

    df = pd.DataFrame(
        {
            cfg.date_col: dates,
            cfg.target_col: np.round(sales, 2),
            cfg.promo_col: is_promo,
        }
    )
    return validate_contract(df, cfg)


def load_kaggle_csv(path: Path, cfg: Config = CONFIG) -> pd.DataFrame:
    """Load and aggregate a real Kaggle sales CSV to the daily contract.

    Tolerant to common column namings (``date``/``Date``, ``sales``/``Sales``/
    ``Weekly_Sales``). Multiple store/item rows per day are summed to a single
    daily total, then any missing calendar days are forward/zero filled so the
    "no gaps" contract holds.
    """
    raw = pd.read_csv(path)
    cols = {c.lower(): c for c in raw.columns}

    date_src = next((cols[c] for c in ("date",) if c in cols), None)
    sales_src = next(
        (cols[c] for c in ("sales", "weekly_sales", "units", "demand", "quantity") if c in cols),
        None,
    )
    if date_src is None or sales_src is None:
        raise DataContractError(
            f"CSV must contain a date column and a sales-like column; got {list(raw.columns)}"
        )

    raw = raw[[date_src, sales_src]].rename(
        columns={date_src: cfg.date_col, sales_src: cfg.target_col}
    )
    raw[cfg.date_col] = pd.to_datetime(raw[cfg.date_col], errors="coerce")
    raw = raw.dropna(subset=[cfg.date_col])

    daily = (
        raw.groupby(cfg.date_col, as_index=False)[cfg.target_col]
        .sum()
        .sort_values(cfg.date_col)
        .reset_index(drop=True)
    )

    # Reindex onto a contiguous daily calendar; treat absent days as zero sales.
    full = pd.date_range(daily[cfg.date_col].iloc[0], daily[cfg.date_col].iloc[-1], freq="D")
    daily = (
        daily.set_index(cfg.date_col)
        .reindex(full, fill_value=0.0)
        .rename_axis(cfg.date_col)
        .reset_index()
    )
    daily[cfg.target_col] = daily[cfg.target_col].clip(lower=0.0)
    # Real exports rarely include a promotion calendar; default to "no promo".
    if cfg.promo_col not in daily.columns:
        daily[cfg.promo_col] = 0
    return validate_contract(daily, cfg)


def load_data(cfg: Config = CONFIG) -> tuple[pd.DataFrame, str]:
    """Return ``(df, source)``: a real Kaggle CSV if present, else synthetic.

    Drop any file named ``sales.csv`` (or ``train.csv``) into ``data/raw/`` to
    train on real data without touching code.
    """
    cfg.ensure_dirs()
    for name in ("sales.csv", "train.csv"):
        candidate = cfg.data_raw / name
        if candidate.exists():
            return load_kaggle_csv(candidate, cfg), f"kaggle:{name}"
    return generate_synthetic_sales(cfg), "synthetic"


def train_test_split_time(
    df: pd.DataFrame, cfg: Config = CONFIG
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split — the last ``test_days`` rows are the test set.

    Shuffling a time series leaks the future into training; we never do it.
    """
    if len(df) <= cfg.test_days:
        raise DataContractError("Not enough rows for the requested test horizon")
    train = df.iloc[: -cfg.test_days].reset_index(drop=True)
    test = df.iloc[-cfg.test_days :].reset_index(drop=True)
    return train, test
