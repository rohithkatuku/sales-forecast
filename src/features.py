"""Feature engineering, shared by training and serving.

The exact same functions build features at train time and at inference time —
there is no separate "serving copy" to drift out of sync. Every feature is
strictly backward-looking so a row's features are knowable at prediction time:

* calendar  : day-of-week, month, day, week, quarter, cyclical sin/cos encodings
* lags      : sales N days ago (config.lags)
* rolling   : mean/std over trailing windows, shifted by 1 (never include today)
* seasonal  : the STL weekly seasonal profile, learned on TRAIN ONLY then mapped
              by day-of-week — this is how time-series decomposition feeds the
              regression models, leak-free and trivially serveable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import CONFIG, Config
from src.decomposition import decompose


def add_calendar_features(df: pd.DataFrame, cfg: Config = CONFIG) -> pd.DataFrame:
    d = df[cfg.date_col].dt
    out = df.copy()
    out["dayofweek"] = d.dayofweek
    out["month"] = d.month
    out["day"] = d.day
    out["weekofyear"] = d.isocalendar().week.astype("int32")
    out["quarter"] = d.quarter
    out["is_weekend"] = (d.dayofweek >= 5).astype("int8")
    # Cyclical encodings so the model treats Dec/Jan and Sun/Mon as adjacent.
    out["dow_sin"] = np.sin(2 * np.pi * d.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * d.dayofweek / 7)
    out["doy_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)
    return out


def add_lag_features(df: pd.DataFrame, cfg: Config = CONFIG) -> pd.DataFrame:
    out = df.copy()
    for lag in cfg.lags:
        out[f"lag_{lag}"] = out[cfg.target_col].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, cfg: Config = CONFIG) -> pd.DataFrame:
    out = df.copy()
    # shift(1) guarantees the window ends *yesterday* — today is never included.
    shifted = out[cfg.target_col].shift(1)
    for w in cfg.rolling_windows:
        out[f"roll_mean_{w}"] = shifted.rolling(w).mean()
        out[f"roll_std_{w}"] = shifted.rolling(w).std()
    return out


def fit_seasonal_profile(train: pd.DataFrame, cfg: Config = CONFIG) -> pd.Series:
    """Learn the weekly seasonal profile from TRAIN ONLY via STL.

    Returns a length-7 Series indexed by day-of-week (0=Mon). Using only the
    training window keeps the feature leak-free; mapping by day-of-week makes it
    available for any future date at serving time.
    """
    series = train.set_index(cfg.date_col)[cfg.target_col]
    decomp = decompose(series, cfg)
    seasonal = decomp.seasonal.copy()
    seasonal.index = series.index
    profile = seasonal.groupby(series.index.dayofweek).mean()
    profile.index.name = "dayofweek"
    return profile


def add_seasonal_feature(
    df: pd.DataFrame, profile: pd.Series, cfg: Config = CONFIG
) -> pd.DataFrame:
    out = df.copy()
    out["seasonal_profile"] = out[cfg.date_col].dt.dayofweek.map(profile).astype(float)
    return out


def add_promo_feature(df: pd.DataFrame, cfg: Config = CONFIG) -> pd.DataFrame:
    """Surface the planned-promotion flag as a feature (0 when not supplied).

    Promotion schedules are known ahead of time, so this is available at
    prediction time and does not leak the future.
    """
    out = df.copy()
    out[cfg.promo_col] = (
        df[cfg.promo_col].astype(int) if cfg.promo_col in df.columns else 0
    )
    return out


def feature_columns(cfg: Config = CONFIG) -> list[str]:
    """The exact, ordered feature set the models consume."""
    cols = [
        "dayofweek",
        "month",
        "day",
        "weekofyear",
        "quarter",
        "is_weekend",
        cfg.promo_col,
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "seasonal_profile",
    ]
    cols += [f"lag_{lag}" for lag in cfg.lags]
    cols += [f"roll_mean_{w}" for w in cfg.rolling_windows]
    cols += [f"roll_std_{w}" for w in cfg.rolling_windows]
    return cols


def build_feature_frame(
    df: pd.DataFrame, profile: pd.Series, cfg: Config = CONFIG
) -> pd.DataFrame:
    """Assemble the full modelling frame (date + target + features).

    Rows whose backward-looking features are undefined (the warmup window at the
    very start of the series) are dropped. Because the test horizon sits at the
    end of the series, it always retains full history and is never dropped.
    """
    out = add_calendar_features(df, cfg)
    out = add_lag_features(out, cfg)
    out = add_rolling_features(out, cfg)
    out = add_seasonal_feature(out, profile, cfg)
    out = add_promo_feature(out, cfg)
    feats = feature_columns(cfg)
    out = out.dropna(subset=feats).reset_index(drop=True)
    return out[[cfg.date_col, cfg.target_col, *feats]]
