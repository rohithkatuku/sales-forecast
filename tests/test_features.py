"""Tests for feature engineering, focused on leakage prevention."""

from __future__ import annotations

import numpy as np

from config import CONFIG
from src.data import generate_synthetic_sales, train_test_split_time
from src.features import (
    add_lag_features,
    add_rolling_features,
    build_feature_frame,
    feature_columns,
    fit_seasonal_profile,
)


def _frame():
    df = generate_synthetic_sales(CONFIG)
    train, _ = train_test_split_time(df, CONFIG)
    profile = fit_seasonal_profile(train, CONFIG)
    return df, profile


def test_lag_is_strictly_backward_looking():
    df = generate_synthetic_sales(CONFIG)
    out = add_lag_features(df, CONFIG)
    # lag_1 at row i must equal the target at row i-1 (never the future).
    assert out["lag_1"].iloc[5] == df[CONFIG.target_col].iloc[4]
    assert np.isnan(out["lag_1"].iloc[0])  # nothing before the first row


def test_rolling_excludes_current_day():
    df = generate_synthetic_sales(CONFIG)
    out = add_rolling_features(df, CONFIG)
    w = CONFIG.rolling_windows[0]
    # The window at row i ends yesterday, so it equals mean of the *previous* w.
    expected = df[CONFIG.target_col].iloc[w : 2 * w].mean()
    got = out[f"roll_mean_{w}"].iloc[2 * w]
    assert abs(got - expected) < 1e-6


def test_seasonal_profile_has_seven_days():
    _, profile = _frame()
    assert len(profile) == 7
    assert set(profile.index) == set(range(7))


def test_feature_frame_has_no_nans_and_expected_columns():
    df, profile = _frame()
    feat_df = build_feature_frame(df, profile, CONFIG)
    feats = feature_columns(CONFIG)
    assert set(feats).issubset(feat_df.columns)
    assert not feat_df[feats].isna().any().any()
    # Warmup rows (max lag / max window) are dropped from the front only.
    dropped = len(df) - len(feat_df)
    assert dropped == max(max(CONFIG.lags), max(CONFIG.rolling_windows))


def test_feature_frame_preserves_full_test_horizon():
    df, profile = _frame()
    feat_df = build_feature_frame(df, profile, CONFIG)
    # The last test_days rows must survive (they're never warmup rows).
    tail_dates = set(df[CONFIG.date_col].iloc[-CONFIG.test_days :])
    assert tail_dates.issubset(set(feat_df[CONFIG.date_col]))
