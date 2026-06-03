"""Tests for metrics, the baseline, and the promotion gate."""

from __future__ import annotations

import numpy as np

from src.evaluate import (
    assert_promotion_ready,
    compute_metrics,
    improvement_vs_baseline,
    seasonal_naive_forecast,
)


def test_perfect_prediction_has_zero_error():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = compute_metrics(y, y)
    assert m["mae"] == 0
    assert m["rmse"] == 0
    assert m["mape"] == 0
    assert m["r2"] == 1.0


def test_metrics_match_hand_computation():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mae"] == 15.0  # (10 + 20) / 2
    # compute_metrics rounds to 4 dp, so compare within rounding tolerance.
    assert abs(m["rmse"] - np.sqrt((100 + 400) / 2)) < 1e-3


def test_seasonal_naive_repeats_last_week():
    history = np.arange(14.0)  # 0..13
    preds = seasonal_naive_forecast(history, horizon=3, period=7)
    # Day t = value 7 days earlier: 7, 8, 9
    assert list(preds) == [7.0, 8.0, 9.0]


def test_improvement_is_positive_when_error_drops():
    assert improvement_vs_baseline(model_metric=82.0, baseline_metric=100.0) == 18.0


def test_promotion_gate_blocks_underperformers():
    failing = {"rmse_improvement_pct": 5.0, "r2": 0.5}
    assert assert_promotion_ready(failing)  # non-empty = failures


def test_promotion_gate_passes_when_thresholds_met():
    passing = {"rmse_improvement_pct": 25.0, "r2": 0.9}
    assert assert_promotion_ready(passing) == []
