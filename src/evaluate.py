"""Metrics, baselines, and promotion gates.

The resume claim is "improved forecast accuracy by ~18% over the baseline", so
the baseline is a first-class citizen here, not an afterthought. We report MAE,
RMSE, MAPE and R^2 for every model and always express improvement relative to a
naive seasonal baseline.
"""

from __future__ import annotations

import numpy as np

# --- Metrics --------------------------------------------------------------


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error (%), guarded against divide-by-zero."""
    y_true = np.asarray(y_true, dtype=float)
    denom = np.where(np.abs(y_true) < 1e-9, np.nan, y_true)
    return float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1 - ss_res / ss_tot)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": round(mae(y_true, y_pred), 4),
        "rmse": round(rmse(y_true, y_pred), 4),
        "mape": round(mape(y_true, y_pred), 4),
        "r2": round(r2(y_true, y_pred), 4),
    }


# --- Baseline -------------------------------------------------------------


def seasonal_naive_forecast(history: np.ndarray, horizon: int, period: int = 7) -> np.ndarray:
    """Seasonal-naive baseline: tomorrow looks like the same weekday last week.

    `history` is the observed series up to (not including) the forecast window.
    This is the honest bar a "real" model must clear to justify its complexity.
    """
    if len(history) < period:
        raise ValueError("history shorter than one seasonal period")
    preds = np.empty(horizon, dtype=float)
    extended = list(history)
    for i in range(horizon):
        preds[i] = extended[-period]
        extended.append(extended[-period])  # roll the season forward
    return preds


def improvement_vs_baseline(model_metric: float, baseline_metric: float) -> float:
    """Percent reduction in error vs the baseline (positive = better)."""
    if baseline_metric == 0:
        return 0.0
    return round((baseline_metric - model_metric) / baseline_metric * 100, 2)


# --- Promotion gates ------------------------------------------------------

# Declared BEFORE training finishes. A model that fails these does not ship.
PROMOTION_GATES: dict[str, tuple[str, float]] = {
    "rmse_improvement_pct": ("min", 18.0),  # the resume target
    "r2": ("min", 0.70),
}


def assert_promotion_ready(metrics: dict[str, float]) -> list[str]:
    """Return the list of failing gates (empty = ready to promote)."""
    failures: list[str] = []
    for name, (direction, threshold) in PROMOTION_GATES.items():
        if name not in metrics:
            failures.append(f"{name} (missing)")
            continue
        value = metrics[name]
        if direction == "min" and value < threshold:
            failures.append(f"{name}={value} < {threshold}")
        elif direction == "max" and value > threshold:
            failures.append(f"{name}={value} > {threshold}")
    return failures
