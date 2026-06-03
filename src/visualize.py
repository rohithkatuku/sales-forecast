"""Stakeholder-facing visualizations.

Matplotlib charts (the resume bullet) are saved as PNGs; an interactive Plotly
forecast (the extra) is saved as a standalone HTML. All functions take explicit
arrays/paths and never read globals, so they are easy to test and reuse.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render to files, never pop a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.decomposition import Decomposition

plt.rcParams.update({"figure.autolayout": True, "axes.grid": True, "grid.alpha": 0.3})


def plot_decomposition(decomp: Decomposition, path: Path) -> Path:
    """Observed / trend / seasonal / residual stacked panels."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    panels = [
        ("Observed sales", decomp.observed, "#1f3b73"),
        (f"Trend (strength={decomp.trend_strength:.2f})", decomp.trend, "#c0392b"),
        (f"Seasonal (strength={decomp.seasonal_strength:.2f})", decomp.seasonal, "#27ae60"),
        ("Residual", decomp.resid, "#7f8c8d"),
    ]
    for ax, (title, series, color) in zip(axes, panels):
        ax.plot(series.index, series.to_numpy(), color=color, linewidth=1.1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axes[-1].set_xlabel("Date")
    fig.suptitle("Time-Series Decomposition of Daily Sales", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_forecasts(
    dates: pd.Series,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    path: Path,
) -> Path:
    """Actual vs. each model's predictions over the test horizon."""
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(dates, y_true, label="Actual", color="black", linewidth=2.2, zorder=5)
    for name, preds in predictions.items():
        ax.plot(dates, preds, label=name, linewidth=1.3, alpha=0.85)
    ax.set_title("Sales Forecast vs. Actual (held-out test horizon)", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily sales")
    ax.legend(loc="upper left", ncol=2)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> Path:
    """Grouped bars: RMSE and MAE per model (lower is better)."""
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(metrics))
    width = 0.38
    ax.bar(x - width / 2, metrics["rmse"], width, label="RMSE", color="#2980b9")
    ax.bar(x + width / 2, metrics["mae"], width, label="MAE", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["model"], rotation=15, ha="right")
    ax.set_ylabel("Error (lower is better)")
    ax.set_title("Model Comparison vs. Baseline", fontweight="bold")
    ax.legend()
    for i, (rmse_v, mae_v) in enumerate(zip(metrics["rmse"], metrics["mae"])):
        ax.text(i - width / 2, rmse_v, f"{rmse_v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, mae_v, f"{mae_v:.0f}", ha="center", va="bottom", fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_feature_importance(
    importances: dict[str, float], path: Path, top_n: int = 15
) -> Path:
    """Horizontal bar chart of the most influential features for the best model."""
    items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    names = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(names, values, color="#16a085")
    ax.set_title("Top Feature Importances (best model)", fontweight="bold")
    ax.set_xlabel("Importance")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plotly_interactive_forecast(
    dates: pd.Series,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    path: Path,
) -> Path:
    """Interactive HTML forecast chart stakeholders can zoom/hover (extra)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates, y=y_true, name="Actual", mode="lines",
            line=dict(color="black", width=3),
        )
    )
    for name, preds in predictions.items():
        fig.add_trace(go.Scatter(x=dates, y=preds, name=name, mode="lines"))
    fig.update_layout(
        title="Interactive Sales Forecast vs. Actual",
        xaxis_title="Date",
        yaxis_title="Daily sales",
        hovermode="x unified",
        template="plotly_white",
    )
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path
