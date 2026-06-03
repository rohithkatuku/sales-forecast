"""End-to-end training pipeline.

Run ``python train.py`` to reproduce everything from scratch:

1. Load data (real Kaggle CSV if present in data/raw/, else synthetic).
2. Chronological train/test split (no shuffling).
3. STL decomposition + leak-free feature engineering.
4. Train Linear Regression, Random Forest, XGBoost; fit SARIMA; build a
   seasonal-naive baseline.
5. Evaluate every model one-step-ahead and report improvement over baseline.
6. Save the best model as a self-contained artifact (model + preprocessing
   inputs + metadata) and write all figures + a metrics report.
7. Check promotion gates and exit non-zero if the model is not ship-ready.

The pipeline is deterministic given config.seed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from config import CONFIG, Config
from src import evaluate
from src.data import load_data, train_test_split_time
from src.decomposition import decompose
from src.features import build_feature_frame, feature_columns, fit_seasonal_profile
from src.models import build_regressors, fit_sarima, sarima_forecast
from src import visualize

ARTIFACT_VERSION = "1.0.0"


def _artifact_id(cfg: Config, source: str) -> str:
    key = f"{source}:{cfg.seed}:{cfg.n_days}:{cfg.test_days}:{cfg.lags}:{cfg.rolling_windows}"
    return f"{ARTIFACT_VERSION}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def _importances(name: str, model, feats: list[str]) -> dict[str, float]:
    """Best-effort feature importance for whichever model won."""
    if hasattr(model, "feature_importances_"):
        return dict(zip(feats, (float(v) for v in model.feature_importances_)))
    # Linear Regression lives inside a Pipeline; use absolute scaled coefficients.
    inner = getattr(model, "named_steps", {}).get("model")
    if inner is not None and hasattr(inner, "coef_"):
        return dict(zip(feats, (abs(float(v)) for v in np.ravel(inner.coef_))))
    return {}


def main(cfg: Config = CONFIG) -> int:
    np.random.seed(cfg.seed)
    cfg.ensure_dirs()

    df, source = load_data(cfg)
    print(f"[data] source={source} rows={len(df)} "
          f"range={df[cfg.date_col].iloc[0].date()}..{df[cfg.date_col].iloc[-1].date()}")

    train_df, test_df = train_test_split_time(df, cfg)
    cutoff = test_df[cfg.date_col].iloc[0]

    # --- Decomposition + features (seasonal profile learned on train only) ---
    profile = fit_seasonal_profile(train_df, cfg)
    feat_df = build_feature_frame(df, profile, cfg)
    feats = feature_columns(cfg)

    train_feat = feat_df[feat_df[cfg.date_col] < cutoff]
    test_feat = feat_df[feat_df[cfg.date_col] >= cutoff].reset_index(drop=True)

    X_train, y_train = train_feat[feats], train_feat[cfg.target_col].to_numpy()
    X_test, y_test = test_feat[feats], test_feat[cfg.target_col].to_numpy()
    test_dates = test_feat[cfg.date_col]

    predictions: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    # --- Baseline ---------------------------------------------------------
    history = df[df[cfg.date_col] < cutoff][cfg.target_col].to_numpy()
    base_pred = evaluate.seasonal_naive_forecast(history, len(y_test), cfg.seasonal_period)
    base_metrics = evaluate.compute_metrics(y_test, base_pred)
    predictions["Seasonal-Naive (baseline)"] = base_pred
    rows.append({"model": "Seasonal-Naive (baseline)", **base_metrics, "rmse_improvement_pct": 0.0})
    print(f"[baseline] rmse={base_metrics['rmse']:.2f} mae={base_metrics['mae']:.2f}")

    # --- Feature-based regressors ----------------------------------------
    fitted: dict[str, object] = {}
    for name, model in build_regressors(cfg).items():
        model.fit(X_train, y_train)
        pred = np.asarray(model.predict(X_test), dtype=float)
        m = evaluate.compute_metrics(y_test, pred)
        m["rmse_improvement_pct"] = evaluate.improvement_vs_baseline(
            m["rmse"], base_metrics["rmse"]
        )
        predictions[name] = pred
        fitted[name] = model
        rows.append({"model": name, **m})
        print(f"[model] {name:<18} rmse={m['rmse']:.2f} mae={m['mae']:.2f} "
              f"r2={m['r2']:.3f} impr={m['rmse_improvement_pct']:.1f}%")

    # --- SARIMA (extra, classical TS) ------------------------------------
    try:
        sarima = fit_sarima(train_df.set_index(cfg.date_col)[cfg.target_col], cfg)
        sarima_pred = sarima_forecast(sarima, len(y_test))
        m = evaluate.compute_metrics(y_test, sarima_pred)
        m["rmse_improvement_pct"] = evaluate.improvement_vs_baseline(
            m["rmse"], base_metrics["rmse"]
        )
        predictions["SARIMA"] = sarima_pred
        rows.append({"model": "SARIMA", **m})
        print(f"[model] {'SARIMA':<18} rmse={m['rmse']:.2f} mae={m['mae']:.2f} "
              f"r2={m['r2']:.3f} impr={m['rmse_improvement_pct']:.1f}%")
    except Exception as exc:  # SARIMA can fail to converge on odd data; don't crash the run
        print(f"[warn] SARIMA skipped: {exc}")

    metrics_df = pd.DataFrame(rows)

    # --- Pick the best feature-based model (these are what we serve) -----
    candidates = dict(fitted)
    best_name = min(candidates, key=lambda n: metrics_df.set_index("model").loc[n, "rmse"])
    best_model = candidates[best_name]
    best_metrics = metrics_df.set_index("model").loc[best_name].to_dict()
    print(f"[best] {best_name} (rmse_improvement={best_metrics['rmse_improvement_pct']:.1f}%)")

    # --- Persist artifact -------------------------------------------------
    artifact_id = _artifact_id(cfg, source)
    bundle = {
        "version": ARTIFACT_VERSION,
        "artifact_id": artifact_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_source": source,
        "model_name": best_name,
        "model": best_model,
        "feature_columns": feats,
        "seasonal_profile": profile,
        "seed": cfg.seed,
        "lags": list(cfg.lags),
        "rolling_windows": list(cfg.rolling_windows),
        "seasonal_period": cfg.seasonal_period,
        "metrics": best_metrics,
    }
    artifact_path = cfg.models_dir / "best_model.joblib"
    joblib.dump(bundle, artifact_path)
    print(f"[artifact] saved {artifact_path.name} id={artifact_id}")

    # --- Report -----------------------------------------------------------
    report = {
        "artifact_id": artifact_id,
        "data_source": source,
        "n_rows": int(len(df)),
        "test_days": cfg.test_days,
        "best_model": best_name,
        "baseline_rmse": base_metrics["rmse"],
        "headline_rmse_improvement_pct": best_metrics["rmse_improvement_pct"],
        "models": metrics_df.to_dict(orient="records"),
    }
    cfg.report_path.write_text(json.dumps(report, indent=2))
    print(f"[report] wrote {cfg.report_path.name}")

    # --- Figures ----------------------------------------------------------
    full_decomp = decompose(df.set_index(cfg.date_col)[cfg.target_col], cfg)
    visualize.plot_decomposition(full_decomp, cfg.figures_dir / "decomposition.png")
    visualize.plot_forecasts(test_dates, y_test, predictions, cfg.figures_dir / "forecasts.png")
    visualize.plot_model_comparison(metrics_df, cfg.figures_dir / "model_comparison.png")
    imp = _importances(best_name, best_model, feats)
    if imp:
        visualize.plot_feature_importance(imp, cfg.figures_dir / "feature_importance.png")
    visualize.plotly_interactive_forecast(
        test_dates, y_test, predictions, cfg.figures_dir / "forecast_interactive.html"
    )
    print(f"[figures] saved to {cfg.figures_dir}")

    # --- Promotion gate ---------------------------------------------------
    failures = evaluate.assert_promotion_ready(best_metrics)
    if failures:
        print(f"[GATE] NOT ship-ready: {failures}")
        return 1
    print("[GATE] PASSED — model is ship-ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
