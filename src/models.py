"""Model definitions.

Two families:

* Feature-based regressors (scikit-learn API): Linear Regression and Random
  Forest match the resume bullet; XGBoost is the extra. They all consume the
  shared feature frame and are evaluated one-step-ahead.
* A classical time-series model, SARIMA (statsmodels), as a second extra. It
  forecasts the test horizon directly from the raw series.

All randomness is seeded from `config` for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from config import CONFIG, Config


def build_regressors(
    cfg: Config = CONFIG,
) -> dict[str, Pipeline | RandomForestRegressor | XGBRegressor]:
    """Return the named, untrained feature-based regressors.

    Linear Regression is scaled (coefficients/scale-sensitive); the tree models
    are scale-invariant so they are used raw.
    """
    return {
        "Linear Regression": Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "Random Forest": RandomForestRegressor(random_state=cfg.seed, **cfg.rf_params),
        "XGBoost": XGBRegressor(
            random_state=cfg.seed, objective="reg:squarederror", **cfg.xgb_params
        ),
    }


def fit_sarima(train_series: pd.Series, cfg: Config = CONFIG):
    """Fit SARIMA on the raw daily series. Returns the fitted results object."""
    model = SARIMAX(
        train_series,
        order=cfg.sarima_order,
        seasonal_order=cfg.sarima_seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def sarima_forecast(fitted, horizon: int) -> np.ndarray:
    """Forecast `horizon` steps ahead from a fitted SARIMA results object."""
    return np.asarray(fitted.forecast(steps=horizon), dtype=float)
