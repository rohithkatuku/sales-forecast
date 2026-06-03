"""Time-series decomposition (the core resume bullet).

Splits the daily sales series into trend, seasonal, and residual components
using STL (Seasonal-Trend decomposition using LOESS). The components are both:

* a diagnostic the README/figures use to explain the series to stakeholders, and
* a source of leak-free features (a decomposition fit only on history) that the
  regression models consume.

Leakage note: STL here is fit on the *full provided series*. When used for
features in `features.py` we fit it on the training window only and never on the
test window, so no future information reaches the models.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.seasonal import STL

from config import CONFIG, Config


@dataclass(frozen=True)
class Decomposition:
    trend: pd.Series
    seasonal: pd.Series
    resid: pd.Series
    observed: pd.Series

    @property
    def seasonal_strength(self) -> float:
        """Fraction of variance explained by the seasonal component (0..1).

        A standard Hyndman-style strength measure: how much removing the
        seasonal term reduces residual variance.
        """
        var_resid = self.resid.var()
        var_detrended = (self.seasonal + self.resid).var()
        if var_detrended == 0:
            return 0.0
        return float(max(0.0, 1.0 - var_resid / var_detrended))

    @property
    def trend_strength(self) -> float:
        var_resid = self.resid.var()
        var_detrended = (self.trend + self.resid).var()
        if var_detrended == 0:
            return 0.0
        return float(max(0.0, 1.0 - var_resid / var_detrended))


def decompose(series: pd.Series, cfg: Config = CONFIG) -> Decomposition:
    """Run STL on a sales `series` indexed by date.

    `series` must be a clean daily series (the data contract guarantees this).
    """
    stl = STL(series, period=cfg.seasonal_period, robust=True)
    result = stl.fit()
    return Decomposition(
        trend=result.trend,
        seasonal=result.seasonal,
        resid=result.resid,
        observed=series,
    )
