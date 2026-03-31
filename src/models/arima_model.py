"""
SARIMA / ARIMAX forecaster for Kilauea volcanic activity.

Uses statsmodels SARIMAX with:
  - Seismicity count as primary series
  - SO2, tilt, GPS as exogenous variables (ARIMAX mode)
  - Automated order selection via AIC grid search
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parents[2] / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class ARIMAForecaster:
    """
    Seasonal ARIMAX model for volcanic activity time series.

    Target: daily earthquake count (proxy for volcanic unrest)
    Exogenous: SO2 flux, tilt rate, GPS uplift velocity
    """

    DEFAULT_ORDER = (2, 1, 2)
    DEFAULT_SEASONAL = (1, 1, 1, 7)   # weekly seasonality

    def __init__(self, order: tuple = None, seasonal_order: tuple = None):
        self.order = order or self.DEFAULT_ORDER
        self.seasonal_order = seasonal_order or self.DEFAULT_SEASONAL
        self.model: Optional[SARIMAX] = None
        self.result = None
        self.exog_cols: list[str] = []
        self.target_col: str = "eq_count"

    # ------------------------------------------------------------------
    # Stationarity checks
    # ------------------------------------------------------------------

    def check_stationarity(self, series: pd.Series) -> dict:
        """ADF + KPSS stationarity tests."""
        result = {}
        try:
            adf = adfuller(series.dropna(), autolag="AIC")
            result["adf_statistic"] = adf[0]
            result["adf_pvalue"] = adf[1]
            result["adf_stationary"] = adf[1] < 0.05
        except Exception:
            result["adf_stationary"] = None

        try:
            kpss_stat, kpss_pval, _, _ = kpss(series.dropna(), regression="c", nlags="auto")
            result["kpss_statistic"] = kpss_stat
            result["kpss_pvalue"] = kpss_pval
            result["kpss_stationary"] = kpss_pval > 0.05
        except Exception:
            result["kpss_stationary"] = None

        return result

    def auto_select_order(self, series: pd.Series, exog=None) -> tuple[tuple, tuple]:
        """
        Simple AIC-based grid search over p, d, q ∈ {0..2}.
        Returns (order, seasonal_order).
        """
        best_aic = np.inf
        best_order = self.DEFAULT_ORDER
        best_seasonal = (0, 0, 0, 0)

        for p in range(3):
            for d in range(2):
                for q in range(3):
                    try:
                        m = SARIMAX(
                            series,
                            exog=exog,
                            order=(p, d, q),
                            seasonal_order=(0, 0, 0, 0),
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        )
                        r = m.fit(disp=False, maxiter=50)
                        if r.aic < best_aic:
                            best_aic = r.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue

        logger.info("Auto-selected ARIMA order: %s (AIC=%.2f)", best_order, best_aic)
        return best_order, best_seasonal

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "eq_count",
        exog_cols: Optional[list[str]] = None,
        auto_order: bool = False,
    ) -> "ARIMAForecaster":
        self.target_col = target_col
        self.exog_cols = exog_cols or []

        series = df[target_col].astype(float)
        exog = df[self.exog_cols].astype(float) if self.exog_cols else None

        stat = self.check_stationarity(series)
        logger.info("Stationarity ADF p=%.4f, KPSS p=%.4f",
                    stat.get("adf_pvalue", -1), stat.get("kpss_pvalue", -1))

        if auto_order:
            self.order, self.seasonal_order = self.auto_select_order(series, exog)

        logger.info("Fitting SARIMAX%s×%s", self.order, self.seasonal_order)
        self.model = SARIMAX(
            series,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result = self.model.fit(disp=False, maxiter=200)
        logger.info("SARIMAX fit complete — AIC=%.2f  BIC=%.2f",
                    self.result.aic, self.result.bic)
        return self

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------

    def forecast(
        self,
        steps: int = 7,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Forecast `steps` days ahead.
        Returns DataFrame with columns: forecast, lower_ci, upper_ci, model.
        """
        if self.result is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        exog_fut = exog_future[self.exog_cols].astype(float) if (exog_future is not None and self.exog_cols) else None

        pred = self.result.get_forecast(steps=steps, exog=exog_fut)
        ci = pred.conf_int(alpha=0.05)

        # Use the last date from the training data as reference
        last_date = self.result.model.data.dates[-1] if hasattr(self.result.model.data, "dates") else pd.Timestamp.now()
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq="D", tz="UTC")

        return pd.DataFrame(
            {
                "date": future_dates,
                "forecast": np.maximum(pred.predicted_mean.values, 0),
                "lower_ci": np.maximum(ci.iloc[:, 0].values, 0),
                "upper_ci": np.maximum(ci.iloc[:, 1].values, 0),
                "model": "ARIMA",
            }
        )

    def fitted_values(self) -> pd.Series:
        if self.result is None:
            return pd.Series(dtype=float)
        return self.result.fittedvalues

    def residuals(self) -> pd.Series:
        if self.result is None:
            return pd.Series(dtype=float)
        return self.result.resid

    def summary(self) -> str:
        if self.result is None:
            return "Model not fitted."
        return str(self.result.summary())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None):
        path = path or (MODEL_DIR / "arima_model.pkl")
        joblib.dump({"result": self.result, "order": self.order,
                     "seasonal_order": self.seasonal_order,
                     "exog_cols": self.exog_cols, "target_col": self.target_col}, path)
        logger.info("ARIMA model saved → %s", path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ARIMAForecaster":
        path = path or (MODEL_DIR / "arima_model.pkl")
        data = joblib.load(path)
        obj = cls(order=data["order"], seasonal_order=data["seasonal_order"])
        obj.result = data["result"]
        obj.exog_cols = data["exog_cols"]
        obj.target_col = data["target_col"]
        return obj
