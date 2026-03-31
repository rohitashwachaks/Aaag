"""
Facebook Prophet forecaster with volcanic regressors.

Prophet handles:
  - Trend changepoints (eruption-onset inflections)
  - Yearly + weekly seasonality
  - Exogenous regressors: SO2, tilt, GPS, seismic energy
  - Manual eruption-period holidays / special events
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parents[2] / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class ProphetForecaster:
    """
    Prophet-based volcanic activity forecaster.

    Primary target: daily earthquake count (or SO2 flux, configurable).
    Regressors: tilt velocity, SO2 zscore, GPS uplift velocity, composite anomaly.
    """

    REGRESSORS = [
        "tilt_velocity",
        "so2_zscore",
        "gps_up_velocity",
        "composite_anomaly",
        "eq_energy_zscore",
    ]

    def __init__(
        self,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        seasonality_mode: str = "multiplicative",
    ):
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.seasonality_mode = seasonality_mode
        self.model = None
        self.target_col: str = "eq_count"
        self.active_regressors: list[str] = []

    def _make_eruption_holidays(self) -> pd.DataFrame:
        """Build Prophet-compatible holidays DataFrame from eruption catalog."""
        import yaml
        cfg_path = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)

        rows = []
        for ev in cfg.get("eruption_catalog", {}).get("events", []):
            rows.append({
                "holiday": "eruption",
                "ds": pd.Timestamp(ev["start"]),
                "lower_window": -14,
                "upper_window": (pd.Timestamp(ev["end"]) - pd.Timestamp(ev["start"])).days,
            })
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["holiday", "ds", "lower_window", "upper_window"])

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "eq_count",
        regressors: Optional[list[str]] = None,
    ) -> "ProphetForecaster":
        try:
            from prophet import Prophet
        except ImportError:
            raise ImportError("prophet is not installed. Run: pip install prophet")

        self.target_col = target_col

        # Build Prophet's required ds/y format
        pdf = pd.DataFrame()
        pdf["ds"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        pdf["y"] = df[target_col].astype(float)

        # Determine which regressors are available in the DataFrame
        available = [r for r in (regressors or self.REGRESSORS) if r in df.columns]
        self.active_regressors = available

        for col in available:
            pdf[col] = df[col].astype(float).fillna(0)

        holidays = self._make_eruption_holidays()

        logger.info("Fitting Prophet — target=%s, regressors=%s", target_col, available)
        m = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=holidays if not holidays.empty else None,
        )

        for col in available:
            m.add_regressor(col)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(pdf)

        self.model = m
        self._train_df = pdf
        logger.info("Prophet fit complete")
        return self

    def forecast(
        self,
        steps: int = 7,
        future_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Forecast `steps` days.
        If future_df is supplied, it must contain the regressor columns.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        if future_df is not None:
            fut = pd.DataFrame()
            fut["ds"] = pd.to_datetime(future_df["date"]).dt.tz_localize(None)
            for col in self.active_regressors:
                fut[col] = future_df[col].astype(float).fillna(0) if col in future_df else 0.0
        else:
            fut = self.model.make_future_dataframe(periods=steps, freq="D")
            for col in self.active_regressors:
                # Carry-forward last known value
                last_val = self._train_df[col].iloc[-1]
                fut[col] = last_val

        pred = self.model.predict(fut)
        forecast_part = pred.tail(steps) if future_df is None else pred

        result = pd.DataFrame(
            {
                "date": pd.to_datetime(forecast_part["ds"]).dt.tz_localize("UTC"),
                "forecast": np.maximum(forecast_part["yhat"].values, 0),
                "lower_ci": np.maximum(forecast_part["yhat_lower"].values, 0),
                "upper_ci": np.maximum(forecast_part["yhat_upper"].values, 0),
                "trend": forecast_part["trend"].values,
                "model": "Prophet",
            }
        )
        return result

    def plot_components(self, forecast_df: pd.DataFrame):
        """Return matplotlib figure of Prophet components."""
        if self.model is None:
            return None
        import matplotlib.pyplot as plt
        pred = pd.DataFrame()
        pred["ds"] = pd.to_datetime(forecast_df["date"]).dt.tz_localize(None)
        pred["yhat"] = forecast_df["forecast"]
        pred["yhat_lower"] = forecast_df["lower_ci"]
        pred["yhat_upper"] = forecast_df["upper_ci"]
        return self.model.plot_components(pred)

    def get_changepoints(self) -> pd.DataFrame:
        """Return detected trend changepoints."""
        if self.model is None:
            return pd.DataFrame()
        cp_dates = self.model.changepoints
        deltas = self.model.params["delta"].flatten()[:len(cp_dates)]
        return pd.DataFrame({"date": cp_dates, "delta": deltas}).sort_values("date")

    def save(self, path: Optional[Path] = None):
        path = path or (MODEL_DIR / "prophet_model.pkl")
        joblib.dump({
            "model": self.model,
            "target_col": self.target_col,
            "active_regressors": self.active_regressors,
            "train_df": self._train_df,
        }, path)
        logger.info("Prophet model saved → %s", path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ProphetForecaster":
        path = path or (MODEL_DIR / "prophet_model.pkl")
        data = joblib.load(path)
        obj = cls()
        obj.model = data["model"]
        obj.target_col = data["target_col"]
        obj.active_regressors = data["active_regressors"]
        obj._train_df = data["train_df"]
        return obj
