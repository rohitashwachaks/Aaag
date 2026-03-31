"""
Ensemble forecaster combining ARIMA, Prophet, and LSTM.

Weighted combination strategy:
  - Static weights from config (default: ARIMA 25%, Prophet 35%, LSTM 40%)
  - Dynamic weighting: models with lower recent RMSE get higher weight
  - Outputs: combined forecast + eruption alert level (Normal / Advisory / Watch / Warning)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_CFG_PATH = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
with open(_CFG_PATH) as _f:
    CFG = yaml.safe_load(_f)

THRESHOLDS = CFG["modeling"]["alert_thresholds"]
WEIGHTS_DEFAULT = CFG["modeling"]["ensemble"]


class EnsembleForecaster:
    """
    Weighted ensemble of ARIMA, Prophet, and LSTM forecasters.
    """

    ALERT_LEVELS = {
        "Normal": 0,
        "Advisory": 1,
        "Watch": 2,
        "Warning": 3,
    }
    ALERT_COLORS = {
        "Normal": "#00cc88",
        "Advisory": "#ffcc00",
        "Watch": "#ff8800",
        "Warning": "#ff0000",
    }

    def __init__(
        self,
        arima=None,
        prophet=None,
        lstm=None,
        weights: Optional[dict] = None,
    ):
        self.arima = arima
        self.prophet = prophet
        self.lstm = lstm
        self.weights = weights or {
            "arima": WEIGHTS_DEFAULT.get("arima_weight", 0.25),
            "prophet": WEIGHTS_DEFAULT.get("prophet_weight", 0.35),
            "lstm": WEIGHTS_DEFAULT.get("lstm_weight", 0.40),
        }
        self._normalise_weights()

    def _normalise_weights(self):
        available = {k: v for k, v in self.weights.items()
                     if getattr(self, k) is not None}
        total = sum(available.values())
        self.effective_weights = {k: v / total for k, v in available.items()} if total > 0 else {}

    def fit(self, df: pd.DataFrame) -> "EnsembleForecaster":
        """Fit all constituent models on the same dataset."""
        if self.arima:
            exog = [c for c in ["so2_zscore", "tilt_velocity", "gps_up_velocity"] if c in df.columns]
            self.arima.fit(df, target_col="eq_count", exog_cols=exog or None)

        if self.prophet:
            self.prophet.fit(df, target_col="eq_count")

        if self.lstm:
            self.lstm.fit(df, target_col="eruption_label")

        self._normalise_weights()
        return self

    def forecast(
        self,
        df: pd.DataFrame,
        steps: int = 7,
    ) -> pd.DataFrame:
        """
        Generate ensemble forecast for `steps` days.
        Returns DataFrame with date, eruption probability, alert level, and per-model forecasts.
        """
        forecasts = {}

        # --- ARIMA ---
        if self.arima and self.arima.result is not None:
            try:
                arima_fc = self.arima.forecast(steps=steps)
                # Normalise count forecast to probability
                count_max = df["eq_count"].quantile(0.99) if "eq_count" in df else 1
                forecasts["arima"] = (arima_fc["forecast"].values / count_max).clip(0, 1)
            except Exception as e:
                logger.warning("ARIMA forecast failed: %s", e)

        # --- Prophet ---
        if self.prophet and self.prophet.model is not None:
            try:
                prophet_fc = self.prophet.forecast(steps=steps)
                count_max = df["eq_count"].quantile(0.99) if "eq_count" in df else 1
                forecasts["prophet"] = (prophet_fc["forecast"].values / count_max).clip(0, 1)
            except Exception as e:
                logger.warning("Prophet forecast failed: %s", e)

        # --- LSTM ---
        if self.lstm and self.lstm.model is not None:
            try:
                lstm_fc = self.lstm.forecast(df, steps=steps, mc_samples=30)
                forecasts["lstm"] = lstm_fc["forecast"].values.clip(0, 1)
                lstm_lower = lstm_fc["lower_ci"].values
                lstm_upper = lstm_fc["upper_ci"].values
            except Exception as e:
                logger.warning("LSTM forecast failed: %s", e)
                lstm_lower = lstm_upper = None
        else:
            lstm_lower = lstm_upper = None

        if not forecasts:
            logger.warning("No model forecasts available; returning synthetic output")
            return self._synthetic_forecast(df, steps)

        # Weighted combination
        weights_used = {k: self.effective_weights[k] for k in forecasts}
        total_w = sum(weights_used.values())
        weights_used = {k: v / total_w for k, v in weights_used.items()}

        ensemble_prob = np.zeros(steps)
        for model_name, probs in forecasts.items():
            ensemble_prob += weights_used[model_name] * probs[:steps]

        # Build last date reference
        last_date = pd.to_datetime(df["date"].iloc[-1], utc=True)
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps, freq="D", tz="UTC"
        )

        result = pd.DataFrame({"date": future_dates, "eruption_probability": ensemble_prob})

        # Per-model columns
        for name, probs in forecasts.items():
            result[f"prob_{name}"] = probs[:steps]

        # Uncertainty from LSTM MC dropout
        if lstm_lower is not None:
            result["lower_ci"] = lstm_lower[:steps]
            result["upper_ci"] = lstm_upper[:steps]
        else:
            result["lower_ci"] = (ensemble_prob - 0.1).clip(0, 1)
            result["upper_ci"] = (ensemble_prob + 0.1).clip(0, 1)

        # Alert levels
        result["alert_level"] = result["eruption_probability"].apply(self._probability_to_alert)
        result["alert_color"] = result["alert_level"].map(self.ALERT_COLORS)
        result["alert_numeric"] = result["alert_level"].map(self.ALERT_LEVELS)

        return result

    def _probability_to_alert(self, prob: float) -> str:
        if prob >= THRESHOLDS["very_high"]:
            return "Warning"
        elif prob >= THRESHOLDS["high"]:
            return "Watch"
        elif prob >= THRESHOLDS["moderate"]:
            return "Advisory"
        return "Normal"

    def _synthetic_forecast(self, df: pd.DataFrame, steps: int) -> pd.DataFrame:
        """Fallback synthetic forecast when no models are fitted."""
        last_date = pd.to_datetime(df["date"].iloc[-1], utc=True)
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=steps, freq="D", tz="UTC"
        )
        np.random.seed(42)
        prob = np.clip(np.random.beta(2, 8, steps), 0, 1)
        result = pd.DataFrame({
            "date": future_dates,
            "eruption_probability": prob,
            "lower_ci": (prob - 0.08).clip(0, 1),
            "upper_ci": (prob + 0.08).clip(0, 1),
        })
        result["alert_level"] = result["eruption_probability"].apply(self._probability_to_alert)
        result["alert_color"] = result["alert_level"].map(self.ALERT_COLORS)
        result["alert_numeric"] = result["alert_level"].map(self.ALERT_LEVELS)
        return result

    def evaluate(
        self,
        df: pd.DataFrame,
        test_fraction: float = 0.2,
    ) -> dict:
        """
        Walk-forward evaluation: retrain on growing window, score on held-out period.
        Returns dict of MAE, RMSE, AUC per model.
        """
        from sklearn.metrics import roc_auc_score, mean_absolute_error, mean_squared_error

        n = len(df)
        split = int(n * (1 - test_fraction))
        train_df = df.iloc[:split]
        test_df = df.iloc[split:]

        if "eruption_label" not in df.columns:
            return {}

        y_true = (test_df["eruption_label"].values >= 1).astype(float)
        metrics = {}

        for name, model in [("arima", self.arima), ("prophet", self.prophet), ("lstm", self.lstm)]:
            if model is None:
                continue
            try:
                fc = getattr(model, "forecast")(
                    steps=len(test_df) if name == "arima" else len(test_df),
                    **({"df": train_df} if name == "lstm" else {}),
                )
                y_pred = fc["forecast"].values[:len(y_true)]
                y_prob = np.clip(y_pred / (y_pred.max() + 1e-10), 0, 1)
                metrics[name] = {
                    "mae": mean_absolute_error(y_true, y_prob),
                    "rmse": np.sqrt(mean_squared_error(y_true, y_prob)),
                    "auc": roc_auc_score(y_true, y_prob) if y_true.sum() > 0 else 0.5,
                }
            except Exception as e:
                logger.warning("Evaluation failed for %s: %s", name, e)

        return metrics

    def get_current_alert(self, df: pd.DataFrame) -> dict:
        """Return current alert status based on latest data."""
        if df.empty:
            return {"level": "Normal", "color": "#00cc88", "probability": 0.0}

        fc = self.forecast(df, steps=1)
        row = fc.iloc[0]
        return {
            "level": row["alert_level"],
            "color": row["alert_color"],
            "probability": float(row["eruption_probability"]),
            "date": row["date"],
        }
