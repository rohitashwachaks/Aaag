"""
Model training pipeline for Kilauea eruption forecasting.

Usage:
    python scripts/train_models.py [--days 730] [--forecast 7] [--no-lstm]
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd
import numpy as np

from src.data.preprocessors import DataPreprocessor
from src.models import ARIMAForecaster, ProphetForecaster, LSTMForecaster, EnsembleForecaster

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def parse_args():
    p = argparse.ArgumentParser(description="Train Kilauea eruption forecasting models")
    p.add_argument("--days", type=int, default=730, help="Training history in days")
    p.add_argument("--forecast", type=int, default=7, help="Forecast horizon in days")
    p.add_argument("--no-lstm", action="store_true", help="Skip LSTM training (faster)")
    p.add_argument("--no-arima", action="store_true", help="Skip ARIMA fitting")
    p.add_argument("--no-prophet", action="store_true", help="Skip Prophet fitting")
    p.add_argument("--epochs", type=int, default=50, help="LSTM max training epochs")
    p.add_argument("--auto-order", action="store_true", help="Auto-select ARIMA order (slow)")
    return p.parse_args()


def main():
    args = parse_args()

    end = datetime.utcnow()
    start = end - timedelta(days=args.days)

    # ── 1. Build feature dataset ──────────────────────────────────────────
    logger.info("Building feature dataset (%d days of history)…", args.days)
    proc = DataPreprocessor()
    df = proc.build_dataset(start, end, fit_scaler=True, save_parquet=True)

    if df.empty:
        logger.error("Empty dataset — cannot train models.")
        return 1

    logger.info("Dataset: %d rows × %d features", len(df), df.shape[1])
    logger.info("Eruption rate: %.1f%%", (df.get("is_erupting", pd.Series([0])) == 1).mean() * 100)

    results = {}

    # ── 2. ARIMA ──────────────────────────────────────────────────────────
    if not args.no_arima:
        logger.info("Training ARIMA/SARIMA…")
        arima = ARIMAForecaster()
        exog_cols = [c for c in ["so2_zscore", "tilt_velocity", "gps_up_velocity"] if c in df.columns]
        arima.fit(df, target_col="eq_count", exog_cols=exog_cols, auto_order=args.auto_order)
        arima.save()
        fc_arima = arima.forecast(steps=args.forecast)
        logger.info("ARIMA forecast (next %d days):\n%s", args.forecast, fc_arima[["date", "forecast"]].to_string(index=False))
        results["arima"] = arima
    else:
        results["arima"] = None

    # ── 3. Prophet ───────────────────────────────────────────────────────
    if not args.no_prophet:
        logger.info("Training Prophet…")
        prophet = ProphetForecaster()
        prophet.fit(df, target_col="eq_count")
        prophet.save()
        fc_prophet = prophet.forecast(steps=args.forecast)
        logger.info("Prophet forecast (next %d days):\n%s", args.forecast, fc_prophet[["date", "forecast"]].to_string(index=False))
        results["prophet"] = prophet

        # Changepoints
        cp = prophet.get_changepoints()
        if not cp.empty:
            top_cp = cp.nlargest(5, "delta")
            logger.info("Top 5 Prophet changepoints:\n%s", top_cp.to_string(index=False))
    else:
        results["prophet"] = None

    # ── 4. LSTM ───────────────────────────────────────────────────────────
    if not args.no_lstm:
        if len(df) < 60:
            logger.warning("Insufficient data for LSTM (need ≥60 rows, have %d). Skipping.", len(df))
            results["lstm"] = None
        else:
            logger.info("Training LSTM (epochs=%d)…", args.epochs)
            lstm = LSTMForecaster(
                seq_len=min(30, len(df) - 10),
                epochs=args.epochs,
                hidden_units=[64, 32],
            )
            lstm.fit(df, target_col="eruption_label")
            lstm.save()

            hist = lstm.get_training_history()
            if not hist.empty:
                best_auc = hist.get("val_auc", pd.Series([0])).max()
                best_loss = hist.get("val_loss", pd.Series([999])).min()
                logger.info("LSTM best val_auc=%.4f, val_loss=%.4f", best_auc, best_loss)

            results["lstm"] = lstm
    else:
        results["lstm"] = None

    # ── 5. Ensemble ───────────────────────────────────────────────────────
    logger.info("Building ensemble…")
    ensemble = EnsembleForecaster(
        arima=results.get("arima"),
        prophet=results.get("prophet"),
        lstm=results.get("lstm"),
    )
    fc_ensemble = ensemble.forecast(df, steps=args.forecast)

    logger.info("\n%s\n", "=" * 60)
    logger.info("ENSEMBLE FORECAST — %d-day outlook", args.forecast)
    logger.info("%s", "=" * 60)

    display_cols = ["date", "eruption_probability", "alert_level"]
    display_cols = [c for c in display_cols if c in fc_ensemble.columns]
    for _, row in fc_ensemble[display_cols].iterrows():
        date_str = row["date"].strftime("%Y-%m-%d")
        prob = row.get("eruption_probability", 0)
        level = row.get("alert_level", "—")
        bar = "█" * int(prob * 20)
        logger.info("  %s  %5.1f%%  [%-20s]  %s", date_str, prob * 100, bar, level)

    # Save forecast
    out = Path(__file__).parents[1] / "data" / "processed" / "latest_forecast.parquet"
    fc_ensemble.to_parquet(out, index=False)
    logger.info("\nForecast saved → %s", out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
