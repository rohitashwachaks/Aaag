"""
Data preprocessing and feature assembly pipeline for Kilauea monitoring.

Combines seismicity, tilt, SO2, and GPS into a unified daily feature matrix
ready for time series modeling.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
import yaml

from .fetchers import SeismicityFetcher, TiltFetcher, SO2Fetcher, GPSFetcher, EruptionCatalog

logger = logging.getLogger(__name__)

_CFG_PATH = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
with open(_CFG_PATH) as _f:
    CFG = yaml.safe_load(_f)

SCALER_PATH = Path(__file__).parents[2] / "data" / "processed" / "scaler.pkl"
SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)


class DataPreprocessor:
    """
    Orchestrates data fetching, merging, feature engineering,
    and normalization into a model-ready dataset.
    """

    FEATURE_WINDOWS = CFG["modeling"]["feature_windows"]

    def __init__(self):
        self.seismicity = SeismicityFetcher()
        self.tilt = TiltFetcher()
        self.so2 = SO2Fetcher()
        self.gps = GPSFetcher()
        self.catalog = EruptionCatalog()
        self.scaler: Optional[RobustScaler] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_dataset(
        self,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
        fit_scaler: bool = True,
        save_parquet: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch all sources, merge, engineer features, and normalise.
        Returns a single daily-indexed DataFrame.
        """
        if end_date is None:
            end_date = datetime.utcnow()

        logger.info("Building dataset %s → %s", start_date, end_date)

        # 1. Fetch raw data
        df_eq = self.seismicity.fetch(start_date, end_date)
        df_tilt = self.tilt.fetch(start_date, end_date)
        df_so2 = self.so2.fetch(start_date, end_date)
        df_gps = self.gps.fetch(start_date, end_date)
        df_labels = self.catalog.get_labels(start_date, end_date)

        # 2. Align on common date index
        df = self._merge_sources(df_eq, df_tilt, df_so2, df_gps, df_labels, start_date, end_date)

        # 3. Feature engineering
        df = self._engineer_features(df)

        # 4. Impute missing values
        df = self._impute(df)

        # 5. Scale features
        df = self._scale(df, fit=fit_scaler)

        # 6. Persist
        if save_parquet:
            out = Path(__file__).parents[2] / "data" / "processed" / "kilauea_features.parquet"
            df.to_parquet(out, index=False)
            logger.info("Saved dataset → %s (%d rows, %d cols)", out, len(df), df.shape[1])

        return df

    def load_cached(self) -> Optional[pd.DataFrame]:
        path = Path(__file__).parents[2] / "data" / "processed" / "kilauea_features.parquet"
        if path.exists():
            return pd.read_parquet(path)
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _merge_sources(self, df_eq, df_tilt, df_so2, df_gps, df_labels, start_date, end_date) -> pd.DataFrame:
        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        base = pd.DataFrame({"date": dates})

        def _normalize_date(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
            df = df.copy()
            df[col] = pd.to_datetime(df[col], utc=True).dt.floor("D")
            return df

        dfs = {
            "eq": _normalize_date(df_eq) if not df_eq.empty else pd.DataFrame({"date": dates}),
            "tilt": _normalize_date(df_tilt) if not df_tilt.empty else pd.DataFrame({"date": dates}),
            "so2": _normalize_date(df_so2) if not df_so2.empty else pd.DataFrame({"date": dates}),
            "gps": _normalize_date(df_gps) if not df_gps.empty else pd.DataFrame({"date": dates}),
            "label": _normalize_date(df_labels),
        }

        merged = base.copy()
        for name, df in dfs.items():
            # Drop is_synthetic column if present to avoid confusion
            df = df.drop(columns=["is_synthetic"], errors="ignore")
            merged = merged.merge(df, on="date", how="left")

        return merged

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values("date").reset_index(drop=True)

        # ---- Seismicity features ----
        if "eq_count" in df.columns:
            for w in self.FEATURE_WINDOWS:
                df[f"eq_count_roll{w}d"] = df["eq_count"].rolling(w, min_periods=1).mean()
                df[f"eq_mag_max_roll{w}d"] = df["eq_mag_max"].rolling(w, min_periods=1).max()
                df[f"eq_energy_roll{w}d"] = df["eq_energy_j"].rolling(w, min_periods=1).sum()

            # b-value proxy: rate of small vs large earthquakes
            df["eq_b_proxy"] = df["eq_count"] / (df["eq_mag_max"].clip(lower=0.01))

            # Seismic energy anomaly
            df["eq_energy_zscore"] = (
                (df["eq_energy_j"] - df["eq_energy_j"].rolling(30, min_periods=1).mean())
                / (df["eq_energy_j"].rolling(30, min_periods=1).std() + 1e-10)
            )

        # ---- Tilt features ----
        if "tilt_mean_urad" in df.columns:
            df["tilt_velocity"] = df["tilt_mean_urad"].diff()  # rate of change
            df["tilt_acceleration"] = df["tilt_velocity"].diff()
            for w in self.FEATURE_WINDOWS:
                df[f"tilt_roll{w}d"] = df["tilt_mean_urad"].rolling(w, min_periods=1).mean()
            df["tilt_cumulative"] = df["tilt_mean_urad"].cumsum()
            df["tilt_anomaly"] = (
                (df["tilt_mean_urad"] - df["tilt_mean_urad"].rolling(30, min_periods=1).mean())
                / (df["tilt_mean_urad"].rolling(30, min_periods=1).std() + 1e-10)
            )

        # ---- SO2 features ----
        if "so2_flux_td" in df.columns:
            df["so2_velocity"] = df["so2_log"].diff()
            for w in self.FEATURE_WINDOWS:
                df[f"so2_roll{w}d"] = df["so2_flux_td"].rolling(w, min_periods=1).mean()
            df["so2_zscore"] = (
                (df["so2_flux_td"] - df["so2_flux_td"].rolling(30, min_periods=1).mean())
                / (df["so2_flux_td"].rolling(30, min_periods=1).std() + 1e-10)
            )

        # ---- GPS features ----
        if "gps_up_mm" in df.columns:
            df["gps_up_velocity"] = df["gps_up_mm"].diff()          # mm/day uplift rate
            df["gps_up_acceleration"] = df["gps_up_velocity"].diff()
            for w in self.FEATURE_WINDOWS:
                df[f"gps_up_roll{w}d"] = df["gps_up_mm"].rolling(w, min_periods=1).mean()
            df["gps_volume_proxy"] = df["gps_horizontal_mm"] * df["gps_up_mm"].abs()

        # ---- Multi-parameter anomaly score ----
        anomaly_cols = []
        for col in ["eq_energy_zscore", "tilt_anomaly", "so2_zscore"]:
            if col in df.columns:
                anomaly_cols.append(df[col].fillna(0).clip(-5, 5))

        if anomaly_cols:
            df["composite_anomaly"] = np.mean(anomaly_cols, axis=0)

        # ---- Calendar features ----
        df["day_of_year"] = pd.to_datetime(df["date"]).dt.dayofyear
        df["month"] = pd.to_datetime(df["date"]).dt.month
        df["year"] = pd.to_datetime(df["date"]).dt.year
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

        return df

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill then backward-fill numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        df[numeric_cols] = df[numeric_cols].ffill().bfill().fillna(0)
        return df

    def _scale(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numeric features using RobustScaler (robust to outliers)."""
        exclude = {
            "date", "is_erupting", "is_precursor", "eruption_label",
            "days_to_eruption", "year", "month", "day_of_year",
        }
        scale_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]

        if fit:
            self.scaler = RobustScaler()
            df[scale_cols] = self.scaler.fit_transform(df[scale_cols])
            joblib.dump(self.scaler, SCALER_PATH)
        else:
            if self.scaler is None and SCALER_PATH.exists():
                self.scaler = joblib.load(SCALER_PATH)
            if self.scaler:
                df[scale_cols] = self.scaler.transform(df[scale_cols])

        return df

    def get_feature_names(self) -> list[str]:
        """Return feature column names (excluding labels)."""
        exclude = {
            "date", "is_erupting", "is_precursor", "eruption_label",
            "days_to_eruption",
        }
        df = self.load_cached()
        if df is None:
            return []
        return [c for c in df.columns if c not in exclude]

    def prepare_sequences(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert flat DataFrame to (X, y) sliding window sequences for LSTM.
        Returns:
          X: shape (n_samples, seq_len, n_features)
          y: shape (n_samples,)
        """
        X_list, y_list = [], []
        arr = df[feature_cols].values
        target = df[target_col].values

        for i in range(seq_len, len(df)):
            X_list.append(arr[i - seq_len : i])
            y_list.append(target[i])

        return np.array(X_list), np.array(y_list)
