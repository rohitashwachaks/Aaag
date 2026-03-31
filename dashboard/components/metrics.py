"""
Current metric computations from raw monitoring data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

_cfg_path = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
with open(_cfg_path) as _f:
    CFG = yaml.safe_load(_f)

THRESHOLDS = CFG["modeling"]["alert_thresholds"]


def compute_current_metrics(
    raw_data: dict[str, pd.DataFrame],
    features_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Compute KPI metrics shown on the dashboard header.
    """
    metrics: dict = {}

    # ---- Seismicity ----
    eq_df = raw_data.get("seismicity", pd.DataFrame())
    if not eq_df.empty and "eq_count" in eq_df.columns:
        metrics["eq_count_today"] = float(eq_df["eq_count"].iloc[-1])
        metrics["eq_count_avg7d"] = float(eq_df["eq_count"].tail(7).mean())
        metrics["eq_mag_max_today"] = float(eq_df["eq_mag_max"].iloc[-1])
    else:
        metrics["eq_count_today"] = 0
        metrics["eq_count_avg7d"] = 0
        metrics["eq_mag_max_today"] = 0

    # ---- Tilt ----
    tilt_df = raw_data.get("tilt", pd.DataFrame())
    if not tilt_df.empty and "tilt_mean_urad" in tilt_df.columns:
        metrics["tilt_current"] = float(tilt_df["tilt_mean_urad"].iloc[-1])
        if len(tilt_df) >= 2:
            metrics["tilt_velocity"] = float(
                tilt_df["tilt_mean_urad"].iloc[-1] - tilt_df["tilt_mean_urad"].iloc[-2]
            )
        else:
            metrics["tilt_velocity"] = 0.0
    else:
        metrics["tilt_current"] = 0.0
        metrics["tilt_velocity"] = 0.0

    # ---- SO2 ----
    so2_df = raw_data.get("so2", pd.DataFrame())
    if not so2_df.empty and "so2_flux_td" in so2_df.columns:
        metrics["so2_current"] = float(so2_df["so2_flux_td"].iloc[-1])
        metrics["so2_prev7d"] = float(so2_df["so2_flux_td"].tail(8).head(7).mean())
    else:
        metrics["so2_current"] = 0.0
        metrics["so2_prev7d"] = 0.0

    # ---- GPS ----
    gps_df = raw_data.get("gps", pd.DataFrame())
    if not gps_df.empty and "gps_up_mm" in gps_df.columns:
        if len(gps_df) >= 2:
            metrics["gps_up_velocity"] = float(
                gps_df["gps_up_mm"].iloc[-1] - gps_df["gps_up_mm"].iloc[-2]
            )
        else:
            metrics["gps_up_velocity"] = 0.0
    else:
        metrics["gps_up_velocity"] = 0.0

    # ---- Composite anomaly → eruption probability ----
    if features_df is not None and not features_df.empty and "composite_anomaly" in features_df.columns:
        recent_anomaly = features_df["composite_anomaly"].tail(7).mean()
        # Sigmoid transform to [0,1]
        prob = float(1 / (1 + np.exp(-recent_anomaly + 1)))
        metrics["eruption_probability"] = prob
    else:
        metrics["eruption_probability"] = 0.1

    # ---- Alert level ----
    prob = metrics["eruption_probability"]
    if prob >= THRESHOLDS["very_high"]:
        metrics["alert_level"] = "Warning"
    elif prob >= THRESHOLDS["high"]:
        metrics["alert_level"] = "Watch"
    elif prob >= THRESHOLDS["moderate"]:
        metrics["alert_level"] = "Advisory"
    else:
        metrics["alert_level"] = "Normal"

    return metrics
