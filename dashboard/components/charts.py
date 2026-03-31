"""
Plotly chart components for the Kilauea dashboard.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ───────────────────────────────────────────────
# Colour palette
# ───────────────────────────────────────────────
LAVA = "#FF4500"
ERUPTION_BG = "rgba(255,69,0,0.12)"
ADVISORY_BG = "rgba(255,204,0,0.08)"
DARK_TEMPLATE = "plotly_dark"

# Known monitoring station coordinates (lat, lon, name)
MONITORING_STATIONS = [
    (19.421, -155.287, "Summit Caldera", "HVO Summit", "star"),
    (19.423, -155.292, "UWEV", "Tiltmeter / GPS", "circle"),
    (19.386, -155.211, "Pu'u 'Ō'ō", "Former vent (LERZ)", "diamond"),
    (19.432, -155.264, "NPOC", "Seismometer", "circle"),
    (19.389, -155.282, "RIMD", "Seismometer", "circle"),
    (19.424, -155.254, "JOKA", "Seismometer", "circle"),
]


def _add_eruption_bands(fig, labels_df: Optional[pd.DataFrame], row: int = 1, col: int = 1):
    """Shade eruption and precursor periods on a figure."""
    if labels_df is None or labels_df.empty:
        return
    for _, r in labels_df.iterrows():
        if r.get("is_erupting"):
            fig.add_vrect(
                x0=r["date"], x1=r["date"] + pd.Timedelta(days=1),
                fillcolor=ERUPTION_BG, line_width=0,
                row=row, col=col,
            )
        elif r.get("is_precursor"):
            fig.add_vrect(
                x0=r["date"], x1=r["date"] + pd.Timedelta(days=1),
                fillcolor=ADVISORY_BG, line_width=0,
                row=row, col=col,
            )


# ───────────────────────────────────────────────
# Seismicity chart
# ───────────────────────────────────────────────
def plot_seismicity(
    df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.45, 0.3, 0.25],
        vertical_spacing=0.04,
        subplot_titles=["Daily Earthquake Count", "Max Magnitude", "Seismic Energy (J)"],
    )

    # --- Earthquake count ---
    fig.add_trace(
        go.Bar(
            x=df["date"], y=df["eq_count"],
            name="EQ Count", marker_color="#4b9fff", opacity=0.8,
        ),
        row=1, col=1,
    )
    if "eq_count_roll7d" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"], y=df["eq_count_roll7d"],
                mode="lines", name="7d rolling avg",
                line=dict(color="#ffcc00", width=2),
            ),
            row=1, col=1,
        )

    # --- Max magnitude ---
    fig.add_trace(
        go.Scatter(
            x=df["date"], y=df["eq_mag_max"],
            mode="markers+lines",
            marker=dict(color=df["eq_mag_max"], colorscale="Reds", size=6),
            line=dict(color="#888", width=0.8),
            name="Max Magnitude",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=3.5, line_dash="dash", line_color="#ff8800",
                  annotation_text="M3.5", row=2, col=1)

    # --- Seismic energy ---
    if "eq_energy_j" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"], y=np.log10(df["eq_energy_j"].clip(lower=1)),
                mode="lines", fill="tozeroy",
                line=dict(color="#cc00ff", width=1.5),
                fillcolor="rgba(204,0,255,0.15)",
                name="log₁₀ Energy",
            ),
            row=3, col=1,
        )

    # Eruption bands
    if labels_df is not None:
        for row in [1, 2, 3]:
            _add_eruption_bands(fig, labels_df, row=row, col=1)

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=500,
        showlegend=True,
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#333")
    fig.update_yaxes(showgrid=True, gridcolor="#333")
    return fig


# ───────────────────────────────────────────────
# Tilt + GPS chart
# ───────────────────────────────────────────────
def plot_tilt_gps(
    tilt_df: pd.DataFrame,
    gps_df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.06,
        subplot_titles=["Ground Tilt (µrad) — Uwekahuna Station", "GPS Vertical Displacement (mm)"],
    )

    if not tilt_df.empty and "tilt_mean_urad" in tilt_df.columns:
        fig.add_trace(
            go.Scatter(
                x=tilt_df["date"], y=tilt_df["tilt_mean_urad"],
                mode="lines", name="Tilt",
                line=dict(color="#00cc88", width=2),
            ),
            row=1, col=1,
        )
        if "tilt_max" in tilt_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([tilt_df["date"], tilt_df["date"][::-1]]),
                    y=pd.concat([tilt_df["tilt_max"], tilt_df["tilt_min"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(0,204,136,0.15)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Tilt ±1σ",
                    showlegend=True,
                ),
                row=1, col=1,
            )

    if not gps_df.empty and "gps_up_mm" in gps_df.columns:
        fig.add_trace(
            go.Scatter(
                x=gps_df["date"], y=gps_df["gps_up_mm"],
                mode="lines", name="GPS Up (mm)",
                line=dict(color="#4b9fff", width=2),
            ),
            row=2, col=1,
        )
        if "gps_horizontal_mm" in gps_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=gps_df["date"], y=gps_df["gps_horizontal_mm"],
                    mode="lines", name="GPS Horizontal",
                    line=dict(color="#ffcc00", width=1.5, dash="dot"),
                ),
                row=2, col=1,
            )

    if labels_df is not None:
        _add_eruption_bands(fig, labels_df, row=1, col=1)
        _add_eruption_bands(fig, labels_df, row=2, col=1)

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=420,
        showlegend=True,
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    fig.update_yaxes(title_text="µrad", row=1, col=1)
    fig.update_yaxes(title_text="mm", row=2, col=1)
    return fig


# ───────────────────────────────────────────────
# SO2 chart
# ───────────────────────────────────────────────
def plot_so2(
    df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    fig = go.Figure()

    if "so2_flux_td" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["so2_flux_td"],
            mode="lines", fill="tozeroy",
            line=dict(color="#ff8800", width=2),
            fillcolor="rgba(255,136,0,0.2)",
            name="SO₂ Flux (t/day)",
        ))
        if "so2_roll7d" in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["so2_roll7d"],
                mode="lines", name="7d avg",
                line=dict(color="#ffcc00", width=1.5, dash="dot"),
            ))

        # Background threshold
        baseline = df["so2_flux_td"].median()
        fig.add_hline(
            y=baseline * 3, line_dash="dash", line_color="#ff4b4b",
            annotation_text="3× baseline",
        )

    if labels_df is not None:
        _add_eruption_bands(fig, labels_df)

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=300,
        xaxis_title="Date",
        yaxis_title="SO₂ (tonnes/day)",
        legend=dict(orientation="h", y=1.02),
        margin=dict(l=50, r=20, t=20, b=40),
    )
    return fig


# ───────────────────────────────────────────────
# Forecast chart
# ───────────────────────────────────────────────
def plot_forecast(
    forecast_df: pd.DataFrame,
    features_df: pd.DataFrame,
    history_days: int = 60,
) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.06,
        subplot_titles=["Eruption Probability Forecast", "Alert Level"],
    )

    # Historical composite anomaly as proxy
    if not features_df.empty and "composite_anomaly" in features_df.columns:
        hist = features_df.tail(history_days)
        # Normalise to probability-like scale
        hist_prob = (hist["composite_anomaly"] - hist["composite_anomaly"].min()) / (
            hist["composite_anomaly"].max() - hist["composite_anomaly"].min() + 1e-10
        )
        fig.add_trace(
            go.Scatter(
                x=hist["date"], y=hist_prob,
                mode="lines", name="Historical Activity",
                line=dict(color="#888", width=1.5),
                opacity=0.6,
            ),
            row=1, col=1,
        )

    # Uncertainty band
    if "lower_ci" in forecast_df.columns and "upper_ci" in forecast_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
                y=pd.concat([forecast_df["upper_ci"], forecast_df["lower_ci"][::-1]]),
                fill="toself",
                fillcolor="rgba(255,75,75,0.2)",
                line=dict(color="rgba(0,0,0,0)"),
                name="90% CI",
            ),
            row=1, col=1,
        )

    # Main forecast line
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"], y=forecast_df["eruption_probability"],
            mode="lines+markers",
            name="Ensemble Forecast",
            line=dict(color=LAVA, width=3),
            marker=dict(size=8, color=LAVA),
        ),
        row=1, col=1,
    )

    # Per-model lines
    for model_col, color, name in [
        ("prob_arima", "#4b9fff", "ARIMA"),
        ("prob_prophet", "#00cc88", "Prophet"),
        ("prob_lstm", "#cc00ff", "LSTM"),
    ]:
        if model_col in forecast_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=forecast_df["date"], y=forecast_df[model_col],
                    mode="lines", name=name,
                    line=dict(color=color, width=1.5, dash="dot"),
                    opacity=0.7,
                ),
                row=1, col=1,
            )

    # Threshold lines
    from pathlib import Path
    import yaml
    cfg_path = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
    with open(cfg_path) as f:
        thr = yaml.safe_load(f)["modeling"]["alert_thresholds"]

    for thresh, label, color in [
        (thr["moderate"], "Advisory", "#ffcc00"),
        (thr["high"], "Watch", "#ff8800"),
        (thr["very_high"], "Warning", "#ff0000"),
    ]:
        fig.add_hline(y=thresh, line_dash="dash", line_color=color,
                      annotation_text=label, row=1, col=1)

    # Alert level bar
    if "alert_numeric" in forecast_df.columns:
        alert_colors = forecast_df["alert_color"].tolist() if "alert_color" in forecast_df.columns else [LAVA] * len(forecast_df)
        fig.add_trace(
            go.Bar(
                x=forecast_df["date"], y=forecast_df["alert_numeric"],
                name="Alert Level",
                marker_color=alert_colors,
                opacity=0.8,
            ),
            row=2, col=1,
        )
        fig.update_yaxes(
            tickvals=[0, 1, 2, 3],
            ticktext=["Normal", "Advisory", "Watch", "Warning"],
            row=2, col=1,
        )

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=520,
        showlegend=True,
        legend=dict(orientation="h", y=1.04),
        margin=dict(l=50, r=20, t=50, b=40),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
    )
    return fig


# ───────────────────────────────────────────────
# Eruption probability gauge
# ───────────────────────────────────────────────
def plot_eruption_probability_gauge(probability: float, alert_level: str = "Normal") -> go.Figure:
    color_map = {
        "Normal": "#00cc88",
        "Advisory": "#ffcc00",
        "Watch": "#ff8800",
        "Warning": "#ff0000",
    }
    bar_color = color_map.get(alert_level, "#4b9fff")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 42, "color": bar_color}},
        delta={"reference": 10, "valueformat": ".1f", "suffix": "%"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888"},
            "bar": {"color": bar_color, "thickness": 0.3},
            "bgcolor": "#1e2130",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "rgba(0,204,136,0.2)"},
                {"range": [25, 50], "color": "rgba(255,204,0,0.2)"},
                {"range": [50, 75], "color": "rgba(255,136,0,0.2)"},
                {"range": [75, 100], "color": "rgba(255,0,0,0.2)"},
            ],
            "threshold": {
                "line": {"color": bar_color, "width": 4},
                "thickness": 0.8,
                "value": probability * 100,
            },
        },
        title={"text": "7-Day Eruption Probability", "font": {"size": 14, "color": "#aaa"}},
    ))

    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
    )
    return fig


# ───────────────────────────────────────────────
# Multi-parameter heatmap
# ───────────────────────────────────────────────
def plot_multi_parameter_heatmap(
    features_df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame] = None,
    last_n_days: int = 90,
) -> go.Figure:
    z_cols = [
        "eq_count", "eq_mag_max", "eq_energy_zscore",
        "tilt_mean_urad", "tilt_velocity", "tilt_anomaly",
        "so2_flux_td", "so2_zscore",
        "gps_up_mm", "gps_up_velocity",
        "composite_anomaly",
    ]
    available = [c for c in z_cols if c in features_df.columns]
    if not available:
        return go.Figure()

    df = features_df.tail(last_n_days).copy()
    matrix = df[available].T.values

    # Normalise each row to Z-score
    row_means = matrix.mean(axis=1, keepdims=True)
    row_stds = matrix.std(axis=1, keepdims=True) + 1e-10
    matrix_z = (matrix - row_means) / row_stds
    matrix_z = np.clip(matrix_z, -3, 3)

    labels_display = {
        "eq_count": "EQ Count",
        "eq_mag_max": "Max Magnitude",
        "eq_energy_zscore": "Seismic Energy Z",
        "tilt_mean_urad": "Tilt (µrad)",
        "tilt_velocity": "Tilt Velocity",
        "tilt_anomaly": "Tilt Anomaly Z",
        "so2_flux_td": "SO₂ Flux",
        "so2_zscore": "SO₂ Anomaly Z",
        "gps_up_mm": "GPS Uplift",
        "gps_up_velocity": "GPS Uplift Rate",
        "composite_anomaly": "Composite Z",
    }

    y_labels = [labels_display.get(c, c) for c in available]
    x_dates = df["date"].dt.strftime("%b %d").tolist()

    fig = go.Figure(go.Heatmap(
        z=matrix_z,
        x=x_dates,
        y=y_labels,
        colorscale="RdBu_r",
        zmid=0,
        zmin=-3, zmax=3,
        colorbar=dict(title="Z-score", len=0.6),
        hovertemplate="<b>%{y}</b><br>Date: %{x}<br>Z-score: %{z:.2f}<extra></extra>",
    ))

    # Eruption period markers
    if labels_df is not None and not labels_df.empty:
        eruption_dates = labels_df[labels_df["is_erupting"] == 1]["date"].dt.strftime("%b %d").tolist()
        for ed in eruption_dates:
            if ed in x_dates:
                fig.add_vline(x=x_dates.index(ed), line_color=LAVA, line_width=1, opacity=0.5)

    fig.update_layout(
        template=DARK_TEMPLATE,
        height=380,
        margin=dict(l=130, r=20, t=20, b=60),
        xaxis=dict(showticklabels=True, nticks=20),
    )
    return fig


# ───────────────────────────────────────────────
# Interactive map
# ───────────────────────────────────────────────
def plot_kilauea_map(seismicity_df: Optional[pd.DataFrame] = None) -> go.Figure:
    fig = go.Figure()

    # Monitoring stations
    for lat, lon, name, desc, symbol in MONITORING_STATIONS:
        fig.add_trace(go.Scattermapbox(
            lat=[lat], lon=[lon],
            mode="markers+text",
            marker=dict(size=14, color="#4b9fff", symbol=symbol),
            text=[name],
            textposition="top right",
            name=desc,
            hovertemplate=f"<b>{name}</b><br>{desc}<extra></extra>",
        ))

    # Recent earthquakes
    if seismicity_df is not None and not seismicity_df.empty:
        # We don't have individual lat/lon in aggregated data, so show summit centroid
        # In production this would show individual event locations
        fig.add_trace(go.Scattermapbox(
            lat=[19.421],
            lon=[-155.287],
            mode="markers",
            marker=dict(
                size=max(8, min(30, seismicity_df["eq_count"].iloc[-1] if "eq_count" in seismicity_df.columns else 10)),
                color=LAVA,
                opacity=0.7,
            ),
            name="Recent EQ Activity",
            hovertemplate="<b>Summit Region</b><br>Activity concentration<extra></extra>",
        ))

    fig.update_layout(
        mapbox=dict(
            style="carto-darkmatter",
            center=dict(lat=19.42, lon=-155.29),
            zoom=9.5,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=380,
        legend=dict(
            bgcolor="rgba(0,0,0,0.5)",
            font=dict(color="#e0e0e0"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
