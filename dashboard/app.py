"""
Kilauea Volcano Eruption Forecasting Dashboard
==============================================
A Streamlit application providing real-time monitoring, time series visualisation,
and ML-powered eruption probability forecasts for Kilauea, Hawaii.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parents[1]))

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

from src.data.fetchers import (
    SeismicityFetcher,
    TiltFetcher,
    SO2Fetcher,
    GPSFetcher,
    EruptionCatalog,
)
from src.data.preprocessors import DataPreprocessor
from dashboard.components.charts import (
    plot_seismicity,
    plot_tilt_gps,
    plot_so2,
    plot_forecast,
    plot_eruption_probability_gauge,
    plot_multi_parameter_heatmap,
    plot_kilauea_map,
)
from dashboard.components.metrics import compute_current_metrics

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kilauea Eruption Forecasting",
    page_icon="🌋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load config
_cfg_path = Path(__file__).parents[1] / "configs" / "kilauea.yaml"
with open(_cfg_path) as f:
    CFG = yaml.safe_load(f)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #262b3d);
        border-radius: 12px;
        padding: 16px 20px;
        border-left: 4px solid #ff4b4b;
        margin-bottom: 8px;
    }
    .alert-normal  { border-left-color: #00cc88 !important; }
    .alert-advisory{ border-left-color: #ffcc00 !important; }
    .alert-watch   { border-left-color: #ff8800 !important; }
    .alert-warning { border-left-color: #ff0000 !important; }
    .stMetric > div { color: #e0e0e0 !important; }
    h1, h2, h3 { color: #e0e0e0; }
    .section-header {
        font-size: 1.1rem; font-weight: 600;
        color: #ff4b4b; margin-top: 1rem;
        border-bottom: 1px solid #333; padding-bottom: 4px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌋 Kilauea Monitor")
    st.markdown("**Hawaiian Volcano Observatory**")
    st.divider()

    st.markdown("### ⚙️ Settings")
    lookback_days = st.slider("History (days)", 30, 730, 365, step=30)
    forecast_days = st.slider("Forecast horizon (days)", 1, 14, 7)

    st.divider()
    st.markdown("### 📡 Data Sources")
    use_seismicity = st.checkbox("Seismicity (USGS)", value=True)
    use_tilt = st.checkbox("Ground Tilt (HVO)", value=True)
    use_so2 = st.checkbox("SO₂ Emissions", value=True)
    use_gps = st.checkbox("GPS Deformation", value=True)

    st.divider()
    st.markdown("### 🤖 Models")
    use_arima = st.checkbox("ARIMA/SARIMA", value=True)
    use_prophet = st.checkbox("Prophet", value=True)
    use_lstm = st.checkbox("LSTM Neural Net", value=True)

    st.divider()
    auto_refresh = st.checkbox("Auto-refresh (5 min)", value=False)
    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=300_000, key="autorefresh")
        except ImportError:
            st.warning("Install streamlit-autorefresh for auto-refresh")

    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()

    st.divider()
    st.markdown(
        "<small>Data: USGS, HVO, IRIS/FDSN<br>"
        "Model: ARIMA + Prophet + LSTM<br>"
        "Updated: " + datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC") + "</small>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=1800, show_spinner="Fetching monitoring data…")
def load_data(lookback: int) -> dict[str, pd.DataFrame]:
    end = datetime.utcnow()
    start = end - timedelta(days=lookback)

    data = {}
    seismicity_f = SeismicityFetcher()
    tilt_f = TiltFetcher()
    so2_f = SO2Fetcher()
    gps_f = GPSFetcher()
    catalog = EruptionCatalog()

    data["seismicity"] = seismicity_f.fetch(start, end)
    data["tilt"] = tilt_f.fetch(start, end)
    data["so2"] = so2_f.fetch(start, end)
    data["gps"] = gps_f.fetch(start, end)
    data["labels"] = catalog.get_labels(start, end)
    return data


@st.cache_data(ttl=1800, show_spinner="Building feature matrix…")
def build_features(lookback: int) -> pd.DataFrame:
    end = datetime.utcnow()
    start = end - timedelta(days=lookback)
    proc = DataPreprocessor()
    return proc.build_dataset(start, end, fit_scaler=True, save_parquet=False)


@st.cache_data(ttl=3600, show_spinner="Running ensemble forecast…")
def run_forecast(lookback: int, steps: int, use_arima: bool, use_prophet: bool, use_lstm: bool) -> pd.DataFrame:
    """Run ensemble forecast with selected models."""
    from src.models import ARIMAForecaster, ProphetForecaster, LSTMForecaster, EnsembleForecaster

    df = build_features(lookback)
    if df.empty:
        return pd.DataFrame()

    arima = ARIMAForecaster() if use_arima else None
    prophet = ProphetForecaster() if use_prophet else None
    lstm = LSTMForecaster(epochs=30, seq_len=min(30, len(df) - 5)) if use_lstm else None

    ensemble = EnsembleForecaster(arima=arima, prophet=prophet, lstm=lstm)

    try:
        ensemble.fit(df)
    except Exception as e:
        st.warning(f"Model fitting encountered issues: {e}. Using fallback.")

    return ensemble.forecast(df, steps=steps)


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.markdown("# 🌋 Kilauea Volcano Eruption Forecasting System")
st.markdown(
    "_Real-time monitoring & ML-powered eruption probability estimation — Kīlauea, Hawaiʻi_"
)
st.divider()

# Load data
raw_data = load_data(lookback_days)
features_df = build_features(lookback_days)

# Compute current metrics
metrics = compute_current_metrics(raw_data, features_df)

# ---------------------------------------------------------------------------
# Row 1 — KPI cards
# ---------------------------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    alert_color = {"Normal": "🟢", "Advisory": "🟡", "Watch": "🟠", "Warning": "🔴"}
    level = metrics.get("alert_level", "Normal")
    st.metric("Alert Level", f"{alert_color.get(level,'⚪')} {level}")

with col2:
    eq_today = metrics.get("eq_count_today", 0)
    eq_avg = metrics.get("eq_count_avg7d", 0)
    delta = eq_today - eq_avg
    st.metric("Earthquakes Today", int(eq_today), delta=f"{delta:+.0f} vs 7d avg")

with col3:
    tilt_val = metrics.get("tilt_current", 0)
    tilt_vel = metrics.get("tilt_velocity", 0)
    st.metric("Tilt (µrad)", f"{tilt_val:.1f}", delta=f"{tilt_vel:+.2f} µrad/day")

with col4:
    so2_val = metrics.get("so2_current", 0)
    so2_prev = metrics.get("so2_prev7d", 0)
    st.metric("SO₂ Flux (t/day)", f"{so2_val:,.0f}", delta=f"{so2_val-so2_prev:+,.0f}")

with col5:
    gps_up = metrics.get("gps_up_velocity", 0)
    st.metric("GPS Uplift Rate", f"{gps_up:+.2f} mm/day")

st.divider()

# ---------------------------------------------------------------------------
# Row 2 — Map + Gauge
# ---------------------------------------------------------------------------
col_map, col_gauge = st.columns([2, 1])

with col_map:
    st.markdown('<p class="section-header">📍 Monitoring Network Map</p>', unsafe_allow_html=True)
    fig_map = plot_kilauea_map(raw_data.get("seismicity", pd.DataFrame()))
    st.plotly_chart(fig_map, use_container_width=True, key="map_chart")

with col_gauge:
    st.markdown('<p class="section-header">🎯 Current Eruption Probability</p>', unsafe_allow_html=True)
    eruption_prob = metrics.get("eruption_probability", 0.15)
    fig_gauge = plot_eruption_probability_gauge(eruption_prob, level)
    st.plotly_chart(fig_gauge, use_container_width=True, key="gauge_chart")

    # Alert level explanation
    alert_explanations = {
        "Normal":   "Background volcanic activity. No immediate concern.",
        "Advisory": "Elevated activity detected. Increased monitoring.",
        "Watch":    "Significant unrest. Eruption possible within days.",
        "Warning":  "Eruption imminent or ongoing. Hazard zones active.",
    }
    st.info(f"**{level}**: {alert_explanations.get(level, '')}")

# ---------------------------------------------------------------------------
# Tab layout for detailed analysis
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Monitoring Data",
    "🔮 Forecast",
    "🌡️ Multi-Parameter",
    "🧠 Model Insights",
    "📋 Eruption History",
])

# ---- Tab 1: Monitoring Data ----
with tab1:
    st.markdown("### Seismicity")
    if not raw_data["seismicity"].empty:
        fig_eq = plot_seismicity(raw_data["seismicity"], raw_data.get("labels"))
        st.plotly_chart(fig_eq, use_container_width=True, key="seismicity_chart")
    else:
        st.warning("No seismicity data available.")

    col_tilt, col_so2 = st.columns(2)

    with col_tilt:
        st.markdown("### Ground Deformation (Tilt + GPS)")
        if not raw_data["tilt"].empty or not raw_data["gps"].empty:
            fig_tilt = plot_tilt_gps(raw_data["tilt"], raw_data["gps"])
            st.plotly_chart(fig_tilt, use_container_width=True, key="tilt_chart")

    with col_so2:
        st.markdown("### SO₂ Emission Flux")
        if not raw_data["so2"].empty:
            fig_so2 = plot_so2(raw_data["so2"], raw_data.get("labels"))
            st.plotly_chart(fig_so2, use_container_width=True, key="so2_chart")

# ---- Tab 2: Forecast ----
with tab2:
    st.markdown("### Ensemble Eruption Probability Forecast")
    with st.spinner("Running models…"):
        forecast_df = run_forecast(lookback_days, forecast_days, use_arima, use_prophet, use_lstm)

    if not forecast_df.empty:
        fig_fc = plot_forecast(forecast_df, features_df)
        st.plotly_chart(fig_fc, use_container_width=True, key="forecast_chart")

        st.markdown("#### Forecast Table")
        display_cols = ["date", "eruption_probability", "lower_ci", "upper_ci", "alert_level"]
        available_cols = [c for c in display_cols if c in forecast_df.columns]
        fmt_df = forecast_df[available_cols].copy()
        if "date" in fmt_df:
            fmt_df["date"] = fmt_df["date"].dt.strftime("%Y-%m-%d")
        if "eruption_probability" in fmt_df:
            fmt_df["eruption_probability"] = fmt_df["eruption_probability"].apply(lambda x: f"{x:.1%}")
        if "lower_ci" in fmt_df:
            fmt_df["lower_ci"] = fmt_df["lower_ci"].apply(lambda x: f"{x:.1%}")
        if "upper_ci" in fmt_df:
            fmt_df["upper_ci"] = fmt_df["upper_ci"].apply(lambda x: f"{x:.1%}")
        st.dataframe(fmt_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Forecast unavailable — insufficient data for model training.")

# ---- Tab 3: Multi-Parameter Heatmap ----
with tab3:
    st.markdown("### Multi-Parameter Anomaly Heatmap")
    st.caption("Z-score anomalies across all monitoring channels. Red = elevated, blue = depressed.")
    if not features_df.empty:
        fig_heat = plot_multi_parameter_heatmap(features_df, raw_data.get("labels"))
        st.plotly_chart(fig_heat, use_container_width=True, key="heatmap_chart")

    st.markdown("### Composite Anomaly Score")
    if "composite_anomaly" in features_df.columns:
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Scatter(
            x=features_df["date"], y=features_df["composite_anomaly"],
            mode="lines", fill="tozeroy",
            line=dict(color="#ff4b4b", width=1.5),
            fillcolor="rgba(255,75,75,0.2)",
            name="Composite Anomaly",
        ))
        fig_comp.add_hline(y=2.0, line_dash="dash", line_color="#ffcc00",
                           annotation_text="Advisory threshold")
        fig_comp.add_hline(y=3.0, line_dash="dash", line_color="#ff8800",
                           annotation_text="Watch threshold")
        fig_comp.update_layout(
            template="plotly_dark",
            height=300,
            xaxis_title="Date",
            yaxis_title="Z-score",
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_comp, use_container_width=True, key="anomaly_chart")

# ---- Tab 4: Model Insights ----
with tab4:
    st.markdown("### Model Architecture Overview")
    col_a, col_p, col_l = st.columns(3)

    with col_a:
        st.markdown("""
**ARIMA/SARIMA**
- SARIMAX(2,1,2)(1,1,1)₇
- Exogenous: SO₂, tilt, GPS
- Weekly seasonal component
- Auto-selectable via AIC
- Interpretable coefficients
        """)

    with col_p:
        st.markdown("""
**Facebook Prophet**
- Automatic changepoint detection
- Yearly + weekly seasonality
- Eruption period holidays
- Regressors: 5 monitoring channels
- Multiplicative seasonality
        """)

    with col_l:
        st.markdown("""
**LSTM Neural Network**
- Stacked LSTM (64→32 units)
- 30-day lookback window
- 17 input features
- Monte Carlo Dropout uncertainty
- Binary cross-entropy loss
        """)

    st.divider()
    st.markdown("### Feature Importance (Correlation with Eruption Label)")
    if not features_df.empty and "eruption_label" in features_df.columns:
        numeric_features = features_df.select_dtypes(include=[np.number]).columns
        exclude = {"eruption_label", "is_erupting", "is_precursor", "days_to_eruption",
                   "year", "month", "day_of_year"}
        feat_cols = [c for c in numeric_features if c not in exclude][:25]

        corr = features_df[feat_cols + ["eruption_label"]].corr()["eruption_label"].drop("eruption_label")
        corr = corr.abs().sort_values(ascending=False).head(20)

        fig_corr = go.Figure(go.Bar(
            x=corr.values, y=corr.index,
            orientation="h",
            marker_color=px.colors.sequential.Reds_r[:len(corr)],
        ))
        fig_corr.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_title="|Correlation| with Eruption Label",
            margin=dict(l=160, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_corr, use_container_width=True, key="corr_chart")

# ---- Tab 5: Eruption History ----
with tab5:
    st.markdown("### Kilauea Eruption History (2018–2024)")
    eruptions = CFG.get("eruption_catalog", {}).get("events", [])

    events_df = pd.DataFrame([
        {
            "Name": ev["name"],
            "Start": ev["start"],
            "End": ev["end"],
            "VEI": ev.get("vei", "—"),
            "Type": ev.get("type", "—"),
            "Duration (days)": (pd.Timestamp(ev["end"]) - pd.Timestamp(ev["start"])).days,
        }
        for ev in eruptions
    ])

    st.dataframe(events_df, use_container_width=True, hide_index=True)

    # Timeline gantt chart
    fig_gantt = px.timeline(
        pd.DataFrame([
            {"Task": ev["name"], "Start": ev["start"], "Finish": ev["end"],
             "VEI": str(ev.get("vei", ""))}
            for ev in eruptions
        ]),
        x_start="Start", x_end="Finish", y="Task",
        color="VEI",
        color_discrete_map={"1": "#ff8800", "2": "#ff4b4b", "3": "#cc0000"},
        title="Kilauea Eruption Timeline",
        template="plotly_dark",
    )
    fig_gantt.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_gantt, use_container_width=True, key="gantt_chart")

    st.markdown("### Data Sources")
    st.markdown("""
| Source | Data Type | URL |
|--------|-----------|-----|
| USGS Earthquake Catalog | Seismicity (M≥0.5) | earthquake.usgs.gov |
| IRIS/FDSN Web Services | Seismic waveforms, tilt | service.iris.edu |
| Hawaiian Volcano Observatory | SO₂, tilt, GPS | hvo.wr.usgs.gov |
| UNAVCO PBO | GPS position solutions | data.unavco.org |
| USGS Volcano Hazards Program | Multi-parameter monitoring | volcanoes.usgs.gov |
    """)
