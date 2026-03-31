# Kilauea Volcano Eruption Forecasting System

Advanced time series monitoring and ML-powered eruption probability forecasting for Kīlauea volcano, Hawaiʻi.

## Overview

This project ingests multi-parameter volcanic monitoring data from public sources, engineers lagged/rolling features, trains an ensemble of time series models (ARIMA, Prophet, LSTM), and serves results through an interactive Streamlit dashboard.

```
┌─────────────────────────────────────────────────────────────┐
│                   DATA SOURCES                              │
│  USGS EQ Catalog │ IRIS/FDSN │ HVO/USGS │ AirNow │ GPS    │
└──────────────┬──────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│              FEATURE ENGINEERING PIPELINE                   │
│  Seismicity • Tilt • SO₂ • GPS • Rolling windows • Z-scores│
└──────────────┬──────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│                 ENSEMBLE FORECASTER                         │
│   ARIMA/SARIMA  │  Facebook Prophet  │  LSTM (TensorFlow)  │
│   (25%)         │  (35%)             │  (40%)              │
└──────────────┬──────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│              STREAMLIT DASHBOARD                            │
│  Gauges │ Heatmaps │ Forecast chart │ Map │ Alert levels   │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **Real-time data ingestion** from USGS, IRIS/EarthScope, and EPA AirNow with disk caching and retry logic
- **Multi-parameter monitoring**: seismicity, ground tilt, SO₂ flux, GPS deformation
- **SARIMA/ARIMAX** with automated order selection and exogenous regressors
- **Facebook Prophet** with eruption-period holidays and 5 monitoring channel regressors
- **Stacked LSTM** with Monte Carlo Dropout uncertainty quantification
- **Four-level alert system**: Normal → Advisory → Watch → Warning
- **Interactive Streamlit dashboard** with Plotly charts, gauge, map, and multi-parameter heatmap
- **Offline mode**: physically-motivated synthetic data when APIs are unavailable

## Data Sources

| Parameter | Source | API |
|-----------|--------|-----|
| Seismicity (M≥0.5) | USGS Earthquake Catalog | `earthquake.usgs.gov/fdsnws/event/1/` |
| Real-time EQ feeds | USGS GeoJSON feeds | `earthquake.usgs.gov/earthquakes/feed/v1.0/` |
| Seismic waveforms | IRIS/EarthScope FDSN | `service.iris.edu/fdsnws/dataselect/1/` |
| Alert status | USGS HANS API | `volcanoes.usgs.gov/hans-public/api/volcano/` |
| GPS/GNSS | EarthScope GAGE | `gage-data.earthscope.org/` |
| SO₂ ambient | EPA AirNow | `airnowapi.org` (free key) |
| SO₂ satellite | Copernicus TROPOMI | S5P Hub / NASA LANCE |

**Kilauea VNUM**: 332010  |  **HV Seismic Network**  |  **Coordinates**: 19.421°N, 155.287°W

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (uses synthetic data if APIs unavailable)
python scripts/train_models.py --days 730 --forecast 7

# 3. Launch dashboard
streamlit run dashboard/app.py
```

## Project Structure

```
.
├── configs/
│   └── kilauea.yaml           # All parameters, thresholds, API endpoints
├── src/
│   ├── data/
│   │   ├── fetchers.py        # USGS, IRIS, SO2, GPS data fetchers
│   │   └── preprocessors.py   # Feature engineering + normalization
│   └── models/
│       ├── arima_model.py     # SARIMA/ARIMAX with AIC order selection
│       ├── prophet_model.py   # Prophet with volcano-specific holidays
│       ├── lstm_model.py      # Stacked LSTM + MC Dropout uncertainty
│       └── ensemble.py        # Weighted ensemble + alert level logic
├── dashboard/
│   ├── app.py                 # Streamlit application entry point
│   └── components/
│       ├── charts.py          # All Plotly figure factories
│       └── metrics.py         # KPI computation from raw data
├── scripts/
│   └── train_models.py        # CLI training pipeline
├── data/
│   ├── raw/                   # Downloaded raw data files
│   ├── processed/             # Feature matrices + saved models
│   └── cache/                 # HTTP response cache (6-hour TTL)
└── requirements.txt
```

## Monitoring Variables

| Variable | Physical Meaning | Eruption Signal |
|----------|-----------------|-----------------|
| Earthquake count | Seismic unrest, magma movement | Swarm → eruption |
| Max magnitude | Energy of largest event | Spike often precedes eruption |
| Seismic energy | Cumulative seismic energy release | Exponential rise before eruption |
| Tilt (µrad) | Ground inflation/deflation | Inflation → possible eruption |
| Tilt velocity | Rate of deformation change | Rapid change = unrest indicator |
| SO₂ flux (t/day) | Degassing from magma | >5× baseline = active eruption |
| GPS uplift (mm) | Vertical ground displacement | Rapid uplift = magma intrusion |
| Composite Z-score | Multi-parameter anomaly index | >2σ = Advisory, >3σ = Watch |

## Alert Levels

| Level | Probability | Meaning |
|-------|-------------|---------|
| Normal | < 25% | Background volcanic activity |
| Advisory | 25–50% | Elevated activity, increased monitoring |
| Watch | 50–75% | Significant unrest, eruption possible within days |
| Warning | > 75% | Eruption imminent or ongoing |

## Models

### SARIMA/ARIMAX
- Order: (2,1,2)(1,1,1)₇ — weekly seasonal component
- Exogenous regressors: SO₂ z-score, tilt velocity, GPS uplift velocity
- Auto order selection via AIC grid search (`--auto-order` flag)

### Facebook Prophet
- Changepoint prior scale: 0.05
- Yearly + weekly seasonality (multiplicative mode)
- Custom eruption-period holidays from the catalog
- 5 monitoring channel regressors

### LSTM Neural Network
- Architecture: Input(30d, 17f) → LSTM(64) → LSTM(32) → Dense(16) → Sigmoid
- Loss: Binary cross-entropy (eruption vs. non-eruption)
- Uncertainty: Monte Carlo Dropout (50 forward passes)
- Metric: AUC-ROC on held-out validation set

## Training

```bash
# Full training (all models)
python scripts/train_models.py --days 730 --forecast 7 --epochs 100

# Fast run (skip LSTM)
python scripts/train_models.py --no-lstm

# Auto-select ARIMA order (slow but optimal)
python scripts/train_models.py --auto-order
```

## License

MIT License — data from USGS and IRIS/EarthScope is in the public domain.
