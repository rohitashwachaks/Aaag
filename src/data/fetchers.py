"""
Data fetchers for Kilauea volcano monitoring.

Sources:
  - USGS Earthquake Catalog (FDSN)  — seismicity
  - IRIS FDSN Web Services          — seismic waveforms & tilt
  - UNAVCO                          — GPS geodetic
  - USGS Volcano Hazards Program    — multi-parameter
  - Synthetic / cached fallback     — when APIs are unavailable
"""

from __future__ import annotations

import time
import json
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    cfg_path = Path(__file__).parents[2] / "configs" / "kilauea.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


CFG = _load_config()
_CACHE_DIR = Path(__file__).parents[2] / "data" / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# HTTP helper with retry + disk cache
# ---------------------------------------------------------------------------

def _http_get(url: str, params: dict | None = None, cache_hours: int = 6) -> dict | list | str:
    """GET with exponential-backoff retry and local disk cache."""
    key = hashlib.md5(f"{url}{json.dumps(params or {}, sort_keys=True)}".encode()).hexdigest()
    cache_file = _CACHE_DIR / f"{key}.json"

    # Return cached result if fresh enough
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < cache_hours * 3600:
            with open(cache_file) as f:
                return json.load(f)

    for attempt, delay in enumerate([0, 2, 4, 8, 16]):
        try:
            if delay:
                time.sleep(delay)
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            try:
                data = resp.json()
            except Exception:
                data = resp.text
            with open(cache_file, "w") as f:
                json.dump(data, f)
            return data
        except requests.RequestException as exc:
            if attempt == 4:
                logger.warning("API call failed after retries: %s — %s", url, exc)
                raise
            logger.debug("Retry %d for %s: %s", attempt + 1, url, exc)

    raise RuntimeError(f"Failed to fetch {url}")


# ---------------------------------------------------------------------------
# Seismicity (USGS Earthquake Catalog)
# ---------------------------------------------------------------------------

class SeismicityFetcher:
    """
    Fetches earthquake catalog from USGS FDSN Web Service.
    API docs: https://earthquake.usgs.gov/fdsnws/event/1/
    """

    BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    def __init__(self):
        v = CFG["volcano"]
        self.lat = v["latitude"]
        self.lon = v["longitude"]
        sc = CFG["data_sources"]["seismicity"]
        self.min_mag = sc["min_magnitude"]
        self.max_depth = sc["max_depth_km"]
        self.radius_km = CFG["bbox"]["radius_km"]

    def fetch(
        self,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Return daily-aggregated seismicity metrics as a DataFrame."""
        if end_date is None:
            end_date = datetime.utcnow()

        start_str = pd.Timestamp(start_date).strftime("%Y-%m-%dT%H:%M:%S")
        end_str = pd.Timestamp(end_date).strftime("%Y-%m-%dT%H:%M:%S")

        params = {
            "format": "geojson",
            "starttime": start_str,
            "endtime": end_str,
            "latitude": self.lat,
            "longitude": self.lon,
            "maxradiuskm": self.radius_km,
            "minmagnitude": self.min_mag,
            "maxdepth": self.max_depth,
            "orderby": "time-asc",
        }

        logger.info("Fetching seismicity %s → %s", start_str, end_str)
        try:
            raw = _http_get(self.BASE_URL, params=params)
            events = raw.get("features", [])
            return self._parse_events(events)
        except Exception as exc:
            logger.warning("Seismicity API unavailable (%s); generating synthetic data", exc)
            return self._synthetic_fallback(start_date, end_date)

    def _parse_events(self, features: list) -> pd.DataFrame:
        records = []
        for f in features:
            p = f.get("properties", {})
            g = f.get("geometry", {})
            coords = g.get("coordinates", [None, None, None])
            records.append(
                {
                    "time": pd.to_datetime(p.get("time"), unit="ms", utc=True),
                    "magnitude": p.get("mag"),
                    "depth_km": coords[2],
                    "lon": coords[0],
                    "lat": coords[1],
                    "event_id": f.get("id"),
                    "place": p.get("place"),
                    "type": p.get("type"),
                }
            )
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.dropna(subset=["time", "magnitude"])

        # Daily aggregation
        df["date"] = df["time"].dt.floor("D")
        daily = (
            df.groupby("date")
            .agg(
                eq_count=("magnitude", "count"),
                eq_mag_max=("magnitude", "max"),
                eq_mag_mean=("magnitude", "mean"),
                eq_mag_sum=("magnitude", "sum"),       # proxy for seismic energy
                eq_depth_mean=("depth_km", "mean"),
                eq_shallow_count=("depth_km", lambda x: (x < 5).sum()),
            )
            .reset_index()
        )
        # Seismic energy in Joules: E ≈ 10^(1.5M + 4.8)
        daily["eq_energy_j"] = 10 ** (1.5 * daily["eq_mag_mean"] + 4.8)
        return daily

    def _synthetic_fallback(self, start_date, end_date) -> pd.DataFrame:
        """Generate physically-plausible synthetic seismicity for offline use."""
        rng = np.random.default_rng(42)
        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        n = len(dates)

        # Baseline: ~20 micro-quakes/day near Kilauea summit
        base_count = rng.poisson(20, n)

        # Simulate pre-eruption swarms with realistic patterns
        trend = np.ones(n)
        eruption_days = []

        # Known eruption periods from config
        for ev in CFG.get("eruption_catalog", {}).get("events", []):
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            ee = pd.Timestamp(ev["end"]).tz_localize("UTC")
            for i, d in enumerate(dates):
                days_to = (es - d).days
                if 0 <= days_to <= 30:
                    trend[i] *= 1.0 + (30 - days_to) / 30 * 8.0  # ramp-up
                if es <= d <= ee:
                    trend[i] *= 3.0
                    eruption_days.append(i)

        count = (base_count * trend).astype(int)
        mag_mean = 1.5 + rng.normal(0, 0.3, n) + np.log1p(trend) * 0.3
        mag_max = mag_mean + rng.exponential(0.8, n)

        return pd.DataFrame(
            {
                "date": dates,
                "eq_count": np.clip(count, 0, None),
                "eq_mag_max": np.clip(mag_max, 0.5, 6.0),
                "eq_mag_mean": np.clip(mag_mean, 0.3, 4.5),
                "eq_mag_sum": mag_mean * count,
                "eq_depth_mean": rng.uniform(1, 15, n),
                "eq_shallow_count": (count * rng.uniform(0.2, 0.6, n)).astype(int),
                "eq_energy_j": 10 ** (1.5 * mag_mean + 4.8),
                "is_synthetic": True,
            }
        )


# ---------------------------------------------------------------------------
# Ground Deformation / Tilt
# ---------------------------------------------------------------------------

class TiltFetcher:
    """
    Fetches ground deformation data.
    Real source: IRIS FDSN (network HV, channel BD channels for tilt).
    Fallback: physically-motivated synthetic tilt with inflation/deflation cycles.
    """

    IRIS_BASE = "https://service.iris.edu/fdsnws/timeseries/1/query"
    IRIS_STATION = "https://service.iris.edu/fdsnws/station/1/query"

    # Key tiltmeter stations near Kilauea summit
    TILT_STATIONS = {
        "UWEV": "Uwekahuna (summit)",
        "OUTD": "Outlook",
        "MLES": "Mauna Loa East",
        "AHUD": "Ahu",
        "PUHI": "Pu'u Hi'iaka",
    }

    def __init__(self):
        v = CFG["volcano"]
        self.lat = v["latitude"]
        self.lon = v["longitude"]

    def fetch(
        self,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
        station: str = "UWEV",
    ) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.utcnow()

        logger.info("Fetching tilt data for station %s", station)
        try:
            return self._fetch_iris(start_date, end_date, station)
        except Exception as exc:
            logger.warning("Tilt API unavailable (%s); using synthetic data", exc)
            return self._synthetic_fallback(start_date, end_date)

    def _fetch_iris(self, start_date, end_date, station: str) -> pd.DataFrame:
        params = {
            "network": "HV",
            "station": station,
            "channel": "BD*",        # broadband deformation
            "location": "--",
            "starttime": pd.Timestamp(start_date).isoformat(),
            "endtime": pd.Timestamp(end_date).isoformat(),
            "output": "ascii2",
            "nodata": "404",
        }
        raw = _http_get(self.IRIS_BASE, params=params)
        # Parse IRIS ASCII2 format
        lines = raw.strip().split("\n")
        records = []
        for line in lines:
            if line.startswith("TIMESERIES") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2:
                records.append({"time": parts[0], "value": float(parts[1])})

        if not records:
            raise ValueError("Empty IRIS response")

        df = pd.DataFrame(records)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df["date"] = df["time"].dt.floor("D")
        return df.groupby("date")["value"].agg(["mean", "min", "max", "std"]).reset_index().rename(
            columns={"mean": "tilt_mean_urad", "min": "tilt_min", "max": "tilt_max", "std": "tilt_std"}
        )

    def _synthetic_fallback(self, start_date, end_date) -> pd.DataFrame:
        """
        Synthetic tilt mirroring Kilauea's inflation-deflation cycles.
        Positive tilt → ground inflation (magma accumulation)
        Negative tilt → ground deflation (magma drain / eruption)
        """
        rng = np.random.default_rng(7)
        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        n = len(dates)

        # Long-period inflation trend
        inflation = np.cumsum(rng.normal(0.5, 0.2, n))  # slow upward drift in µrad

        # Rapid deflation events at known eruption onsets
        for ev in CFG.get("eruption_catalog", {}).get("events", []):
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            for i, d in enumerate(dates):
                days_after = (d - es).days
                if 0 <= days_after <= 5:
                    inflation[i:] -= rng.exponential(30) * np.exp(-days_after * 0.5)

        noise = rng.normal(0, 0.8, n)
        tilt = inflation + noise

        tilt_std = np.abs(np.diff(tilt, prepend=tilt[0])) + rng.exponential(0.3, n)

        return pd.DataFrame(
            {
                "date": dates,
                "tilt_mean_urad": tilt,
                "tilt_min": tilt - tilt_std,
                "tilt_max": tilt + tilt_std,
                "tilt_std": tilt_std,
                "is_synthetic": True,
            }
        )


# ---------------------------------------------------------------------------
# SO2 Emissions
# ---------------------------------------------------------------------------

class SO2Fetcher:
    """
    Fetches SO2 emission rates.
    Real source: HVO published SO2 flux (tonnes/day).
    Fallback: synthetic SO2 correlated with eruption periods.
    """

    def __init__(self):
        self.lat = CFG["volcano"]["latitude"]
        self.lon = CFG["volcano"]["longitude"]

    def fetch(self, start_date: str | datetime, end_date: str | datetime | None = None) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.utcnow()
        logger.info("Fetching SO2 data")
        # HVO does not expose a clean REST API; fall back to synthetic
        return self._synthetic_fallback(start_date, end_date)

    def _synthetic_fallback(self, start_date, end_date) -> pd.DataFrame:
        """
        Synthetic SO2 flux matching Kilauea's published averages:
        - Non-eruptive: ~500–1000 t/day
        - Active lava lake: ~2000–5000 t/day
        - 2018 LERZ peak: ~30,000+ t/day
        """
        rng = np.random.default_rng(13)
        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        n = len(dates)

        baseline = rng.lognormal(np.log(700), 0.3, n)  # ~700 t/day baseline

        eruption_mask = np.zeros(n, dtype=float)
        for ev in CFG.get("eruption_catalog", {}).get("events", []):
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            ee = pd.Timestamp(ev["end"]).tz_localize("UTC")
            vei = ev.get("vei", 1)
            multiplier = 10 ** vei  # VEI 1 → ×10, VEI 3 → ×1000
            for i, d in enumerate(dates):
                if es <= d <= ee:
                    eruption_mask[i] = multiplier

        # Add pre-eruption SO2 rise (~2 weeks before)
        for ev in CFG.get("eruption_catalog", {}).get("events", []):
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            for i, d in enumerate(dates):
                days_to = (es - d).days
                if 0 < days_to <= 14:
                    eruption_mask[i] = max(eruption_mask[i], (14 - days_to) / 14 * 5)

        so2 = baseline * (1 + eruption_mask)
        so2_noise = rng.lognormal(0, 0.15, n)
        so2 = so2 * so2_noise

        return pd.DataFrame(
            {
                "date": dates,
                "so2_flux_td": so2,                           # tonnes/day
                "so2_log": np.log1p(so2),
                "so2_anomaly": so2 > np.percentile(so2, 85),
                "is_synthetic": True,
            }
        )


# ---------------------------------------------------------------------------
# GPS / Geodetic
# ---------------------------------------------------------------------------

class GPSFetcher:
    """
    Fetches GPS ground deformation data (vertical + horizontal displacements).
    Real source: UNAVCO PBO position files.
    Fallback: synthetic GPS correlated with tilt/inflation cycles.
    """

    UNAVCO_BASE = "https://data.unavco.org/archive/gnss/products/position"
    STATIONS = ["UWEV", "CRIM", "BYRL", "MLPM", "HOVL"]

    def __init__(self):
        pass

    def fetch(
        self,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
        station: str = "UWEV",
    ) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.utcnow()
        logger.info("Fetching GPS data for station %s", station)
        try:
            return self._fetch_unavco(start_date, end_date, station)
        except Exception as exc:
            logger.warning("GPS API unavailable (%s); using synthetic data", exc)
            return self._synthetic_fallback(start_date, end_date)

    def _fetch_unavco(self, start_date, end_date, station: str) -> pd.DataFrame:
        """
        UNAVCO PBO .pos files: ftp/https download of daily position solutions.
        Format: year, doy, MJD, east_mm, north_mm, up_mm, ...
        """
        url = f"{self.UNAVCO_BASE}/{station.lower()}.pbo.final_igs14.pos"
        raw = _http_get(url, cache_hours=24)
        lines = raw.strip().split("\n")

        records = []
        for line in lines:
            if line.startswith("*") or not line.strip() or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 15:
                continue
            try:
                dt = datetime.strptime(f"{parts[0]} {parts[1]} {parts[2]}", "%Y %m %d")
                records.append(
                    {
                        "date": pd.Timestamp(dt).tz_localize("UTC"),
                        "gps_east_mm": float(parts[8]),
                        "gps_north_mm": float(parts[10]),
                        "gps_up_mm": float(parts[12]),
                    }
                )
            except (ValueError, IndexError):
                continue

        df = pd.DataFrame(records)
        df = df[(df["date"] >= pd.Timestamp(start_date).tz_localize("UTC")) &
                (df["date"] <= pd.Timestamp(end_date).tz_localize("UTC"))]
        df["gps_horizontal_mm"] = np.sqrt(df["gps_east_mm"] ** 2 + df["gps_north_mm"] ** 2)
        return df.reset_index(drop=True)

    def _synthetic_fallback(self, start_date, end_date) -> pd.DataFrame:
        """Synthetic GPS: inflation → outward + upward displacement."""
        rng = np.random.default_rng(99)
        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        n = len(dates)

        # Slow cumulative uplift (~20 mm/yr at summit)
        uplift_rate = 20 / 365
        up = np.cumsum(uplift_rate + rng.normal(0, 0.1, n))
        east = np.cumsum(rng.normal(0.03, 0.08, n))
        north = np.cumsum(rng.normal(0.02, 0.08, n))

        # Rapid subsidence at eruption onset
        for ev in CFG.get("eruption_catalog", {}).get("events", []):
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            for i, d in enumerate(dates):
                days_after = (d - es).days
                if 0 <= days_after <= 7:
                    drop = rng.exponential(50) * np.exp(-days_after * 0.3)
                    up[i:] -= drop
                    east[i:] -= drop * 0.3
                    north[i:] -= drop * 0.2
                    break  # apply once

        return pd.DataFrame(
            {
                "date": dates,
                "gps_east_mm": east,
                "gps_north_mm": north,
                "gps_up_mm": up,
                "gps_horizontal_mm": np.sqrt(east**2 + north**2),
                "is_synthetic": True,
            }
        )


# ---------------------------------------------------------------------------
# Eruption Catalog (labels for supervised learning)
# ---------------------------------------------------------------------------

class EruptionCatalog:
    """
    Creates a labeled time series from the known eruption catalog.
    Returns binary eruption flags and pre-eruption warning windows.
    """

    def __init__(self):
        self.events = CFG.get("eruption_catalog", {}).get("events", [])

    def get_labels(
        self,
        start_date: str | datetime,
        end_date: str | datetime | None = None,
        precursor_days: int = 14,
    ) -> pd.DataFrame:
        """
        Returns daily label DataFrame with columns:
          - is_erupting      : 1 if actively erupting
          - is_precursor     : 1 if within `precursor_days` before eruption
          - eruption_label   : 0=normal, 1=precursor, 2=eruption
          - days_to_eruption : days until next eruption (-1 if none in window)
        """
        if end_date is None:
            end_date = datetime.utcnow()

        dates = pd.date_range(start_date, end_date, freq="D", tz="UTC")
        is_erupting = np.zeros(len(dates), dtype=int)
        is_precursor = np.zeros(len(dates), dtype=int)
        days_to_eruption = np.full(len(dates), -1, dtype=float)

        for ev in self.events:
            es = pd.Timestamp(ev["start"]).tz_localize("UTC")
            ee = pd.Timestamp(ev["end"]).tz_localize("UTC")
            pre_start = es - timedelta(days=precursor_days)

            for i, d in enumerate(dates):
                if es <= d <= ee:
                    is_erupting[i] = 1
                elif pre_start <= d < es:
                    is_precursor[i] = 1
                    days_to_eruption[i] = (es - d).days

        eruption_label = np.where(is_erupting == 1, 2, np.where(is_precursor == 1, 1, 0))

        return pd.DataFrame(
            {
                "date": dates,
                "is_erupting": is_erupting,
                "is_precursor": is_precursor,
                "eruption_label": eruption_label,
                "days_to_eruption": days_to_eruption,
            }
        )
