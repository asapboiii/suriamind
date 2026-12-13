"""Open-Meteo weather service (live data used by the agent and the API).

Open-Meteo needs no API key. If the network is down we fall back to a
deterministic clear-sky-style curve and label it `source="fallback"` so the
rest of the system (and the homeowner) can tell it is not live data.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from suriamind.config import get_settings

log = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,precipitation,cloud_cover,shortwave_radiation"
TIMEZONE = "Asia/Kuala_Lumpur"
PERFORMANCE_RATIO = 0.80  # typical system losses (inverter, wiring, soiling)
CACHE_TTL_S = 300          # live data: re-fetch at most every 5 minutes
FALLBACK_TTL_S = 30        # if we are on fallback data, retry the network soon
_cache: dict[int, tuple[float, pd.DataFrame]] = {}


def fallback_forecast(days: int = 3) -> pd.DataFrame:
    """Offline substitute: half-sine daylight curve, mild cloud. NOT real data."""
    start = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("D")
    times = pd.date_range(start, periods=24 * days, freq="h")
    hour = times.hour.to_numpy()
    sun = np.clip(np.sin((hour - 7) / 12 * np.pi), 0, None)
    df = pd.DataFrame({
        "datetime": times,
        "temperature_c": 27 + 5 * sun,
        "humidity_pct": 90 - 20 * sun,
        "rainfall_mm": 0.0,
        "cloud_cover_pct": 40.0,
        "irradiance_wm2": 800 * sun * 0.7,
    })
    df["cloud_factor"] = df["cloud_cover_pct"] / 100.0
    df.attrs["source"] = "fallback"
    return df


def fetch_hourly_forecast(days: int = 3, timeout: int = 15, use_cache: bool = True) -> pd.DataFrame:
    """Hourly forecast for the configured location (default Shah Alam). Cached briefly."""
    hit = _cache.get(days)
    if use_cache and hit:
        ttl = CACHE_TTL_S if hit[1].attrs.get("source") == "open-meteo" else FALLBACK_TTL_S
        if time.time() - hit[0] < ttl:
            return hit[1]
    df = _fetch_hourly_forecast(days, timeout)
    _cache[days] = (time.time(), df)
    return df


def clear_cache() -> None:
    _cache.clear()


def _fetch_hourly_forecast(days: int, timeout: int) -> pd.DataFrame:
    s = get_settings()
    params = {
        "latitude": s.latitude, "longitude": s.longitude,
        "hourly": HOURLY_VARS, "timezone": TIMEZONE, "forecast_days": days,
    }
    try:
        r = requests.get(OPEN_METEO_URL, params=params, timeout=timeout)
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame({
            "datetime": pd.to_datetime(h["time"]),
            "temperature_c": h["temperature_2m"],
            "humidity_pct": h["relative_humidity_2m"],
            "rainfall_mm": h["precipitation"],
            "cloud_cover_pct": h["cloud_cover"],
            "irradiance_wm2": h["shortwave_radiation"],
        })
        df["cloud_factor"] = df["cloud_cover_pct"] / 100.0
        df.attrs["source"] = "open-meteo"
        return df
    except Exception as exc:  # network, JSON or schema problems
        log.warning("Open-Meteo unavailable (%s) — using fallback weather", exc)
        return fallback_forecast(days)


def current_weather(forecast: pd.DataFrame | None = None) -> dict:
    """The row for the current local hour, as a plain dict."""
    df = forecast if forecast is not None else fetch_hourly_forecast(days=1)
    now = datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    idx = (df["datetime"] - pd.Timestamp(now)).abs().idxmin()
    row = df.loc[idx]
    return {
        "temperature_c": round(float(row["temperature_c"]), 1),
        "humidity_pct": round(float(row["humidity_pct"]), 1),
        "rainfall_mm": round(float(row["rainfall_mm"]), 2),
        "cloud_cover_pct": round(float(row["cloud_cover_pct"]), 1),
        "irradiance_wm2": round(float(row["irradiance_wm2"]), 1),
        "source": df.attrs.get("source", "open-meteo"),
    }


def next_hours(df: pd.DataFrame, n: int = 24) -> pd.DataFrame:
    """The n hourly rows starting at the current local hour."""
    now = datetime.now(ZoneInfo(TIMEZONE)).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    out = df[df["datetime"] >= pd.Timestamp(now)].head(n).reset_index(drop=True)
    out.attrs.update(df.attrs)
    return out


def estimate_pv_kw(irradiance_wm2: float, kwp: float | None = None) -> float:
    """Physics-style estimate of AC output (kW). Used when no trained model exists.

    Open-Meteo's shortwave radiation already includes cloud effects, so no
    extra cloud derating is applied here.
    """
    kwp = kwp if kwp is not None else get_settings().household_kwp
    return max(0.0, float(irradiance_wm2) / 1000.0 * kwp * PERFORMANCE_RATIO)
