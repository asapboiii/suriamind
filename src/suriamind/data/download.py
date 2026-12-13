"""Download the public datasets (NASA POWER, Open-Meteo, data.gov.my).

The two Kaggle datasets must be downloaded by hand (they need a Kaggle login) —
see docs/DEVELOPMENT_GUIDE.md, Step 4.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

from suriamind.config import get_paths, get_settings
from suriamind.services.weather import fetch_hourly_forecast

log = logging.getLogger(__name__)

NASA_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
NASA_PARAMS = "ALLSKY_SFC_SW_DWN,T2M,RH2M,PRECTOTCORR,CLRSKY_SFC_SW_DWN"
# Verify this URL in the data.gov.my catalogue — portals sometimes rename files.
CONSUMPTION_URL = "https://storage.data.gov.my/energy/electricity_consumption.parquet"


def download_nasa_power(start: str, end: str, out_path: Path | None = None) -> Path:
    """Hourly NASA POWER weather for the configured location.

    start/end are 'YYYYMMDD'. Use the SAME period as your Kaggle generation file
    (the Plant_1 data covers 15 May – 17 Jun 2020), otherwise the later inner
    join will be empty.
    """
    s, paths = get_settings(), get_paths()
    paths.ensure()
    out = out_path or paths.data_raw / "nasa_power_raw.csv"
    params = {
        "parameters": NASA_PARAMS, "community": "RE",
        "longitude": s.longitude, "latitude": s.latitude,
        "start": start, "end": end, "format": "CSV",
    }
    log.info("Downloading NASA POWER %s → %s for (%.4f, %.4f)", start, end, s.latitude, s.longitude)
    r = requests.get(NASA_URL, params=params, timeout=180)
    r.raise_for_status()
    out.write_bytes(r.content)
    log.info("Saved %s", out)
    return out


def download_live_weather(out_path: Path | None = None) -> pd.DataFrame:
    """72-hour Open-Meteo forecast snapshot (the agent fetches this live at runtime)."""
    paths = get_paths()
    paths.ensure()
    df = fetch_hourly_forecast(days=3)
    out = out_path or paths.data_live / "live_weather.csv"
    df.to_csv(out, index=False)
    log.info("Saved %d rows → %s (source=%s)", len(df), out, df.attrs.get("source"))
    return df


def download_consumption(out_path: Path | None = None) -> Path | None:
    """Domestic electricity consumption from data.gov.my.

    Returns None on failure instead of inventing numbers: data in a thesis
    must be real, so a failed download should be visible, not hidden.
    """
    paths = get_paths()
    paths.ensure()
    out = out_path or paths.data_raw / "tnb_domestic.csv"
    try:
        df = pd.read_parquet(CONSUMPTION_URL)
        if "sector" in df.columns:
            df = df[df["sector"].astype(str).str.contains("domestic", case=False)]
        df.to_csv(out, index=False)
        log.info("Saved %d rows → %s", len(df), out)
        return out
    except Exception as exc:
        log.error("Consumption download failed: %s — download it manually from data.gov.my", exc)
        return None
