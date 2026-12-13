"""Shared forecast service: used by both the API and the agent's forecast tool."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from suriamind.models import forecasting, store
from suriamind.services.weather import estimate_pv_kw, fetch_hourly_forecast, next_hours


@lru_cache(maxsize=2)
def _load_cached(mtime: float):
    return forecasting.load()


def get_model():
    """The trained Prophet model (cached, reloads if the file changes) or None."""
    path = store.model_path(forecasting.MODEL_FILE)
    return _load_cached(path.stat().st_mtime) if path.exists() else None


def forecast_next_hours(hours: int = 24) -> dict:
    """Forecast generation for the next `hours` using live weather.

    Uses Prophet when trained; otherwise a physical estimate (labelled as such).
    """
    weather = next_hours(fetch_hourly_forecast(days=max(2, hours // 24 + 2)), hours)
    model = get_model()
    if model is not None:
        fc = forecasting.forecast(model, weather)
        method = "prophet"
    else:
        fc = pd.DataFrame({
            "datetime": weather["datetime"],
            "forecast_kw": [round(estimate_pv_kw(v), 3) for v in weather["irradiance_wm2"]],
        })
        method = "physical-estimate"
    return {
        "method": method,
        "weather_source": weather.attrs.get("source", "unknown"),
        "total_kwh": round(float(fc["forecast_kw"].sum()), 2),   # hourly kW x 1 h = kWh
        "peak_kw": round(float(fc["forecast_kw"].max()), 2),
        "hourly": [{"datetime": d.isoformat(), "forecast_kw": float(k)}
                   for d, k in zip(fc["datetime"], fc["forecast_kw"])],
    }
