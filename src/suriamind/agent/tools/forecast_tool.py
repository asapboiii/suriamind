import json

from langchain_core.tools import tool

from suriamind.services.forecast import forecast_next_hours


@tool
def forecast_solar() -> str:
    """Forecast solar generation (kWh) for the next 24 hours from live weather.
    Returns total_kwh, peak_kw and the method used."""
    result = forecast_next_hours(24)
    result.pop("hourly", None)  # keep the LLM context small
    return json.dumps(result)
