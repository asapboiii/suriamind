import json

from langchain_core.tools import tool

from suriamind.services.anomaly import check_reading


@tool
def check_anomaly(irradiance: float, temperature: float, humidity: float,
                  actual_kw: float) -> str:
    """Check whether the panel output is abnormal for the current weather.
    irradiance is sunlight in W/m², actual_kw is the panels' current output."""
    try:
        return json.dumps(check_reading({
            "irradiance_wm2": irradiance, "temperature_c": temperature,
            "humidity_pct": humidity, "ac_power_kw": actual_kw}))
    except Exception as exc:
        return json.dumps({"is_anomaly": False, "severity": "unknown", "error": str(exc)})
