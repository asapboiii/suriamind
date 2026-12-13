import json

from langchain_core.tools import tool

from suriamind.services.weather import current_weather


@tool
def get_live_weather() -> str:
    """Get the current weather for the homeowner's location (Open-Meteo, no key needed)."""
    return json.dumps(current_weather())
