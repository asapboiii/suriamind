from fastapi import APIRouter

from suriamind.api.dashboard_state import dashboard
from suriamind.services import users
from suriamind.services.forecast import forecast_next_hours
from suriamind.services.memory import recent
from suriamind.services.weather import current_weather

router = APIRouter(tags=["dashboard"])


@router.get("/state")
def get_state():
    w = current_weather()
    dashboard.refresh_panels(w["irradiance_wm2"])
    return {**dashboard.snapshot(), "homeowner": users.homeowner_name()}


@router.get("/weather")
def weather():
    return current_weather()


@router.get("/forecast")
def forecast(hours: int = 72):
    result = forecast_next_hours(max(1, min(hours, 72)))
    return {"forecast": result["hourly"], "count": len(result["hourly"]),
            "method": result["method"], "total_kwh": result["total_kwh"]}


@router.get("/panels")
def panels():
    return {"panels": dashboard.data["panels"]}


@router.get("/log")
def log():
    return {"log": dashboard.data["agent_log"], "memory": recent(10)}
