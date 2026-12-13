"""Request/response models (they also generate the /docs page)."""
from pydantic import BaseModel, Field


class OptimizeRequest(BaseModel):
    battery_pct: float = Field(ge=0, le=100)
    forecast_kwh: float = Field(ge=0)
    grid_price: float = Field(ge=0, description="RM per kWh")
    current_output_kw: float = Field(ge=0)
