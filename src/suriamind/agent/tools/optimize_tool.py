import json

from langchain_core.tools import tool

from suriamind.optimizer.rules import decide


@tool
def optimize_energy(battery_pct: float, forecast_kwh: float, grid_price: float,
                    current_kw: float) -> str:
    """Decide the best energy action: store, sell or use. grid_price is RM per kWh."""
    return json.dumps(decide(battery_pct, forecast_kwh, grid_price, current_kw).to_dict())
