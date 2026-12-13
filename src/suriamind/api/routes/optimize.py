from fastapi import APIRouter

from suriamind.api.dashboard_state import dashboard
from suriamind.api.schemas import OptimizeRequest
from suriamind.optimizer.rules import decide

router = APIRouter(tags=["optimizer"])


@router.post("/optimize")
def optimize(req: OptimizeRequest):
    d = decide(req.battery_pct, req.forecast_kwh, req.grid_price, req.current_output_kw)
    dashboard.apply_decision(d.decision, d.reason, d.confidence)
    return d.to_dict()
