"""Store / sell / use decision logic.

This is the "optimisation" capability. It is deliberately a small, pure,
explainable rule set: the agent's LLM calls it as a tool and explains the result
to the homeowner. No hidden state, so it is trivial to unit-test.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from suriamind.config import Settings, get_settings

LOW_FORECAST_KWH = 8.0
LOW_FORECAST_BATTERY_PCT = 60.0
USE_MIN_BATTERY_PCT = 50.0


@dataclass(frozen=True)
class Decision:
    decision: str      # "store" | "sell" | "use"
    reason: str
    confidence: int    # 0-100

    def to_dict(self) -> dict:
        return asdict(self)


def decide(battery_pct: float, forecast_kwh: float, grid_price: float,
           current_kw: float, settings: Settings | None = None) -> Decision:
    s = settings or get_settings()
    if battery_pct < s.battery_low_pct:
        return Decision("store", f"Battery low at {battery_pct:.0f}%", 95)
    if battery_pct > s.battery_high_pct and grid_price >= s.sell_price_threshold:
        return Decision("sell", f"Battery full and grid price high (RM {grid_price:.2f}/kWh)", 90)
    if forecast_kwh < LOW_FORECAST_KWH and battery_pct < LOW_FORECAST_BATTERY_PCT:
        return Decision("store", f"Low generation forecast ({forecast_kwh:.1f} kWh)", 85)
    if battery_pct >= USE_MIN_BATTERY_PCT:
        reason = "Using solar directly" if current_kw > 0 else "Using stored battery energy"
        return Decision("use", reason, 80)
    return Decision("store", "Default: store surplus", 70)
