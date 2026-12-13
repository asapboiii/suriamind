"""Simulated homeowner scenarios for testing the decision logic (Chapter 3.8).

Each scenario states the situation and the decision a sensible homeowner would
expect. The table this produces can go straight into the thesis as evidence that
the optimiser behaves correctly across situations.
"""
from __future__ import annotations

from suriamind.optimizer.rules import decide


def _sc(name, battery, forecast, price, output, expected):
    return {"name": name, "battery_pct": battery, "forecast_kwh": forecast,
            "grid_price": price, "current_kw": output, "expected": expected}


SCENARIOS = [
    _sc("Battery nearly empty", 12, 20, 0.45, 3.0, "store"),
    _sc("Battery full, high tariff", 95, 18, 0.50, 4.0, "sell"),
    _sc("Battery full, low tariff", 95, 18, 0.20, 4.0, "use"),
    _sc("Cloudy day ahead, half-full battery", 45, 5, 0.38, 1.0, "store"),
    _sc("Sunny, healthy battery", 70, 22, 0.38, 4.2, "use"),
    _sc("Night, no generation, low-ish battery", 40, 15, 0.38, 0.0, "store"),
    _sc("Night, no generation, charged battery", 75, 15, 0.38, 0.0, "use"),
]


def run_rule_scenarios() -> list[dict]:
    rows = []
    for sc in SCENARIOS:
        d = decide(sc["battery_pct"], sc["forecast_kwh"], sc["grid_price"], sc["current_kw"])
        rows.append({**sc, "actual": d.decision, "reason": d.reason, "passed": d.decision == sc["expected"]})
    return rows
