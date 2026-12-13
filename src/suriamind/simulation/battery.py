"""Battery model and the energy flows each decision causes (one hour at a time).

Energy is conserved every hour:
    solar  = solar_to_load + to_battery + exported
    load   = solar_to_load + from_battery + imported
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Battery:
    capacity_kwh: float = 10.0
    soc_kwh: float = 6.7           # stored energy
    max_rate_kw: float = 3.0       # charge/discharge limit per hour
    charge_efficiency: float = 0.95

    @property
    def pct(self) -> float:
        return 100.0 * self.soc_kwh / self.capacity_kwh if self.capacity_kwh > 0 else 0.0

    def charge(self, offered_kwh: float) -> float:
        """Take up to `offered_kwh` from solar; return how much was taken."""
        if self.capacity_kwh <= 0 or offered_kwh <= 0:
            return 0.0
        room = (self.capacity_kwh - self.soc_kwh) / self.charge_efficiency
        taken = max(0.0, min(offered_kwh, self.max_rate_kw, room))
        self.soc_kwh = min(self.capacity_kwh, self.soc_kwh + taken * self.charge_efficiency)
        return taken

    def discharge(self, wanted_kwh: float, floor_pct: float) -> float:
        """Deliver up to `wanted_kwh` without going below `floor_pct`; return delivered."""
        if self.capacity_kwh <= 0 or wanted_kwh <= 0:
            return 0.0
        available = self.soc_kwh - self.capacity_kwh * floor_pct / 100.0
        given = max(0.0, min(wanted_kwh, self.max_rate_kw, available))
        self.soc_kwh -= given
        return given


@dataclass
class HourFlow:
    solar_to_load: float
    to_battery: float
    from_battery: float
    exported: float
    imported: float

    def to_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def apply_decision(decision: str, solar_kwh: float, load_kwh: float, battery: Battery,
                   floor_pct: float) -> HourFlow:
    """What actually happens to the energy for one hour under each decision.

    use   — solar feeds the home; surplus charges the battery, then exports;
            shortfall comes from the battery (down to floor_pct), then the grid.
    store — like `use`, but the battery is NOT discharged (kept for later).
    sell  — surplus is exported straight to the grid; shortfall from the battery.
    """
    if decision not in {"use", "store", "sell"}:
        raise ValueError(f"unknown decision: {decision}")
    solar_kwh, load_kwh = max(0.0, solar_kwh), max(0.0, load_kwh)
    solar_to_load = min(solar_kwh, load_kwh)
    surplus, deficit = solar_kwh - solar_to_load, load_kwh - solar_to_load

    to_battery = 0.0 if decision == "sell" else battery.charge(surplus)
    exported = surplus - to_battery
    from_battery = 0.0 if decision == "store" else battery.discharge(deficit, floor_pct)
    imported = deficit - from_battery
    return HourFlow(solar_to_load, to_battery, from_battery, exported, imported)
