"""Simulated household: electricity demand and tariffs.

There is no smart meter in this project, so household demand is SIMULATED with a
typical daily shape (morning bump, evening peak). The daily total comes from
HOUSEHOLD_DAILY_KWH and, if available, is scaled month by month using the real
data.gov.my domestic consumption series (seasonality only — that dataset is
national, not per household).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from suriamind.config import Settings, get_settings

log = logging.getLogger(__name__)

# Share of daily demand in each hour 0-23 (sums to 1). Typical Malaysian terrace
# house: fridge base load, morning routine, air-conditioning in the evening.
_SHAPE = np.array([2.2, 2.0, 1.9, 1.9, 2.0, 2.6, 4.0, 4.8, 4.2, 3.4, 3.2, 3.4,
                   3.8, 3.8, 3.6, 3.6, 4.0, 4.8, 6.0, 7.0, 7.4, 7.2, 5.8, 3.4])
LOAD_SHAPE = _SHAPE / _SHAPE.sum()

PEAK_EXPORT_HOURS = range(11, 16)  # 11:00-15:59 = simulated high-price export window


def consumption_multiplier(month: int, csv_path: Path | None) -> float:
    """Month's national domestic consumption ÷ the yearly average (1.0 if unavailable)."""
    if csv_path is None or not Path(csv_path).exists():
        return 1.0
    try:
        df = pd.read_csv(csv_path)
        date_col = next(c for c in df.columns if "date" in c.lower())
        val_col = next(c for c in df.columns if "consumption" in c.lower())
        s = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce"),
                          "v": pd.to_numeric(df[val_col], errors="coerce")}).dropna()
        by_month = s.groupby(s["date"].dt.month)["v"].mean()
        if month not in by_month.index or by_month.mean() <= 0:
            return 1.0
        return float(np.clip(by_month[month] / by_month.mean(), 0.8, 1.2))
    except Exception as exc:  # unknown file layout → no seasonality, but say so
        log.warning("Could not read consumption seasonality from %s (%s); using 1.0", csv_path, exc)
        return 1.0


def hourly_load_kw(hour: int, daily_kwh: float, multiplier: float = 1.0) -> float:
    """Average household demand during that hour (kW = kWh over one hour)."""
    return float(daily_kwh * multiplier * LOAD_SHAPE[hour])


def export_price(hour: int, settings: Settings | None = None) -> float:
    """Simulated price paid for exported energy, RM/kWh."""
    s = settings or get_settings()
    return s.export_price_peak_rm if hour in PEAK_EXPORT_HOURS else s.export_price_offpeak_rm
