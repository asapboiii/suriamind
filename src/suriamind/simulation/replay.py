"""Replay engine: step through real historical data one hour at a time.

For each simulated hour the system does what it would do live:
  07:00  forecast the day (Prophet)            → morning message
  every hour (daytime): anomaly check          → low-output alert (+ photo diagnosis)
  every hour: store / sell / use decision      → decision alert when it changes
           battery and grid energy flows are simulated from the decision
  20:00  daily summary                         → daily report

The same hours are also run under two baselines so the results can be compared
(Chapter 3.8: "compare performance against a baseline passive approach"):
  passive        — no battery, surplus exported, no intelligence (today's typical home)
  self_consume   — same battery, fixed 'use' rule (a standard inverter default)
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from suriamind.alerts import templates
from suriamind.config import Settings, get_paths, get_settings
from suriamind.data.preprocess import chronological_split
from suriamind.models import forecasting
from suriamind.optimizer.rules import decide
from suriamind.services import users
from suriamind.services.anomaly import check_reading
from suriamind.services.forecast import get_model as get_forecast_model
from suriamind.services.weather import estimate_pv_kw
from suriamind.simulation.battery import Battery, apply_decision
from suriamind.simulation.household import consumption_multiplier, export_price, hourly_load_kw
from suriamind.simulation.notifier import Notifier
from suriamind.vision.predict import predict as predict_image

log = logging.getLogger(__name__)

MORNING_HOUR, REPORT_HOUR = 7, 20
DAYLIGHT_WM2 = 50
ANOMALY_COOLDOWN_H = 6
DECISION_MIN_GAP_H = 3
QUIET_HOURS = set(range(21, 24)) | set(range(0, 7))   # no decision messages at night
NOTIFY_DECISIONS = {"store", "sell"}                  # 'use' is the normal state: stay silent
MIN_EXPECTED_KW = 0.5                                 # ignore shortfalls when little output is expected
START_BATTERY_PCT = 67.0


@dataclass
class FaultInjection:
    """A known fault added on purpose so the alert path can be demonstrated and measured."""
    day_index: int = 1          # which replay day (0 = first)
    start_hour: int = 10
    end_hour: int = 15          # exclusive
    drop: float = 0.55          # fraction of output lost
    label: str = "simulated soiling"


@dataclass
class ReplayConfig:
    days: int = 3
    start_day: int = 0
    use_test_split: bool = True     # replay only data the models never trained on
    fault: FaultInjection | None = field(default_factory=FaultInjection)
    fault_image: Path | None = None
    speed_s: float = 0.0            # real seconds per simulated hour
    panel_id: str = "Panel-C"


# ─── data ──────────────────────────────────────────────────────────────────────
def complete_days(df: pd.DataFrame, min_hours: int = 20) -> list[pd.DataFrame]:
    """Split into calendar days, each re-indexed to 24 hours (small gaps interpolated)."""
    out = []
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    for day, g in df.groupby(df["datetime"].dt.normalize()):
        if len(g) < min_hours:
            log.info("Skipping %s: only %d of 24 hours", day.date(), len(g))
            continue
        full = g.set_index("datetime").reindex(pd.date_range(day, periods=24, freq="h"))
        num = full.select_dtypes("number").columns
        full[num] = full[num].interpolate(limit_direction="both").fillna(0)
        full["hour"] = full.index.hour
        out.append(full.rename_axis("datetime").reset_index())
    return out


def select_days(df: pd.DataFrame, cfg: ReplayConfig) -> list[pd.DataFrame]:
    source = chronological_split(df)[1] if cfg.use_test_split else df
    days = complete_days(source)
    chosen = days[cfg.start_day: cfg.start_day + cfg.days]
    if not chosen:
        raise ValueError(f"No complete days to replay (found {len(days)} in the "
                         f"{'test split' if cfg.use_test_split else 'dataset'}).")
    return chosen


def inject_fault(days: list[pd.DataFrame], fault: FaultInjection | None) -> list[pd.DataFrame]:
    out = []
    for i, d in enumerate(days):
        d = d.copy()
        d["fault_injected"] = False
        if fault and i == min(fault.day_index, len(days) - 1):
            mask = d["hour"].between(fault.start_hour, fault.end_hour - 1) & (d["ac_power_kw"] > 0)
            d.loc[mask, "ac_power_kw"] *= (1 - fault.drop)
            d.loc[mask, "fault_injected"] = True
        out.append(d)
    return out


# ─── forecasting ───────────────────────────────────────────────────────────────
def day_forecast(day: pd.DataFrame, model) -> tuple[np.ndarray, str]:
    """Hourly kW forecast for one day from that day's weather regressors.

    Uses the recorded weather as the 'weather forecast' — i.e. a perfect weather
    forecast. State this in the thesis: live use would rely on Open-Meteo forecasts.
    """
    if model is not None:
        return forecasting.forecast(model, day)["forecast_kw"].to_numpy(), "prophet"
    return np.array([estimate_pv_kw(v) for v in day["irradiance_wm2"]]), "physical-estimate"


def best_window(hourly_kw: np.ndarray, width: int = 3) -> str:
    sums = np.convolve(hourly_kw, np.ones(width), mode="valid")
    start = int(np.argmax(sums))
    fmt = lambda h: pd.Timestamp(2000, 1, 1, h % 24).strftime("%I %p").lstrip("0")  # noqa: E731
    return f"{fmt(start)} – {fmt(start + width)}"


# ─── one policy over all days ──────────────────────────────────────────────────
PolicyFn = Callable[[Battery, float, float, float], str]


def suriamind_policy(settings: Settings) -> PolicyFn:
    return lambda bat, forecast_kwh, price, solar_kw: decide(
        bat.pct, forecast_kwh, price, solar_kw, settings).decision


def always_use(bat, forecast_kwh, price, solar_kw) -> str:
    return "use"


def _totals(rows: list[dict], s: Settings) -> dict:
    df = pd.DataFrame(rows)
    load, imp, exp_kwh = df["load_kwh"].sum(), df["imported"].sum(), df["exported"].sum()
    credit = (df["exported"] * df["export_price"]).sum()
    cost = imp * s.import_tariff_rm - credit
    return {
        "solar_kwh": round(df["solar_kwh"].sum(), 2), "load_kwh": round(load, 2),
        "imported_kwh": round(imp, 2), "exported_kwh": round(exp_kwh, 2),
        "self_sufficiency_pct": round(100 * (1 - imp / load), 1) if load else 0.0,
        "net_cost_rm": round(cost, 2),
        "savings_vs_no_solar_rm": round(load * s.import_tariff_rm - cost, 2),
    }


def run_policy(days: list[pd.DataFrame], policy: PolicyFn, battery: Battery, s: Settings,
               multiplier: Callable[[int], float], forecasts: list[np.ndarray]) -> list[dict]:
    rows = []
    for d, fc in zip(days, forecasts, strict=True):
        day_total = float(fc.sum())
        mult = multiplier(int(d["datetime"].iloc[0].month))
        for _, r in d.iterrows():
            h = int(r["hour"])
            solar = float(r["ac_power_kw"])
            load = hourly_load_kw(h, s.household_daily_kwh, mult)
            price = export_price(h, s)
            decision = policy(battery, day_total, price, solar)
            flow = apply_decision(decision, solar, load, battery, s.battery_low_pct)
            rows.append({"datetime": r["datetime"], "solar_kwh": solar, "load_kwh": load,
                         "export_price": price, "decision": decision,
                         "battery_pct": round(battery.pct, 1), **flow.to_dict()})
    return rows


# ─── the full simulation with alerts ───────────────────────────────────────────
def run_replay(df: pd.DataFrame, cfg: ReplayConfig, notifier: Notifier,
               narrator: Callable[[dict], str] | None = None,
               settings: Settings | None = None, consumption_csv: Path | None = None) -> dict:
    s = settings or get_settings()
    days = inject_fault(select_days(df, cfg), cfg.fault)
    model = get_forecast_model()
    forecasts, methods = zip(*(day_forecast(d, model) for d in days), strict=True)
    month_mult = lambda m: consumption_multiplier(m, consumption_csv)  # noqa: E731

    battery = Battery(capacity_kwh=s.battery_capacity_kwh,
                      soc_kwh=s.battery_capacity_kwh * START_BATTERY_PCT / 100)
    hourly: list[dict] = []
    last_anomaly_alert = last_decision_alert = None
    previous_decision, photo_sent = None, False
    anomaly_method = "unknown"

    for i, (d, fc) in enumerate(zip(days, forecasts, strict=True)):
        day_total = float(fc.sum())
        mult = month_mult(int(d["datetime"].iloc[0].month))
        day = {"solar": 0.0, "load": 0.0, "exported": 0.0, "imported": 0.0, "credit": 0.0}
        tomorrow = float(forecasts[i + 1].sum()) if i + 1 < len(forecasts) else None

        for _, r in d.iterrows():
            ts, h = r["datetime"].to_pydatetime(), int(r["hour"])
            solar = float(r["ac_power_kw"])
            load = hourly_load_kw(h, s.household_daily_kwh, mult)
            price = export_price(h, s)

            if h == MORNING_HOUR:
                notifier.text("morning", templates.morning(
                    users.homeowner_name(), day_total, best_window(fc), battery.pct), ts)

            # anomaly check (daytime only)
            flagged, severity, alerted = False, "normal", False
            if r["irradiance_wm2"] > DAYLIGHT_WM2:
                res = check_reading({"irradiance_wm2": r["irradiance_wm2"],
                                     "temperature_c": r["temperature_c"],
                                     "humidity_pct": r["humidity_pct"], "ac_power_kw": solar})
                anomaly_method = res.get("method", anomaly_method)
                flagged, severity = bool(res["is_anomaly"]), res["severity"]
                expected = float(fc[h])
                shortfall = (expected - solar) / expected * 100 if expected > 0 else 0.0
                material = expected >= MIN_EXPECTED_KW and shortfall >= s.anomaly_drop_threshold
                cooled = last_anomaly_alert is None or \
                    (ts - last_anomaly_alert).total_seconds() >= ANOMALY_COOLDOWN_H * 3600
                if flagged and material and cooled:
                    notifier.text("anomaly", templates.anomaly(
                        solar, expected, severity, anomaly_method, ts), ts)
                    last_anomaly_alert, alerted = ts, True
                    if r["fault_injected"] and cfg.fault_image and not photo_sent:
                        vis = predict_image(cfg.fault_image)
                        notifier.photo("photo_diagnosis", Path(cfg.fault_image), templates.cv_fault(
                            cfg.panel_id, vis["fault_type"], vis.get("confidence"),
                            vis["severity"], vis["recommendation"], ts), ts)
                        photo_sent = True

            # decision + energy flows
            d_obj = decide(battery.pct, day_total, price, solar, s)
            decision = d_obj.decision
            flow = apply_decision(decision, solar, load, battery, s.battery_low_pct)
            gap_ok = last_decision_alert is None or \
                (ts - last_decision_alert).total_seconds() >= DECISION_MIN_GAP_H * 3600
            if (decision != previous_decision and decision in NOTIFY_DECISIONS
                    and h not in QUIET_HOURS and gap_ok):
                notifier.text("decision", templates.decision(
                    d_obj.decision, d_obj.reason, d_obj.confidence), ts)
                last_decision_alert = ts
            previous_decision = decision

            day["solar"] += solar
            day["load"] += load
            day["exported"] += flow.exported
            day["imported"] += flow.imported
            day["credit"] += flow.exported * price
            hourly.append({"datetime": ts, "solar_kwh": round(solar, 4), "load_kwh": round(load, 4),
                           "irradiance_wm2": r["irradiance_wm2"], "forecast_kw": round(float(fc[h]), 4),
                           "export_price": price, "decision": decision, "reason": d_obj.reason,
                           "battery_pct": round(battery.pct, 1), "anomaly": flagged,
                           "severity": severity, "alerted": alerted,
                           "fault_injected": bool(r["fault_injected"]),
                           **flow.to_dict()})

            if h == REPORT_HOUR:
                savings = day["load"] * s.import_tariff_rm - \
                    (day["imported"] * s.import_tariff_rm - day["credit"])
                body = templates.daily_report(day["solar"], day["load"], day["exported"],
                                              savings, battery.pct, tomorrow, ts)
                if narrator:
                    try:
                        note = narrator({"date": ts.date().isoformat(), **day, "savings_rm": savings,
                                         "battery_pct": battery.pct, "tomorrow_kwh": tomorrow})
                        body += "\n\n💬 " + escape(note, quote=False)
                    except Exception as exc:
                        log.warning("Narration skipped: %s", exc)
                notifier.text("daily_report", body, ts)
            if cfg.speed_s:
                time.sleep(cfg.speed_s)

    # baselines over exactly the same hours (same injected fault, same demand)
    passive = run_policy(days, always_use, Battery(capacity_kwh=0, soc_kwh=0), s, month_mult, forecasts)
    self_consume = run_policy(days, always_use, Battery(
        capacity_kwh=s.battery_capacity_kwh, soc_kwh=s.battery_capacity_kwh * START_BATTERY_PCT / 100),
        s, month_mult, forecasts)

    h = pd.DataFrame(hourly)
    day_rows = h[h["irradiance_wm2"] > DAYLIGHT_WM2]
    injected = day_rows["fault_injected"]
    return {
        "hourly": h,
        "summary": {
            "period": {"start": str(h["datetime"].min()), "end": str(h["datetime"].max()),
                       "days": len(days), "test_split_only": cfg.use_test_split},
            "methods": {"forecast": sorted(set(methods)), "anomaly": anomaly_method},
            "assumptions": {"household_daily_kwh": s.household_daily_kwh,
                            "battery_capacity_kwh": s.battery_capacity_kwh,
                            "import_tariff_rm": s.import_tariff_rm,
                            "export_price_peak_rm": s.export_price_peak_rm,
                            "export_price_offpeak_rm": s.export_price_offpeak_rm,
                            "weather_forecast": "recorded weather used as a perfect forecast"},
            "fault_injection": asdict(cfg.fault) if cfg.fault else None,
            "anomaly_detection": {
                "daylight_hours": int(len(day_rows)),
                "injected_fault_hours": int(injected.sum()),
                "injected_hours_detected": int((injected & day_rows["anomaly"]).sum()),
                "other_hours_flagged": int((~injected & day_rows["anomaly"]).sum()),
                "alerts_during_injected_fault": int((injected & day_rows["alerted"]).sum()),
                "alerts_outside_injected_fault": int((~injected & day_rows["alerted"]).sum()),
            },
            "policies": {"suriamind": _totals(hourly, s),
                         "passive_no_battery": _totals(passive, s),
                         "self_consumption": _totals(self_consume, s)},
            "messages": {"sent": len(notifier.sent), "failed": notifier.failed,
                         "by_kind": pd.Series([m["kind"] for m in notifier.sent]).value_counts().to_dict()},
        },
    }


def save_results(result: dict, run_dir: Path | None = None) -> Path:
    import json

    run_dir = run_dir or get_paths().results / "simulation" / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    result["hourly"].to_csv(run_dir / "hourly.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(result["summary"], indent=2, default=str))
    return run_dir
