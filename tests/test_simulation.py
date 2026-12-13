"""Simulation: energy accounting, alert policy, Telegram payloads and the CLI guard rails."""
import json
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from suriamind.data.preprocess import DEMO_MARKER, chronological_split
from suriamind.data.synthetic import make_synthetic_hourly, make_toy_panel_images
from suriamind.models import anomaly
from suriamind.simulation.battery import Battery, apply_decision
from suriamind.simulation.household import LOAD_SHAPE, consumption_multiplier, hourly_load_kw
from suriamind.simulation.notifier import Notifier
from suriamind.simulation.replay import FaultInjection, ReplayConfig, complete_days, inject_fault, run_replay


# ── battery and energy flows ──────────────────────────────────────────────────
@pytest.mark.parametrize("decision", ["use", "store", "sell"])
def test_energy_is_conserved(decision):
    rng = np.random.default_rng(0)
    bat = Battery(capacity_kwh=10, soc_kwh=5)
    for _ in range(300):
        solar, load = rng.uniform(0, 5), rng.uniform(0, 3)
        f = apply_decision(decision, solar, load, bat, floor_pct=20)
        assert f.solar_to_load + f.to_battery + f.exported == pytest.approx(solar)
        assert f.solar_to_load + f.from_battery + f.imported == pytest.approx(load)
        assert 0 <= bat.soc_kwh <= bat.capacity_kwh + 1e-9


def test_store_keeps_battery_and_sell_skips_charging():
    bat = Battery(capacity_kwh=10, soc_kwh=8)
    night = apply_decision("store", 0, 1.0, bat, 20)
    assert night.from_battery == 0 and night.imported == pytest.approx(1.0)
    sunny = apply_decision("sell", 4.0, 1.0, bat, 20)
    assert sunny.to_battery == 0 and sunny.exported == pytest.approx(3.0)


def test_battery_respects_floor_and_rate():
    bat = Battery(capacity_kwh=10, soc_kwh=2.5, max_rate_kw=3)
    assert bat.discharge(5, floor_pct=20) == pytest.approx(0.5)
    assert Battery(capacity_kwh=10, soc_kwh=0).charge(10) == pytest.approx(3)


def test_no_battery_means_passive_export():
    f = apply_decision("use", 4.0, 1.0, Battery(capacity_kwh=0, soc_kwh=0), 20)
    assert f.exported == pytest.approx(3.0) and f.from_battery == 0


# ── household ─────────────────────────────────────────────────────────────────
def test_load_shape_sums_to_daily_total():
    assert LOAD_SHAPE.sum() == pytest.approx(1)
    assert sum(hourly_load_kw(h, 12) for h in range(24)) == pytest.approx(12)


def test_consumption_multiplier(tmp_path):
    csv = tmp_path / "c.csv"
    values = [100 + (20 if m % 12 in (4, 5) else 0) for m in range(24)]
    pd.DataFrame({"date": pd.date_range("2022-01-01", periods=24, freq="MS"),
                  "sector": "local_domestic", "consumption": values}).to_csv(csv, index=False)
    assert consumption_multiplier(5, csv) > 1.0 > consumption_multiplier(1, csv)
    assert consumption_multiplier(5, None) == 1.0
    (tmp_path / "bad.csv").write_text("x,y\n1,2\n")
    assert consumption_multiplier(5, tmp_path / "bad.csv") == 1.0


# ── data selection ────────────────────────────────────────────────────────────
def test_complete_days_reindexes_and_skips_short_days():
    df = make_synthetic_hourly(3)
    df = df.drop(index=[5, 6]).drop(index=range(48, 60))  # day 1: 2 gaps; day 2: half missing
    days = complete_days(df)
    assert len(days) == 2 and all(len(d) == 24 for d in days)
    assert not days[0]["ac_power_kw"].isna().any()


def test_inject_fault_only_touches_window():
    days = complete_days(make_synthetic_hourly(2))
    out = inject_fault(days, FaultInjection(day_index=1, start_hour=10, end_hour=13, drop=0.5))
    assert not out[0]["fault_injected"].any()
    hit = out[1]["fault_injected"]
    assert set(out[1].loc[hit, "hour"]) <= {10, 11, 12}
    assert out[1].loc[hit, "ac_power_kw"].to_numpy() == pytest.approx(days[1].loc[hit, "ac_power_kw"] * 0.5)


# ── full replay ───────────────────────────────────────────────────────────────
def _replay(tmp_path, days=3, narrator=None, image=True):
    df = make_synthetic_hourly(40)
    anomaly.save(anomaly.train(chronological_split(df)[0]))
    img = None
    if image:
        make_toy_panel_images(tmp_path / "imgs", per_class=1)
        img = next((tmp_path / "imgs" / "dust").glob("*.jpg"))
    printed = []
    n = Notifier(dry_run=True, printer=printed.append)
    cfg = ReplayConfig(days=days, fault=FaultInjection(day_index=1), fault_image=img)
    return run_replay(df, cfg, n, narrator=narrator), printed


def test_replay_sends_every_alert_type(tmp_path):
    result, printed = _replay(tmp_path)
    kinds = result["summary"]["messages"]["by_kind"]
    assert kinds["morning"] == 3 and kinds["daily_report"] == 3
    assert kinds["decision"] >= 1 and kinds["anomaly"] >= 1 and kinds["photo_diagnosis"] == 1
    assert all("Replay ·" in p for p in printed)          # every message carries the simulated time
    assert any("Low Output Detected" in p for p in printed)


def test_replay_detects_the_injected_fault(tmp_path):
    ad = _replay(tmp_path)[0]["summary"]["anomaly_detection"]
    assert ad["injected_fault_hours"] == 5
    assert ad["injected_hours_detected"] >= 4


def test_replay_hourly_energy_balances_and_baselines_make_sense(tmp_path):
    result, _ = _replay(tmp_path)
    h = result["hourly"]
    assert len(h) == 72
    assert np.allclose(h["solar_to_load"] + h["to_battery"] + h["exported"], h["solar_kwh"], atol=1e-3)
    assert np.allclose(h["solar_to_load"] + h["from_battery"] + h["imported"], h["load_kwh"], atol=1e-3)
    p = result["summary"]["policies"]
    assert p["passive_no_battery"]["imported_kwh"] >= p["self_consumption"]["imported_kwh"]
    assert p["suriamind"]["solar_kwh"] == p["passive_no_battery"]["solar_kwh"]  # same fault, same sun


def test_decision_messages_skip_night_and_normal_use(tmp_path):
    import re

    from suriamind.simulation.replay import QUIET_HOURS
    _, printed = _replay(tmp_path)
    decisions = [p for p in printed if "Energy Decision" in p]
    assert 1 <= len(decisions) <= 9                       # a few per day, not every hour
    hours = [int(re.search(r", (\d\d):00", p).group(1)) for p in decisions]
    assert not set(hours) & QUIET_HOURS
    assert all("Action: USE" not in p for p in decisions)


def test_small_shortfalls_do_not_alert(tmp_path):
    result, _ = _replay(tmp_path, image=False)
    h = result["hourly"]
    alerted = h[h["alerted"]]
    shortfall = (alerted["forecast_kw"] - alerted["solar_kwh"]) / alerted["forecast_kw"] * 100
    assert (shortfall >= 15).all() and (alerted["forecast_kw"] >= 0.5).all()
    assert result["summary"]["anomaly_detection"]["alerts_during_injected_fault"] == 1


def test_anomaly_alerts_are_throttled(tmp_path):
    result, _ = _replay(tmp_path, image=False)
    flagged = int(result["hourly"]["anomaly"].sum())
    assert result["summary"]["messages"]["by_kind"]["anomaly"] < max(flagged, 2)


def test_narrator_text_is_added_to_daily_report(tmp_path):
    _, printed = _replay(tmp_path, days=1, narrator=lambda day: "Sunny day, run the washer at noon.",
                         image=False)
    assert any("Sunny day, run the washer" in p for p in printed)


def test_llm_narrator_with_fake_model():
    from langchain_core.messages import AIMessage

    from suriamind.simulation.narrator import make_llm_narrator

    class Fake:
        def invoke(self, messages):
            assert "Generated 20.0 kWh" in messages[1].content
            return AIMessage(content="Good solar day.")

    text = make_llm_narrator(Fake())({"date": "2020-06-10", "solar": 20, "load": 12, "exported": 6,
                                      "imported": 2, "savings_rm": 5.5, "battery_pct": 80,
                                      "tomorrow_kwh": None})
    assert text == "Good solar day."


# ── Telegram payload (network mocked) ─────────────────────────────────────────
class _Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._body = status, body or {"ok": True}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))


def test_notifier_sends_real_telegram_payload(monkeypatch):
    import requests
    calls = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append((url, kw)) or _Resp())
    n = Notifier(dry_run=False, min_interval_s=0)
    n.text("morning", "<b>hello</b>", pd.Timestamp("2020-06-10 07:00").to_pydatetime())
    url, kw = calls[0]
    assert url == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert kw["data"]["chat_id"] == "987" and kw["data"]["parse_mode"] == "HTML"
    assert kw["data"]["text"].startswith("🧪 <i>Replay · Wed 10 Jun 2020, 07:00</i>")
    assert n.sent[0]["delivered"] and n.failed == 0


def test_telegram_waits_and_retries_on_rate_limit(monkeypatch):
    import requests

    from suriamind.alerts import telegram
    replies = [_Resp(429, {"ok": False, "parameters": {"retry_after": 0}}), _Resp()]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    monkeypatch.setattr(requests, "post", lambda url, **kw: replies.pop(0))
    assert telegram.send_text("hi") is True and not replies


def test_notifier_counts_failures_and_caps_messages(monkeypatch):
    import requests
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    monkeypatch.setattr(requests, "post", lambda url, **kw: _Resp(401))
    n = Notifier(dry_run=False, min_interval_s=0, max_messages=2)
    when = pd.Timestamp("2020-06-10").to_pydatetime()
    for _ in range(5):
        n.text("x", "y", when)
    assert len(n.sent) == 2 and n.failed == 2


# ── command-line guard rails ──────────────────────────────────────────────────
def _run_script(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["08_simulate.py", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path("scripts/08_simulate.py", run_name="__main__")
    return exc.value.code


def test_cli_refuses_demo_data_and_missing_telegram(isolated_env, monkeypatch, capsys):
    from suriamind.config import get_paths
    p = get_paths()
    p.ensure()
    make_synthetic_hourly(40).to_csv(p.data_processed / "merged_hourly.csv", index=False)
    (p.data_processed / DEMO_MARKER).write_text("demo")
    assert _run_script(monkeypatch, "--dry-run") == 1
    assert "SYNTHETIC" in capsys.readouterr().out
    assert _run_script(monkeypatch, "--allow-demo") == 1            # no Telegram configured
    assert "Telegram is not configured" in capsys.readouterr().out


def test_cli_dry_run_writes_results(isolated_env, monkeypatch):
    from suriamind.config import get_paths
    p = get_paths()
    p.ensure()
    make_synthetic_hourly(40).to_csv(p.data_processed / "merged_hourly.csv", index=False)
    assert _run_script(monkeypatch, "--dry-run", "--days", "2", "--no-fault") == 0
    run = next((p.results / "simulation").iterdir())
    summary = json.loads((run / "summary.json").read_text())
    assert summary["period"]["days"] == 2 and (run / "hourly.csv").exists()
