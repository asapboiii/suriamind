"""Automatic alerts: what the autopilot sends by itself, and when (with a fake clock)."""
import time
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from suriamind.alerts import telegram
from suriamind.api import live_alerts
from suriamind.api.autopilot import Autopilot
from suriamind.api.dashboard_state import dashboard
from suriamind.services import memory

DAY = datetime(2026, 12, 9)


def at(h, m=0, day=0):
    return DAY.replace(day=DAY.day + day, hour=h, minute=m)


@pytest.fixture
def phone(monkeypatch):
    """Telegram switched on; messages land in a list instead of the internet."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    inbox = []
    monkeypatch.setattr(telegram, "send_text", lambda text: inbox.append(text) or True)
    return inbox


@pytest.fixture
def sun(monkeypatch):
    """Sunlight follows the fake clock: bright 7 AM–7 PM, dark otherwise."""
    state = {"wm2": 0.0}
    monkeypatch.setattr(live_alerts, "current_weather", lambda *a, **k: {"irradiance_wm2": state["wm2"]})
    return state


def tick(pilot, sun, when):
    sun["wm2"] = 900.0 if 7 <= when.hour < 19 else 0.0
    return pilot.tick(when)


def test_a_normal_day(phone, sun):
    p = Autopilot()
    assert tick(p, sun, at(6, 59)) == []                          # before 7 AM: nothing
    assert tick(p, sun, at(7, 0)) == ["morning", "anomaly"]       # forecast + Panel-C is 18% low
    assert "Good morning" in phone[0] and "Low Output" in phone[1] and "Panel-C" in phone[1]
    assert tick(p, sun, at(7, 1)) == []                           # never twice
    assert tick(p, sun, at(13, 0)) == []                          # Panel-C: once a day only
    assert tick(p, sun, at(20, 0)) == ["daily_report"]
    assert "Daily Report" in phone[-1]
    assert tick(p, sun, at(22, 0)) == []
    assert tick(p, sun, at(7, 5, day=1)) == ["morning", "anomaly"]  # next day starts again
    hist = memory.recent(20, kind="telegram")
    assert hist[0]["message"] == "anomaly: delivered (automatic)" and len(hist) == 5


def test_restart_does_not_repeat_messages(phone, sun):
    assert tick(Autopilot(), sun, at(7, 0)) == ["morning", "anomaly"]
    assert tick(Autopilot(), sun, at(7, 30)) == []                # new process, same day


def test_late_start_skips_a_missed_morning(phone, sun):
    assert "morning" not in tick(Autopilot(), sun, at(11, 0))     # 7–9:59 AM only


def test_decision_alerts_follow_the_simulation_rules(phone, sun, monkeypatch):
    p = Autopilot()
    monkeypatch.setitem(dashboard.data, "battery_pct", 10.0)      # low battery → store
    assert "decision" in tick(p, sun, at(10, 0))
    assert "STORE" in next(m for m in phone if "Energy Decision" in m)
    assert "decision" not in tick(p, sun, at(10, 10))             # unchanged: quiet
    monkeypatch.setitem(dashboard.data, "battery_pct", 95.0)
    monkeypatch.setitem(dashboard.data, "grid_price_rm", 0.45)    # full battery, good price → sell
    assert "decision" not in tick(p, sun, at(11, 0))              # < 3 h since the last one
    monkeypatch.setitem(dashboard.data, "battery_pct", 10.0)
    assert "decision" not in tick(p, sun, at(22, 0))              # night: quiet even though it changed
    assert dashboard.data["last_decision"] == "store"


def test_use_is_not_announced(phone, sun):
    tick(Autopilot(), sun, at(10, 0))
    assert dashboard.data["last_decision"] == "use"
    assert not any("Energy Decision" in m for m in phone)


def test_failed_send_is_retried_later_not_every_minute(sun, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    calls = []
    monkeypatch.setattr(telegram, "send_text", lambda text: calls.append(text) and False)
    p = Autopilot()
    sun["wm2"] = 0.0
    p.tick(at(20, 0))
    p.tick(at(20, 5))                                             # waiting: no new attempt
    assert len(calls) == 1
    assert memory.recent(1, kind="telegram")[0]["message"] == "daily_report: failed (automatic)"
    monkeypatch.setattr(telegram, "send_text", lambda text: True)
    assert p.tick(at(20, 16)) == ["daily_report"]                 # retried after 15 minutes


def test_without_telegram_it_still_decides_but_sends_nothing(sun):
    assert Autopilot().tick(at(7, 0)) == []
    assert dashboard.data["last_confidence"] > 0                  # a decision was made
    assert memory.recent(5, kind="telegram") == []


def test_decisions_are_logged_only_when_they_change(sun):
    p = Autopilot()
    for minute in (0, 5, 10, 15):
        p.tick(at(10, minute))
    assert sum(e["type"] == "decision" for e in dashboard.data["agent_log"]) == 1


def test_status_lists_the_schedule(signed_in_client, phone, sun):
    from suriamind.api.autopilot import autopilot
    autopilot.tick(at(7, 0))
    d = signed_in_client.get("/alerts/auto").json()
    rules = {r["kind"]: r for r in d["rules"]}
    assert d["enabled"] is False and d["telegram_enabled"] is True   # tests run with AUTO_ALERTS=false
    assert rules["morning"]["when"] == "Every day at 7 AM"
    assert rules["morning"]["last_sent"].startswith("2026-12-09T07:00")
    assert rules["daily_report"]["when"] == "Every day at 8 PM" and rules["daily_report"]["last_sent"] is None
    assert "between 7 AM and 9 PM" in rules["decision"]["when"]
    assert "15%" in rules["anomaly"]["when"]


def test_panel_fault_photo_is_recorded(signed_in_client, phone, monkeypatch):
    import io

    from PIL import Image

    import suriamind.api.routes.vision as vision_route
    monkeypatch.setattr(vision_route, "predict", lambda path: {
        "fault_type": "dust", "severity": "warning", "confidence": 88, "method": "heuristic",
        "recommendation": "Clean the panel."})
    sent = []
    monkeypatch.setattr(vision_route, "notify_cv_fault", lambda *a: sent.append(a) or True)
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    r = signed_in_client.post("/vision/analyse", data={"panel_id": "Panel-C"},
                              files={"file": ("p.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200 and len(sent) == 1
    assert memory.recent(1, kind="telegram")[0]["message"] == "panel_fault: delivered (automatic)"
    rules = {x["kind"]: x for x in signed_in_client.get("/alerts/auto").json()["rules"]}
    assert rules["panel_fault"]["last_sent"] is not None


def test_server_starts_and_stops_the_autopilot(isolated_env, monkeypatch):
    from suriamind.api import autopilot as mod
    from suriamind.api.main import create_app
    monkeypatch.setenv("AUTO_ALERTS", "true")
    monkeypatch.setattr(mod.autopilot, "_last_check", None)
    with TestClient(create_app()):
        for _ in range(50):                                       # the first check runs at start-up
            if mod.autopilot._last_check:
                break
            time.sleep(0.1)
        assert mod.autopilot._last_check is not None
    # leaving the block shut the server down; the loop was cancelled without errors
