import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from suriamind.api.main import create_app


@pytest.fixture
def client(signed_in_client):
    return signed_in_client


def _png_bytes(panel: bool = True):
    """A dark-blue solar panel with its cell grid, or (panel=False) a plain blue square."""
    img = Image.new("RGB", (400, 300), (30, 60, 120))
    if panel:
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        for x in range(0, 400, 40):
            d.line([(x, 0), (x + 6, 300)], fill=(200, 205, 205), width=2)
        for y in range(0, 300, 30):
            d.line([(0, y), (400, y + 3)], fill=(170, 172, 170), width=1)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_state_matches_frontend_contract(client):
    d = client.get("/state").json()
    for key in ("current_output_kw", "battery_pct", "total_today_kwh", "savings_today_rm",
                "last_decision", "last_reason", "last_confidence", "last_updated",
                "panels", "agent_log"):
        assert key in d, key
    assert {"id", "location", "output_kw", "expected_kw", "status", "drop_pct"} <= d["panels"][0].keys()


def test_forecast_endpoint(client):
    d = client.get("/forecast?hours=24").json()
    assert d["count"] == 24 and d["method"] in {"prophet", "physical-estimate"}


def test_optimize_endpoint_and_validation(client):
    ok = client.post("/optimize", json={"battery_pct": 10, "forecast_kwh": 12,
                                        "grid_price": 0.4, "current_output_kw": 2})
    assert ok.json()["decision"] == "store"
    bad = client.post("/optimize", json={"battery_pct": 150, "forecast_kwh": 12,
                                         "grid_price": 0.4, "current_output_kw": 2})
    assert bad.status_code == 422


def test_vision_upload_success(client, isolated_env):
    r = client.post("/vision/analyse", data={"panel_id": "Panel-A"},
                    files={"file": ("../../evil name.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success" and body["result"]["panel_id"] == "Panel-A"
    saved = list((isolated_env / "artifacts" / "uploads").iterdir())
    assert len(saved) == 1 and "evil" not in saved[0].name    # client filename never used
    assert client.get("/state").json()["cv_results"][0]["panel_id"] == "Panel-A"


def test_vision_refuses_a_photo_that_is_not_a_panel(client, isolated_env):
    r = client.post("/vision/analyse", data={"panel_id": "Panel-A"},
                    files={"file": ("x.png", _png_bytes(panel=False), "image/png")})
    assert r.status_code == 422 and "doesn't look like a solar panel" in r.json()["detail"]
    assert not list((isolated_env / "artifacts" / "uploads").iterdir())   # nothing kept
    assert client.get("/state").json()["cv_results"] == []                  # nothing logged


def test_vision_rejects_non_images(client):
    r = client.post("/vision/analyse", data={"panel_id": "Panel-A"},
                    files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_agent_run_rules_mode_without_api_key(client):
    d = client.post("/agent/run").json()
    assert d["status"] == "success" and d["mode"] == "rules"
    assert d["decision"]["decision"] in {"store", "sell", "use"}


def test_alerts_status_without_telegram(client):
    d = client.get("/alerts").json()
    assert d["telegram_enabled"] is False and "morning" in d["kinds"]


@pytest.mark.parametrize("kind", ["test", "morning", "decision", "daily_report"])
def test_send_alert_builds_message_even_without_telegram(client, kind):
    if kind == "decision":
        client.post("/agent/run")                       # a decision must exist first
    d = client.post(f"/alerts/send/{kind}").json()
    assert d["kind"] == kind and d["delivered"] is False and "SuriaMind" in d["message"]
    hist = client.get("/alerts").json()["history"]
    assert hist[0]["message"] == f"{kind}: not configured"


def test_send_anomaly_alert_needs_an_underperforming_panel(client, monkeypatch):
    from suriamind.services import weather
    monkeypatch.setattr(weather, "current_weather", lambda *a, **k: {"irradiance_wm2": 0.0})
    from suriamind.api import live_alerts
    monkeypatch.setattr(live_alerts, "current_weather", lambda *a, **k: {"irradiance_wm2": 0.0})
    assert client.post("/alerts/send/anomaly").status_code == 409        # night: nothing to report
    monkeypatch.setattr(live_alerts, "current_weather", lambda *a, **k: {"irradiance_wm2": 900.0})
    d = client.post("/alerts/send/anomaly").json()
    assert "Low Output Detected" in d["message"] and "Panel-C" in d["message"]
    panel_c = next(p for p in client.get("/panels").json()["panels"] if p["id"] == "Panel-C")
    assert f"Shortfall: <b>{panel_c['drop_pct']}%</b>" in d["message"]   # same number as the dashboard


def test_send_alert_unknown_kind(client):
    assert client.post("/alerts/send/fireworks").status_code == 404


def test_send_alert_delivers_when_telegram_configured(client, monkeypatch):
    import requests
    calls = []

    class Ok:
        status_code = 200

        def raise_for_status(self):
            pass

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append(kw) or Ok())
    d = client.post("/alerts/send/test").json()
    assert d["delivered"] is True and calls[0]["data"]["chat_id"] == "987"
    assert client.get("/alerts").json()["history"][0]["message"] == "test: delivered"


def test_dashboard_serves_html_with_new_brand(isolated_env):
    import shutil
    from pathlib import Path
    shutil.copytree(Path(__file__).resolve().parents[1] / "frontend", isolated_env / "frontend")
    from suriamind.services import users
    users.create_user("siti", "another good password", "Siti")
    c = TestClient(create_app())
    page = c.get("/login")                      # the sign-in page is served before signing in
    assert page.status_code == 200 and 'id="si-pass"' in page.text and 'id="setupForm"' in page.text
    font = c.get("/app/fonts/plus-jakarta-sans-latin-400-normal.woff2")
    assert font.status_code == 200              # its font loads without a session
    c.post("/auth/login", json={"username": "siti", "password": "another good password"})
    r = c.get("/app/")
    assert r.status_code == 200 and "SuriaMind" in r.text and 'id="signOut"' in r.text


def test_decision_alert_needs_a_decision_first(client):
    r = client.get("/alerts/preview/decision")
    assert r.status_code == 409 and "Run SuriaMind" in r.json()["detail"]


def test_preview_alert_does_not_send(client, monkeypatch):
    import requests
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "987")
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("preview must not send"))
    client.post("/agent/run")
    d = client.get("/alerts/preview/decision").json()
    assert "Energy Decision" in d["message"]
    assert client.get("/alerts").json()["history"] == []


def test_morning_alert_from_dashboard_says_next_24_hours(client):
    msg = client.get("/alerts/preview/morning").json()["message"]
    assert "Next 24 hours:" in msg and "Today's forecast" not in msg
