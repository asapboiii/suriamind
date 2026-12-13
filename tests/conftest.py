"""Shared fixtures: every test runs in a throw-away project folder with no network."""
import pytest
import requests


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SURIAMIND_HOME", str(tmp_path))
    for key in ("DEEPSEEK_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AUTO_ALERTS", "false")   # no background loop inside tests

    def no_network(*args, **kwargs):
        raise requests.ConnectionError("network disabled in tests")

    monkeypatch.setattr(requests, "get", no_network)
    monkeypatch.setattr(requests, "post", no_network)

    from suriamind.api import auth
    from suriamind.api.dashboard_state import dashboard
    from suriamind.services import anomaly, forecast, weather
    auth.reset_lockouts()
    weather.clear_cache()
    forecast._load_cached.cache_clear()
    anomaly._load_cached.cache_clear()
    dashboard.reset()
    yield tmp_path


@pytest.fixture
def signed_in_client(isolated_env):
    """A test client already signed in as the homeowner 'ahmad'."""
    from fastapi.testclient import TestClient

    from suriamind.api.main import create_app
    from suriamind.services import users
    users.create_user("ahmad", "correct horse battery", "Ahmad")
    client = TestClient(create_app())
    r = client.post("/auth/login", json={"username": "ahmad", "password": "correct horse battery"})
    assert r.status_code == 200, r.text
    return client
