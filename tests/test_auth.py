"""Sign-in: accounts, password storage, session cookies and the request guard."""
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from suriamind.api import auth
from suriamind.api.main import create_app
from suriamind.services import users

PW = "correct horse battery"


@pytest.fixture
def app_client(isolated_env):
    return TestClient(create_app())


# ── account store ─────────────────────────────────────────────────────────────
def test_password_is_never_stored_in_plain_text(isolated_env):
    users.create_user("Ahmad", PW, "Ahmad")
    raw = sqlite3.connect(isolated_env / "artifacts" / "users.db").execute("SELECT * FROM users").fetchall()
    assert PW.encode() not in b"".join(v if isinstance(v, bytes) else str(v).encode() for v in raw[0])
    assert raw[0][0] == "ahmad"                                  # usernames are case-insensitive


def test_authenticate_right_wrong_and_unknown():
    users.create_user("ahmad", PW)
    assert users.authenticate("AHMAD", PW).username == "ahmad"
    assert users.authenticate("ahmad", "wrong password") is None
    assert users.authenticate("nobody", PW) is None


@pytest.mark.parametrize("name,pw,msg", [
    ("ab", PW, "3–32"), ("bad name", PW, "3–32"),
    ("ahmad", "short", "at least 8"), ("ahmad", " spaced pass ", "space")])
def test_account_rules(name, pw, msg):
    with pytest.raises(users.AccountError, match=msg):
        users.create_user(name, pw)


def test_duplicate_and_reset():
    users.create_user("ahmad", PW)
    with pytest.raises(users.AccountError, match="already exists"):
        users.create_user("ahmad", PW)
    users.reset_password("ahmad", "a brand new password")
    assert users.authenticate("ahmad", PW) is None
    assert users.authenticate("ahmad", "a brand new password")
    with pytest.raises(users.AccountError, match="no account"):
        users.reset_password("ghost", "a brand new password")


# ── tokens ────────────────────────────────────────────────────────────────────
def test_token_roundtrip_tamper_expiry_and_revocation():
    u = users.create_user("ahmad", PW)
    tok = auth.make_token(u)
    assert auth.read_token(tok).username == "ahmad"
    body, sig = tok.split(".")
    forged_body = auth._b64(b"ahmad|1|9999999999")
    assert auth.read_token(f"{forged_body}.{sig}") is None        # edited token
    assert auth.read_token(tok[:-2] + "AA") is None               # bad signature
    assert auth.read_token("garbage") is None and auth.read_token(None) is None
    assert auth.read_token(auth.make_token(u, hours=-1)) is None  # expired
    users.reset_password("ahmad", "a brand new password")
    assert auth.read_token(tok) is None                           # password reset signs out


def test_secret_is_kept_between_restarts(isolated_env):
    first = auth._secret()
    assert auth._secret() == first and (isolated_env / "artifacts" / ".session_secret").exists()


def test_session_secret_from_env_must_be_long(isolated_env, monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "short")
    file_secret = auth._secret()                                  # too short: ignored
    assert file_secret != b"short"
    monkeypatch.setenv("SESSION_SECRET", "x" * 40)
    assert auth._secret() == b"x" * 40
    monkeypatch.setenv("SESSION_SECRET", "")
    assert auth._secret() == file_secret                          # empty: the generated one


# ── guard ─────────────────────────────────────────────────────────────────────
def test_everything_is_locked_until_signed_in(app_client):
    for path in ("/state", "/forecast", "/alerts", "/panels", "/weather", "/auth/me"):
        assert app_client.get(path).status_code == 401, path
    assert app_client.post("/agent/run").status_code == 401
    assert app_client.post("/alerts/send/test").status_code == 401
    for page in ("/", "/app/", "/docs"):
        r = app_client.get(page, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"].startswith("/login?next="), page


def test_public_paths_stay_open(app_client):
    assert app_client.get("/health").status_code == 200
    assert app_client.post("/auth/login", json={"username": "x", "password": "y"}).status_code == 401


def test_sign_in_sign_out_cycle(app_client):
    users.create_user("ahmad", PW, "Ahmad")
    bad = app_client.post("/auth/login", json={"username": "ahmad", "password": "nope nope"})
    assert bad.status_code == 401 and bad.json()["detail"] == "Wrong username or password."
    ok = app_client.post("/auth/login", json={"username": "Ahmad", "password": PW})
    assert ok.status_code == 200 and ok.json()["display_name"] == "Ahmad"
    cookie = ok.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert app_client.get("/state").status_code == 200
    assert app_client.get("/auth/me").json()["username"] == "ahmad"
    assert app_client.get("/", follow_redirects=False).headers["location"] == "/app/"
    app_client.post("/auth/logout")
    assert app_client.get("/state").status_code == 401


def test_same_message_for_wrong_password_and_unknown_user(app_client):
    users.create_user("ahmad", PW)
    a = app_client.post("/auth/login", json={"username": "ahmad", "password": "wrong password"}).json()
    b = app_client.post("/auth/login", json={"username": "nobody", "password": "wrong password"}).json()
    assert a == b                                                # no hint whether the name exists


def test_first_run_message_when_no_account(app_client):
    r = app_client.post("/auth/login", json={"username": "ahmad", "password": PW})
    assert r.status_code == 401 and "Create one first" in r.json()["detail"]


def test_lockout_after_five_wrong_passwords(app_client, monkeypatch):
    users.create_user("ahmad", PW)
    for _ in range(5):
        app_client.post("/auth/login", json={"username": "ahmad", "password": "wrong password"})
    r = app_client.post("/auth/login", json={"username": "ahmad", "password": PW})   # even the right one
    assert r.status_code == 429 and "Try again in" in r.json()["detail"]
    real = time.time
    monkeypatch.setattr(auth.time, "time", lambda: real() + auth.LOCK_SECONDS + 1)
    assert app_client.post("/auth/login", json={"username": "ahmad", "password": PW}).status_code == 200


@pytest.mark.parametrize("target,expected", [("/app/#alerts", "/app/#alerts"), ("//evil.com", "/app/"),
                                             ("https://evil.com", "/app/"), ("/\\evil.com", "/app/"),
                                             (None, "/app/")])
def test_no_redirect_to_other_websites(target, expected):
    assert auth.safe_next(target) == expected


def test_signed_in_user_skips_login_page(signed_in_client):
    r = signed_in_client.get("/login?next=//evil.com", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/app/"


def test_secure_cookie_flag_for_https(app_client, monkeypatch):
    users.create_user("ahmad", PW)
    monkeypatch.setenv("COOKIE_SECURE", "true")
    r = app_client.post("/auth/login", json={"username": "ahmad", "password": PW})
    assert "secure" in r.headers["set-cookie"].lower()
