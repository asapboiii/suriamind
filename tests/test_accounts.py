"""Creating the account in the browser, recovery codes, and account settings."""
import re
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from suriamind.api.main import create_app
from suriamind.services import users

PW = "correct horse battery"
CODE = re.compile(r"^[A-HJ-NP-Z2-9]{4}(-[A-HJ-NP-Z2-9]{4}){3}$")


@pytest.fixture
def client(isolated_env):
    return TestClient(create_app())


def setup(client, **over):
    body = {"username": "haziq", "display_name": "Haziq", "password": PW, **over}
    return client.post("/auth/setup", json=body)


# ── first-run sign-up ─────────────────────────────────────────────────────────
def test_status_says_whether_the_home_has_an_account(client):
    assert client.get("/auth/status").json() == {"has_account": False}
    setup(client)
    assert client.get("/auth/status").json() == {"has_account": True}


def test_setup_creates_signs_in_and_gives_a_recovery_code(client):
    r = setup(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["display_name"] == "Haziq" and CODE.match(body["recovery_code"])
    assert client.get("/state").status_code == 200              # already signed in
    assert client.get("/auth/me").json()["has_recovery_code"] is True


def test_sign_up_closes_after_the_first_account(client):
    setup(client)
    other = TestClient(create_app())
    r = setup(other, username="intruder")
    assert r.status_code == 409 and "already has an account" in r.json()["detail"]
    assert users.get_user("intruder") is None
    assert other.get("/state").status_code == 401                 # and it signed nobody in


@pytest.mark.parametrize("over,msg", [
    ({"username": "a b"}, "3–32"), ({"password": "short"}, "at least 8"),
    ({"display_name": "   "}, "name to show"), ({"display_name": "x" * 41}, "at most 40")])
def test_setup_rules(client, over, msg):
    r = setup(client, **over)
    assert r.status_code == 400 and msg in r.json()["detail"]
    assert client.get("/auth/status").json() == {"has_account": False}


def test_two_people_creating_at_once_only_one_wins(isolated_env):
    results = []

    def go(name):
        try:
            users.create_first_user(name, PW, name)
            results.append("ok")
        except users.AccountExists:
            results.append("closed")

    threads = [threading.Thread(target=go, args=(f"user{i}",)) for i in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["closed"] * 4 + ["ok"]


def test_setup_is_reachable_without_signing_in_but_settings_are_not(client):
    assert client.post("/auth/password", json={"current_password": PW, "new_password": PW}).status_code == 401
    assert client.patch("/auth/me", json={"display_name": "X"}).status_code == 401
    assert client.post("/auth/recovery-code", json={"password": PW}).status_code == 401


# ── the name on the dashboard and in Telegram ─────────────────────────────────
def test_dashboard_and_telegram_use_the_account_name(client):
    setup(client)
    assert client.get("/state").json()["homeowner"] == "Haziq"
    assert "Good morning, Haziq" in client.get("/alerts/preview/morning").json()["message"]
    client.patch("/auth/me", json={"display_name": "  Ammar   Haziq "})
    assert client.get("/state").json()["homeowner"] == "Ammar Haziq"


def test_without_an_account_the_env_name_is_used(isolated_env):
    assert users.homeowner_name() == "Ahmad"                     # HOMEOWNER_NAME default


def test_bad_display_name_is_refused(client):
    setup(client)
    assert client.patch("/auth/me", json={"display_name": ""}).status_code == 400
    assert client.patch("/auth/me", json={"display_name": "a\x00b"}).status_code == 400


# ── recovery code ─────────────────────────────────────────────────────────────
def test_recover_with_the_code_then_it_is_used_up(client):
    code = setup(client).json()["recovery_code"]
    fresh = TestClient(create_app())
    messy = code.lower().replace("-", " ")                      # typed by hand: case and dashes don't matter
    r = fresh.post("/auth/recover", json={"username": "Haziq", "recovery_code": messy,
                                          "new_password": "a brand new password"})
    assert r.status_code == 200, r.text
    new_code = r.json()["recovery_code"]
    assert CODE.match(new_code) and new_code != code
    assert fresh.get("/state").status_code == 200               # signed in
    assert client.get("/state").status_code == 401              # the old session was signed out
    assert users.authenticate("haziq", PW) is None
    assert users.authenticate("haziq", "a brand new password")
    again = fresh.post("/auth/recover", json={"username": "haziq", "recovery_code": code,
                                              "new_password": "another new password"})
    assert again.status_code == 401                             # the old code no longer works


def test_wrong_code_and_unknown_user_get_the_same_answer(client):
    setup(client)
    a = client.post("/auth/recover", json={"username": "haziq", "recovery_code": "AAAA-AAAA-AAAA-AAAA",
                                           "new_password": "a brand new password"})
    b = client.post("/auth/recover", json={"username": "nobody", "recovery_code": "AAAA-AAAA-AAAA-AAAA",
                                           "new_password": "a brand new password"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()
    assert users.authenticate("haziq", PW)                       # nothing changed


def test_recovery_locks_after_five_wrong_codes(client):
    code = setup(client).json()["recovery_code"]
    body = {"username": "haziq", "recovery_code": "AAAA-AAAA-AAAA-AAAA",
            "new_password": "a brand new password"}
    for _ in range(5):
        client.post("/auth/recover", json=body)
    r = client.post("/auth/recover", json={**body, "recovery_code": code})
    assert r.status_code == 429                                   # even the right code waits


def test_recover_checks_the_new_password(client):
    code = setup(client).json()["recovery_code"]
    r = client.post("/auth/recover",
                    json={"username": "haziq", "recovery_code": code, "new_password": "short"})
    assert r.status_code == 400 and "at least 8" in r.json()["detail"]
    assert users.authenticate("haziq", PW)


def test_new_recovery_code_needs_the_password(client):
    old = setup(client).json()["recovery_code"]
    assert client.post("/auth/recovery-code", json={"password": "wrong password"}).status_code == 400
    new = client.post("/auth/recovery-code", json={"password": PW}).json()["recovery_code"]
    assert CODE.match(new) and new != old
    r = client.post("/auth/recover", json={"username": "haziq", "recovery_code": old,
                                           "new_password": "a brand new password"})
    assert r.status_code == 401                                   # only the newest code works


def test_code_is_stored_hashed(client, isolated_env):
    code = setup(client).json()["recovery_code"]
    raw = sqlite3.connect(isolated_env / "artifacts" / "users.db").execute("SELECT * FROM users").fetchall()
    blob = b"".join(v if isinstance(v, bytes) else str(v).encode() for v in raw[0])
    assert code.encode() not in blob and code.replace("-", "").encode() not in blob


# ── change password ───────────────────────────────────────────────────────────
def test_change_password_keeps_this_device_and_signs_out_others(client):
    setup(client)
    other = TestClient(create_app())
    other.post("/auth/login", json={"username": "haziq", "password": PW})
    assert other.get("/state").status_code == 200
    bad = client.post("/auth/password",
                      json={"current_password": "wrong password", "new_password": "new password 1"})
    assert bad.status_code == 400 and "current password" in bad.json()["detail"]
    ok = client.post("/auth/password", json={"current_password": PW, "new_password": "new password 1"})
    assert ok.status_code == 200
    assert client.get("/state").status_code == 200              # this device stays signed in
    assert other.get("/state").status_code == 401               # the other one is signed out
    assert users.authenticate("haziq", "new password 1")


# ── accounts made by version 3.1 ──────────────────────────────────────────────
def test_old_account_table_is_upgraded(isolated_env):
    path = isolated_env / "artifacts" / "users.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE users (username TEXT PRIMARY KEY, display_name TEXT NOT NULL, "
                 "salt BLOB NOT NULL, pw_hash BLOB NOT NULL, session_version INTEGER NOT NULL DEFAULT 1, "
                 "created TEXT NOT NULL)")
    conn.commit()
    conn.close()
    users.create_user("haziq", PW, "Haziq")                      # same INSERT as before, on the old table
    assert users.has_recovery_code("haziq") is False
    assert CODE.match(users.new_recovery_code("haziq"))
    assert users.has_recovery_code("haziq") is True
