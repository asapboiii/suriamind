"""The homeowner's dashboard account (one household, so one account).

The first person to open SuriaMind creates the account in the browser; after that,
sign-up is closed. Passwords are never stored: we keep a random salt and a scrypt
hash (Python's standard library, memory-hard, designed for passwords) and compare
in constant time. A one-time recovery code, hashed the same way, lets the
homeowner set a new password without a terminal. `session_version` goes up when
the password changes, which signs out every other session.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime

from suriamind.config import get_paths, get_settings

USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
MIN_PASSWORD, MAX_PASSWORD = 8, 128
MAX_NAME = 40
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}
_DUMMY_SALT = b"suriamind-dummy-salt"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # no 0/O or 1/I, easy to copy by hand
CODE_GROUPS, CODE_GROUP_LEN = 4, 4                     # XXXX-XXXX-XXXX-XXXX, 80 bits
_lock = threading.Lock()

SCHEMA = """CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    salt BLOB NOT NULL,
    pw_hash BLOB NOT NULL,
    session_version INTEGER NOT NULL DEFAULT 1,
    created TEXT NOT NULL,
    recovery_salt BLOB,
    recovery_hash BLOB)"""


class AccountError(ValueError):
    """Raised with a message that can be shown to the person using the account."""


class AccountExists(AccountError):
    """Sign-up is closed: this home already has its account."""


@dataclass(frozen=True)
class User:
    username: str
    display_name: str
    session_version: int


def _connect() -> sqlite3.Connection:
    path = get_paths().root / "artifacts" / "users.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
    for col in ("recovery_salt", "recovery_hash"):     # accounts made by version 3.1 lack these
        if col not in cols:
            conn.execute(f"ALTER TABLE users ADD COLUMN {col} BLOB")
    return conn


def _hash(secret: str, salt: bytes) -> bytes:
    return hashlib.scrypt(secret.encode("utf-8"), salt=salt, **_SCRYPT)


def normalise(username: str) -> str:
    return (username or "").strip().lower()


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"Password must be at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"Password can be at most {MAX_PASSWORD} characters.")
    if password.strip() != password:
        raise AccountError("Password can't start or end with a space.")


def validate(username: str, password: str) -> None:
    if not USERNAME_RE.match(username):
        raise AccountError("Username must be 3–32 characters: letters, numbers, dot, dash or underscore.")
    validate_password(password)


def clean_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise AccountError("Enter the name to show on your dashboard.")
    if len(name) > MAX_NAME:
        raise AccountError(f"Name can be at most {MAX_NAME} characters.")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise AccountError("Name can only contain ordinary letters, numbers and punctuation.")
    return name


def any_users() -> bool:
    with closing(_connect()) as conn:
        return conn.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def get_user(username: str) -> User | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT username, display_name, session_version FROM users WHERE username = ?",
                           (normalise(username),)).fetchone()
    return User(*row) if row else None


def homeowner_name() -> str:
    """The name the dashboard and Telegram use: the account's, else HOMEOWNER_NAME from .env."""
    with closing(_connect()) as conn:
        row = conn.execute("SELECT display_name FROM users ORDER BY created, rowid LIMIT 1").fetchone()
    return row[0] if row else get_settings().homeowner_name


def create_user(username: str, password: str, display_name: str | None = None) -> User:
    username = normalise(username)
    validate(username, password)
    name = clean_name(display_name or username)
    if get_user(username):
        raise AccountError(f"An account called '{username}' already exists.")
    salt = secrets.token_bytes(16)
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT INTO users (username, display_name, salt, pw_hash, session_version, created) "
                     "VALUES (?,?,?,?,1,?)",
                     (username, name, salt, _hash(password, salt),
                      datetime.now().isoformat(timespec="seconds")))
    return get_user(username)


def create_first_user(username: str, password: str, display_name: str) -> tuple[User, str]:
    """Sign-up from the browser: works only while the home has no account.

    Returns the new user and their recovery code (shown once, never stored in plain text).
    """
    with _lock:                         # two people pressing Create at once: only one wins
        if any_users():
            raise AccountExists("This home already has an account. Sign in instead.")
        user = create_user(username, password, display_name)
        return user, new_recovery_code(user.username)


def reset_password(username: str, password: str) -> User:
    username = normalise(username)
    validate(username, password)
    if not get_user(username):
        raise AccountError(f"There is no account called '{username}'.")
    salt = secrets.token_bytes(16)
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE users SET salt = ?, pw_hash = ?, session_version = session_version + 1 "
                     "WHERE username = ?", (salt, _hash(password, salt), username))
    return get_user(username)


def authenticate(username: str, password: str) -> User | None:
    """The user if the password is right, else None. Takes the same time either way."""
    with closing(_connect()) as conn:
        row = conn.execute("SELECT salt, pw_hash FROM users WHERE username = ?",
                           (normalise(username),)).fetchone()
    if row is None:
        _hash(password or "", _DUMMY_SALT)  # same work as a real check: no hint the name exists
        return None
    salt, stored = row
    return get_user(username) if hmac.compare_digest(_hash(password or "", salt), stored) else None


def change_password(username: str, current: str, new: str) -> User:
    validate_password(new)
    if authenticate(username, current) is None:
        raise AccountError("Your current password isn't right.")
    return reset_password(username, new)


def set_display_name(username: str, name: str) -> User:
    name = clean_name(name)
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE users SET display_name = ? WHERE username = ?", (name, normalise(username)))
    return get_user(username)


# ─── recovery codes ────────────────────────────────────────────────────────────
def _normalise_code(code: str) -> str:
    return "".join(c for c in (code or "").upper() if c.isalnum())


def new_recovery_code(username: str) -> str:
    """Make a new recovery code for the user (the old one stops working) and return it."""
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_GROUPS * CODE_GROUP_LEN))
    salt = secrets.token_bytes(16)
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE users SET recovery_salt = ?, recovery_hash = ? WHERE username = ?",
                     (salt, _hash(raw, salt), normalise(username)))
    return "-".join(raw[i:i + CODE_GROUP_LEN] for i in range(0, len(raw), CODE_GROUP_LEN))


def has_recovery_code(username: str) -> bool:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT recovery_hash FROM users WHERE username = ?",
                           (normalise(username),)).fetchone()
    return bool(row and row[0])


def recover(username: str, code: str, new_password: str) -> tuple[User, str] | None:
    """Set a new password with the recovery code. Returns (user, next recovery code), or None.

    The code is used up: a new one is made and must be saved again.
    """
    validate_password(new_password)
    with closing(_connect()) as conn:
        row = conn.execute("SELECT recovery_salt, recovery_hash FROM users WHERE username = ?",
                           (normalise(username),)).fetchone()
    given = _normalise_code(code)
    if not row or not row[1]:
        _hash(given, _DUMMY_SALT)          # same work either way: no hint whether the name exists
        return None
    if not hmac.compare_digest(_hash(given, row[0]), row[1]):
        return None
    user = reset_password(username, new_password)
    return user, new_recovery_code(user.username)
