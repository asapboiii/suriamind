"""Sign-in for the dashboard: a signed session cookie and a guard on every request.

The first visitor creates the home's account in the browser (/auth/setup); after
that, sign-up is closed. A forgotten password is reset with the recovery code shown
when the account was made (/auth/recover). No terminal is needed for either.

Token = base64url("username|session_version|expiry") + "." + HMAC-SHA256 signature.
The secret comes from SESSION_SECRET in .env, or is generated once and kept in
artifacts/.session_secret (so signing in survives a server restart).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
import time
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from suriamind.config import get_paths, get_settings
from suriamind.services import users

log = logging.getLogger(__name__)

COOKIE = "suriamind_session"
SESSION_HOURS = 12
MAX_FAILS, LOCK_SECONDS = 5, 60
PUBLIC_PATHS = {"/login", "/auth/login", "/auth/status", "/auth/setup", "/auth/recover",
                "/health", "/favicon.ico"}
PUBLIC_PREFIXES = ("/app/fonts/",)
PAGE_PREFIXES = ("/app", "/docs", "/redoc", "/openapi.json")   # browser pages → redirect, not 401

router = APIRouter(tags=["auth"])
_fails: dict[str, list[float]] = {}  # "kind:username" → [failed attempts, locked until]


# ─── tokens ────────────────────────────────────────────────────────────────────
def _secret() -> bytes:
    env = get_settings().session_secret
    if env and not env.startswith("your_"):
        if len(env) >= 32:
            return env.encode()
        log.warning("SESSION_SECRET is shorter than 32 characters, so it is ignored; "
                    "using artifacts/.session_secret instead")
    path = get_paths().root / "artifacts" / ".session_secret"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32))
        try:
            path.chmod(0o600)
        except OSError:  # Windows: permissions work differently
            pass
    return path.read_text().strip().encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def make_token(user: users.User, hours: float = SESSION_HOURS) -> str:
    body = _b64(f"{user.username}|{user.session_version}|{int(time.time() + hours * 3600)}".encode())
    sig = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(token: str | None) -> users.User | None:
    """The signed-in user, or None if the token is missing, forged, expired or revoked."""
    if not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    good = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        return None
    try:
        username, version, expiry = _unb64(body).decode().split("|")
        if int(expiry) < time.time():
            return None
    except (ValueError, UnicodeDecodeError):
        return None
    user = users.get_user(username)
    return user if user and str(user.session_version) == version else None


# ─── guard ─────────────────────────────────────────────────────────────────────
def is_public(path: str) -> bool:
    return path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES)


def safe_next(target: str | None) -> str:
    """Only allow returning to a page on this site (no open redirects)."""
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return "/app/"


async def guard(request: Request, call_next):
    path = request.url.path
    if is_public(path):
        return await call_next(request)
    user = read_token(request.cookies.get(COOKIE))
    if user:
        request.state.user = user
        return await call_next(request)
    if path == "/" or path.startswith(PAGE_PREFIXES):
        return RedirectResponse(f"/login?next={quote(path)}", status_code=303)
    return JSONResponse({"detail": "Please sign in."}, status_code=401)


def cookie_secure() -> bool:
    """Set COOKIE_SECURE=true when SuriaMind is served over HTTPS."""
    return get_settings().cookie_secure


# ─── routes ────────────────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=400)


class SetupRequest(BaseModel):
    username: str = Field(max_length=200)
    display_name: str = Field(max_length=200)
    password: str = Field(max_length=400)


class RecoverRequest(BaseModel):
    username: str = Field(max_length=200)
    recovery_code: str = Field(max_length=100)
    new_password: str = Field(max_length=400)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=400)
    new_password: str = Field(max_length=400)


class ProfileUpdate(BaseModel):
    display_name: str = Field(max_length=200)


class PasswordOnly(BaseModel):
    password: str = Field(max_length=400)


def _check_lock(key: str) -> None:
    fails, locked_until = _fails.get(key, [0, 0.0])
    if locked_until > time.time():
        wait = int(locked_until - time.time()) + 1
        raise HTTPException(429, f"Too many wrong attempts. Try again in {wait} seconds.")


def _failed(key: str) -> None:
    fails = _fails.get(key, [0, 0.0])[0] + 1
    _fails[key] = [0, time.time() + LOCK_SECONDS] if fails >= MAX_FAILS else [fails, 0.0]


def _sign_in(response: Response, user: users.User) -> None:
    response.set_cookie(COOKIE, make_token(user), max_age=SESSION_HOURS * 3600, httponly=True,
                        samesite="lax", secure=cookie_secure(), path="/")


@router.get("/login", include_in_schema=False)
def login_page(request: Request, next_page: str | None = Query(None, alias="next")):
    if read_token(request.cookies.get(COOKIE)):
        return RedirectResponse(safe_next(next_page), status_code=303)
    page = get_paths().frontend / "login.html"
    if not page.exists():
        raise HTTPException(404, "frontend/login.html is missing")
    return FileResponse(page, headers={"Cache-Control": "no-store"})


@router.get("/auth/status")
def status():
    """Whether this home has its account yet: the sign-in page shows "Create account" if not."""
    return {"has_account": users.any_users()}


@router.post("/auth/setup")
def setup(req: SetupRequest, response: Response):
    """Create the home's account from the browser. Works once; then sign-up is closed."""
    try:
        user, code = users.create_first_user(req.username, req.password, req.display_name)
    except users.AccountExists as exc:
        raise HTTPException(409, str(exc)) from exc
    except users.AccountError as exc:
        raise HTTPException(400, str(exc)) from exc
    _sign_in(response, user)
    return {"ok": True, "username": user.username, "display_name": user.display_name, "recovery_code": code}


@router.post("/auth/login")
def login(req: LoginRequest, response: Response):
    name = users.normalise(req.username)
    _check_lock("login:" + name)
    user = users.authenticate(name, req.password)
    if user is None:
        _failed("login:" + name)
        if not users.any_users():
            raise HTTPException(401, "No account yet. Create one first.")
        raise HTTPException(401, "Wrong username or password.")
    _fails.pop("login:" + name, None)
    _sign_in(response, user)
    return {"ok": True, "username": user.username, "display_name": user.display_name}


@router.post("/auth/recover")
def recover(req: RecoverRequest, response: Response):
    """Forgot the password: set a new one with the recovery code. Returns the next code."""
    name = users.normalise(req.username)
    _check_lock("recover:" + name)
    try:
        result = users.recover(name, req.recovery_code, req.new_password)
    except users.AccountError as exc:
        raise HTTPException(400, str(exc)) from exc
    if result is None:
        _failed("recover:" + name)
        raise HTTPException(401, "That username and recovery code don't match.")
    _fails.pop("recover:" + name, None)
    _fails.pop("login:" + name, None)
    user, code = result
    _sign_in(response, user)
    return {"ok": True, "username": user.username, "display_name": user.display_name, "recovery_code": code}


@router.post("/auth/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/auth/me")
def me(request: Request):
    u = request.state.user
    return {"username": u.username, "display_name": u.display_name,
            "has_recovery_code": users.has_recovery_code(u.username)}


@router.patch("/auth/me")
def update_me(req: ProfileUpdate, request: Request):
    try:
        u = users.set_display_name(request.state.user.username, req.display_name)
    except users.AccountError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"username": u.username, "display_name": u.display_name}


@router.post("/auth/password")
def change_password(req: PasswordChange, request: Request, response: Response):
    """Change the password. Other signed-in devices are signed out; this one stays in."""
    name = request.state.user.username
    _check_lock("password:" + name)
    try:
        user = users.change_password(name, req.current_password, req.new_password)
    except users.AccountError as exc:
        if "current password" in str(exc):
            _failed("password:" + name)
        raise HTTPException(400, str(exc)) from exc
    _fails.pop("password:" + name, None)
    _sign_in(response, user)
    return {"ok": True}


@router.post("/auth/recovery-code")
def make_recovery_code(req: PasswordOnly, request: Request):
    """A new recovery code (the old one stops working). Asks for the password first."""
    name = request.state.user.username
    _check_lock("password:" + name)
    if users.authenticate(name, req.password) is None:
        _failed("password:" + name)
        raise HTTPException(400, "Your password isn't right.")
    _fails.pop("password:" + name, None)
    return {"recovery_code": users.new_recovery_code(name)}


def reset_lockouts() -> None:
    _fails.clear()
