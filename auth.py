"""Cookie-session authentication and RBAC for VisionGuard.

Tokens are signed (not encrypted), short lived, and contain only user id,
role, issue/expiry times, and a random session id.  Password verification is
constant-time and uses PBKDF2-HMAC-SHA256 with a per-password random salt.

Session lifetime is *sliding*: a token past half its TTL is silently reissued
on the next authenticated request (see `main.py`'s refresh middleware), so an
operator watching a live wall never gets logged out mid-incident, while an
abandoned session still expires within SESSION_TTL_MINUTES.

Brute-force protection is keyed on both the client IP and the submitted
username, so one attacker cannot lock every account from a single address and
a distributed attack still cannot grind a single account.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from pymongo.database import Database

import repositories as repo
from config import settings
from database import get_db
from models import AuditLog, User, UserRole

_PBKDF2_ROUNDS = 310_000
MIN_PASSWORD_LENGTH = 12

# Usernames are validated at the schema layer too; this is defence in depth for
# any caller that reaches these helpers directly.
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")

# key -> timestamps of recent failures. Guarded by _attempts_lock because
# FastAPI serves requests from a thread pool.
_attempts: Dict[str, Deque[float]] = defaultdict(deque)
_attempts_lock = threading.Lock()
# Bound the dict so a spray of random usernames cannot grow it without limit.
_MAX_TRACKED_KEYS = 4096


# ---------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------

def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must contain at least {MIN_PASSWORD_LENGTH} characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ROUNDS)
    return (
        f"pbkdf2_sha256${_PBKDF2_ROUNDS}"
        f"${base64.urlsafe_b64encode(salt).decode()}"
        f"${base64.urlsafe_b64encode(digest).decode()}"
    )


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time password check. Any malformed hash is a failure, not a crash."""
    if not password or not encoded:
        return False
    try:
        algorithm, rounds, salt_b64, digest_b64 = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), base64.urlsafe_b64decode(salt_b64), int(rounds)
        )
        return hmac.compare_digest(actual, base64.urlsafe_b64decode(digest_b64))
    except (ValueError, TypeError, UnicodeError):
        return False


# ---------------------------------------------------------------------
# Token encoding
# ---------------------------------------------------------------------

def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _session_secret() -> bytes:
    """The signing key, refusing to operate on an empty secret.

    Without this guard an unset VG_SESSION_SECRET would sign every token with
    the empty key -- which anyone can forge.
    """
    secret = settings.SESSION_SECRET or ""
    if len(secret) < 16:
        raise RuntimeError(
            "VG_SESSION_SECRET must be set to at least 16 characters when "
            "authentication is enabled"
        )
    return secret.encode()


def issue_token(user: User) -> str:
    now = int(time.time())
    payload = {
        "sub": user.id,
        "role": user.role.value if hasattr(user.role, "value") else str(user.role),
        "iat": now,
        "exp": now + settings.SESSION_TTL_MINUTES * 60,
        "jti": secrets.token_urlsafe(18),
    }
    encoded = _b64(json.dumps(payload, separators=(",", ":")).encode())
    signature = hmac.new(_session_secret(), encoded.encode(), hashlib.sha256).digest()
    return f"{encoded}.{_b64(signature)}"


def read_token(token: str) -> dict:
    """Verify signature and expiry, returning the payload.

    Raises HTTP 401 for every failure mode so a caller cannot distinguish
    "bad signature" from "expired" from "malformed".
    """
    try:
        encoded, signature = token.split(".", 1)
        expected = hmac.new(_session_secret(), encoded.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _unb64(signature)):
            raise ValueError("bad signature")
        payload = json.loads(_unb64(encoded))
        if not isinstance(payload, dict):
            raise ValueError("malformed payload")
        if int(payload["exp"]) <= int(time.time()):
            raise ValueError("expired")
        return payload
    except RuntimeError:
        # Missing server secret is an operator error, not a client error.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session signing key is not configured",
        )
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session"
        )


def should_refresh(payload: dict) -> bool:
    """True once a token is past SESSION_REFRESH_THRESHOLD_RATIO of its life."""
    try:
        issued = int(payload["iat"])
        expires = int(payload["exp"])
    except (KeyError, TypeError, ValueError):
        return False
    lifetime = expires - issued
    if lifetime <= 0:
        return False
    elapsed = int(time.time()) - issued
    return elapsed >= lifetime * settings.SESSION_REFRESH_THRESHOLD_RATIO


# ---------------------------------------------------------------------
# Login rate limiting
# ---------------------------------------------------------------------

def attempt_keys(client_ip: str, username: str = "") -> Tuple[str, ...]:
    """The buckets a login attempt counts against."""
    keys = [f"ip:{client_ip or 'unknown'}"]
    if username:
        keys.append(f"user:{username.lower()}")
    return tuple(keys)


def _prune(entries: Deque[float], now: float) -> None:
    while entries and now - entries[0] > settings.LOGIN_WINDOW_SECONDS:
        entries.popleft()


def login_allowed(*keys: str) -> bool:
    """False if any bucket for this attempt has hit LOGIN_MAX_ATTEMPTS."""
    now = time.monotonic()
    with _attempts_lock:
        for key in keys:
            entries = _attempts.get(key)
            if entries is None:
                continue
            _prune(entries, now)
            if len(entries) >= settings.LOGIN_MAX_ATTEMPTS:
                return False
    return True


def record_failed_login(*keys: str) -> None:
    now = time.monotonic()
    with _attempts_lock:
        if len(_attempts) > _MAX_TRACKED_KEYS:
            _evict_expired(now)
        for key in keys:
            entries = _attempts[key]
            _prune(entries, now)
            entries.append(now)


def clear_failed_logins(*keys: str) -> None:
    """Reset counters after a successful login so a user who mistyped twice
    then succeeded is not still one attempt from a lockout."""
    with _attempts_lock:
        for key in keys:
            _attempts.pop(key, None)


def _evict_expired(now: float) -> None:
    """Drop buckets with no live attempts. Caller must hold _attempts_lock."""
    for key in [k for k, v in _attempts.items() if not v or now - v[-1] > settings.LOGIN_WINDOW_SECONDS]:
        _attempts.pop(key, None)


def retry_after_seconds(*keys: str) -> int:
    """Seconds until the earliest bucket frees a slot -- for Retry-After."""
    now = time.monotonic()
    waits = []
    with _attempts_lock:
        for key in keys:
            entries = _attempts.get(key)
            if not entries:
                continue
            waits.append(settings.LOGIN_WINDOW_SECONDS - (now - entries[0]))
    return max(1, int(max(waits))) if waits else settings.LOGIN_WINDOW_SECONDS


def client_ip(request: Request) -> str:
    """Best-effort client address.

    X-Forwarded-For is only trusted when the app is knowingly behind a proxy;
    otherwise a client could spoof the header and dodge the rate limiter
    entirely by rotating it.
    """
    if settings.TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------

def current_user(request: Request, db: Database = Depends(get_db)) -> Optional[User]:
    """Resolve the session cookie to a live, active user.

    Returns None when AUTH_REQUIRED is off -- the whole API is open in that
    mode, which is why `settings.security_warnings()` flags it.
    """
    if not settings.AUTH_REQUIRED:
        return None
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )
    payload = read_token(token)
    user = repo.get_active_user_by_id(db, payload["sub"])
    if not user:
        # Deactivated or deleted mid-session: the signed token is still valid
        # but the identity behind it is gone.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Session user is unavailable"
        )
    # Role changes take effect immediately rather than at token expiry.
    if payload.get("role") != user.role.value or should_refresh(payload):
        request.state.refresh_session_for = user
    return user


def require_role(*roles: UserRole) -> Callable:
    """Route dependency enforcing that the caller holds one of `roles`."""
    def dependency(user: Optional[User] = Depends(current_user)) -> Optional[User]:
        if user is not None and user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient privileges"
            )
        return user
    return dependency


require_admin = require_role(UserRole.ADMIN)
require_reader = require_role(UserRole.ADMIN, UserRole.STANDARD)
# ENROLLER is deliberately excluded from require_reader: that role must never
# see dashboard/events/cameras/schedules/users/system data, only enroll.
require_enroller = require_role(UserRole.ADMIN, UserRole.ENROLLER)


# ---------------------------------------------------------------------
# Auditing and user administration
# ---------------------------------------------------------------------

def audit(db: Database, actor: Optional[User], action: str, target: str = "",
          detail: str = "") -> None:
    """Append an audit row."""
    repo.insert_audit_log(
        db,
        AuditLog(
            actor_user_id=actor.id if actor else None,
            action=action[:96],
            target=target[:256] if target else None,
            detail=detail[:4000] if detail else None,
        ),
    )


def create_user(db: Database, username: str, password: str,
                role: UserRole = UserRole.STANDARD) -> User:
    """Create a user after validating the username and password strength.

    Raises ValueError on invalid input so the API layer can translate it into
    a 400 without leaking internals.
    """
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise ValueError(
            "Username must be 3-64 characters using letters, digits, '.', '_' or '-'"
        )
    if repo.get_user_by_username(db, username):
        raise ValueError("A user with that username already exists")
    user = User(
        username=username, password_hash=hash_password(password), role=role, is_active=True
    )
    return repo.insert_user(db, user)


def count_active_admins(db: Database, excluding_id: Optional[int] = None) -> int:
    """How many active administrators remain -- used to block self-lockout."""
    return repo.count_active_admins(db, excluding_id=excluding_id)


def bootstrap_admin(db: Database) -> Optional[User]:
    """Create an initial administrator only from environment variables.

    Never invents a default password: with no bootstrap env vars set, the
    system simply has no users and the login endpoint rejects everyone.
    """
    if not settings.BOOTSTRAP_ADMIN_USERNAME or not settings.BOOTSTRAP_ADMIN_PASSWORD:
        return None
    existing = repo.get_user_by_username(db, settings.BOOTSTRAP_ADMIN_USERNAME)
    if existing:
        return existing
    try:
        user = create_user(
            db,
            settings.BOOTSTRAP_ADMIN_USERNAME,
            settings.BOOTSTRAP_ADMIN_PASSWORD,
            UserRole.ADMIN,
        )
    except ValueError as exc:
        # A bad bootstrap value must not abort startup.
        raise RuntimeError(f"BOOTSTRAP_ADMIN configuration is invalid: {exc}") from exc
    return user
