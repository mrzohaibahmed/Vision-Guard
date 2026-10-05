"""Authentication, session token, rate-limiting and RBAC tests."""

from __future__ import annotations

import base64
import json
import time

import pytest
from fastapi import HTTPException

import auth
import repositories as repo
from auth import (
    MIN_PASSWORD_LENGTH,
    _b64,
    clear_failed_logins,
    count_active_admins,
    create_user,
    hash_password,
    issue_token,
    login_allowed,
    read_token,
    record_failed_login,
    should_refresh,
    verify_password,
)
from models import UserRole


@pytest.fixture(autouse=True)
def _clear_rate_limiter():
    """Rate-limit state is module-global; reset it around every test."""
    auth._attempts.clear()
    yield
    auth._attempts.clear()


# ---------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------

class TestPasswordHashing:
    def test_hash_is_salted_and_verifies(self, test_password):
        first = hash_password(test_password)
        second = hash_password(test_password)
        assert first != second, "identical passwords must not produce identical hashes"
        assert verify_password(test_password, first)
        assert verify_password(test_password, second)

    def test_hash_never_contains_the_plaintext(self, test_password):
        assert test_password not in hash_password(test_password)

    def test_wrong_password_is_rejected(self, test_password):
        encoded = hash_password(test_password)
        assert not verify_password(test_password + "x", encoded)
        assert not verify_password("", encoded)

    def test_short_password_is_refused(self):
        with pytest.raises(ValueError):
            hash_password("a" * (MIN_PASSWORD_LENGTH - 1))

    @pytest.mark.parametrize(
        "corrupt",
        ["", "not-a-hash", "bcrypt$1$abc$def", "pbkdf2_sha256$notanint$abc$def",
         "pbkdf2_sha256$1000$!!!$!!!"],
    )
    def test_malformed_hash_returns_false_instead_of_raising(self, corrupt, test_password):
        assert verify_password(test_password, corrupt) is False


# ---------------------------------------------------------------------
# Session tokens
# ---------------------------------------------------------------------

class TestSessionTokens:
    def test_roundtrip_carries_identity_and_role(self, admin_user):
        payload = read_token(issue_token(admin_user))
        assert payload["sub"] == admin_user.id
        assert payload["role"] == UserRole.ADMIN.value
        assert payload["exp"] > payload["iat"]

    def test_tokens_are_unique_per_issue(self, admin_user):
        assert issue_token(admin_user) != issue_token(admin_user)

    def test_tampered_payload_is_rejected(self, admin_user):
        """The classic privilege-escalation attempt: rewrite the role claim."""
        encoded, signature = issue_token(admin_user).split(".", 1)
        payload = json.loads(
            base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        )
        payload["role"] = "ADMIN"
        payload["sub"] = 999
        forged = _b64(json.dumps(payload, separators=(",", ":")).encode())
        with pytest.raises(HTTPException) as exc:
            read_token(f"{forged}.{signature}")
        assert exc.value.status_code == 401

    def test_bad_signature_is_rejected(self, admin_user):
        encoded, _ = issue_token(admin_user).split(".", 1)
        with pytest.raises(HTTPException) as exc:
            read_token(f"{encoded}.{_b64(b'wrong-signature-bytes')}")
        assert exc.value.status_code == 401

    @pytest.mark.parametrize("garbage", ["", "no-dot", "a.b.c", "...", "x." + "y" * 40])
    def test_garbage_tokens_are_rejected(self, garbage):
        with pytest.raises(HTTPException) as exc:
            read_token(garbage)
        assert exc.value.status_code == 401

    def test_expired_token_is_rejected(self, admin_user, api_settings, monkeypatch):
        token = issue_token(admin_user)
        # Jump past the TTL rather than sleeping through it. The real clock is
        # captured first: a lambda calling time.time() would recurse into its
        # own replacement.
        future = time.time() + api_settings.SESSION_TTL_MINUTES * 60 + 10
        monkeypatch.setattr(auth.time, "time", lambda: future)
        with pytest.raises(HTTPException) as exc:
            read_token(token)
        assert exc.value.status_code == 401

    def test_missing_secret_is_a_server_error_not_an_auth_failure(self, admin_user, api_settings):
        """An unset signing key must not silently sign with the empty string."""
        token = issue_token(admin_user)
        original = api_settings.SESSION_SECRET
        api_settings.SESSION_SECRET = ""
        try:
            with pytest.raises(HTTPException) as exc:
                read_token(token)
            assert exc.value.status_code == 503
        finally:
            api_settings.SESSION_SECRET = original

    def test_should_refresh_only_past_the_halfway_mark(self):
        now = int(time.time())
        fresh = {"iat": now, "exp": now + 1800}
        stale = {"iat": now - 1700, "exp": now + 100}
        assert should_refresh(fresh) is False
        assert should_refresh(stale) is True
        assert should_refresh({"iat": "bad"}) is False


# ---------------------------------------------------------------------
# Brute-force protection
# ---------------------------------------------------------------------

class TestLoginRateLimiting:
    def test_allows_up_to_the_limit_then_blocks(self, api_settings):
        api_settings.LOGIN_MAX_ATTEMPTS = 3
        keys = auth.attempt_keys("10.0.0.1", "someone")
        for _ in range(3):
            assert login_allowed(*keys)
            record_failed_login(*keys)
        assert not login_allowed(*keys)

    def test_username_bucket_blocks_a_distributed_attack(self, api_settings):
        """Five failures against one account from five addresses still locks it."""
        api_settings.LOGIN_MAX_ATTEMPTS = 5
        for i in range(5):
            record_failed_login(*auth.attempt_keys(f"10.0.0.{i}", "victim"))
        assert not login_allowed(*auth.attempt_keys("10.0.0.99", "victim"))

    def test_one_account_lockout_does_not_lock_a_different_account(self, api_settings):
        api_settings.LOGIN_MAX_ATTEMPTS = 3
        for _ in range(3):
            record_failed_login("user:victim")
        assert login_allowed("user:bystander")

    def test_window_expiry_frees_the_bucket(self, api_settings, monkeypatch):
        api_settings.LOGIN_MAX_ATTEMPTS = 2
        keys = auth.attempt_keys("10.0.0.5", "someone")
        base = time.monotonic()
        monkeypatch.setattr(auth.time, "monotonic", lambda: base)
        record_failed_login(*keys)
        record_failed_login(*keys)
        assert not login_allowed(*keys)
        monkeypatch.setattr(
            auth.time, "monotonic", lambda: base + api_settings.LOGIN_WINDOW_SECONDS + 1
        )
        assert login_allowed(*keys)

    def test_success_clears_the_counters(self, api_settings):
        api_settings.LOGIN_MAX_ATTEMPTS = 3
        keys = auth.attempt_keys("10.0.0.7", "someone")
        record_failed_login(*keys)
        record_failed_login(*keys)
        clear_failed_logins(*keys)
        assert login_allowed(*keys)
        assert auth.retry_after_seconds(*keys) > 0


# ---------------------------------------------------------------------
# User administration
# ---------------------------------------------------------------------

class TestUserAdministration:
    def test_create_user_defaults_to_standard_role(self, db, test_password):
        user = create_user(db, "new.operator", test_password)
        assert user.role == UserRole.STANDARD
        assert user.password_hash != test_password

    @pytest.mark.parametrize("username", ["ab", "has space", "sql';--", "a" * 65, "aa$bb"])
    def test_invalid_usernames_are_rejected(self, db, username, test_password):
        with pytest.raises(ValueError):
            create_user(db, username, test_password)

    def test_duplicate_username_is_rejected(self, db, test_password):
        create_user(db, "duplicate.user", test_password)
        with pytest.raises(ValueError):
            create_user(db, "duplicate.user", test_password)

    def test_count_active_admins_supports_last_admin_guard(self, db, admin_user, test_password):
        assert count_active_admins(db) == 1
        assert count_active_admins(db, excluding_id=admin_user.id) == 0

        second = create_user(db, "second.admin", test_password, UserRole.ADMIN)
        assert count_active_admins(db, excluding_id=admin_user.id) == 1

        repo.update_user_fields(db, second.id, {"is_active": False})
        assert count_active_admins(db, excluding_id=admin_user.id) == 0

    def test_inactive_admins_are_not_counted(self, db, test_password):
        user = create_user(db, "dormant.admin", test_password, UserRole.ADMIN)
        repo.update_user_fields(db, user.id, {"is_active": False})
        assert count_active_admins(db) == 0
