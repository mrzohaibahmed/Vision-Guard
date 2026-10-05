"""End-to-end API tests: login flow, role enforcement, and credential hygiene.

The TestClient is deliberately *not* used as a context manager: entering it
would run the app's lifespan, which starts the camera pipeline and loads YOLO
and InsightFace. These tests exercise routing and access control, so the
schema is created by the session fixture instead and the pipeline stays unstarted.
"""

from __future__ import annotations

import pathlib

import pytest
from fastapi.testclient import TestClient

import auth
import main
import repositories as repo
from models import Camera, Event, EmployeeSchedule, EventStatus, EventType, User, UserRole

API = "/api/v1"


@pytest.fixture
def client(api_settings):
    api_settings.AUTH_REQUIRED = True
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    auth._attempts.clear()
    yield
    auth._attempts.clear()


def sign_in(client, username, password):
    return client.post(f"{API}/auth/login", json={"username": username, "password": password})


# ---------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------

class TestLoginEndpoint:
    def test_valid_credentials_set_a_hardened_cookie(self, client, admin_user, test_password):
        response = sign_in(client, admin_user.username, test_password)
        assert response.status_code == 200
        assert response.json()["role"] == "ADMIN"

        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie, "the session cookie must be unreadable from JS"
        assert "SameSite=strict" in cookie.replace("samesite", "SameSite")
        assert "Path=/" in cookie

    def test_session_token_is_not_in_the_response_body(self, client, admin_user, test_password):
        body = sign_in(client, admin_user.username, test_password).json()
        assert set(body) == {"username", "role", "expires_in_seconds"}

    def test_wrong_password_is_rejected(self, client, admin_user):
        response = sign_in(client, admin_user.username, "wrong-password-x")
        assert response.status_code == 401

    def test_unknown_and_wrong_password_are_indistinguishable(
        self, client, admin_user, test_password
    ):
        """Response shape must not confirm whether an account exists."""
        unknown = sign_in(client, "ghost.account", test_password)
        wrong = sign_in(client, admin_user.username, "wrong-password-x")
        assert unknown.status_code == wrong.status_code == 401
        assert unknown.json()["detail"] == wrong.json()["detail"]

    def test_inactive_user_cannot_sign_in(self, client, db, admin_user, test_password):
        repo.update_user_fields(db, admin_user.id, {"is_active": False})
        assert sign_in(client, admin_user.username, test_password).status_code == 401

    @pytest.mark.parametrize(
        "username", ["ab", "has space", "admin'; DROP TABLE users;--", "<script>x</script>", "a" * 65]
    )
    def test_malformed_usernames_are_rejected_by_validation(self, client, username, test_password):
        response = sign_in(client, username, test_password)
        assert response.status_code == 422, "input is rejected before touching the database"

    def test_rate_limit_returns_429_with_retry_after(self, client, admin_user, api_settings):
        api_settings.LOGIN_MAX_ATTEMPTS = 3
        for _ in range(3):
            sign_in(client, admin_user.username, "wrong-password-x")
        blocked = sign_in(client, admin_user.username, "wrong-password-x")
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) > 0

    def test_rate_limit_blocks_even_the_correct_password(
        self, client, admin_user, api_settings, test_password
    ):
        """Otherwise an attacker could keep guessing until they got it right."""
        api_settings.LOGIN_MAX_ATTEMPTS = 2
        for _ in range(2):
            sign_in(client, admin_user.username, "wrong-password-x")
        assert sign_in(client, admin_user.username, test_password).status_code == 429

    def test_successful_login_resets_the_counter(
        self, client, admin_user, api_settings, test_password
    ):
        api_settings.LOGIN_MAX_ATTEMPTS = 3
        sign_in(client, admin_user.username, "wrong-password-x")
        assert sign_in(client, admin_user.username, test_password).status_code == 200
        sign_in(client, admin_user.username, "wrong-password-x")
        sign_in(client, admin_user.username, "wrong-password-x")
        assert sign_in(client, admin_user.username, test_password).status_code == 200


# ---------------------------------------------------------------------
# Route protection
# ---------------------------------------------------------------------

class TestUnauthenticatedAccess:
    @pytest.mark.parametrize(
        "method,path",
        [
            ("get", f"{API}/dashboard"),
            ("get", f"{API}/events"),
            ("get", f"{API}/cameras"),
            ("get", f"{API}/employees"),
            ("get", f"{API}/schedules"),
            ("get", f"{API}/users"),
            ("get", f"{API}/system/health"),
            ("get", f"{API}/system/logs"),
            ("post", f"{API}/cameras"),
            ("post", f"{API}/schedules"),
            ("post", f"{API}/users"),
            ("delete", f"{API}/cameras/CAM-01"),
            ("delete", f"{API}/employees/EMP-001"),
            ("get", f"{API}/events/1/snapshot/face"),
        ],
    )
    def test_every_api_route_requires_a_session(self, client, method, path):
        assert getattr(client, method)(path).status_code == 401

    def test_login_and_static_pages_stay_public(self, client):
        assert client.get("/login").status_code == 200
        assert sign_in(client, "nobody", "some-password").status_code in (401, 429)


class TestStandardUserIsReadOnly:
    @pytest.fixture
    def viewer(self, client, standard_user, test_password):
        assert sign_in(client, standard_user.username, test_password).status_code == 200
        return client

    @pytest.mark.parametrize(
        "path", [f"{API}/dashboard", f"{API}/events", f"{API}/cameras",
                 f"{API}/employees", f"{API}/schedules", f"{API}/system/health"]
    )
    def test_read_routes_are_permitted(self, viewer, cameras, path):
        assert viewer.get(path).status_code == 200

    @pytest.mark.parametrize(
        "method,path,payload",
        [
            ("post", f"{API}/cameras", {"camera_id": "CAM-09", "stream_host": "192.168.10.99"}),
            ("put", f"{API}/cameras/CAM-01", {"stream_host": "192.168.10.99"}),
            ("delete", f"{API}/cameras/CAM-01", None),
            ("delete", f"{API}/employees/EMP-001", None),
            ("post", f"{API}/users", {"username": "sneaky", "password": "a-long-password"}),
            ("get", f"{API}/users", None),
        ],
    )
    def test_admin_routes_are_forbidden(self, viewer, cameras, method, path, payload):
        call = getattr(viewer, method)
        response = call(path, json=payload) if payload is not None else call(path)
        assert response.status_code == 403, f"{method.upper()} {path} must be admin-only"

    def test_forbidden_write_does_not_change_state(self, viewer, db, cameras):
        before = db.cameras.count_documents({})
        viewer.post(f"{API}/cameras", json={"camera_id": "CAM-09", "stream_host": "10.0.0.9"})
        assert db.cameras.count_documents({}) == before


class TestEnrollerRoleIsLockedToEnrollmentOnly:
    """ENROLLER is deliberately excluded from require_reader (see auth.py):
    it must never reach dashboard/events/cameras/schedules/users/system data,
    only the enroll endpoint. The 403 boundary here is the real security
    control -- the frontend hiding those nav items is a UX nicety on top."""

    @pytest.fixture
    def enroller(self, client, db, test_password):
        repo.insert_user(db, User(
            username="desk.enroller", password_hash=auth.hash_password(test_password),
            role=UserRole.ENROLLER, is_active=True,
        ))
        assert sign_in(client, "desk.enroller", test_password).status_code == 200
        return client

    @pytest.mark.parametrize(
        "path", [f"{API}/dashboard", f"{API}/events", f"{API}/cameras",
                 f"{API}/employees", f"{API}/schedules", f"{API}/system/health",
                 f"{API}/system/logs", f"{API}/users"]
    )
    def test_every_other_route_is_forbidden(self, enroller, cameras, path):
        assert enroller.get(path).status_code == 403

    def test_enroll_endpoint_is_reachable(self, enroller):
        """No photos attached -- proves the *role* check passed (not a 401/403)
        by hitting request validation instead; the full face-detection
        pipeline needs real photos and isn't exercised by this test suite."""
        response = enroller.post(
            f"{API}/employees/enroll",
            data={"employee_id": "EMP-900", "name": "Desk Enrollee"},
        )
        assert response.status_code not in (401, 403)

    def test_admin_can_still_enroll(self, client, admin_user, test_password):
        response = client.post(f"{API}/auth/login", json={
            "username": admin_user.username, "password": test_password,
        })
        assert response.status_code == 200
        response = client.post(
            f"{API}/employees/enroll",
            data={"employee_id": "EMP-901", "name": "Admin Enrolled"},
        )
        assert response.status_code not in (401, 403)


class TestAdminAccess:
    @pytest.fixture
    def admin(self, client, admin_user, test_password):
        assert sign_in(client, admin_user.username, test_password).status_code == 200
        return client

    def test_session_endpoint_reports_the_role(self, admin, admin_user):
        body = admin.get(f"{API}/auth/session").json()
        assert body["username"] == admin_user.username and body["role"] == "ADMIN"

    def test_admin_can_manage_users(self, admin, db):
        created = admin.post(
            f"{API}/users",
            json={"username": "new.viewer", "password": "another-long-password", "role": "STANDARD"},
        )
        assert created.status_code == 201
        user_id = created.json()["id"]

        assert any(u["username"] == "new.viewer" for u in admin.get(f"{API}/users").json())
        assert admin.put(f"{API}/users/{user_id}", json={"role": "ADMIN"}).json()["role"] == "ADMIN"
        assert admin.delete(f"{API}/users/{user_id}").status_code == 200

        assert repo.get_user_by_id(db, user_id).is_active is False

    def test_short_passwords_are_rejected(self, admin):
        response = admin.post(
            f"{API}/users", json={"username": "weak.user", "password": "short"}
        )
        assert response.status_code == 422

    def test_cannot_deactivate_the_last_administrator(self, admin, admin_user):
        """Removing the final admin would lock everyone out of configuration."""
        response = admin.delete(f"{API}/users/{admin_user.id}")
        assert response.status_code == 409

    def test_cannot_demote_the_last_administrator(self, admin, admin_user):
        response = admin.put(f"{API}/users/{admin_user.id}", json={"role": "STANDARD"})
        assert response.status_code == 409

    def test_cannot_self_deactivate_via_put_even_with_a_peer_admin(self, admin, admin_user, db):
        """PUT must refuse a self-mutation the same way DELETE already does.

        With a second active admin present, the last-admin-count guard alone
        would allow this through -- self-deactivation must be blocked in its
        own right, not merely as a side effect of being the only admin.
        """
        repo.insert_user(db, User(
            username="second-admin", password_hash=auth.hash_password("another-long-password"),
            role=UserRole.ADMIN, is_active=True,
        ))

        response = admin.put(f"{API}/users/{admin_user.id}", json={"is_active": False})
        assert response.status_code == 409

        assert repo.get_user_by_id(db, admin_user.id).is_active is True

    def test_cannot_self_demote_via_put_even_with_a_peer_admin(self, admin, admin_user, db):
        repo.insert_user(db, User(
            username="second-admin", password_hash=auth.hash_password("another-long-password"),
            role=UserRole.ADMIN, is_active=True,
        ))

        response = admin.put(f"{API}/users/{admin_user.id}", json={"role": "STANDARD"})
        assert response.status_code == 409

    def test_logout_sends_a_cookie_clearing_header(self, admin):
        """Without an explicit Set-Cookie the browser keeps a valid session."""
        response = admin.post(f"{API}/auth/logout")
        assert response.status_code == 204
        cookie = response.headers.get("set-cookie", "")
        assert "visionguard_session=" in cookie
        assert 'Max-Age=0' in cookie or "expires=Thu, 01 Jan 1970" in cookie.lower()

    def test_logout_ends_the_session(self, admin):
        admin.post(f"{API}/auth/logout")
        admin.cookies.clear()
        assert admin.get(f"{API}/auth/session").status_code == 401

    def test_refresh_issues_a_new_cookie(self, admin):
        response = admin.post(f"{API}/auth/refresh")
        assert response.status_code == 200
        assert "set-cookie" in response.headers

    def test_fresh_session_is_not_reissued_on_every_request(self, admin, cameras):
        """Renewing on every call would rewrite the cookie constantly."""
        assert "set-cookie" not in admin.get(f"{API}/cameras").headers

    def test_session_past_half_its_life_is_renewed_automatically(
        self, admin, cameras, monkeypatch, api_settings
    ):
        """Sliding expiry: an operator in continuous use is never logged out."""
        half_life = api_settings.SESSION_TTL_MINUTES * 60 * 0.5
        future = auth.time.time() + half_life + 60
        monkeypatch.setattr(auth.time, "time", lambda: future)

        response = admin.get(f"{API}/cameras")
        assert response.status_code == 200
        assert "visionguard_session=" in response.headers.get("set-cookie", "")

    def test_role_change_takes_effect_without_waiting_for_expiry(
        self, admin, db, admin_user, cameras
    ):
        """A demoted admin must lose admin routes immediately, not at token expiry."""
        assert admin.get(f"{API}/users").status_code == 200

        second = User(
            username="standby.admin",
            password_hash=admin_user.password_hash,
            role=UserRole.ADMIN,
            is_active=True,
        )
        repo.insert_user(db, second)
        repo.update_user_fields(db, admin_user.id, {"role": UserRole.STANDARD})

        assert admin.get(f"{API}/users").status_code == 403


# ---------------------------------------------------------------------
# Camera credential hygiene
# ---------------------------------------------------------------------

class TestCameraCredentialHandling:
    @pytest.fixture
    def admin(self, client, admin_user, test_password):
        sign_in(client, admin_user.username, test_password)
        return client

    def test_url_with_an_embedded_password_is_refused(self, admin):
        """Accepting it would write the secret into the DB and every response."""
        response = admin.post(
            f"{API}/cameras",
            json={"camera_id": "CAM-77", "rtsp_url": "rtsp://admin:%40wk%3Aw%2Frd%231@192.168.10.29:554/stream1"},
        )
        assert response.status_code == 400
        assert "credential_ref" in response.json()["detail"]

    def test_structured_camera_is_accepted_and_stored_without_a_secret(self, admin, db):
        response = admin.post(
            f"{API}/cameras",
            json={
                "camera_id": "CAM-77", "location": "gate pillar",
                "stream_host": "192.168.10.29", "stream_port": 554, "stream_path": "/stream1",
            },
        )
        assert response.status_code == 201
        body = response.json()
        assert body["stream_host"] == "192.168.10.29"
        assert "@wk:w/rd#1" not in body["rtsp_url"]

        stored = repo.get_camera_by_camera_id(db, "CAM-77")
        assert "@wk:w/rd#1" not in stored.rtsp_url

    def test_unknown_credential_ref_is_rejected(self, admin, api_settings):
        api_settings.RTSP_CREDENTIALS = {}
        response = admin.post(
            f"{API}/cameras",
            json={"camera_id": "CAM-78", "stream_host": "192.168.10.29",
                  "credential_ref": "not-registered"},
        )
        assert response.status_code == 400

    def test_listing_never_exposes_a_password(self, admin, db, cameras):
        """Even a legacy row that still holds a secret is redacted on the way out."""
        legacy = repo.get_camera_by_camera_id(db, "CAM-01")
        legacy.rtsp_url = "rtsp://admin:%40wk%3Aw%2Frd%231@192.168.10.29:554/stream1"
        repo.update_camera(db, legacy)

        payload = admin.get(f"{API}/cameras").json()
        for camera in payload:
            assert "%40wk%3Aw%2Frd%231" not in camera["rtsp_url"]
            assert "@wk:w/rd#1" not in camera["rtsp_url"]

    def test_duplicate_camera_id_conflicts(self, admin, cameras):
        response = admin.post(
            f"{API}/cameras", json={"camera_id": "CAM-01", "stream_host": "10.0.0.1"}
        )
        assert response.status_code == 409

    def test_camera_without_a_location_is_rejected(self, admin):
        assert admin.post(f"{API}/cameras", json={"camera_id": "CAM-79"}).status_code == 422


# ---------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------

class TestScheduleEndpoints:
    @pytest.fixture
    def admin(self, client, admin_user, test_password):
        sign_in(client, admin_user.username, test_password)
        return client

    def _payload(self, **overrides):
        payload = {
            "employee_id": "EMP-001",
            "zone_camera_ids": ["CAM-01"],
            "weekdays": [0, 1, 2, 3, 4],
            "shift_start": "09:00",
            "shift_end": "17:00",
            "grace_minutes": 10,
        }
        payload.update(overrides)
        return payload

    def test_create_and_list(self, admin, db, employee, cameras):
        created = admin.post(f"{API}/schedules", json=self._payload())
        assert created.status_code == 201
        body = created.json()
        assert body["employee_id"] == "EMP-001"
        assert body["zone_camera_ids"] == ["CAM-01"]
        assert body["weekdays"] == [0, 1, 2, 3, 4]

        assert len(admin.get(f"{API}/schedules").json()) == 1

    def test_unknown_camera_is_rejected(self, admin, employee, cameras):
        response = admin.post(
            f"{API}/schedules", json=self._payload(zone_camera_ids=["CAM-DOES-NOT-EXIST"])
        )
        assert response.status_code == 400
        assert "CAM-DOES-NOT-EXIST" in response.json()["detail"]

    def test_unknown_employee_is_rejected(self, admin, cameras):
        response = admin.post(f"{API}/schedules", json=self._payload(employee_id="EMP-NOPE"))
        assert response.status_code == 404

    @pytest.mark.parametrize(
        "override",
        [
            {"shift_start": "25:00"},
            {"shift_start": "9am"},
            {"weekdays": [7]},
            {"weekdays": []},
            {"zone_camera_ids": []},
            {"lunch_start": "13:00"},          # lunch_end missing
            {"shift_start": "09:00", "shift_end": "09:00"},
            {"grace_minutes": 500},
        ],
    )
    def test_invalid_payloads_are_rejected(self, admin, employee, cameras, override):
        assert admin.post(f"{API}/schedules", json=self._payload(**override)).status_code == 422

    def test_delete_removes_the_assignment(self, admin, db, employee, cameras):
        schedule_id = admin.post(f"{API}/schedules", json=self._payload()).json()["id"]
        assert admin.delete(f"{API}/schedules/{schedule_id}").status_code == 200
        assert db.employee_schedules.count_documents({}) == 0

    def test_update_replaces_the_assignment(self, admin, employee, cameras):
        schedule_id = admin.post(f"{API}/schedules", json=self._payload()).json()["id"]
        updated = admin.put(
            f"{API}/schedules/{schedule_id}",
            json=self._payload(zone_camera_ids=["CAM-02"], shift_start="22:00", shift_end="06:00"),
        )
        assert updated.status_code == 200
        assert updated.json()["zone_camera_ids"] == ["CAM-02"]
        assert updated.json()["shift_start"] == "22:00"


class TestEventSnapshots:
    """Captured-image delivery for the event log: presence flags, the image
    endpoint itself, and the path-traversal defense in front of it."""

    @pytest.fixture
    def admin(self, client, admin_user, test_password):
        sign_in(client, admin_user.username, test_password)
        return client

    @pytest.fixture
    def viewer(self, client, standard_user, test_password):
        sign_in(client, standard_user.username, test_password)
        return client

    def _make_event(self, db, cameras, tmp_path, with_snapshots=True):
        face_path = frame_path = None
        if with_snapshots:
            face_path = str(tmp_path / "face.jpg")
            frame_path = str(tmp_path / "frame.jpg")
            pathlib.Path(face_path).write_bytes(b"\xff\xd8\xff\xe0fake-face-jpeg")
            pathlib.Path(frame_path).write_bytes(b"\xff\xd8\xff\xe0fake-frame-jpeg")
        event = Event(
            camera_id="CAM-01", event_type=EventType.UNKNOWN_PERSON_DETECTED,
            status=EventStatus.NEW, confidence=0.8,
            snapshot_face_path=face_path, snapshot_frame_path=frame_path,
        )
        repo.insert_event(db, event)
        return event

    def test_event_list_exposes_flags_not_filesystem_paths(self, admin, db, cameras, tmp_path, api_settings):
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path)
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path)
        self._make_event(db, cameras, tmp_path)

        body = admin.get(f"{API}/events").json()["items"][0]
        assert body["has_face_snapshot"] is True
        assert body["has_frame_snapshot"] is True
        assert "snapshot_face_path" not in body
        assert "snapshot_frame_path" not in body
        assert str(tmp_path) not in str(body), "no server filesystem path may reach the client"

    def test_face_snapshot_is_served_as_an_image(self, admin, db, cameras, tmp_path, api_settings):
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path)
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path)
        event = self._make_event(db, cameras, tmp_path)

        response = admin.get(f"{API}/events/{event.id}/snapshot/face")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == b"\xff\xd8\xff\xe0fake-face-jpeg"

    def test_reader_role_can_view_snapshots(self, viewer, db, cameras, tmp_path, api_settings):
        """Snapshot viewing is a read, not a write -- STANDARD users need it too."""
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path)
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path)
        event = self._make_event(db, cameras, tmp_path)
        assert viewer.get(f"{API}/events/{event.id}/snapshot/face").status_code == 200

    def test_missing_snapshot_is_404_not_500(self, admin, db, cameras, tmp_path):
        event = self._make_event(db, cameras, tmp_path, with_snapshots=False)
        assert admin.get(f"{API}/events/{event.id}/snapshot/face").status_code == 404

    def test_event_with_no_row_is_404(self, admin):
        assert admin.get(f"{API}/events/999999/snapshot/face").status_code == 404

    def test_invalid_kind_is_rejected(self, admin, db, cameras, tmp_path):
        event = self._make_event(db, cameras, tmp_path)
        assert admin.get(f"{API}/events/{event.id}/snapshot/thumbnail").status_code == 400

    def test_file_removed_from_disk_after_the_event_was_logged_is_404(
        self, admin, db, cameras, tmp_path, api_settings
    ):
        """The cleanup job deletes old snapshot files; a stale DB path must not 500."""
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path)
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path)
        event = self._make_event(db, cameras, tmp_path)
        import os
        os.remove(event.snapshot_face_path)
        assert admin.get(f"{API}/events/{event.id}/snapshot/face").status_code == 404

    def test_path_escaping_the_snapshot_directory_is_refused(
        self, admin, db, cameras, tmp_path, api_settings
    ):
        """A row pointing outside the configured snapshot directory (corruption,
        or a future bug elsewhere) must never be served -- defense in depth."""
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "faces").mkdir()
        outside = tmp_path / "secret.txt"
        outside.write_text("not a snapshot")

        event = Event(
            camera_id="CAM-01", event_type=EventType.UNKNOWN_PERSON_DETECTED,
            status=EventStatus.NEW, snapshot_face_path=str(outside),
        )
        repo.insert_event(db, event)

        assert admin.get(f"{API}/events/{event.id}/snapshot/face").status_code == 404


class TestEventAcknowledgment:
    @pytest.fixture
    def admin(self, client, admin_user, test_password):
        sign_in(client, admin_user.username, test_password)
        return client

    @pytest.fixture
    def viewer(self, client, standard_user, test_password):
        sign_in(client, standard_user.username, test_password)
        return client

    def _event(self, db, camera_id="CAM-01", event_type=EventType.UNKNOWN_PERSON_DETECTED,
              status=EventStatus.NEW):
        return repo.insert_event(db, Event(camera_id=camera_id, event_type=event_type, status=status))

    def test_acknowledge_single_event(self, admin, db, cameras):
        event = self._event(db)
        assert admin.post(f"{API}/events/{event.id}/acknowledge").status_code == 200
        assert repo.get_event_by_id(db, event.id).status == EventStatus.REVIEWED

    def test_acknowledge_missing_event_is_404(self, admin):
        assert admin.post(f"{API}/events/999999/acknowledge").status_code == 404

    def test_standard_user_cannot_acknowledge(self, viewer, db, cameras):
        event = self._event(db)
        assert viewer.post(f"{API}/events/{event.id}/acknowledge").status_code == 403

    def test_acknowledge_all_only_touches_outstanding_events(self, admin, db, cameras):
        new_event = self._event(db, status=EventStatus.NEW)
        alerted_event = self._event(db, status=EventStatus.ALERTED)
        resolved_event = self._event(db, status=EventStatus.RESOLVED)

        response = admin.post(f"{API}/events/acknowledge-all")
        assert response.status_code == 200
        assert response.json()["acknowledged"] == 2

        assert repo.get_event_by_id(db, new_event.id).status == EventStatus.REVIEWED
        assert repo.get_event_by_id(db, alerted_event.id).status == EventStatus.REVIEWED
        assert repo.get_event_by_id(db, resolved_event.id).status == EventStatus.RESOLVED

    def test_acknowledge_all_respects_the_camera_filter(self, admin, db, cameras):
        cam01_event = self._event(db, camera_id="CAM-01")
        cam02_event = self._event(db, camera_id="CAM-02")

        response = admin.post(f"{API}/events/acknowledge-all?camera_id=CAM-01")
        assert response.json()["acknowledged"] == 1
        assert repo.get_event_by_id(db, cam01_event.id).status == EventStatus.REVIEWED
        assert repo.get_event_by_id(db, cam02_event.id).status == EventStatus.NEW

    def test_acknowledge_all_respects_the_event_type_filter(self, admin, db, cameras):
        unknown_event = self._event(db, event_type=EventType.UNKNOWN_PERSON_DETECTED)
        recognized_event = self._event(db, event_type=EventType.EMPLOYEE_RECOGNIZED)

        response = admin.post(f"{API}/events/acknowledge-all?event_type=UNKNOWN_PERSON_DETECTED")
        assert response.json()["acknowledged"] == 1
        assert repo.get_event_by_id(db, unknown_event.id).status == EventStatus.REVIEWED
        assert repo.get_event_by_id(db, recognized_event.id).status == EventStatus.NEW

    def test_standard_user_cannot_acknowledge_all(self, viewer, db, cameras):
        self._event(db)
        assert viewer.post(f"{API}/events/acknowledge-all").status_code == 403


class TestHealthEndpoint:
    def test_reports_security_warnings(self, client, admin_user, test_password, api_settings):
        sign_in(client, admin_user.username, test_password)
        body = client.get(f"{API}/system/health").json()
        assert body["status"] in ("ok", "degraded")
        assert "security_warnings" in body
        assert "alert_stats" in body
        assert body["geofence_enabled"] is api_settings.GEOFENCE_ENABLED
