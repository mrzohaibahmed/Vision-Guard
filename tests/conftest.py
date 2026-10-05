"""
Shared pytest fixtures for the CPBM VisionGuard test suite.

Isolation matters here: `config.settings`, `database.client`/`database.db`, and
the storage directories are all created at import time from the environment.
So this module sets a throwaway environment *before* importing anything from
the app, which guarantees no test can touch the production MongoDB database,
the real storage tree, a real SMTP server, or a real camera.

Each test session gets its own MongoDB database (a random name on the same
server VG_MONGODB_URI points at -- point it at a local single-node replica
set, e.g. `mongodb://localhost:27017/?replicaSet=rs0`), created via
`ensure_indexes()` and dropped again at the end of the session, mirroring the
previous SQLite temp-file-per-session setup. A real MongoDB (not a mock) is
used deliberately, for the same reason the old suite used a real (if
temporary) SQLite file rather than mocking the DB layer: fidelity to what
production actually does, including transactional cascade-deletes, which
require a genuine replica set.

Run with:  ../.venv/bin/python -m pytest tests -q     (from the `files/` dir)
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

# --- Environment must be configured before the app package is imported ------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="visionguard-tests-"))
_TEST_DB_NAME = f"visionguard_test_{uuid.uuid4().hex[:12]}"

os.environ.update(
    {
        "VG_ENV": "test",
        "VG_DEBUG": "false",
        "VG_MONGODB_URI": os.environ.get(
            "VG_MONGODB_URI", "mongodb://localhost:27017/?replicaSet=rs0"
        ),
        "VG_MONGODB_DB_NAME": _TEST_DB_NAME,
        "VG_STORAGE_ROOT": str(_TMP_ROOT / "storage"),
        "VG_SNAPSHOT_FACE_DIR": str(_TMP_ROOT / "storage/faces"),
        "VG_SNAPSHOT_FRAME_DIR": str(_TMP_ROOT / "storage/frames"),
        "VG_REPORT_OUTPUT_DIR": str(_TMP_ROOT / "storage/reports"),
        "VG_EMPLOYEE_IMAGE_DIR": str(_TMP_ROOT / "storage/employees"),
        "VG_LOG_DIR": str(_TMP_ROOT / "storage/logs"),
        # Auth on, with a deterministic signing key.
        "VG_AUTH_REQUIRED": "true",
        "VG_SESSION_SECRET": "test-session-secret-value-of-sufficient-length",
        "VG_SESSION_TTL_MINUTES": "30",
        "VG_API_KEY": "",
        "VG_BOOTSTRAP_ADMIN_USERNAME": "",
        "VG_BOOTSTRAP_ADMIN_PASSWORD": "",
        # No outbound anything.
        "VG_EMAIL_ENABLED": "false",
        "VG_TWILIO_ENABLED": "false",
        "VG_LOG_TO_DB": "false",
        "VG_TIMEZONE": "Asia/Karachi",
        "VG_RTSP_CREDENTIALS": "{}",
        # Keep camera bootstrap from inventing rows during tests.
        "VG_DEFAULT_CAMERAS": "[]",
    }
)

from config import settings  # noqa: E402
from database import client, db as _db_handle  # noqa: E402
from migrations import ensure_indexes  # noqa: E402
import repositories as repo  # noqa: E402
from auth import hash_password  # noqa: E402
from models import Camera, CameraStatus, Employee, User, UserRole  # noqa: E402

TEST_PASSWORD = "correct-horse-battery"  # >= 12 chars, satisfies the policy


@pytest.fixture
def test_password() -> str:
    """Exposed as a fixture rather than imported: an unrelated `tests` package
    on sys.path would otherwise shadow `tests.conftest`."""
    return TEST_PASSWORD


@pytest.fixture(scope="session", autouse=True)
def _create_schema():
    """Build the indexes once for the whole session; drop the test database after."""
    ensure_indexes(_db_handle)
    yield
    client.drop_database(_TEST_DB_NAME)


@pytest.fixture
def db():
    """The shared database handle, wiped clean after each test.

    Named `db` (shadowing the module-level `_db_handle` import inside this
    fixture's own scope) so every test keeps spelling it `db`, matching the
    old `db: Session` parameter name.
    """
    try:
        yield _db_handle
    finally:
        for name in _db_handle.list_collection_names():
            _db_handle[name].delete_many({})


@pytest.fixture
def admin_user(db):
    user = User(
        username="test-admin",
        password_hash=hash_password(TEST_PASSWORD),
        role=UserRole.ADMIN,
        is_active=True,
    )
    return repo.insert_user(db, user)


@pytest.fixture
def standard_user(db):
    user = User(
        username="test-viewer",
        password_hash=hash_password(TEST_PASSWORD),
        role=UserRole.STANDARD,
        is_active=True,
    )
    return repo.insert_user(db, user)


@pytest.fixture
def employee(db):
    emp = Employee(
        employee_id="EMP-001", name="Test Person", department="Security", is_active=True
    )
    return repo.insert_employee(db, emp)


@pytest.fixture
def cameras(db):
    rows = [
        Camera(
            camera_id="CAM-01", location="gate pillar", rtsp_url="rtsp://192.168.10.29:554/stream1",
            stream_host="192.168.10.29", stream_port=554, stream_path="/stream1",
            status=CameraStatus.OFFLINE,
        ),
        Camera(
            camera_id="CAM-02", location="roof top", rtsp_url="rtsp://192.168.10.56:554/stream1",
            stream_host="192.168.10.56", stream_port=554, stream_path="/stream1",
            status=CameraStatus.OFFLINE,
        ),
    ]
    return [repo.insert_camera(db, row) for row in rows]


@pytest.fixture
def api_settings():
    """Hand tests the live settings object and undo any mutation afterwards."""
    original = {
        key: getattr(settings, key)
        for key in (
            "AUTH_REQUIRED", "GEOFENCE_ENABLED", "EMAIL_ENABLED", "TWILIO_ENABLED",
            "ALERT_RETRY_ATTEMPTS", "ALERT_RETRY_BACKOFF_SECONDS", "LOGIN_MAX_ATTEMPTS",
            "FACE_MATCH_COSINE_THRESHOLD", "RTSP_CREDENTIALS", "SESSION_TTL_MINUTES",
            "GEOFENCE_ABSENCE_GRACE_MINUTES", "ENROLLMENT_MIN_EMBEDDINGS",
        )
    }
    yield settings
    for key, value in original.items():
        setattr(settings, key, value)
