"""Employee enrollment: API → face gate → MongoDB → embedding cache.

InsightFace is mocked. JPEG bytes are real enough for cv2.imdecode.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import auth
import main
import repositories as repo
from config import settings
from models import User, UserRole
from pipeline import EmployeeEmbeddingCache

DIM = 512
API = "/api/v1"


def unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


def jpeg_bytes(color=(40, 80, 120), size=(160, 160)) -> bytes:
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    image[:] = color
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def photo_files(n: int, prefix: str = "angle"):
    return [
        (f"{prefix}{i}.jpg", jpeg_bytes(color=(30 + i * 10, 60, 90)))
        for i in range(n)
    ]


def enroll_payload(employee_id="EMP-200", name="Test Person", department="Ops",
                   wears_glasses=False, n_photos=None):
    required = settings.ENROLLMENT_REQUIRED_PHOTOS * (2 if wears_glasses else 1)
    count = required if n_photos is None else n_photos
    data = {
        "employee_id": employee_id,
        "name": name,
        "department": department or "",
    }
    if wears_glasses:
        data["wears_glasses"] = "true"
    files = [
        ("photos", (fname, io.BytesIO(blob), "image/jpeg"))
        for fname, blob in photo_files(count)
    ]
    return data, files


def sign_in(client, username, password):
    return client.post(f"{API}/auth/login", json={"username": username, "password": password})


@pytest.fixture
def client(api_settings):
    api_settings.AUTH_REQUIRED = True
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    auth._attempts.clear()
    yield
    auth._attempts.clear()


@pytest.fixture
def admin_client(client, admin_user, test_password):
    assert sign_in(client, admin_user.username, test_password).status_code == 200
    return client


@pytest.fixture
def enroller_client(client, db, test_password):
    repo.insert_user(db, User(
        username="enroll.op",
        password_hash=auth.hash_password(test_password),
        role=UserRole.ENROLLER,
        is_active=True,
    ))
    assert sign_in(client, "enroll.op", test_password).status_code == 200
    return client


@pytest.fixture
def standard_client(client, db, test_password):
    repo.insert_user(db, User(
        username="viewer.std",
        password_hash=auth.hash_password(test_password),
        role=UserRole.STANDARD,
        is_active=True,
    ))
    assert sign_in(client, "viewer.std", test_password).status_code == 200
    return client


@pytest.fixture
def mock_faces(monkeypatch):
    """Return a unique usable embedding for every enrollment photo by default."""
    counter = {"n": 0}

    def fake_enroll(_image):
        counter["n"] += 1
        return unit_vector(counter["n"])

    monkeypatch.setattr("main.enroll_employee_face", fake_enroll)
    return counter


class TestEnrollmentSuccess:
    def test_successful_enrollment_stores_multi_embeddings_and_files(
        self, admin_client, db, mock_faces
    ):
        data, files = enroll_payload("EMP-201", "Ada Lovelace", "R&D")
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["employee"]["employee_id"] == "EMP-201"
        assert "4 face angles" in body["message"]

        emp = repo.get_employee_by_employee_id(db, "EMP-201")
        assert emp is not None
        assert emp.name == "Ada Lovelace"
        assert emp.get_embeddings().shape == (settings.ENROLLMENT_MIN_EMBEDDINGS, DIM)
        for i in range(1, 5):
            path = Path(settings.EMPLOYEE_IMAGE_DIR) / f"EMP-201_{i}.jpg"
            assert path.is_file()
            assert not Path(str(path).replace(".jpg", ".enrolling.jpg")).exists()

    def test_glasses_mode_requires_eight_photos(self, admin_client, db, mock_faces):
        data, files = enroll_payload("EMP-202", "Glasses User", wears_glasses=True)
        assert len(files) == 8
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 200
        assert response.json()["success"] is True
        emp = repo.get_employee_by_employee_id(db, "EMP-202")
        assert emp.get_embeddings().shape[0] == 8

    def test_glasses_mode_rejects_four_photos(self, admin_client, mock_faces):
        data, files = enroll_payload("EMP-203", "Short", wears_glasses=True, n_photos=4)
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 400
        assert "8" in response.json()["detail"]


class TestEnrollmentValidation:
    def test_invalid_image_rejected(self, admin_client, mock_faces):
        data = {"employee_id": "EMP-210", "name": "Bad Img"}
        files = [
            ("photos", (f"a{i}.jpg", io.BytesIO(b"not-an-image"), "image/jpeg"))
            for i in range(settings.ENROLLMENT_REQUIRED_PHOTOS)
        ]
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 400
        assert "not a valid image" in response.json()["detail"]

    def test_no_face_does_not_create_employee_or_files(self, admin_client, db, monkeypatch):
        monkeypatch.setattr("main.enroll_employee_face", lambda _img: None)
        data, files = enroll_payload("EMP-212", "Ghost")
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is False
        assert "detectable face" in body["message"].lower() or "usable face" in body["message"].lower()
        assert repo.get_employee_by_employee_id(db, "EMP-212") is None
        assert list(Path(settings.EMPLOYEE_IMAGE_DIR).glob("EMP-212*")) == []

    def test_insufficient_faces_rejected(self, admin_client, db, monkeypatch):
        results = [unit_vector(1), unit_vector(2), None, None]

        def limited(_img):
            return results.pop(0) if results else None

        monkeypatch.setattr("main.enroll_employee_face", limited)
        data, files = enroll_payload("EMP-213", "Partial")
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        body = response.json()
        assert body["success"] is False
        assert "2 of 4" in body["message"]
        assert repo.get_employee_by_employee_id(db, "EMP-213") is None

    def test_wrong_photo_count_rejected(self, admin_client, mock_faces):
        data, files = enroll_payload("EMP-214", "Count", n_photos=2)
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 400


class TestReEnrollmentAndCache:
    def test_reenroll_updates_embeddings(self, admin_client, db, mock_faces):
        data, files = enroll_payload("EMP-220", "First Name")
        assert admin_client.post(f"{API}/employees/enroll", data=data, files=files).json()["success"]

        first = repo.get_employee_by_employee_id(db, "EMP-220").get_embeddings().copy()
        data2, files2 = enroll_payload("EMP-220", "Second Name", department="Security")
        body = admin_client.post(f"{API}/employees/enroll", data=data2, files=files2).json()
        assert body["success"] is True
        emp = repo.get_employee_by_employee_id(db, "EMP-220")
        assert emp.name == "Second Name"
        assert emp.department == "Security"
        second = emp.get_embeddings()
        assert second.shape == first.shape
        assert not np.allclose(first, second)

    def test_cache_refresh_after_enrollment_enables_recognition(
        self, admin_client, db, monkeypatch
    ):
        vectors = [unit_vector(i) for i in range(10, 14)]
        queue = list(vectors)

        monkeypatch.setattr("main.enroll_employee_face", lambda _img: queue.pop(0))

        cache = EmployeeEmbeddingCache(refresh_interval_seconds=10_000)
        manager = MagicMock()
        manager.embedding_cache = cache
        monkeypatch.setattr("main._pipeline_manager", manager)

        data, files = enroll_payload("EMP-221", "Cached")
        assert admin_client.post(f"{API}/employees/enroll", data=data, files=files).json()["success"]

        # Enroll path called refresh(force=True) on the live cache — no restart needed.
        assert cache.size() == 4
        match = cache.match(vectors[2], settings.FACE_MATCH_COSINE_THRESHOLD)
        assert match.matched is True
        emp = repo.get_employee_by_employee_id(db, "EMP-221")
        assert match.employee_id == emp.id


class TestEnrollmentPermissions:
    def test_enroller_can_enroll(self, enroller_client, db, mock_faces):
        data, files = enroll_payload("EMP-230", "Desk Hire")
        response = enroller_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 200
        assert response.json()["success"] is True
        assert repo.get_employee_by_employee_id(db, "EMP-230") is not None

    def test_standard_user_cannot_enroll(self, standard_client, mock_faces):
        data, files = enroll_payload("EMP-231", "Denied")
        response = standard_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 403


class TestEnrollmentRollback:
    def test_db_failure_leaves_no_orphan_files(self, admin_client, db, mock_faces, monkeypatch):
        def boom(*_a, **_k):
            raise RuntimeError("mongo write failed")

        monkeypatch.setattr("main.repo.insert_employee", boom)
        data, files = enroll_payload("EMP-240", "Orphan Check")
        response = admin_client.post(f"{API}/employees/enroll", data=data, files=files)
        assert response.status_code == 500
        assert list(Path(settings.EMPLOYEE_IMAGE_DIR).glob("EMP-240*")) == []
        assert repo.get_employee_by_employee_id(db, "EMP-240") is None

    def test_reenroll_db_failure_keeps_previous_final_images(
        self, admin_client, db, mock_faces, monkeypatch
    ):
        data, files = enroll_payload("EMP-241", "Keep Me")
        assert admin_client.post(f"{API}/employees/enroll", data=data, files=files).json()["success"]
        before = {
            p.name: p.read_bytes()
            for p in Path(settings.EMPLOYEE_IMAGE_DIR).glob("EMP-241_*.jpg")
            if ".enrolling" not in p.name
        }
        assert len(before) == 4

        def boom(*_a, **_k):
            raise RuntimeError("update failed")

        monkeypatch.setattr("main.repo.update_employee", boom)
        data2, files2 = enroll_payload("EMP-241", "Overwrite Attempt")
        response = admin_client.post(f"{API}/employees/enroll", data=data2, files=files2)
        assert response.status_code == 500

        after = {
            p.name: p.read_bytes()
            for p in Path(settings.EMPLOYEE_IMAGE_DIR).glob("EMP-241_*.jpg")
            if ".enrolling" not in p.name
        }
        assert after == before
        assert list(Path(settings.EMPLOYEE_IMAGE_DIR).glob("EMP-241*.enrolling.jpg")) == []
        emp = repo.get_employee_by_employee_id(db, "EMP-241")
        assert emp.name == "Keep Me"
