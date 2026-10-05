"""Deterministic AI-path tests for the CPBM VisionGuard recognition pipeline.

YOLO and InsightFace are mocked. Business logic around person filtering, face
gates, embedding normalisation, cosine matching, known/unknown decisions,
event creation, and deduplication is exercised with synthetic tensors.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config import settings
from models import EventStatus, EventType
from pipeline import (
    CameraWorker,
    DedupTracker,
    DetectedFace,
    EmployeeEmbeddingCache,
    MatchResult,
    UnknownPersonTracker,
    _is_valid_person_roi,
    detect_and_embed_faces,
    detect_persons,
    enroll_employee_face,
)

DIM = 512


def unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------------------
# YOLO person filtering
# ---------------------------------------------------------------------------

class _FakeBox:
    def __init__(self, xyxy, conf, cls_id=0):
        self.xyxy = [np.asarray(xyxy, dtype=np.float32)]
        self.conf = [np.asarray([conf], dtype=np.float32)]
        self.cls = [np.asarray([cls_id], dtype=np.float32)]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class TestYoloPersonFiltering:
    def test_detect_persons_passes_configured_threshold_and_person_class(self, monkeypatch):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        model = MagicMock()
        model.predict.return_value = [
            _FakeResult([_FakeBox([10, 20, 110, 200], conf=0.91)])
        ]
        monkeypatch.setattr("pipeline._get_yolo_model", lambda: model)

        boxes = detect_persons(frame)

        kwargs = model.predict.call_args.kwargs
        assert kwargs["conf"] == settings.YOLO_CONFIDENCE_THRESHOLD
        assert kwargs["iou"] == settings.YOLO_IOU_THRESHOLD
        assert kwargs["classes"] == [settings.YOLO_PERSON_CLASS_ID]
        assert kwargs["device"] == settings.YOLO_DEVICE
        assert boxes == [(10, 20, 110, 200, pytest.approx(0.91))]

    def test_detect_persons_drops_degenerate_and_clamps_to_frame(self, monkeypatch):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        model = MagicMock()
        model.predict.return_value = [
            _FakeResult([
                _FakeBox([-5, -5, 50, 50], conf=0.95),   # clamped
                _FakeBox([40, 40, 40, 80], conf=0.99),   # zero width → drop
                _FakeBox([10, 10, 200, 200], conf=0.88), # clamped to frame
            ])
        ]
        monkeypatch.setattr("pipeline._get_yolo_model", lambda: model)

        boxes = detect_persons(frame)
        assert len(boxes) == 2
        assert boxes[0][0:4] == (0, 0, 50, 50)
        assert boxes[0][4] == pytest.approx(0.95)
        assert boxes[1][0:4] == (10, 10, 100, 100)
        assert boxes[1][4] == pytest.approx(0.88)

    def test_empty_yolo_result_returns_no_boxes(self, monkeypatch):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        model = MagicMock()
        model.predict.return_value = [_FakeResult(None)]
        monkeypatch.setattr("pipeline._get_yolo_model", lambda: model)
        assert detect_persons(frame) == []


# ---------------------------------------------------------------------------
# Person ROI + face detection filtering
# ---------------------------------------------------------------------------

class TestPersonRoiAndFaceFiltering:
    def test_tiny_or_empty_roi_is_invalid(self):
        assert _is_valid_person_roi(np.zeros((0, 80, 3), dtype=np.uint8)) is False
        assert _is_valid_person_roi(np.zeros((10, 10, 3), dtype=np.uint8)) is False
        assert _is_valid_person_roi(np.zeros((80, 80, 3), dtype=np.uint8)) is True

    def test_face_below_detection_threshold_is_dropped(self, monkeypatch):
        crop = np.zeros((120, 80, 3), dtype=np.uint8)
        low = SimpleNamespace(
            det_score=settings.FACE_DETECTION_CONFIDENCE - 0.05,
            bbox=np.array([10, 10, 70, 70], dtype=np.float32),
            normed_embedding=unit_vector(1),
            embedding=None,
        )
        app = MagicMock()
        app.get.return_value = [low]
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)
        assert detect_and_embed_faces(crop, offset=(5, 5)) == []

    def test_face_below_min_size_is_dropped(self, monkeypatch):
        crop = np.zeros((120, 80, 3), dtype=np.uint8)
        tiny = SimpleNamespace(
            det_score=0.99,
            bbox=np.array([10, 10, 10 + settings.FACE_MIN_SIZE_PX - 1, 50], dtype=np.float32),
            normed_embedding=unit_vector(2),
            embedding=None,
        )
        app = MagicMock()
        app.get.return_value = [tiny]
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)
        assert detect_and_embed_faces(crop, offset=(0, 0)) == []

    def test_accepted_face_translates_bbox_and_normalises_embedding(self, monkeypatch):
        crop = np.zeros((160, 120, 3), dtype=np.uint8)
        raw = unit_vector(3) * 7.5  # unnormalised ArcFace-style vector
        face = SimpleNamespace(
            det_score=0.97,
            bbox=np.array([12, 18, 92, 98], dtype=np.float32),
            normed_embedding=None,
            embedding=raw,
        )
        app = MagicMock()
        app.get.return_value = [face]
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)

        detected = detect_and_embed_faces(crop, offset=(100, 50))
        assert len(detected) == 1
        assert detected[0].bbox == (112, 68, 192, 148)
        assert detected[0].det_score == pytest.approx(0.97)
        assert detected[0].embedding.shape == (DIM,)
        assert float(np.linalg.norm(detected[0].embedding)) == pytest.approx(1.0, abs=1e-5)

    def test_invalid_roi_short_circuits_without_calling_insightface(self, monkeypatch):
        app = MagicMock()
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)
        assert detect_and_embed_faces(np.zeros((5, 5, 3), dtype=np.uint8), (0, 0)) == []
        app.get.assert_not_called()


# ---------------------------------------------------------------------------
# Cosine similarity / threshold / known-unknown decision
# ---------------------------------------------------------------------------

class TestKnownUnknownDecision:
    def _cache(self, vectors, records):
        cache = EmployeeEmbeddingCache(refresh_interval_seconds=10_000)
        cache._matrix = np.asarray(vectors, dtype=np.float32)
        cache._records = records
        cache._last_refresh = float("inf")
        return cache

    def test_similarity_at_or_above_configured_threshold_is_known(self):
        from pipeline import CachedIdentity

        vector = unit_vector(11)
        cache = self._cache([vector], [CachedIdentity(7, "EMP-007", "Nora")])
        threshold = settings.FACE_MATCH_COSINE_THRESHOLD
        result = cache.match(vector, threshold)
        assert result.matched is True
        assert result.similarity >= threshold
        assert result.employee_id == 7

    def test_similarity_below_configured_threshold_is_unknown(self):
        from pipeline import CachedIdentity

        cache = self._cache([unit_vector(12)], [CachedIdentity(8, "EMP-008", "Omar")])
        threshold = settings.FACE_MATCH_COSINE_THRESHOLD
        result = cache.match(unit_vector(999), threshold)
        assert result.matched is False
        assert result.similarity < threshold

    def test_best_of_multiple_enrolled_embeddings_wins(self):
        from pipeline import CachedIdentity

        front, profile = unit_vector(21), unit_vector(22)
        alice = CachedIdentity(1, "EMP-001", "Alice")
        cache = self._cache([front, profile], [alice, alice])
        result = cache.match(profile, settings.FACE_MATCH_COSINE_THRESHOLD)
        assert result.matched and result.similarity == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Deduplication + unknown identity tracking
# ---------------------------------------------------------------------------

class TestDedupAndUnknownTracking:
    def test_employee_dedup_window_suppresses_repeat(self, monkeypatch):
        monkeypatch.setattr(settings, "DEDUP_WINDOW_SECONDS", 60)
        tracker = DedupTracker()
        key = "emp:1:CAM-1"
        assert tracker.should_log(key, 60) is True
        assert tracker.should_log(key, 60) is False
        tracker._last_seen[key] = datetime.utcnow() - timedelta(seconds=61)
        assert tracker.should_log(key, 60) is True

    def test_unknown_dedup_window_is_120_seconds(self, monkeypatch):
        monkeypatch.setattr(settings, "UNKNOWN_DEDUP_WINDOW_SECONDS", 120)
        tracker = DedupTracker()
        key = "unknown:CAM-1"
        assert tracker.should_log(key, 120) is True
        assert tracker.should_log(key, 120) is False
        tracker._last_seen[key] = datetime.utcnow() - timedelta(seconds=121)
        assert tracker.should_log(key, 120) is True

    def test_unknown_tracker_counts_same_identity(self, monkeypatch):
        monkeypatch.setattr(settings, "FACE_MATCH_COSINE_THRESHOLD", 0.55)
        monkeypatch.setattr(settings, "UNKNOWN_TRACK_WINDOW_SECONDS", 1800)
        tracker = UnknownPersonTracker()
        emb = unit_vector(40)
        now = datetime.utcnow()
        assert tracker.record(emb, now) == 1
        assert tracker.record(emb, now + timedelta(seconds=10)) == 2
        assert tracker.record(unit_vector(41), now + timedelta(seconds=20)) == 1


# ---------------------------------------------------------------------------
# Event creation via CameraWorker decision path
# ---------------------------------------------------------------------------

class TestEventCreationPath:
    def _worker(self, cache):
        return CameraWorker("CAM-AI", lambda: "rtsp://x", cache)

    def test_known_above_threshold_creates_recognized_event(self, monkeypatch):
        from pipeline import CachedIdentity

        vector = unit_vector(50)
        cache = EmployeeEmbeddingCache(refresh_interval_seconds=10_000)
        cache._matrix = np.asarray([vector], dtype=np.float32)
        cache._records = [CachedIdentity(3, "EMP-003", "Priya", "Ops")]
        cache._last_refresh = float("inf")

        worker = self._worker(cache)
        inserted = []

        def fake_insert(db, event):
            inserted.append(event)
            event.id = 101

        monkeypatch.setattr("pipeline.repo.insert_event", fake_insert)
        monkeypatch.setattr(
            "pipeline.repo.get_camera_by_camera_id",
            lambda db, cid: SimpleNamespace(id=9, camera_id=cid),
        )
        monkeypatch.setattr(worker, "_evaluate_geofence", MagicMock())
        face = DetectedFace(bbox=(1, 2, 60, 70), embedding=vector, det_score=0.94)
        with patch("pipeline.session_scope") as scope:
            scope.return_value.__enter__ = MagicMock(return_value=MagicMock())
            scope.return_value.__exit__ = MagicMock(return_value=False)
            worker._handle_face(np.zeros((100, 100, 3), dtype=np.uint8), face, 0.9)

        assert len(inserted) == 1
        event = inserted[0]
        assert event.event_type == EventType.EMPLOYEE_RECOGNIZED
        assert event.person_id == 3
        assert event.camera_id == "CAM-AI"
        assert event.confidence == pytest.approx(1.0, abs=1e-5)
        assert event.status == EventStatus.RESOLVED
        # Second call within dedup window must not insert again.
        with patch("pipeline.session_scope") as scope:
            scope.return_value.__enter__ = MagicMock(return_value=MagicMock())
            scope.return_value.__exit__ = MagicMock(return_value=False)
            worker._handle_face(np.zeros((100, 100, 3), dtype=np.uint8), face, 0.9)
        assert len(inserted) == 1

    def test_unknown_below_threshold_creates_event_snapshot_and_alert(self, monkeypatch, tmp_path):
        cache = EmployeeEmbeddingCache(refresh_interval_seconds=10_000)
        cache._matrix = np.asarray([unit_vector(60)], dtype=np.float32)
        from pipeline import CachedIdentity
        cache._records = [CachedIdentity(1, "EMP-001", "Alice")]
        cache._last_refresh = float("inf")

        monkeypatch.setattr(settings, "SNAPSHOT_FACE_DIR", str(tmp_path / "faces"))
        monkeypatch.setattr(settings, "SNAPSHOT_FRAME_DIR", str(tmp_path / "frames"))
        (tmp_path / "faces").mkdir()
        (tmp_path / "frames").mkdir()

        worker = self._worker(cache)
        inserted = []
        alerts = []

        def fake_insert(db, event):
            inserted.append(event)
            event.id = 202

        monkeypatch.setattr("pipeline.repo.insert_event", fake_insert)
        monkeypatch.setattr(
            "pipeline.repo.get_camera_by_camera_id",
            lambda db, cid: SimpleNamespace(id=1, camera_id=cid),
        )
        worker.on_unknown_person = lambda event_id, repeat_count: alerts.append((event_id, repeat_count))

        probe = unit_vector(999)  # unrelated → below threshold
        face = DetectedFace(bbox=(10, 10, 80, 80), embedding=probe, det_score=0.91)
        frame = np.zeros((200, 200, 3), dtype=np.uint8)

        with patch("pipeline.session_scope") as scope:
            scope.return_value.__enter__ = MagicMock(return_value=MagicMock())
            scope.return_value.__exit__ = MagicMock(return_value=False)
            worker._handle_face(frame, face, 0.85)

        assert len(inserted) == 1
        event = inserted[0]
        assert event.event_type == EventType.UNKNOWN_PERSON_DETECTED
        assert event.person_id is None
        assert event.camera_id == "CAM-AI"
        assert event.confidence == pytest.approx(0.91)
        assert event.status == EventStatus.NEW
        assert event.snapshot_face_path and event.snapshot_frame_path
        assert alerts == [(202, 1)]


class TestInsightFaceInit:
    def test_prepare_receives_configured_face_detection_threshold(self, monkeypatch):
        """SCRFD det_thresh must come from FACE_DETECTION_CONFIDENCE, not 0.5."""
        import pipeline as pipeline_mod

        monkeypatch.setattr(pipeline_mod, "_FACE_APP", None)
        fake_app = MagicMock()

        class FakeFaceAnalysis:
            def __init__(self, *args, **kwargs):
                pass

            def prepare(self, *args, **kwargs):
                fake_app.prepare(*args, **kwargs)

        monkeypatch.setattr(
            "insightface.app.FaceAnalysis",
            FakeFaceAnalysis,
            raising=False,
        )

        # Patch the import site used inside _get_face_app
        import sys
        fake_module = SimpleNamespace(FaceAnalysis=FakeFaceAnalysis)
        monkeypatch.setitem(sys.modules, "insightface.app", fake_module)
        monkeypatch.setitem(sys.modules, "insightface", SimpleNamespace(app=fake_module))

        app = pipeline_mod._get_face_app()
        assert app is not None
        assert fake_app.prepare.called
        kwargs = fake_app.prepare.call_args.kwargs
        assert kwargs["det_thresh"] == settings.FACE_DETECTION_CONFIDENCE
        assert kwargs["det_size"] == (settings.FACE_DETECTION_SIZE, settings.FACE_DETECTION_SIZE)
        # Reset singleton so other tests are unaffected.
        monkeypatch.setattr(pipeline_mod, "_FACE_APP", None)

class TestEnrollmentGates:
    def test_enrollment_rejects_low_confidence_face(self, monkeypatch):
        weak = SimpleNamespace(
            det_score=settings.FACE_DETECTION_CONFIDENCE - 0.1,
            bbox=np.array([0, 0, 100, 100], dtype=np.float32),
            normed_embedding=unit_vector(70),
            embedding=None,
        )
        app = MagicMock()
        app.get.return_value = [weak]
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)
        assert enroll_employee_face(np.zeros((200, 200, 3), dtype=np.uint8)) is None

    def test_enrollment_returns_normalised_embedding_for_usable_face(self, monkeypatch):
        good = SimpleNamespace(
            det_score=0.95,
            bbox=np.array([20, 20, 120, 140], dtype=np.float32),
            normed_embedding=None,
            embedding=unit_vector(71) * 3.0,
        )
        app = MagicMock()
        app.get.return_value = [good]
        monkeypatch.setattr("pipeline._get_face_app", lambda: app)
        emb = enroll_employee_face(np.zeros((240, 240, 3), dtype=np.uint8))
        assert emb is not None
        assert emb.shape == (DIM,)
        assert float(np.linalg.norm(emb)) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Process-frame ROI skip
# ---------------------------------------------------------------------------

class TestProcessFrameRoi:
    def test_process_frame_skips_invalid_roi_before_face_detection(self, monkeypatch):
        cache = MagicMock()
        worker = CameraWorker("CAM-ROI", lambda: "rtsp://x", cache)
        # One valid-looking box that yields a tiny crop after clamping logic
        # is already done — simulate by returning a box whose crop is tiny.
        monkeypatch.setattr(
            "pipeline.detect_persons",
            lambda frame: [(0, 0, 10, 10, 0.99)],
        )
        face_calls = []
        monkeypatch.setattr(
            "pipeline.detect_and_embed_faces",
            lambda *a, **k: face_calls.append(1) or [],
        )
        worker._process_frame(np.zeros((200, 200, 3), dtype=np.uint8))
        assert face_calls == []
