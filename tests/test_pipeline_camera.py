"""Deterministic tests for FrameGrabber / CameraWorker lifecycle.

Uses mocked OpenCV captures and patched DB writes — no real RTSP hardware.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from models import CameraStatus
from pipeline import CameraWorker, FrameGrabber, PipelineManager


class FakeCapture:
    """Minimal cv2.VideoCapture stand-in with scripted behaviour."""

    created: List["FakeCapture"] = []
    open_results: List[bool] = []
    read_results: List[Tuple[bool, Optional[np.ndarray]]] = []

    def __init__(self, source, api=None):
        self.source = source
        self.api = api
        if FakeCapture.open_results:
            self._open = bool(FakeCapture.open_results.pop(0))
        else:
            self._open = True
        self.released = False
        FakeCapture.created.append(self)

    def isOpened(self) -> bool:
        return self._open

    def read(self):
        if FakeCapture.read_results:
            ok, frame = FakeCapture.read_results.pop(0)
            return ok, frame
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._open = False

    def set(self, prop, value) -> None:
        pass

    @classmethod
    def reset(cls) -> None:
        cls.created.clear()
        cls.open_results.clear()
        cls.read_results.clear()


@contextmanager
def _patched_grabber_env(monkeypatch, *, stale_seconds: float = 2.0, target_fps: int = 100,
                         reconnect_delay: float = 0.01, max_attempts: int = 0):
    """Patch settings and DB writes for fast, isolated grabber tests."""
    from config import settings

    monkeypatch.setattr(settings, "FRAME_STALE_SECONDS", stale_seconds)
    monkeypatch.setattr(settings, "TARGET_FPS", target_fps)
    monkeypatch.setattr(settings, "RECONNECT_DELAY_SECONDS", reconnect_delay)
    monkeypatch.setattr(settings, "RECONNECT_BACKOFF_MAX_SECONDS", reconnect_delay)
    monkeypatch.setattr(settings, "MAX_RECONNECT_ATTEMPTS", max_attempts)
    monkeypatch.setattr(settings, "CAPTURE_BUFFER_SIZE", 1)

    status_updates: List[Tuple[str, CameraStatus]] = []

    def _fake_update(db, camera_id, status, **kwargs):
        status_updates.append((camera_id, status))

    with patch("pipeline.repo.update_camera_status", side_effect=_fake_update), patch(
        "pipeline.session_scope"
    ) as scope:
        scope.return_value.__enter__ = MagicMock(return_value=MagicMock())
        scope.return_value.__exit__ = MagicMock(return_value=False)
        with patch("pipeline.cv2.VideoCapture", FakeCapture), patch(
            "pipeline.db_log", MagicMock()
        ):
            FakeCapture.reset()
            yield status_updates


def _run_grabber_until(grabber: FrameGrabber, predicate, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError("condition not met before timeout")


class TestFrameGrabberLifecycle:
    def test_is_stalled_uses_last_successful_frame_time(self, monkeypatch):
        """Watchdog ages from the last real success, not from 'now' at check time."""
        with _patched_grabber_env(monkeypatch, stale_seconds=0.1):
            grabber = FrameGrabber("CAM-STALL", lambda: "rtsp://127.0.0.1:554/stream1")
            grabber._last_frame_at = 0.0
            assert grabber._is_stalled(now=10.0) is False  # never received a frame

            grabber._last_frame_at = 10.0
            assert grabber._is_stalled(now=10.05) is False
            assert grabber._is_stalled(now=10.20) is True

    def test_initial_connection_failure_then_recovery(self, monkeypatch):
        with _patched_grabber_env(monkeypatch) as updates:
            grabber = FrameGrabber("CAM-A", lambda: "rtsp://127.0.0.1:554/stream1")
            # First open fails, second succeeds.
            FakeCapture.open_results = [False, True]
            grabber.start()

            def recovered():
                return grabber.connected and any(s == CameraStatus.ONLINE for _, s in updates)

            _run_grabber_until(grabber, recovered)
            grabber.stop()
            assert any(s == CameraStatus.RECONNECTING for _, s in updates)
            assert any(s == CameraStatus.ONLINE for _, s in updates)

    def test_successful_read_delivers_frame(self, monkeypatch):
        with _patched_grabber_env(monkeypatch):
            grabber = FrameGrabber("CAM-B", lambda: "rtsp://127.0.0.1:554/stream1")
            grabber.start()
            _run_grabber_until(grabber, lambda: grabber.read() is not None)
            assert grabber.connected is True
            frame = grabber.read()
            assert frame is not None
            assert frame.frame.shape == (48, 64, 3)
            grabber.stop()
            assert grabber.connected is False
            assert FakeCapture.created[-1].released is True

    def test_frame_read_failure_triggers_reconnect(self, monkeypatch):
        with _patched_grabber_env(monkeypatch) as updates:
            grabber = FrameGrabber("CAM-C", lambda: "rtsp://127.0.0.1:554/stream1")
            FakeCapture.read_results = [(False, None), (True, np.zeros((48, 64, 3), dtype=np.uint8))]
            grabber.start()
            # Assert reconnect was entered with the read-failure reason *before*
            # a successful reopen clears last_error (correct recovery behavior).
            _run_grabber_until(
                grabber,
                lambda: (
                    sum(1 for _, s in updates if s == CameraStatus.RECONNECTING) >= 1
                    and "frame read returned no data" in (grabber.last_error or "")
                ),
            )
            _run_grabber_until(grabber, lambda: grabber.read() is not None)
            grabber.stop()
            assert any(s == CameraStatus.ONLINE for _, s in updates)

    def test_stale_frame_watchdog_forces_reconnect(self, monkeypatch):
        # TARGET_FPS=5 → ~0.2s between frames; FRAME_STALE=0.05s so the
        # pre-read watchdog must trip after the first successful frame.
        with _patched_grabber_env(monkeypatch, stale_seconds=0.05, target_fps=5) as updates:
            grabber = FrameGrabber("CAM-D", lambda: "rtsp://127.0.0.1:554/stream1")
            grabber.start()
            _run_grabber_until(grabber, lambda: grabber.read() is not None)
            assert any(s == CameraStatus.ONLINE for _, s in updates)

            _run_grabber_until(
                grabber,
                lambda: grabber.last_error == "stream stalled",
                timeout=3.0,
            )
            assert any(s == CameraStatus.RECONNECTING for _, s in updates)
            # Recovery after forced reconnect.
            _run_grabber_until(grabber, lambda: grabber.connected and grabber.read() is not None)
            grabber.stop()
            assert any(s == CameraStatus.ONLINE for _, s in updates)

    def test_max_reconnect_attempts_marks_offline(self, monkeypatch):
        with _patched_grabber_env(monkeypatch, max_attempts=2) as updates:
            grabber = FrameGrabber("CAM-E", lambda: "rtsp://127.0.0.1:554/stream1")

            def always_fail_open(*args, **kwargs):
                cap = FakeCapture(*args, **kwargs)
                cap._open = False
                return cap

            with patch("pipeline.cv2.VideoCapture", always_fail_open):
                grabber.start()
                _run_grabber_until(
                    grabber,
                    lambda: any(s == CameraStatus.OFFLINE for _, s in updates),
                    timeout=5.0,
                )
                grabber.stop()
            assert grabber.connected is False
            assert any(s == CameraStatus.OFFLINE for _, s in updates)

    def test_stop_releases_capture_and_clears_connected(self, monkeypatch):
        with _patched_grabber_env(monkeypatch):
            grabber = FrameGrabber("CAM-F", lambda: "rtsp://127.0.0.1:554/stream1")
            grabber.start()
            _run_grabber_until(grabber, lambda: grabber.read() is not None)
            cap = FakeCapture.created[-1]
            grabber.stop()
            assert cap.released is True
            assert grabber.connected is False


class TestCameraWorkerResilience:
    def test_processing_exception_does_not_stop_worker(self, monkeypatch):
        with _patched_grabber_env(monkeypatch):
            worker = CameraWorker(
                "CAM-G",
                lambda: "rtsp://127.0.0.1:554/stream1",
                embedding_cache=MagicMock(),
            )
            worker.start()
            _run_grabber_until(worker.grabber, lambda: worker.grabber.read() is not None)

            calls = {"n": 0}

            def boom(_frame):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("simulated inference failure")

            with patch.object(worker, "_process_frame", side_effect=boom):
                time.sleep(0.15)
            assert worker._thread.is_alive()
            worker.stop()

    def test_multiple_workers_run_independently(self, monkeypatch):
        with _patched_grabber_env(monkeypatch):
            cache = MagicMock()
            w1 = CameraWorker("CAM-H1", lambda: "rtsp://127.0.0.1:554/a", cache)
            w2 = CameraWorker("CAM-H2", lambda: "rtsp://127.0.0.1:554/b", cache)
            w1.start()
            w2.start()
            _run_grabber_until(w1.grabber, lambda: w1.grabber.read() is not None)
            _run_grabber_until(w2.grabber, lambda: w2.grabber.read() is not None)
            assert w1.grabber.connected and w2.grabber.connected
            w1.grabber.connected = False
            assert w2.grabber.connected is True
            w1.stop()
            w2.stop()


class TestPipelineManagerShutdown:
    def test_stop_all_stops_every_worker(self, monkeypatch):
        with _patched_grabber_env(monkeypatch):
            manager = PipelineManager()
            with patch.object(manager, "bootstrap_cameras"), patch.object(
                manager.embedding_cache, "refresh"
            ), patch("pipeline.session_scope") as scope, patch(
                "pipeline.repo.list_cameras_excluding_status",
                return_value=[
                    MagicMock(camera_id="CAM-I1", rtsp_url="rtsp://x"),
                    MagicMock(camera_id="CAM-I2", rtsp_url="rtsp://y"),
                ],
            ):
                scope.return_value.__enter__ = MagicMock(return_value=MagicMock())
                scope.return_value.__exit__ = MagicMock(return_value=False)
                manager.start_all()
            assert len(manager._workers) == 2
            manager.stop_all()
            assert manager._workers == {}
            for cap in FakeCapture.created:
                assert cap.released is True
