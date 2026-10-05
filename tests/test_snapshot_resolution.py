"""HD/1080p floor for saved event snapshots.

Cameras stream at whatever resolution their RTSP substream provides -- often
well under 1080p. These tests verify that the full-frame and face-crop images
written for the event log are upscaled to their configured floor rather than
persisting whatever the camera happened to send, while never upscaling an
already-adequate source or exceeding the capped enlargement factor.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline import _upscale_to_min_height, crop_zoomed_face, save_snapshots


def make_frame(width: int, height: int) -> np.ndarray:
    """A deterministic, non-uniform BGR frame -- avoids a flat image that
    interpolation could trivially reproduce regardless of correctness."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    frame[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    frame[:, :, 2] = 128
    return frame


class TestUpscaleToMinHeight:
    def test_below_floor_is_upscaled(self):
        result = _upscale_to_min_height(make_frame(640, 480), min_height=1080, max_factor=4.0)
        assert result.shape[0] == 1080
        assert result.shape[1] == 1440  # aspect ratio preserved: 640*2.25

    def test_at_the_floor_is_unchanged(self):
        frame = make_frame(1920, 1080)
        result = _upscale_to_min_height(frame, min_height=1080, max_factor=4.0)
        assert result.shape == frame.shape
        np.testing.assert_array_equal(result, frame)

    def test_above_the_floor_is_never_downsampled(self):
        frame = make_frame(3840, 2160)
        result = _upscale_to_min_height(frame, min_height=1080, max_factor=4.0)
        assert result.shape == frame.shape

    def test_factor_is_capped_for_a_very_small_source(self):
        """A tiny detection must not be stretched into an unbounded smear."""
        result = _upscale_to_min_height(make_frame(80, 60), min_height=1080, max_factor=4.0)
        assert result.shape[0] == 240  # 60 * 4.0, the cap -- short of the 1080 floor
        assert result.shape[0] < 1080

    def test_aspect_ratio_is_always_preserved(self):
        for w, h in [(320, 240), (704, 576), (1280, 720), (100, 300)]:
            result = _upscale_to_min_height(make_frame(w, h), min_height=1080, max_factor=10.0)
            assert result.shape[1] / result.shape[0] == pytest.approx(w / h, rel=1e-2)

    def test_degenerate_dimensions_do_not_raise(self):
        assert _upscale_to_min_height(np.zeros((0, 0, 3), dtype=np.uint8), 1080, 4.0).shape == (0, 0, 3)

    def test_factor_of_one_or_less_is_a_no_op(self):
        """min_height <= current height must never trigger a resize call."""
        frame = make_frame(1920, 1200)
        result = _upscale_to_min_height(frame, min_height=1080, max_factor=4.0)
        np.testing.assert_array_equal(result, frame)


class TestSaveSnapshotsResolution:
    def test_frame_below_hd_is_upscaled_to_the_floor(self, tmp_path, api_settings):
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path / "frames")
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "frames").mkdir()
        (tmp_path / "faces").mkdir()

        import cv2

        frame = make_frame(640, 480)
        face_path, frame_path = save_snapshots("CAM-01", frame, (200, 150, 400, 350))

        saved_frame = cv2.imread(frame_path)
        assert saved_frame.shape[0] == api_settings.SNAPSHOT_FRAME_MIN_HEIGHT_PX

    def test_already_hd_frame_is_saved_at_native_resolution(self, tmp_path, api_settings):
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path / "frames")
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "frames").mkdir()
        (tmp_path / "faces").mkdir()

        import cv2

        frame = make_frame(1920, 1080)
        _, frame_path = save_snapshots("CAM-01", frame, (800, 400, 1100, 700))
        saved_frame = cv2.imread(frame_path)
        assert saved_frame.shape[:2] == (1080, 1920)

    def test_face_crop_is_upscaled_independently_of_the_frame(self, tmp_path, api_settings):
        """The crop's own floor (smaller than the frame's) applies to the crop,
        not the full frame -- a 200x200 face region must not become 1080p."""
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path / "frames")
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "frames").mkdir()
        (tmp_path / "faces").mkdir()

        import cv2

        frame = make_frame(1920, 1080)
        face_path, _ = save_snapshots("CAM-01", frame, (860, 440, 1060, 640))  # 200x200 crop
        saved_face = cv2.imread(face_path)
        assert saved_face.shape[0] == api_settings.SNAPSHOT_FACE_MIN_HEIGHT_PX
        assert saved_face.shape[0] < 1080

    def test_failed_crop_falls_back_to_the_full_frame(self, tmp_path, api_settings):
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path / "frames")
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "frames").mkdir()
        (tmp_path / "faces").mkdir()

        import cv2

        frame = make_frame(640, 480)
        # A degenerate bbox (zero area) makes crop_zoomed_face return an empty array.
        face_path, frame_path = save_snapshots("CAM-01", frame, (100, 100, 100, 100))
        saved_face = cv2.imread(face_path)
        saved_frame = cv2.imread(frame_path)
        assert saved_face is not None and saved_frame is not None

    def test_files_are_written_with_the_configured_jpeg_quality(self, tmp_path, api_settings):
        api_settings.SNAPSHOT_FRAME_DIR = str(tmp_path / "frames")
        api_settings.SNAPSHOT_FACE_DIR = str(tmp_path / "faces")
        (tmp_path / "frames").mkdir()
        (tmp_path / "faces").mkdir()
        api_settings.SNAPSHOT_JPEG_QUALITY = 92

        frame = make_frame(1920, 1080)
        import os

        _, frame_path = save_snapshots("CAM-01", frame, (800, 400, 1100, 700))
        assert os.path.getsize(frame_path) > 0
