"""
pipeline.py
-----------
Core AI processing pipeline for CPBM VisionGuard.

Flow per camera:
    RTSP frame (threaded OpenCV reader)
        -> YOLOv8n person detection
        -> crop person ROI
        -> SCRFD face detection (within ROI)
        -> ArcFace 512D embedding extraction
        -> cosine similarity match against cached employee embeddings
        -> decision:
             match found      -> log EMPLOYEE_RECOGNIZED event
             no match found   -> log UNKNOWN_PERSON_DETECTED event,
                                  save zoomed-face + full-frame snapshots,
                                  create Alert row, enqueue email background task

Design notes:
- `FrameGrabber` isolates blocking cv2.VideoCapture reads on their own
  thread so the detection/recognition thread never blocks on network I/O
  and always processes the *latest* frame (bounded queue with drop-oldest
  semantics), which is how you sustain 10-15 FPS despite RTSP jitter.
- `_get_face_app()` wraps InsightFace's FaceAnalysis app, which internally
  loads the SCRFD detector and ArcFace recognition model from the
  `buffalo_l` model pack.
- `EmployeeEmbeddingCache` keeps a thread-safe, periodically-refreshed
  in-memory matrix of employee embeddings so every frame's matching step
  is a single vectorized cosine-similarity computation instead of a DB
  round trip.
- `CameraWorker` owns the full per-camera pipeline and is safe to run as
  one thread per camera inside `PipelineManager`.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

import repositories as repo
from camera_config import (
    ffmpeg_capture_options,
    is_webcam_capture_source,
    parse_webcam_device_index,
    redact_rtsp_url,
    resolve_stream_url,
    scrub_secret,
    webcam_display_url,
)
from config import settings
from database import session_scope
from logging_utils import db_log, get_logger
from models import Camera, CameraStatus, Event, EventStatus, EventType

logger = get_logger("pipeline")

# The FFmpeg backend reads this at capture-open time. Setting it here means
# every VideoCapture in the process gets the RTSP transport and timeouts from
# config, instead of FFmpeg's default of "UDP, block forever".
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", ffmpeg_capture_options())

# How often a healthy camera refreshes its last_heartbeat row. Frequent enough
# for the dashboard to spot a wedged stream, rare enough not to be a write
# amplifier at 12 FPS across a fleet.
_HEARTBEAT_INTERVAL_SECONDS = 30.0

# Lazy globals for heavyweight ML libraries — imported inside functions so
# that modules which only need e.g. the DB layer (main.py at import time,
# tests, etc.) don't pay the cost / hard dependency of loading YOLO/InsightFace.
_YOLO_MODEL = None
_FACE_APP = None
_ML_LOCK = threading.Lock()


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        with _ML_LOCK:
            if _YOLO_MODEL is None:
                from ultralytics import YOLO

                logger.info("Loading YOLOv8n model from %s", settings.YOLO_MODEL_PATH)
                _YOLO_MODEL = YOLO(settings.YOLO_MODEL_PATH)
    return _YOLO_MODEL


def _get_face_app():
    """Returns an InsightFace FaceAnalysis app (SCRFD detector + ArcFace recognizer)."""
    global _FACE_APP
    if _FACE_APP is None:
        with _ML_LOCK:
            if _FACE_APP is None:
                from insightface.app import FaceAnalysis

                logger.info(
                    "Loading InsightFace app '%s' (SCRFD detection + ArcFace recognition)",
                    settings.SCRFD_MODEL_NAME,
                )
                app = FaceAnalysis(
                    name=settings.SCRFD_MODEL_NAME,
                    providers=settings.INSIGHTFACE_PROVIDERS,
                )
                # Pass FACE_DETECTION_CONFIDENCE into SCRFD itself so low-score
                # faces are dropped at detection time, not only in post-filter.
                app.prepare(
                    ctx_id=settings.INSIGHTFACE_CTX_ID,
                    det_thresh=settings.FACE_DETECTION_CONFIDENCE,
                    det_size=(settings.FACE_DETECTION_SIZE, settings.FACE_DETECTION_SIZE),
                )
                _FACE_APP = app
    return _FACE_APP


# ---------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------

@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2 (in FULL FRAME coordinates)
    embedding: np.ndarray
    det_score: float


@dataclass
class MatchResult:
    matched: bool
    employee_id: Optional[int] = None
    employee_code: Optional[str] = None
    employee_name: Optional[str] = None
    department: Optional[str] = None
    similarity: float = 0.0


@dataclass
class TimedFrame:
    frame: np.ndarray
    captured_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------
# Threaded RTSP frame grabber
# ---------------------------------------------------------------------

class FrameGrabber:
    """Reads frames from an RTSP stream on a dedicated thread.

    Keeps only the most recent frame in a size-1 "mailbox" so downstream
    processing always works on fresh data instead of backing up behind a
    slow consumer, which is essential for real-time CCTV throughput.

    Reconnect behaviour:
    - The dial URL comes from `url_provider` and is resolved *per attempt*, so
      a rotated RTSP password takes effect on the next reconnect without a
      process restart -- and the secret is never held as a long-lived attribute.
    - Failures back off exponentially (RECONNECT_DELAY_SECONDS doubling up to
      RECONNECT_BACKOFF_MAX_SECONDS) so a camera that is off the network
      overnight does not spin the CPU or flood the log.
    - A stream that goes silent without an error (common on RTSP: the socket
      stays open but frames stop) is caught by the FRAME_STALE_SECONDS
      watchdog and forced through a full reconnect.
    """

    def __init__(self, camera_id: str, url_provider: Callable[[], str]):
        self.camera_id = camera_id
        self._url_provider = url_provider
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[TimedFrame] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.last_error: str = ""
        self._reconnect_attempts = 0
        self._reported_status: Optional[CameraStatus] = None
        self._last_frame_at: float = 0.0
        self._last_heartbeat_at: float = 0.0

    def start(self) -> "FrameGrabber":
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"FrameGrabber-{self.camera_id}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self.connected = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                # A capture blocked deep inside FFmpeg cannot be interrupted;
                # the thread is a daemon so it dies with the process.
                logger.warning(
                    "Frame grabber for %s did not stop within 5s", self.camera_id
                )
        self._release_capture()

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                logger.exception("Error releasing capture for %s", self.camera_id)
            self._cap = None

    def _backoff_delay(self) -> float:
        """Exponential backoff, capped, based on consecutive failures."""
        delay = settings.RECONNECT_DELAY_SECONDS * (2 ** max(0, self._reconnect_attempts - 1))
        return min(delay, settings.RECONNECT_BACKOFF_MAX_SECONDS)

    def _sleep_interruptibly(self, seconds: float) -> None:
        """Wait, but wake immediately on stop() so shutdown is not delayed by
        a long backoff."""
        self._stop_event.wait(timeout=max(0.0, seconds))

    def _open_webcam_capture(self, device_index: int) -> cv2.VideoCapture:
        """Open a local USB webcam. Windows needs CAP_DSHOW for reliable access."""
        import sys

        if sys.platform == "win32":
            cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(device_index)
        return cap

    def _open_capture(self) -> bool:
        """Resolve the URL and open a capture. Returns True on success."""
        self._release_capture()
        try:
            source = self._url_provider()
        except Exception as exc:  # noqa: BLE001 - config errors must not kill the thread
            self.last_error = f"stream URL unavailable: {exc}"
            logger.error("Camera %s: %s", self.camera_id, self.last_error)
            return False

        if is_webcam_capture_source(source):
            device_index = parse_webcam_device_index(source)
            display = webcam_display_url(device_index)
            try:
                cap = self._open_webcam_capture(device_index)
            except cv2.error as exc:
                self.last_error = f"webcam open failed: {exc}"
                logger.error("Camera %s: could not open %s: %s", self.camera_id, display, exc)
                return False
            if not cap.isOpened():
                cap.release()
                self.last_error = (
                    f"webcam device {device_index} did not open "
                    "(not connected or in use by another app)"
                )
                logger.error("Camera %s: %s", self.camera_id, self.last_error)
                return False
        else:
            url = source
            # Refresh per attempt in case transport settings changed.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_capture_options()
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            except cv2.error as exc:
                # The FFmpeg/OpenCV backend sometimes echoes the failing source
                # string (including embedded credentials) inside its own error
                # text, so it must be scrubbed before it reaches the log, DB
                # (last_error), or the API -- none of which may ever see a
                # password.
                safe_detail = scrub_secret(str(exc), url)
                self.last_error = f"capture open failed: {safe_detail}"
                logger.error(
                    "Camera %s: could not open %s: %s",
                    self.camera_id, redact_rtsp_url(url), safe_detail,
                )
                return False

            if not cap.isOpened():
                cap.release()
                self.last_error = "stream did not open (unreachable, refused, or bad credentials)"
                return False

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)
        except cv2.error:
            # Not every backend honours BUFFERSIZE; a failure here is harmless.
            logger.debug("Camera %s: capture does not support BUFFERSIZE", self.camera_id)

        self._cap = cap
        self.last_error = ""
        self._last_frame_at = time.time()
        return True

    def _is_stalled(self, now: Optional[float] = None) -> bool:
        """True when no genuinely successful frame has arrived within the stale window.

        Checked *before* each read so a timestamp updated by the previous
        successful frame can age independently -- checking immediately after
        updating `_last_frame_at` would always see ~0s elapsed and never trip.
        """
        if not self._last_frame_at:
            return False
        now = now if now is not None else time.time()
        return (now - self._last_frame_at) > settings.FRAME_STALE_SECONDS

    def _exceeded_max_reconnects(self) -> bool:
        max_attempts = settings.MAX_RECONNECT_ATTEMPTS
        return bool(max_attempts and self._reconnect_attempts >= max_attempts)

    def _mark_offline_permanent(self) -> None:
        logger.error(
            "Camera %s exceeded max reconnect attempts (%d); giving up.",
            self.camera_id, settings.MAX_RECONNECT_ATTEMPTS,
        )
        self.connected = False
        self._update_camera_status(CameraStatus.OFFLINE)
        db_log(
            "ERROR",
            f"Camera {self.camera_id} offline: reconnect attempts exhausted",
            "pipeline",
        )

    def _begin_reconnect(self, reason: str, *, increment_attempt: bool = True) -> bool:
        """Tear down the capture and mark RECONNECTING.

        Returns False when reconnect attempts are exhausted (caller should exit).
        """
        self.last_error = reason
        self.connected = False
        self._release_capture()
        self._update_camera_status(CameraStatus.RECONNECTING)
        if increment_attempt:
            self._reconnect_attempts += 1
        if self._exceeded_max_reconnects():
            self._mark_offline_permanent()
            return False
        return True

    def _run(self) -> None:
        frame_interval = 1.0 / max(settings.TARGET_FPS, 1)
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self.connected = False
                self._update_camera_status(CameraStatus.RECONNECTING)
                if not self._open_capture():
                    self._reconnect_attempts += 1
                    if self._exceeded_max_reconnects():
                        self._mark_offline_permanent()
                        return
                    delay = self._backoff_delay()
                    logger.warning(
                        "Camera %s reconnect attempt %d failed (%s); retrying in %.1fs",
                        self.camera_id, self._reconnect_attempts, self.last_error, delay,
                    )
                    self._sleep_interruptibly(delay)
                    continue

                self._reconnect_attempts = 0
                self.connected = True
                self._update_camera_status(CameraStatus.ONLINE)
                db_log("INFO", f"Camera {self.camera_id} connected", "pipeline")

            loop_start = time.time()

            # Stall watchdog runs before read() so `_last_frame_at` reflects the
            # previous successful frame, not the one we are about to fetch.
            if self._is_stalled(loop_start):
                logger.warning(
                    "Camera %s: no fresh frames for %.0fs; forcing reconnect",
                    self.camera_id, settings.FRAME_STALE_SECONDS,
                )
                if not self._begin_reconnect("stream stalled"):
                    return
                self._sleep_interruptibly(self._backoff_delay())
                continue

            try:
                ok, frame = self._cap.read()
            except cv2.error as exc:
                ok, frame = False, None
                self.last_error = f"read error: {exc}"

            if not ok or frame is None:
                self.last_error = self.last_error or "frame read returned no data"
                logger.warning(
                    "Camera %s: frame read failed (%s), will reconnect",
                    self.camera_id, self.last_error,
                )
                if not self._begin_reconnect(self.last_error):
                    return
                self._sleep_interruptibly(self._backoff_delay())
                continue

            self._last_frame_at = time.time()
            with self._lock:
                self._latest = TimedFrame(frame=frame, captured_at=self._last_frame_at)
            self._maybe_heartbeat()

            elapsed = time.time() - loop_start
            sleep_for = frame_interval - elapsed
            if sleep_for > 0:
                self._sleep_interruptibly(sleep_for)

    def _update_camera_status(self, status: CameraStatus) -> None:
        """Persist a status change.

        Only writes on an actual transition -- the previous version wrote a row
        on every reconnect loop, which on an offline camera meant a database
        write every few seconds, forever. Liveness is kept fresh separately by
        `_maybe_heartbeat`.
        """
        if status == self._reported_status:
            return
        self._reported_status = status
        self._write_camera_row(status)

    def _maybe_heartbeat(self) -> None:
        """Refresh last_heartbeat periodically while frames are flowing, so the
        dashboard can distinguish 'streaming' from 'stuck ONLINE since boot'."""
        now = time.time()
        if now - self._last_heartbeat_at < _HEARTBEAT_INTERVAL_SECONDS:
            return
        self._last_heartbeat_at = now
        self._write_camera_row(CameraStatus.ONLINE)

    def _write_camera_row(self, status: CameraStatus) -> None:
        try:
            with session_scope() as db:
                repo.update_camera_status(
                    db, self.camera_id, status,
                    # Only bump last_heartbeat on a confirmed-alive report --
                    # it marks "last time this camera was actually connected",
                    # which the camera-offline geofence rule relies on to tell
                    # an ongoing outage apart from a fresh one.
                    last_heartbeat=datetime.utcnow() if status == CameraStatus.ONLINE else None,
                    last_error=self.last_error[:512] if self.last_error else None,
                )
        except Exception:
            logger.exception("Failed updating camera status for %s", self.camera_id)

    def read(self) -> Optional[TimedFrame]:
        with self._lock:
            return self._latest


# ---------------------------------------------------------------------
# Employee embedding cache
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class CachedIdentity:
    """One enrollment angle's owner.

    A plain value object rather than a detached `Employee` instance: the
    previous version constructed ORM objects inside an open session purely to
    carry four strings, which risks them being picked up by a flush and is far
    heavier than the matching loop needs.
    """

    employee_id: int
    employee_code: str
    name: str
    department: Optional[str] = None


class EmployeeEmbeddingCache:
    """Thread-safe cache of active employees' embeddings for fast matching.

    Multi-angle model: every enrolled angle becomes its own row in the matrix,
    all pointing at the same identity. Matching is therefore a single
    vectorised dot product over every angle of every employee, and a person
    matches if *any* of their enrolled angles clears the threshold -- which is
    the point of enrolling front/left/right/varied-lighting.
    """

    def __init__(self, refresh_interval_seconds: float = 30.0):
        self._lock = threading.RLock()
        self._matrix: np.ndarray = np.zeros((0, settings.ARCFACE_EMBEDDING_DIM), dtype=np.float32)
        self._records: List[CachedIdentity] = []
        self._last_refresh: float = 0.0
        self._refresh_interval = refresh_interval_seconds

    def refresh(self, force: bool = False) -> None:
        """Reload from the database if the cache is stale (or `force`).

        A failure leaves the previous matrix in place and backs off for one
        interval, so a transient DB blip degrades to slightly stale matching
        rather than to no recognition at all.
        """
        now = time.time()
        with self._lock:
            if not force and (now - self._last_refresh) < self._refresh_interval:
                return
            # Claim the refresh slot up front so concurrent camera threads do
            # not all pile into the same query.
            self._last_refresh = now

        try:
            with session_scope() as db:
                employees = repo.list_active_employees_with_embeddings(db)
                vectors: List[np.ndarray] = []
                records: List[CachedIdentity] = []
                for emp in employees:
                    identity = CachedIdentity(
                        employee_id=emp.id,
                        employee_code=emp.employee_id,
                        name=emp.name,
                        department=emp.department,
                    )
                    # One cache row per enrollment angle; each points at the
                    # same identity when it wins the similarity match.
                    for vec in emp.get_embeddings():
                        if vec.shape[0] != settings.ARCFACE_EMBEDDING_DIM:
                            continue
                        norm = float(np.linalg.norm(vec))
                        if norm == 0.0 or not np.isfinite(norm):
                            continue
                        vectors.append(vec / norm)
                        records.append(identity)
        except Exception:
            logger.exception("Employee embedding cache refresh failed; keeping previous matrix")
            return

        matrix = (
            np.vstack(vectors).astype(np.float32)
            if vectors
            else np.zeros((0, settings.ARCFACE_EMBEDDING_DIM), dtype=np.float32)
        )
        with self._lock:
            self._matrix = matrix
            self._records = records
            self._last_refresh = time.time()
        logger.debug(
            "Employee embedding cache refreshed: %d angles across %d employees",
            len(records), len({r.employee_id for r in records}),
        )

    def size(self) -> int:
        with self._lock:
            return len(self._records)

    def match(self, embedding: np.ndarray, threshold: float) -> MatchResult:
        self.refresh()
        with self._lock:
            matrix = self._matrix
            records = self._records
        if matrix.shape[0] == 0:
            return MatchResult(matched=False, similarity=0.0)

        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if embedding.shape[0] != matrix.shape[1]:
            logger.warning(
                "Discarding %dD probe embedding; cache holds %dD vectors",
                embedding.shape[0], matrix.shape[1],
            )
            return MatchResult(matched=False, similarity=0.0)

        norm = float(np.linalg.norm(embedding))
        if norm == 0.0 or not np.isfinite(norm):
            return MatchResult(matched=False, similarity=0.0)
        query = (embedding / norm).astype(np.float32)

        similarities = matrix @ query  # cosine similarity since both are L2-normalized
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= threshold:
            identity = records[best_idx]
            return MatchResult(
                matched=True,
                employee_id=identity.employee_id,
                employee_code=identity.employee_code,
                employee_name=identity.name,
                department=identity.department,
                similarity=best_score,
            )
        return MatchResult(matched=False, similarity=best_score)


# ---------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------

def detect_persons(frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
    """Runs YOLOv8n and returns person bounding boxes: (x1, y1, x2, y2, conf)."""
    model = _get_yolo_model()
    results = model.predict(
        source=frame,
        conf=settings.YOLO_CONFIDENCE_THRESHOLD,
        iou=settings.YOLO_IOU_THRESHOLD,
        classes=[settings.YOLO_PERSON_CLASS_ID],
        device=settings.YOLO_DEVICE,
        verbose=False,
    )
    boxes: List[Tuple[int, int, int, int, float]] = []
    if not results:
        return boxes
    result = results[0]
    if result.boxes is None:
        return boxes
    h, w = frame.shape[:2]
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = [int(max(0, v)) for v in xyxy]
        x2, y2 = min(x2, w), min(y2, h)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2, conf))
    return boxes


def _is_valid_person_roi(crop: np.ndarray) -> bool:
    """True when a YOLO person crop is large enough to run face detection on."""
    if crop is None or crop.size == 0 or crop.ndim < 2:
        return False
    h, w = crop.shape[:2]
    # A face smaller than FACE_MIN_SIZE_PX cannot appear inside a tinier ROI.
    return h >= settings.FACE_MIN_SIZE_PX and w >= settings.FACE_MIN_SIZE_PX


def detect_and_embed_faces(person_crop: np.ndarray, offset: Tuple[int, int]) -> List[DetectedFace]:
    """Runs SCRFD detection + ArcFace embedding extraction on a person crop.

    `offset` is the (x1, y1) of the person crop within the full frame, used
    to translate face bboxes back into full-frame coordinates for storage.
    """
    if not _is_valid_person_roi(person_crop):
        return []
    app = _get_face_app()
    faces = app.get(person_crop)
    ox, oy = offset
    detected: List[DetectedFace] = []
    for face in faces:
        if face.det_score < settings.FACE_DETECTION_CONFIDENCE:
            continue
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        if (x2 - x1) < settings.FACE_MIN_SIZE_PX or (y2 - y1) < settings.FACE_MIN_SIZE_PX:
            continue
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
        if embedding is None:
            continue
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != settings.ARCFACE_EMBEDDING_DIM:
            continue
        # Prefer InsightFace's already-normalised vector; fall back to L2
        # normalisation of the raw ArcFace output so matching stays cosine.
        norm = float(np.linalg.norm(vec))
        if norm == 0.0 or not np.isfinite(norm):
            continue
        if abs(norm - 1.0) > 1e-3:
            vec = vec / norm
        full_bbox = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
        detected.append(
            DetectedFace(bbox=full_bbox, embedding=vec.astype(np.float32),
                         det_score=float(face.det_score))
        )
    return detected


def crop_zoomed_face(frame: np.ndarray, bbox: Tuple[int, int, int, int],
                      margin_ratio: float = None) -> np.ndarray:
    """Crops a face bbox with extra margin ("zoomed") for the alert snapshot."""
    if margin_ratio is None:
        margin_ratio = settings.ZOOM_MARGIN_RATIO
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin_ratio), int(bh * margin_ratio)
    nx1, ny1 = max(0, x1 - mx), max(0, y1 - my)
    nx2, ny2 = min(w, x2 + mx), min(h, y2 + my)
    return frame[ny1:ny2, nx1:nx2].copy()


# ---------------------------------------------------------------------
# Snapshot persistence
# ---------------------------------------------------------------------

def _upscale_to_min_height(image: np.ndarray, min_height: int, max_factor: float) -> np.ndarray:
    """Upscale `image` so its height reaches at least `min_height` pixels.

    Never downsamples -- a source already at or above the target is returned
    unchanged. The factor is capped so a very low-res detection (a distant or
    small face) is enlarged into something legible rather than blown up past
    the point of visible smearing; short of the floor in that case is the
    honest outcome, since no interpolation recovers detail the source never
    captured. Lanczos gives noticeably less smearing than the default
    bilinear/cubic resize for this kind of enlargement.
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0 or h >= min_height:
        return image
    factor = min(min_height / h, max_factor)
    if factor <= 1.0:
        return image
    new_size = (max(1, round(w * factor)), max(1, round(h * factor)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)


def save_snapshots(camera_id: str, frame: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Tuple[str, str]:
    """Saves the zoomed face crop and the full frame to disk; returns their paths.

    Both are upscaled to their configured HD floor (1080p for the full frame,
    a smaller legibility floor for the face crop) when the camera's native
    resolution falls short, so the event log always shows an evidentiary-
    quality capture regardless of the source stream's resolution.
    """
    import os

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
    uid = uuid.uuid4().hex[:8]

    face_filename = f"{camera_id}_{ts}_{uid}_face.jpg"
    frame_filename = f"{camera_id}_{ts}_{uid}_frame.jpg"

    face_path = os.path.join(settings.SNAPSHOT_FACE_DIR, face_filename)
    frame_path = os.path.join(settings.SNAPSHOT_FRAME_DIR, frame_filename)

    # Crop from the native-resolution frame first -- face_bbox is in that
    # coordinate space -- then scale the crop and the full frame independently.
    zoomed = crop_zoomed_face(frame, face_bbox)
    face_image = zoomed if zoomed.size > 0 else frame  # fallback: whole frame if the crop failed
    face_image = _upscale_to_min_height(
        face_image, settings.SNAPSHOT_FACE_MIN_HEIGHT_PX, settings.SNAPSHOT_MAX_UPSCALE_FACTOR
    )
    frame_image = _upscale_to_min_height(
        frame, settings.SNAPSHOT_FRAME_MIN_HEIGHT_PX, settings.SNAPSHOT_MAX_UPSCALE_FACTOR
    )

    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, settings.SNAPSHOT_JPEG_QUALITY]
    cv2.imwrite(face_path, face_image, jpeg_params)
    cv2.imwrite(frame_path, frame_image, jpeg_params)

    return face_path, frame_path


# ---------------------------------------------------------------------
# Deduplication tracker
# ---------------------------------------------------------------------

class DedupTracker:
    """Prevents flooding the DB/inbox with repeat events for the same
    person/camera (or repeated unknown detections) within a short window.
    """

    def __init__(self):
        self._last_seen: Dict[str, datetime] = {}
        self._lock = threading.Lock()

    def should_log(self, key: str, window_seconds: int) -> bool:
        now = datetime.utcnow()
        with self._lock:
            last = self._last_seen.get(key)
            if last is not None and (now - last) < timedelta(seconds=window_seconds):
                return False
            self._last_seen[key] = now
            return True


@dataclass
class _UnknownSighting:
    embedding: np.ndarray  # L2-normalized
    last_seen: datetime
    count: int


class UnknownPersonTracker:
    """Correlates logged unknown-person sightings on one camera so repeat
    appearances of the *same* unidentified individual can be told apart from
    a series of different passers-by.

    Identity is inferred purely from embedding similarity (the same cosine
    bar used for employee matching) within a rolling window -- there is no
    cross-camera correlation and nothing is persisted, so a restart or a
    sighting on a different camera starts a fresh count.
    """

    def __init__(self):
        self._sightings: List[_UnknownSighting] = []
        self._lock = threading.Lock()

    def record(self, embedding: np.ndarray, now: datetime) -> int:
        """Registers a sighting and returns how many times (including this
        one) this individual has been seen within the tracking window."""
        raw = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(raw))
        if norm == 0.0 or not np.isfinite(norm):
            return 1
        query = raw / norm

        window = timedelta(seconds=settings.UNKNOWN_TRACK_WINDOW_SECONDS)
        with self._lock:
            self._sightings = [s for s in self._sightings if now - s.last_seen < window]

            best: Optional[_UnknownSighting] = None
            best_score = -1.0
            for sighting in self._sightings:
                score = float(np.dot(sighting.embedding, query))
                if score > best_score:
                    best_score = score
                    best = sighting

            if best is not None and best_score >= settings.FACE_MATCH_COSINE_THRESHOLD:
                best.last_seen = now
                best.count += 1
                return best.count

            self._sightings.append(_UnknownSighting(embedding=query, last_seen=now, count=1))
            return 1


# ---------------------------------------------------------------------
# Camera worker: full pipeline for one camera
# ---------------------------------------------------------------------

class CameraWorker:
    """Full detect -> recognise -> decide pipeline for a single camera.

    Runs on its own thread and never blocks on I/O it does not control:
    snapshots are written locally, events are short DB transactions, and every
    notification is handed to the async alert dispatcher.
    """

    def __init__(
        self,
        camera_id: str,
        url_provider: Callable[[], str],
        embedding_cache: EmployeeEmbeddingCache,
        on_unknown_person: Optional[Callable[[int, int], None]] = None,
        display_url: str = "",
    ):
        self.camera_id = camera_id
        # Display-safe URL only. The dialable URL (with credentials) is
        # produced on demand by url_provider and never stored on the worker.
        self.display_url = display_url
        self.embedding_cache = embedding_cache
        self.on_unknown_person = on_unknown_person
        self.grabber = FrameGrabber(camera_id, url_provider)
        self.dedup = DedupTracker()
        self.unknown_tracker = UnknownPersonTracker()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_counter = 0

    def start(self) -> "CameraWorker":
        self.grabber.start()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"CameraWorker-{self.camera_id}", daemon=True
        )
        self._thread.start()
        logger.info("Started pipeline worker for camera %s", self.camera_id)
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.grabber.stop()
        logger.info("Stopped pipeline worker for camera %s", self.camera_id)

    def _run(self) -> None:
        frame_interval = 1.0 / max(settings.TARGET_FPS, 1)
        while not self._stop_event.is_set():
            loop_start = time.time()
            timed_frame = self.grabber.read()
            if timed_frame is not None:
                self._frame_counter += 1
                if self._frame_counter % max(settings.DETECTION_INTERVAL_FRAMES, 1) == 0:
                    try:
                        self._process_frame(timed_frame.frame)
                    except Exception:
                        logger.exception("Error processing frame for camera %s", self.camera_id)
                        db_log("ERROR", f"Frame processing error on {self.camera_id}", "pipeline")
            elapsed = time.time() - loop_start
            sleep_for = frame_interval - elapsed
            time.sleep(max(sleep_for, 0.001))

    def _process_frame(self, frame: np.ndarray) -> None:
        person_boxes = detect_persons(frame)
        for (x1, y1, x2, y2, person_conf) in person_boxes:
            person_crop = frame[y1:y2, x1:x2]
            if not _is_valid_person_roi(person_crop):
                continue
            faces = detect_and_embed_faces(person_crop, offset=(x1, y1))
            if not faces:
                continue
            # Use the highest-confidence face detected within this person box
            face = max(faces, key=lambda f: f.det_score)
            self._handle_face(frame, face, person_conf)

    def _handle_face(self, frame: np.ndarray, face: DetectedFace, person_conf: float) -> None:
        match = self.embedding_cache.match(face.embedding, settings.FACE_MATCH_COSINE_THRESHOLD)

        if match.matched:
            dedup_key = f"emp:{match.employee_id}:{self.camera_id}"
            if not self.dedup.should_log(dedup_key, settings.DEDUP_WINDOW_SECONDS):
                return
            self._log_employee_recognized(match, face)
        else:
            dedup_key = f"unknown:{self.camera_id}"
            if not self.dedup.should_log(dedup_key, settings.UNKNOWN_DEDUP_WINDOW_SECONDS):
                return
            # Correlated at the point of logging (not per-frame), so the
            # count reflects distinct occasions the dedup gate let through
            # rather than every frame of one continuous presence.
            repeat_count = self.unknown_tracker.record(face.embedding, datetime.utcnow())
            self._log_unknown_person(frame, face, repeat_count)

    def _log_employee_recognized(self, match: MatchResult, face: DetectedFace) -> None:
        seen_at = datetime.utcnow()
        try:
            with session_scope() as db:
                cam = repo.get_camera_by_camera_id(db, self.camera_id)
                event = Event(
                    timestamp=seen_at,
                    camera_id=self.camera_id,
                    camera_id_fk=cam.id if cam else None,
                    event_type=EventType.EMPLOYEE_RECOGNIZED,
                    person_id=match.employee_id,
                    confidence=match.similarity,
                    status=EventStatus.RESOLVED,
                    notes=f"Recognized {match.employee_name} ({match.employee_code}), dept={match.department}",
                )
                repo.insert_event(db, event)
            logger.info(
                "Employee recognized: %s (%s) on %s sim=%.3f",
                match.employee_name, match.employee_code, self.camera_id, match.similarity,
            )
        except Exception:
            logger.exception("Failed logging EMPLOYEE_RECOGNIZED event")
            return

        # Geofence check runs after the sighting is committed, so the absence
        # sweep can see it. It swallows its own errors and dispatches any alert
        # asynchronously, so this call stays cheap.
        self._evaluate_geofence(match, seen_at)

    def _evaluate_geofence(self, match: MatchResult, seen_at: datetime) -> None:
        """Apply the zone policy to a fresh recognition."""
        if not settings.GEOFENCE_ENABLED or match.employee_id is None:
            return
        try:
            from geofence import evaluate_recognition

            evaluate_recognition(match.employee_id, self.camera_id, seen_at)
        except Exception:
            logger.exception(
                "Geofence evaluation raised for employee %s on %s",
                match.employee_id, self.camera_id,
            )

    def _log_unknown_person(self, frame: np.ndarray, face: DetectedFace, repeat_count: int = 1) -> None:
        is_repeat = repeat_count >= settings.UNKNOWN_ESCALATION_SIGHTING_COUNT
        try:
            face_path, frame_path = save_snapshots(self.camera_id, frame, face.bbox)
            if is_repeat:
                notes = (
                    f"Repeat unknown person — same individual seen {repeat_count} times on "
                    f"{self.camera_id} within {settings.UNKNOWN_TRACK_WINDOW_SECONDS // 60} min "
                    "(possible loitering)"
                )
            else:
                notes = "Unknown person detected — no match above similarity threshold"
            with session_scope() as db:
                cam = repo.get_camera_by_camera_id(db, self.camera_id)
                event = Event(
                    camera_id=self.camera_id,
                    camera_id_fk=cam.id if cam else None,
                    event_type=EventType.UNKNOWN_PERSON_DETECTED,
                    person_id=None,
                    confidence=face.det_score,
                    snapshot_face_path=face_path,
                    snapshot_frame_path=frame_path,
                    status=EventStatus.NEW,
                    notes=notes,
                )
                repo.insert_event(db, event)
                event_id = event.id

            if is_repeat:
                logger.warning(
                    "Repeat unknown person on %s: seen %d times (event_id=%d)",
                    self.camera_id, repeat_count, event_id,
                )
                db_log(
                    "WARNING",
                    f"Repeat unknown person on {self.camera_id} (seen {repeat_count}x)",
                    "pipeline",
                )
            else:
                logger.warning("Unknown person detected on %s (event_id=%d)", self.camera_id, event_id)
                db_log("WARNING", f"Unknown person detected on {self.camera_id}", "pipeline")

            if self.on_unknown_person is not None:
                self.on_unknown_person(event_id, repeat_count)
        except Exception:
            logger.exception("Failed logging UNKNOWN_PERSON_DETECTED event")


# ---------------------------------------------------------------------
# Pipeline manager: orchestrates all camera workers
# ---------------------------------------------------------------------

def camera_url_provider(camera_id: str) -> Callable[[], str]:
    """A callable that resolves a camera's dialable URL at connect time.

    Deliberately re-reads the camera row and the credential vault on every
    call, so both an edited stream path and a rotated password take effect on
    the next reconnect. The secret exists only inside the returned string, for
    as long as the capture call takes.
    """

    def provider() -> str:
        with session_scope() as db:
            camera = repo.get_camera_by_camera_id(db, camera_id)
            if camera is None:
                raise ValueError(f"Camera {camera_id} is no longer configured")
            return resolve_stream_url(camera)

    return provider


class PipelineManager:
    """Top-level orchestrator: one CameraWorker per active camera row."""

    def __init__(self, on_unknown_person: Optional[Callable[[int, int], None]] = None):
        self.on_unknown_person = on_unknown_person
        self.embedding_cache = EmployeeEmbeddingCache()
        self._workers: Dict[str, CameraWorker] = {}
        self._lock = threading.Lock()

    def bootstrap_cameras(self) -> None:
        """Ensure DB `cameras` rows exist for the configured default cameras.

        Only the redacted URL is stored; the password stays in the credential
        vault and is resolved when the stream is dialled.
        """
        from camera_config import StreamEndpoint, parse_rtsp_url

        with session_scope() as db:
            for cam_cfg in settings.DEFAULT_CAMERAS:
                existing = repo.get_camera_by_camera_id(db, cam_cfg.camera_id)
                if existing:
                    continue
                try:
                    if cam_cfg.host:
                        endpoint = StreamEndpoint(
                            host=cam_cfg.host,
                            port=cam_cfg.port,
                            path=cam_cfg.path,
                            credential_ref=cam_cfg.credential_ref,
                        )
                    elif cam_cfg.rtsp_url:
                        endpoint = parse_rtsp_url(cam_cfg.rtsp_url)
                    else:
                        logger.error(
                            "Default camera %s has neither host nor rtsp_url; skipping",
                            cam_cfg.camera_id,
                        )
                        continue
                except ValueError:
                    logger.exception(
                        "Default camera %s has an invalid stream configuration",
                        cam_cfg.camera_id,
                    )
                    continue

                repo.insert_camera(
                    db,
                    Camera(
                        camera_id=cam_cfg.camera_id,
                        location=cam_cfg.location,
                        rtsp_url=endpoint.redacted_url(),
                        stream_host=endpoint.host,
                        stream_port=endpoint.port,
                        stream_path=endpoint.path,
                        credential_ref=endpoint.credential_ref or None,
                        status=CameraStatus.OFFLINE,
                    ),
                )
                logger.info(
                    "Bootstrapped camera %s at %s:%s",
                    cam_cfg.camera_id, endpoint.host, endpoint.port,
                )

    def _spawn(self, camera_id: str, display_url: str = "") -> CameraWorker:
        """Create and start a worker. Caller must hold self._lock."""
        worker = CameraWorker(
            camera_id=camera_id,
            url_provider=camera_url_provider(camera_id),
            embedding_cache=self.embedding_cache,
            on_unknown_person=self.on_unknown_person,
            display_url=display_url,
        ).start()
        self._workers[camera_id] = worker
        return worker

    def start_all(self) -> None:
        self.bootstrap_cameras()
        # Warm the identity cache before any frame arrives, so the first face
        # seen after boot is matched against a populated matrix rather than an
        # empty one (and /system/health reports the real angle count).
        self.embedding_cache.refresh(force=True)

        with session_scope() as db:
            cameras = repo.list_cameras_excluding_status(db, CameraStatus.DISABLED)
            camera_list = [(c.camera_id, redact_rtsp_url(c.rtsp_url)) for c in cameras]

        with self._lock:
            for camera_id, display_url in camera_list:
                if camera_id in self._workers:
                    continue
                self._spawn(camera_id, display_url)

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        # Stop outside the lock: each stop() joins a thread for up to 5s, and
        # holding the lock would block status_snapshot() for the whole fleet.
        for worker in workers:
            worker.stop()

    def add_camera(self, camera_id: str, display_url: str = "") -> None:
        """Start a worker for an already-persisted camera row."""
        with self._lock:
            if camera_id in self._workers:
                return
            self._spawn(camera_id, display_url)

    def remove_camera(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker:
            worker.stop()

    def restart_camera(self, camera_id: str, display_url: str = "") -> None:
        """Apply changed stream settings by replacing the camera's worker."""
        self.remove_camera(camera_id)
        with self._lock:
            self._spawn(camera_id, display_url)

    def status_snapshot(self) -> Dict[str, dict]:
        """Live per-camera state for the dashboard.

        `stream_url` is the redacted form -- this dict is serialized into an
        API response, so it must never carry a password.
        """
        with self._lock:
            workers = list(self._workers.items())
        return {
            cam_id: {
                "connected": worker.grabber.connected,
                "stream_url": redact_rtsp_url(worker.display_url),
                "last_error": worker.grabber.last_error or None,
            }
            for cam_id, worker in workers
        }


def enroll_employee_face(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Utility used by the enrollment endpoint: detects the single largest
    face in an enrollment photo and returns its 512D ArcFace embedding.

    Applies the same detection-confidence and minimum-size gates as the
    live recognition path so enrolled faces remain detectable at runtime.
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return None
    app = _get_face_app()
    faces = app.get(image_bgr)
    if not faces:
        return None

    usable = []
    for face in faces:
        if float(face.det_score) < settings.FACE_DETECTION_CONFIDENCE:
            continue
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        if (x2 - x1) < settings.FACE_MIN_SIZE_PX or (y2 - y1) < settings.FACE_MIN_SIZE_PX:
            continue
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(face, "embedding", None)
        if embedding is None:
            continue
        usable.append((face, np.asarray(embedding, dtype=np.float32)))

    if not usable:
        return None

    _, embedding = max(
        usable,
        key=lambda item: (item[0].bbox[2] - item[0].bbox[0]) * (item[0].bbox[3] - item[0].bbox[1]),
    )
    vec = embedding.reshape(-1)
    if vec.shape[0] != settings.ARCFACE_EMBEDDING_DIM:
        return None
    norm = float(np.linalg.norm(vec))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    if abs(norm - 1.0) > 1e-3:
        vec = vec / norm
    return vec.astype(np.float32)
