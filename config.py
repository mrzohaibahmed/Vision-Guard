"""
config.py
---------
Centralized, structured configuration for CPBM VisionGuard using
pydantic-settings. All values are overridable via environment variables
or a `.env` file placed at the project root.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing_extensions import Annotated


def _parse_string_list(value):
    """Accept a JSON array, a comma-separated string, or an already-parsed list.

    pydantic-settings would otherwise JSON-decode these fields inside the env
    source and raise before any validator runs -- which makes a perfectly
    reasonable `VG_TWILIO_WHATSAPP_TO=` or `VG_CORS_ALLOW_ORIGINS=a,b` a hard
    startup failure. Pairing `NoDecode` with this parser accepts both forms.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list):
            return [str(v).strip() for v in decoded if str(v).strip()]
    return [part.strip() for part in text.split(",") if part.strip()]


# A list field that tolerates both `["a","b"]` and `a,b` in the environment.
StringList = Annotated[List[str], NoDecode]


class RtspCredential(BaseModel):
    """One RTSP username/password pair, referenced by cameras via a short key.

    Credentials live only here (i.e. in the process environment / secret
    manager). They are never written to the database and never serialized
    into an API response -- cameras store a `credential_ref` key instead.
    """

    username: str = Field(default="")
    password: str = Field(default="")

    def is_complete(self) -> bool:
        return bool(self.username and self.password)


class CameraConfig(BaseSettings):
    """A single camera's connection info, expressed as env-driven defaults.

    For multi-camera fleets, cameras are primarily managed via the
    `cameras` DB table (see models.py). This class only supplies the
    bootstrap / default cameras used when the DB table is empty.

    Prefer the structured `host`/`port`/`path`/`credential_ref` form: it keeps
    the password out of both the DB row and the API payload. The legacy
    `rtsp_url` field is still honoured so existing deployments keep working.
    """

    camera_id: str = Field(default="CAM-01")
    location: str = Field(default="Main Entrance")
    host: str = Field(default="")
    port: int = Field(default=554, ge=1, le=65535)
    path: str = Field(default="/stream1")
    credential_ref: str = Field(default="")
    rtsp_url: str = Field(default="")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="VG_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # ---------------------------------------------------------------
    # General
    # ---------------------------------------------------------------
    APP_NAME: str = "CPBM VisionGuard"
    ENV: str = Field(default="development")  # development | staging | production
    DEBUG: bool = Field(default=True)
    TIMEZONE: str = Field(default="Asia/Karachi")

    # ---------------------------------------------------------------
    # Database
    # ---------------------------------------------------------------
    MONGODB_URI: str = Field(default="mongodb://localhost:27017/?replicaSet=rs0")
    MONGODB_DB_NAME: str = Field(default="visionguard")
    # Fail fast if mongod is unreachable rather than hanging requests.
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = Field(default=5000, ge=100)

    # ---------------------------------------------------------------
    # Storage paths
    # ---------------------------------------------------------------
    STORAGE_ROOT: str = Field(default="storage")
    SNAPSHOT_FACE_DIR: str = Field(default="storage/snapshots/faces")
    SNAPSHOT_FRAME_DIR: str = Field(default="storage/snapshots/frames")
    REPORT_OUTPUT_DIR: str = Field(default="storage/reports")
    EMPLOYEE_IMAGE_DIR: str = Field(default="storage/employee_images")
    LOG_DIR: str = Field(default="storage/logs")

    # ---------------------------------------------------------------
    # RTSP / Ingestion
    # ---------------------------------------------------------------
    DEFAULT_CAMERAS: List[CameraConfig] = Field(
        default_factory=lambda: [CameraConfig(host="127.0.0.1", port=8554)]
    )
    TARGET_FPS: int = Field(default=12, ge=1, le=30)
    FRAME_QUEUE_MAXLEN: int = Field(default=64)
    RECONNECT_DELAY_SECONDS: float = Field(default=5.0)
    MAX_RECONNECT_ATTEMPTS: int = Field(default=0)  # 0 = infinite
    CAPTURE_BUFFER_SIZE: int = Field(default=1)  # cv2.CAP_PROP_BUFFERSIZE

    # Credential vault for RTSP streams, keyed by `credential_ref`. Supply as
    # JSON, e.g. VG_RTSP_CREDENTIALS={"gate":{"username":"admin","password":"..."}}
    # Never commit real values -- inject them from your secret manager.
    RTSP_CREDENTIALS: Dict[str, RtspCredential] = Field(default_factory=dict)
    RTSP_DEFAULT_PORT: int = Field(default=554, ge=1, le=65535)
    RTSP_DEFAULT_PATH: str = Field(default="/stream1")
    RTSP_TRANSPORT: str = Field(default="tcp")  # 'tcp' | 'udp' (FFmpeg rtsp_transport)
    RTSP_OPEN_TIMEOUT_MS: int = Field(default=8000, ge=1000)
    RTSP_READ_TIMEOUT_MS: int = Field(default=10000, ge=1000)
    # Exponential reconnect backoff: delay doubles from RECONNECT_DELAY_SECONDS
    # up to this ceiling, so a camera that is off the network overnight does
    # not hammer it (or the log) once a second.
    RECONNECT_BACKOFF_MAX_SECONDS: float = Field(default=60.0, ge=1.0)
    # A grabber whose newest frame is older than this is treated as stalled and
    # the capture is torn down and reopened (RTSP can go silent without EOF).
    FRAME_STALE_SECONDS: float = Field(default=15.0, ge=1.0)

    # ---------------------------------------------------------------
    # AI Models
    # ---------------------------------------------------------------
    YOLO_MODEL_PATH: str = Field(default="models/yolov8n.pt")
    YOLO_PERSON_CLASS_ID: int = Field(default=0)  # COCO 'person'
    # 0.80 floor: only high-confidence person detections proceed to face
    # detection at all, so a snapshot is never captured off a marginal box.
    YOLO_CONFIDENCE_THRESHOLD: float = Field(default=0.80, ge=0.0, le=1.0)
    YOLO_IOU_THRESHOLD: float = Field(default=0.5, ge=0.0, le=1.0)
    YOLO_DEVICE: str = Field(default="cpu")  # 'cpu' | 'cuda:0'

    SCRFD_MODEL_NAME: str = Field(default="buffalo_l")  # insightface model pack
    FACE_DETECTION_SIZE: int = Field(default=640)
    # 0.80 floor applied to SCRFD det_score (prepare det_thresh + post-filter).
    # UNKNOWN_PERSON_DETECTED events store this face detection score as
    # Event.confidence; EMPLOYEE_RECOGNIZED events store cosine similarity
    # instead (see FACE_MATCH_COSINE_THRESHOLD).
    FACE_DETECTION_CONFIDENCE: float = Field(default=0.80, ge=0.0, le=1.0)

    ARCFACE_EMBEDDING_DIM: int = Field(default=512)
    INSIGHTFACE_PROVIDERS: StringList = Field(
        default_factory=lambda: ["CPUExecutionProvider"]
    )
    INSIGHTFACE_CTX_ID: int = Field(default=-1)  # -1 CPU, >=0 GPU device id

    FACE_MATCH_COSINE_THRESHOLD: float = Field(default=0.55, ge=-1.0, le=1.0)
    FACE_MIN_SIZE_PX: int = Field(default=40)

    # Multi-angle enrollment standard: how many photos the operator must submit
    # and how many of them must yield a usable 512D embedding. The recognition
    # standard calls for >= 4 embeddings per identity (front, left, right,
    # varied lighting), so both default to 4.
    ENROLLMENT_REQUIRED_PHOTOS: int = Field(default=4, ge=1, le=10)
    ENROLLMENT_MIN_EMBEDDINGS: int = Field(default=4, ge=1, le=10)

    # ---------------------------------------------------------------
    # Pipeline behavior
    # ---------------------------------------------------------------
    ZOOM_MARGIN_RATIO: float = Field(default=0.35)  # margin around face bbox for zoomed crop
    DEDUP_WINDOW_SECONDS: int = Field(default=60)  # suppress duplicate events per person/camera
    UNKNOWN_DEDUP_WINDOW_SECONDS: int = Field(default=120)

    # Repeat-sighting tracking for unknown persons: correlates unknown faces
    # by embedding similarity (reusing FACE_MATCH_COSINE_THRESHOLD) on a
    # per-camera basis, across a rolling window, so a person seen more than
    # once can be flagged as a likely loiterer rather than logged as another
    # routine one-off sighting.
    UNKNOWN_TRACK_WINDOW_SECONDS: int = Field(default=1800, ge=0)
    UNKNOWN_ESCALATION_SIGHTING_COUNT: int = Field(default=2, ge=2)

    NUM_WORKER_THREADS: int = Field(default=2)
    DETECTION_INTERVAL_FRAMES: int = Field(default=1)  # run detection every N frames

    # Event-log snapshot quality. Saved images are upscaled (never downscaled)
    # to at least these floors when the camera's native resolution falls
    # short, so captures read as HD regardless of the source stream.
    SNAPSHOT_FRAME_MIN_HEIGHT_PX: int = Field(default=1080, ge=240)  # full-frame capture: 1080p floor
    SNAPSHOT_FACE_MIN_HEIGHT_PX: int = Field(default=480, ge=120)   # zoomed face crop: legible, not smeared
    # Refuses to stretch a very low-res source past this multiple -- beyond it
    # upscaling produces visible smearing rather than any real detail.
    SNAPSHOT_MAX_UPSCALE_FACTOR: float = Field(default=4.0, ge=1.0)
    SNAPSHOT_JPEG_QUALITY: int = Field(default=92, ge=1, le=100)

    # ---------------------------------------------------------------
    # Email / Alerts (SMTP)
    # ---------------------------------------------------------------
    SMTP_HOST: str = Field(default="smtp.gmail.com")
    SMTP_PORT: int = Field(default=587)
    SMTP_USE_TLS: bool = Field(default=True)
    SMTP_USERNAME: str = Field(default="")
    SMTP_PASSWORD: str = Field(default="")
    ALERT_EMAIL_FROM: str = Field(default="visionguard-alerts@cpbm.local")
    ALERT_EMAIL_RECIPIENTS: StringList = Field(default_factory=lambda: ["security@cpbm.local"])
    ALERT_EMAIL_SUBJECT_PREFIX: str = Field(default="[CPBM VisionGuard] Unknown Person Alert")
    EMAIL_RETRY_ATTEMPTS: int = Field(default=3)
    EMAIL_RETRY_DELAY_SECONDS: float = Field(default=3.0)
    EMAIL_ENABLED: bool = Field(default=True)

    # ---------------------------------------------------------------
    # Asynchronous alert dispatcher
    # ---------------------------------------------------------------
    # Camera worker threads hand alerts to this pool and return immediately, so
    # SMTP / HTTP latency can never stall frame processing.
    ALERT_WORKER_THREADS: int = Field(default=4, ge=1, le=32)
    # Hard ceiling on queued+running alert jobs. Beyond it new alerts are
    # dropped with an ERROR rather than growing an unbounded backlog.
    ALERT_MAX_PENDING: int = Field(default=200, ge=1)
    ALERT_RETRY_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    ALERT_RETRY_BACKOFF_SECONDS: float = Field(default=3.0, ge=0.0)
    ALERT_RETRY_BACKOFF_MAX_SECONDS: float = Field(default=60.0, ge=1.0)
    ALERT_SHUTDOWN_TIMEOUT_SECONDS: float = Field(default=15.0, ge=0.0)

    # ---------------------------------------------------------------
    # Geofencing / schedule policy
    # ---------------------------------------------------------------
    GEOFENCE_ENABLED: bool = Field(default=True)
    # How often the absence sweep runs (minutes).
    GEOFENCE_SWEEP_MINUTES: int = Field(default=5, ge=1, le=120)
    # An on-shift employee unseen on any assigned camera for this long is
    # reported missing from their zone.
    GEOFENCE_ABSENCE_GRACE_MINUTES: int = Field(default=20, ge=1, le=480)
    # Suppression windows so a single ongoing violation alerts once, not
    # once per frame / once per sweep.
    GEOFENCE_UNAUTHORIZED_DEDUP_SECONDS: int = Field(default=900, ge=0)
    GEOFENCE_ABSENCE_DEDUP_SECONDS: int = Field(default=3600, ge=0)
    GEOFENCE_OFF_HOURS_DEDUP_SECONDS: int = Field(default=900, ge=0)
    # How often an unacknowledged "camera offline" alert repeats while a zoned
    # camera stays disconnected.
    CAMERA_OFFLINE_ALERT_INTERVAL_MINUTES: int = Field(default=60, ge=1)

    # ---------------------------------------------------------------
    # Reporting / Scheduler
    # ---------------------------------------------------------------
    DAILY_REPORT_HOUR: int = Field(default=23, ge=0, le=23)
    DAILY_REPORT_MINUTE: int = Field(default=55, ge=0, le=59)
    WEEKLY_REPORT_DAY_OF_WEEK: str = Field(default="sun")  # apscheduler cron day_of_week
    MONTHLY_REPORT_DAY: int = Field(default=1, ge=1, le=28)
    DB_CLEANUP_RETENTION_DAYS: int = Field(default=90)
    SCHEDULER_TIMEZONE: str = Field(default="Asia/Karachi")

    # ---------------------------------------------------------------
    # API / Security
    # ---------------------------------------------------------------
    API_V1_PREFIX: str = Field(default="/api/v1")
    API_KEY: Optional[str] = Field(default=None)  # if set, required via X-API-Key header
    AUTH_REQUIRED: bool = Field(default=False)
    SESSION_SECRET: str = Field(default="")
    SESSION_COOKIE_NAME: str = Field(default="visionguard_session")
    SESSION_TTL_MINUTES: int = Field(default=30, ge=5, le=1440)
    SESSION_SECURE_COOKIE: bool = Field(default=False)
    LOGIN_MAX_ATTEMPTS: int = Field(default=5, ge=1, le=20)
    LOGIN_WINDOW_SECONDS: int = Field(default=300, ge=30, le=3600)
    # Only enable behind a reverse proxy you control. When false, X-Forwarded-For
    # is ignored so a client cannot spoof it to escape the login rate limiter.
    TRUST_PROXY_HEADERS: bool = Field(default=False)
    BOOTSTRAP_ADMIN_USERNAME: str = Field(default="")
    BOOTSTRAP_ADMIN_PASSWORD: str = Field(default="")
    SESSION_REFRESH_THRESHOLD_RATIO: float = Field(default=0.5, ge=0.0, le=1.0)
    TWILIO_ENABLED: bool = Field(default=False)
    TWILIO_ACCOUNT_SID: str = Field(default="")
    TWILIO_AUTH_TOKEN: str = Field(default="")
    TWILIO_WHATSAPP_FROM: str = Field(default="")
    TWILIO_WHATSAPP_TO: StringList = Field(default_factory=list)
    TWILIO_API_BASE_URL: str = Field(default="https://api.twilio.com")
    TWILIO_TIMEOUT_SECONDS: float = Field(default=15.0, ge=1.0)
    CORS_ALLOW_ORIGINS: StringList = Field(default_factory=lambda: ["*"])
    PAGINATION_DEFAULT_LIMIT: int = Field(default=25, ge=1, le=200)
    PAGINATION_MAX_LIMIT: int = Field(default=200, ge=1, le=1000)

    # ---------------------------------------------------------------
    # Logging
    # ---------------------------------------------------------------
    LOG_LEVEL: str = Field(default="INFO")
    LOG_TO_DB: bool = Field(default=True)
    LOG_ROTATE_MAX_BYTES: int = Field(default=10_485_760)
    LOG_ROTATE_BACKUPS: int = Field(default=5)

    @field_validator(
        "ALERT_EMAIL_RECIPIENTS", "CORS_ALLOW_ORIGINS", "INSIGHTFACE_PROVIDERS",
        "TWILIO_WHATSAPP_TO", mode="before",
    )
    @classmethod
    def _parse_list(cls, v):
        return _parse_string_list(v)

    def credential(self, ref: Optional[str]) -> Optional[RtspCredential]:
        """Look up an RTSP credential by reference key, or None if absent."""
        if not ref:
            return None
        found = self.RTSP_CREDENTIALS.get(ref)
        if found is not None and found.is_complete():
            return found
        return None

    def security_warnings(self) -> List[str]:
        """Configuration that is acceptable in development but unsafe in production.

        Surfaced at startup and via /system/health so a misconfigured deployment
        is visible rather than silently insecure.
        """
        warnings: List[str] = []
        production = self.ENV.strip().lower() in {"production", "prod", "staging"}
        if not self.AUTH_REQUIRED:
            warnings.append("AUTH_REQUIRED is false: every API route is unauthenticated.")
        if self.AUTH_REQUIRED and len(self.SESSION_SECRET) < 32:
            warnings.append("SESSION_SECRET is shorter than 32 bytes.")
        if production:
            if self.DEBUG:
                warnings.append("DEBUG is enabled in a production environment.")
            if not self.SESSION_SECURE_COOKIE:
                warnings.append("SESSION_SECURE_COOKIE is false: session cookies may cross plain HTTP.")
            if "*" in self.CORS_ALLOW_ORIGINS:
                warnings.append(
                    "CORS_ALLOW_ORIGINS is '*' while credentials are allowed; set explicit origins."
                )
        return warnings

    def ensure_directories(self) -> None:
        """Create all storage directories if they do not already exist."""
        for path in (
            self.STORAGE_ROOT,
            self.SNAPSHOT_FACE_DIR,
            self.SNAPSHOT_FRAME_DIR,
            self.REPORT_OUTPUT_DIR,
            self.EMPLOYEE_IMAGE_DIR,
            self.LOG_DIR,
        ):
            os.makedirs(path, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """Cached settings accessor — import and call this everywhere,
    never instantiate Settings() directly, so the whole app shares
    one configuration object.
    """
    settings = Settings()
    settings.ensure_directories()
    return settings


settings = get_settings()
