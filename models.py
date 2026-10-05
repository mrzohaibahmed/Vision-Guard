"""
models.py
---------
Document dataclasses for CPBM VisionGuard's MongoDB collections:
    users, employees, cameras, events, alerts, employee_schedules,
    audit_logs, system_logs

These replace the former SQLAlchemy ORM classes. Each dataclass mirrors the
previous table's columns 1:1 (same attribute names, same defaults), so
business-logic call sites that read/write plain attributes are largely
unaffected by the move away from an ORM -- only relationship traversal
(`event.person`, `event.camera`, etc.) had to be rewritten as an explicit
repository lookup, since there is no lazy-loading session behind these
objects any more.

Face embeddings are stored as raw float32 bytes (portable to BSON as-is --
PyMongo round-trips `bytes` transparently) with helper (de)serialization
methods so callers never touch struct-packing directly.

`id` mirrors the Mongo `_id` field. IDs are assigned by `repositories.next_id`
(an autoincrement-emulating counter) rather than by Mongo's default ObjectId,
so every existing API path, path param, and FK field keeps working as a plain
integer.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type

import numpy as np

from config import settings


# ---------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------

class EventType(str, enum.Enum):
    EMPLOYEE_RECOGNIZED = "EMPLOYEE_RECOGNIZED"
    UNKNOWN_PERSON_DETECTED = "UNKNOWN_PERSON_DETECTED"
    PERSON_DETECTED = "PERSON_DETECTED"          # person seen, face not yet resolved
    CAMERA_OFFLINE = "CAMERA_OFFLINE"
    CAMERA_ONLINE = "CAMERA_ONLINE"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    # -- geofence policy violations -----------------------------------
    UNAUTHORIZED_ZONE = "UNAUTHORIZED_ZONE"      # on shift, but in a zone they are not assigned to
    EMPLOYEE_MISSING_FROM_ZONE = "EMPLOYEE_MISSING_FROM_ZONE"  # on shift, unseen in their assigned zone
    EMPLOYEE_OUT_OF_HOURS_ZONE = "EMPLOYEE_OUT_OF_HOURS_ZONE"  # off shift, recognised away from their post


class AlertChannel(str, enum.Enum):
    EMAIL = "EMAIL"
    WHATSAPP = "WHATSAPP"


class EventStatus(str, enum.Enum):
    NEW = "NEW"
    REVIEWED = "REVIEWED"
    ALERTED = "ALERTED"
    RESOLVED = "RESOLVED"
    IGNORED = "IGNORED"


class CameraStatus(str, enum.Enum):
    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    RECONNECTING = "RECONNECTING"
    DISABLED = "DISABLED"


class LogLevel(str, enum.Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class UserRole(str, enum.Enum):
    ADMIN = "ADMIN"
    STANDARD = "STANDARD"
    ENROLLER = "ENROLLER"  # restricted: can only enroll employees, nothing else


# ---------------------------------------------------------------------
# Document base: generic Mongo doc <-> dataclass (de)serialization
# ---------------------------------------------------------------------

class _Document:
    """Mixin providing `to_doc()`/`from_doc()` for a dataclass with an `id` field.

    `_ENUM_FIELDS` (declared per subclass) lists which fields must be coerced
    back to their Enum type on the way out of Mongo -- BSON only knows plain
    strings, and a few call sites do `some_enum_field.value` without the
    `hasattr(..., "value")` guard used elsewhere in this codebase.
    """

    id: Optional[int] = None
    _ENUM_FIELDS: Dict[str, Type[enum.Enum]] = {}

    def to_doc(self) -> dict:
        doc = {}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            if f.name == "id":
                continue
            value = getattr(self, f.name)
            if isinstance(value, enum.Enum):
                value = value.value
            doc[f.name] = value
        if self.id is not None:
            doc["_id"] = self.id
        return doc

    @classmethod
    def from_doc(cls, doc: Optional[dict]):
        if doc is None:
            return None
        data = dict(doc)
        _id = data.pop("_id", None)
        for field_name, enum_cls in cls._ENUM_FIELDS.items():
            if data.get(field_name) is not None:
                data[field_name] = enum_cls(data[field_name])
        return cls(id=_id, **data)


# ---------------------------------------------------------------------
# users
# ---------------------------------------------------------------------

@dataclass
class User(_Document):
    """Application user. Passwords are salted PBKDF2 hashes, never plaintext."""

    username: str
    password_hash: str
    role: UserRole = UserRole.STANDARD
    is_active: bool = True
    created_on: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    last_login_on: Optional[dt.datetime] = None
    id: Optional[int] = None

    _ENUM_FIELDS = {"role": UserRole}


# ---------------------------------------------------------------------
# employee_schedules
# ---------------------------------------------------------------------

@dataclass
class EmployeeSchedule(_Document):
    """Recurring local-time zone assignment used by the geofence policy worker.

    Times are wall-clock strings ("HH:MM") interpreted in `settings.TIMEZONE`,
    not UTC, because a shift is a local-calendar concept: 09:00 stays 09:00
    across a daylight-saving change.
    """

    employee_id_fk: int
    zone_camera_ids: str  # JSON list; validated at API boundary
    shift_start: str
    shift_end: str
    weekdays: str = "0,1,2,3,4"
    lunch_start: Optional[str] = None
    lunch_end: Optional[str] = None
    grace_minutes: int = 10
    is_active: bool = True
    id: Optional[int] = None

    def zone_camera_id_list(self) -> List[str]:
        """Assigned camera ids, tolerant of both JSON and legacy CSV storage."""
        raw = (self.zone_camera_ids or "").strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return []
            return [str(c).strip() for c in parsed if str(c).strip()]
        return [c.strip() for c in raw.split(",") if c.strip()]

    def weekday_list(self) -> List[int]:
        """Weekday numbers this schedule applies to (0 = Monday)."""
        days = []
        for token in (self.weekdays or "").split(","):
            token = token.strip()
            if not token:
                continue
            try:
                day = int(token)
            except ValueError:
                continue
            if 0 <= day <= 6:
                days.append(day)
        return sorted(set(days))

    def __repr__(self) -> str:
        return f"<EmployeeSchedule id={self.id} employee={self.employee_id_fk} {self.shift_start}-{self.shift_end}>"


# ---------------------------------------------------------------------
# audit_logs
# ---------------------------------------------------------------------

@dataclass
class AuditLog(_Document):
    action: str
    actor_user_id: Optional[int] = None
    target: Optional[str] = None
    detail: Optional[str] = None
    created_on: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    id: Optional[int] = None


# ---------------------------------------------------------------------
# employees
# ---------------------------------------------------------------------

@dataclass
class Employee(_Document):
    employee_id: str
    name: str
    department: Optional[str] = None
    face_embedding: Optional[bytes] = None
    image_path: Optional[str] = None
    added_on: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    is_active: bool = True
    id: Optional[int] = None

    # -- embedding (de)serialization helpers -------------------------------
    def set_embedding(self, vector: np.ndarray) -> None:
        self.face_embedding = np.asarray(vector, dtype=np.float32).tobytes()

    def get_embedding(self) -> Optional[np.ndarray]:
        """Return the first stored embedding for backward compatibility."""
        embeddings = self.get_embeddings()
        return embeddings[0] if embeddings.size else None

    def set_embeddings(self, vectors: List[np.ndarray]) -> None:
        """Store one ArcFace vector for every accepted enrollment angle."""
        dim = settings.ARCFACE_EMBEDDING_DIM
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != dim:
            raise ValueError(f"Face embeddings must be a matrix of {dim}D vectors")
        self.face_embedding = matrix.tobytes()

    def get_embeddings(self) -> np.ndarray:
        """Return all stored embeddings as an N x ARCFACE_EMBEDDING_DIM matrix.

        Existing single-photo records remain valid and become a one-row matrix.
        A truncated or otherwise corrupt blob yields an empty matrix rather
        than raising: one damaged row must not abort the whole cache refresh
        and leave the fleet with no recognition at all.
        """
        dim = settings.ARCFACE_EMBEDDING_DIM
        empty = np.zeros((0, dim), dtype=np.float32)
        if not self.face_embedding:
            return empty
        # np.frombuffer raises unless the length is a whole number of float32s,
        # so the byte length has to be checked before the conversion.
        if len(self.face_embedding) % (dim * 4):
            return empty
        values = np.frombuffer(self.face_embedding, dtype=np.float32)
        if values.size == 0:
            return empty
        return values.reshape((-1, dim))

    def __repr__(self) -> str:
        return f"<Employee id={self.id} employee_id={self.employee_id} name={self.name!r}>"


# ---------------------------------------------------------------------
# cameras
# ---------------------------------------------------------------------

@dataclass
class Camera(_Document):
    """A configured RTSP camera.

    Security note: this row deliberately holds no stream password. The network
    location lives in `stream_host`/`stream_port`/`stream_path` and the
    credentials are looked up at connect time from the environment-backed vault
    via `camera_config.resolve_stream_url`. `rtsp_url` is kept for backward
    compatibility and stores the *redacted* URL, which is what the API and the
    dashboard display.
    """

    camera_id: str
    rtsp_url: str  # redacted display form
    location: Optional[str] = None
    stream_host: Optional[str] = None
    stream_port: Optional[int] = None
    stream_path: Optional[str] = None
    credential_ref: Optional[str] = None
    status: CameraStatus = CameraStatus.OFFLINE
    last_heartbeat: Optional[dt.datetime] = None
    last_error: Optional[str] = None
    created_on: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    id: Optional[int] = None

    _ENUM_FIELDS = {"status": CameraStatus}

    def __repr__(self) -> str:
        return f"<Camera camera_id={self.camera_id} status={self.status}>"


# ---------------------------------------------------------------------
# events
# ---------------------------------------------------------------------

@dataclass
class Event(_Document):
    camera_id: str
    event_type: EventType
    timestamp: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    camera_id_fk: Optional[int] = None
    person_id: Optional[int] = None
    confidence: Optional[float] = None
    snapshot_face_path: Optional[str] = None
    snapshot_frame_path: Optional[str] = None
    status: EventStatus = EventStatus.NEW
    notes: Optional[str] = None
    id: Optional[int] = None

    _ENUM_FIELDS = {"event_type": EventType, "status": EventStatus}

    def __repr__(self) -> str:
        return f"<Event id={self.id} type={self.event_type} camera={self.camera_id}>"


# ---------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------

@dataclass
class Alert(_Document):
    """One delivery attempt-set for one event on one channel.

    `email_sent` / `email_status` keep their original names (the reporter and
    the public AlertOut schema depend on them) but now mean "delivered" and
    "outcome" for whichever `channel` the row describes.
    """

    event_id: int
    alert_time: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    channel: AlertChannel = AlertChannel.EMAIL
    email_sent: bool = False
    email_status: Optional[str] = None
    recipients: Optional[str] = None
    attempt_count: int = 0
    id: Optional[int] = None

    _ENUM_FIELDS = {"channel": AlertChannel}

    def __repr__(self) -> str:
        return f"<Alert id={self.id} event_id={self.event_id} channel={self.channel} sent={self.email_sent}>"


# ---------------------------------------------------------------------
# system_logs
# ---------------------------------------------------------------------

@dataclass
class SystemLog(_Document):
    message: str
    log_time: dt.datetime = field(default_factory=lambda: dt.datetime.utcnow())
    log_level: LogLevel = LogLevel.INFO
    source: Optional[str] = None
    id: Optional[int] = None

    _ENUM_FIELDS = {"log_level": LogLevel}

    def __repr__(self) -> str:
        return f"<SystemLog id={self.id} level={self.log_level} source={self.source}>"
