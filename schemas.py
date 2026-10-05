"""
schemas.py
----------
Pydantic (v2) schemas for API request/response validation and serialization.
Kept separate from the ORM models so the DB layer and API contract can
evolve independently.
"""

from __future__ import annotations

import datetime as dt
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Shared field constraints. Usernames and camera ids are echoed into logs,
# filenames and audit rows, so they are restricted to a safe character set at
# the API boundary rather than sanitized ad hoc downstream.
USERNAME_PATTERN = r"^[A-Za-z0-9_.-]+$"
IDENTIFIER_PATTERN = r"^[A-Za-z0-9_.-]+$"
HHMM_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
MIN_PASSWORD_LENGTH = 12


class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=USERNAME_PATTERN)
    password: str = Field(min_length=1, max_length=256)


class SessionOut(BaseModel):
    username: str
    role: str
    expires_in_seconds: int


# ---------------------------------------------------------------------
# Users (admin-managed)
# ---------------------------------------------------------------------

class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: str
    is_active: bool
    created_on: dt.datetime
    last_login_on: Optional[dt.datetime] = None

    @field_validator("role", mode="before")
    @classmethod
    def _role_to_str(cls, v):
        return v.value if hasattr(v, "value") else str(v)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=USERNAME_PATTERN)
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=256)
    role: str = Field(default="STANDARD", pattern="^(ADMIN|STANDARD|ENROLLER)$")


class UserUpdate(BaseModel):
    """Partial update. Every field is optional; omitted fields are untouched."""

    password: Optional[str] = Field(default=None, min_length=MIN_PASSWORD_LENGTH, max_length=256)
    role: Optional[str] = Field(default=None, pattern="^(ADMIN|STANDARD|ENROLLER)$")
    is_active: Optional[bool] = None

    @model_validator(mode="after")
    def _at_least_one_field(self):
        if self.password is None and self.role is None and self.is_active is None:
            raise ValueError("Provide at least one of: password, role, is_active")
        return self


# ---------------------------------------------------------------------
# Schedules (geofence policy)
# ---------------------------------------------------------------------

class ScheduleCreate(BaseModel):
    employee_id: str = Field(min_length=1, max_length=64, pattern=IDENTIFIER_PATTERN)
    zone_camera_ids: List[str] = Field(min_length=1, max_length=64)
    weekdays: List[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    shift_start: str = Field(pattern=HHMM_PATTERN)
    shift_end: str = Field(pattern=HHMM_PATTERN)
    lunch_start: Optional[str] = Field(default=None, pattern=HHMM_PATTERN)
    lunch_end: Optional[str] = Field(default=None, pattern=HHMM_PATTERN)
    grace_minutes: int = Field(default=10, ge=0, le=120)
    is_active: bool = True

    @field_validator("weekdays")
    @classmethod
    def _valid_weekdays(cls, v):
        if not v:
            raise ValueError("At least one weekday is required")
        if any(day < 0 or day > 6 for day in v):
            raise ValueError("Weekdays must be 0 (Monday) through 6 (Sunday)")
        return sorted(set(v))

    @field_validator("zone_camera_ids")
    @classmethod
    def _valid_camera_ids(cls, v):
        cleaned = [c.strip() for c in v if c and c.strip()]
        if not cleaned:
            raise ValueError("At least one zone camera id is required")
        return sorted(set(cleaned))

    @model_validator(mode="after")
    def _lunch_is_paired(self):
        # A half-configured lunch break would silently disable break handling,
        # so require both ends or neither.
        if (self.lunch_start is None) != (self.lunch_end is None):
            raise ValueError("lunch_start and lunch_end must be provided together")
        if self.shift_start == self.shift_end:
            raise ValueError("shift_start and shift_end must differ")
        return self


class ScheduleOut(BaseModel):
    id: int
    employee_id: str
    employee_name: str
    zone_camera_ids: List[str]
    weekdays: List[int]
    shift_start: str
    shift_end: str
    lunch_start: Optional[str] = None
    lunch_end: Optional[str] = None
    grace_minutes: int
    is_active: bool


# ---------------------------------------------------------------------
# Employees
# ---------------------------------------------------------------------

class EmployeeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    employee_id: str
    name: str
    department: Optional[str] = None
    image_path: Optional[str] = None
    added_on: dt.datetime
    is_active: bool


class EmployeeEnrollResponse(BaseModel):
    success: bool
    employee: Optional[EmployeeOut] = None
    message: str


# ---------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------

class CameraOut(BaseModel):
    """Public camera view.

    `rtsp_url` is the *redacted* display URL. The real credentials live in the
    server-side vault and are never serialized -- clients see the host they can
    verify plus the credential_ref they can reconfigure, and nothing more.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: str
    location: Optional[str] = None
    rtsp_url: str
    stream_host: Optional[str] = None
    stream_port: Optional[int] = None
    stream_path: Optional[str] = None
    credential_ref: Optional[str] = None
    status: str
    last_heartbeat: Optional[dt.datetime] = None
    last_error: Optional[str] = None


class _CameraStreamFields(BaseModel):
    """Stream location, supplied either structured or as a whole RTSP URL.

    For webcam testing, set stream_host='webcam' and stream_port to the device
    index (0 = default camera). stream_port may be 0 only for webcam sources;
    RTSP ports remain 1-65535.
    """

    location: Optional[str] = Field(default=None, max_length=256)
    stream_host: Optional[str] = Field(default=None, max_length=255)
    # ge=0 so webcam device index 0 is accepted; RTSP port 0 is rejected below.
    stream_port: Optional[int] = Field(default=None, ge=0, le=65535)
    stream_path: Optional[str] = Field(default=None, max_length=255)
    credential_ref: Optional[str] = Field(default=None, max_length=64)
    # Convenience for operators pasting a URL from the NVR. Any credentials in
    # it are parsed out and discarded rather than stored.
    rtsp_url: Optional[str] = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _needs_a_location(self):
        host = (self.stream_host or "").strip().lower()
        if host == "webcam":
            if self.stream_port is not None and self.stream_port < 0:
                raise ValueError("Webcam device index must be >= 0")
            return self
        if self.stream_port is not None and self.stream_port < 1:
            raise ValueError("RTSP stream_port must be between 1 and 65535")
        if not self.stream_host and not self.rtsp_url:
            raise ValueError("Provide either stream_host, stream_host='webcam', or rtsp_url")
        return self


class CameraCreate(_CameraStreamFields):
    camera_id: str = Field(min_length=1, max_length=64, pattern=IDENTIFIER_PATTERN)


class CameraUpdate(_CameraStreamFields):
    """Camera id is taken from the path and cannot be changed here."""


# ---------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------

class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: dt.datetime
    camera_id: str
    event_type: str
    person_id: Optional[int] = None
    person_name: Optional[str] = None
    confidence: Optional[float] = None
    # Presence flags only -- never the server filesystem path. The image
    # itself is fetched from GET /events/{id}/snapshot/{face|frame}, which
    # enforces the same session auth as everything else.
    has_face_snapshot: bool = False
    has_frame_snapshot: bool = False
    status: str
    notes: Optional[str] = None


class PaginatedEvents(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[EventOut]


# ---------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------

class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    event_id: int
    alert_time: dt.datetime
    channel: str = "EMAIL"
    email_sent: bool
    email_status: Optional[str] = None
    attempt_count: int

    @field_validator("channel", mode="before")
    @classmethod
    def _channel_to_str(cls, v):
        if v is None:
            return "EMAIL"
        return v.value if hasattr(v, "value") else str(v)


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------

class DashboardCameraStatus(BaseModel):
    camera_id: str
    location: Optional[str] = None
    status: str
    connected: bool
    last_heartbeat: Optional[dt.datetime] = None
    last_error: Optional[str] = None


class DashboardSummary(BaseModel):
    total_employees: int
    active_cameras: int
    total_cameras: int
    events_today: int
    unknown_events_today: int
    alerts_today: int
    recognized_today: int
    geofence_violations_today: int = 0


class DashboardOut(BaseModel):
    summary: DashboardSummary
    cameras: List[DashboardCameraStatus]
    recent_events: List[EventOut]


# ---------------------------------------------------------------------
# System health
# ---------------------------------------------------------------------

class SystemLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    log_time: dt.datetime
    log_level: str
    message: str
    source: Optional[str] = None


class SystemHealthOut(BaseModel):
    status: str
    uptime_seconds: float
    database_ok: bool
    cameras_online: int
    cameras_total: int
    pipeline_running: bool
    scheduler_running: bool
    scheduled_jobs: List[str]
    recent_logs: List[SystemLogOut]
    # Operational visibility into the async alert path and the security posture.
    alert_queue_pending: int = 0
    alert_stats: dict = Field(default_factory=dict)
    enrolled_face_angles: int = 0
    geofence_enabled: bool = False
    security_warnings: List[str] = Field(default_factory=list)


class ReportRequest(BaseModel):
    period: str = Field(pattern="^(daily|weekly|monthly)$")
