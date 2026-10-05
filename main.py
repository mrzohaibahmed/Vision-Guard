"""
main.py
-------
FastAPI application entrypoint for CPBM VisionGuard.

Wires together:
- Database initialization + additive schema migrations
- AI pipeline manager (RTSP ingestion -> detection -> recognition -> events)
- Asynchronous alert dispatcher (email + WhatsApp, off the hot path)
- Geofence policy worker (unauthorized zone / missing from zone)
- APScheduler (automated reports, cleanup, geofence sweep)
- REST API: auth, users, dashboard, events, reports, employees, schedules,
  cameras, system health

Access control
--------------
Every route carries an explicit dependency:
  `require_reader` -> ADMIN or STANDARD (read-only views)
  `require_admin`  -> ADMIN only (anything that mutates configuration or identity)
When VG_AUTH_REQUIRED is false these resolve to None and the API is open --
intended only for local development, and reported by `/system/health`.

Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pymongo.database import Database

import repositories as repo
from alerts import get_dispatcher, shutdown_dispatcher
from auth import (
    attempt_keys,
    audit,
    bootstrap_admin,
    clear_failed_logins,
    client_ip,
    count_active_admins,
    create_user,
    current_user,
    hash_password,
    issue_token,
    login_allowed,
    record_failed_login,
    require_admin,
    require_enroller,
    require_reader,
    retry_after_seconds,
    verify_password,
)
from camera_config import WEBCAM_HOST, StreamEndpoint, parse_rtsp_url, redact_rtsp_url
from config import settings
from database import get_db, init_db, session_scope
from geofence import to_local, to_utc_naive
from logging_utils import configure_logging, db_log, get_logger
from models import (
    Alert,
    Camera,
    CameraStatus,
    Employee,
    EmployeeSchedule,
    Event,
    EventStatus,
    EventType,
    SystemLog,
    User,
    UserRole,
)
from notifier import resend_alert, send_unknown_person_alert
from pipeline import PipelineManager, enroll_employee_face
from reporter import generate_report
from schemas import (
    AlertOut,
    CameraCreate,
    CameraOut,
    CameraUpdate,
    DashboardCameraStatus,
    DashboardOut,
    DashboardSummary,
    EmployeeEnrollResponse,
    EmployeeOut,
    EventOut,
    LoginRequest,
    PaginatedEvents,
    ReportRequest,
    ScheduleCreate,
    ScheduleOut,
    SessionOut,
    SystemHealthOut,
    SystemLogOut,
    UserCreate,
    UserOut,
    UserUpdate,
)

configure_logging()
logger = get_logger("main")

_APP_START_TIME = time.time()
_pipeline_manager: Optional[PipelineManager] = None

# Geofence policy violations, grouped for dashboard counting.
GEOFENCE_EVENT_TYPES = (
    EventType.UNAUTHORIZED_ZONE,
    EventType.EMPLOYEE_OUT_OF_HOURS_ZONE,
    EventType.EMPLOYEE_MISSING_FROM_ZONE,
    EventType.CAMERA_OFFLINE,
)



def _on_unknown_person(event_id: int, repeat_count: int = 1) -> None:
    """Callback invoked by the pipeline (from a camera worker thread) whenever
    an unknown person is logged. `repeat_count` is how many times this same
    individual (by face-embedding similarity) has been seen on that camera
    within the tracking window -- >1 means the alert gets escalated wording.

    `send_unknown_person_alert` now hands the work to the async dispatcher, so
    this returns immediately and the camera loop is never blocked by SMTP or
    HTTP latency -- no per-event thread required.
    """
    try:
        send_unknown_person_alert(event_id, repeat_count=repeat_count)
    except Exception:
        logger.exception("Failed to queue unknown-person alert for event %s", event_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline_manager
    logger.info("Starting CPBM VisionGuard (%s environment)", settings.ENV)

    for warning in settings.security_warnings():
        logger.warning("SECURITY: %s", warning)
        db_log("WARNING", f"Security configuration: {warning}", "main")

    init_db()
    with session_scope() as db:
        try:
            bootstrap_admin(db)
        except RuntimeError:
            logger.exception("Administrator bootstrap failed")
    db_log("INFO", "Application startup: database initialized", "main")

    get_dispatcher()  # start the alert worker pool before anything can raise an alert

    from scheduler import start_scheduler
    start_scheduler()

    _pipeline_manager = PipelineManager(on_unknown_person=_on_unknown_person)
    try:
        _pipeline_manager.start_all()
    except Exception:
        logger.exception(
            "Failed to start AI pipeline - API will still serve, but no live detection is running"
        )
        db_log("ERROR", "Pipeline failed to start at boot", "main")

    yield

    logger.info("Shutting down CPBM VisionGuard")
    if _pipeline_manager:
        _pipeline_manager.stop_all()
    from scheduler import shutdown_scheduler
    shutdown_scheduler()
    shutdown_dispatcher()  # after the pipeline, so in-flight alerts can drain
    db_log("INFO", "Application shutdown complete", "main")


app = FastAPI(
    title=settings.APP_NAME,
    version="2.0.0",
    description="AI-powered CCTV monitoring, face recognition, geofencing, and security alerting backend.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

API_PREFIX = settings.API_V1_PREFIX


def _set_session_cookie(response: Response, token: str) -> None:
    """Apply the session cookie with the full hardening set.

    httponly blocks JS access (so XSS cannot exfiltrate the session),
    samesite=strict blocks cross-site CSRF, and secure keeps it off plain HTTP
    in any environment configured for TLS.
    """
    response.set_cookie(
        settings.SESSION_COOKIE_NAME,
        token,
        httponly=True,
        secure=settings.SESSION_SECURE_COOKIE,
        samesite="strict",
        max_age=settings.SESSION_TTL_MINUTES * 60,
        path="/",
    )


@app.middleware("http")
async def refresh_session_cookie(request: Request, call_next):
    """Sliding session renewal.

    `auth.current_user` flags a request whose token is past half its lifetime;
    here the reissued cookie is attached to the outgoing response. The result
    is that continuous use keeps a session alive while an idle one still
    expires on schedule.
    """
    response = await call_next(request)
    user = getattr(request.state, "refresh_session_for", None)
    if user is not None:
        try:
            _set_session_cookie(response, issue_token(user))
        except Exception:
            # A refresh failure must not break an otherwise successful response;
            # the client simply keeps its current cookie until it expires.
            logger.exception("Failed to refresh session cookie for user %s", user.id)
    return response


# ---------------------------------------------------------------------
# Auth dependency (optional API key, layered under the session RBAC)
# ---------------------------------------------------------------------

def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.API_KEY and x_api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key"
        )


# Read access: any signed-in role. Admin access: administrators only.
READER = [Depends(require_api_key), Depends(require_reader)]
ADMIN = [Depends(require_api_key), Depends(require_admin)]


# ---------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------

@app.post(f"{API_PREFIX}/auth/login", response_model=SessionOut)
def login(payload: LoginRequest, request: Request, db: Database = Depends(get_db)):
    """Exchange credentials for a session cookie.

    Rate limited on both the source address and the submitted username, so
    neither a single host nor a distributed attempt can grind an account. The
    response is deliberately identical for "no such user" and "wrong password".
    """
    keys = attempt_keys(client_ip(request), payload.username)
    if not login_allowed(*keys):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts; try again later",
            headers={"Retry-After": str(retry_after_seconds(*keys))},
        )

    user = repo.get_active_user_by_username(db, payload.username)
    if not user or not verify_password(payload.password, user.password_hash):
        record_failed_login(*keys)
        audit(db, None, "AUTH.LOGIN_FAILED", payload.username)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password"
        )

    try:
        token = issue_token(user)
    except RuntimeError as exc:
        logger.error("Cannot issue session token: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session signing key is not configured",
        )

    clear_failed_logins(*keys)
    user.last_login_on = datetime.utcnow()
    repo.update_user_fields(db, user.id, {"last_login_on": user.last_login_on})
    audit(db, user, "AUTH.LOGIN", user.username)

    response = JSONResponse(
        SessionOut(
            username=user.username,
            role=user.role.value,
            expires_in_seconds=settings.SESSION_TTL_MINUTES * 60,
        ).model_dump()
    )
    _set_session_cookie(response, token)
    return response


@app.post(f"{API_PREFIX}/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout():
    """Clear the session cookie.

    The expiry must be set on the response object that is actually returned:
    FastAPI uses a returned Response as-is and does not merge headers from an
    injected `response` parameter, so mutating that one would silently leave
    the browser holding a still-valid session cookie.
    """
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(
        settings.SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=settings.SESSION_SECURE_COOKIE,
        samesite="strict",
    )
    return response


@app.get(f"{API_PREFIX}/auth/session", response_model=SessionOut)
def session(user: Optional[User] = Depends(current_user)):
    # Any authenticated role may check who it's signed in as -- this is not
    # privileged data, and the frontend's role-based UI branching (including
    # the ENROLLER lockdown) depends on every role being able to reach it.
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is disabled or no session exists",
        )
    return SessionOut(
        username=user.username,
        role=user.role.value,
        expires_in_seconds=settings.SESSION_TTL_MINUTES * 60,
    )


@app.post(f"{API_PREFIX}/auth/refresh", response_model=SessionOut)
def refresh_session(user: Optional[User] = Depends(current_user)):
    """Explicitly extend the current session.

    Sessions also renew themselves automatically past half their TTL; this
    endpoint lets a long-lived dashboard renew on demand.
    """
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="No active session to refresh"
        )
    try:
        token = issue_token(user)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    response = JSONResponse(
        SessionOut(
            username=user.username,
            role=user.role.value,
            expires_in_seconds=settings.SESSION_TTL_MINUTES * 60,
        ).model_dump()
    )
    _set_session_cookie(response, token)
    return response


# ---------------------------------------------------------------------
# Users (admin only)
# ---------------------------------------------------------------------

@app.get(f"{API_PREFIX}/users", response_model=List[UserOut], dependencies=ADMIN)
def list_users(db: Database = Depends(get_db)):
    return repo.list_users(db)


@app.post(f"{API_PREFIX}/users", response_model=UserOut, status_code=status.HTTP_201_CREATED,
          dependencies=[Depends(require_api_key)])
def add_user(payload: UserCreate, db: Database = Depends(get_db),
             actor: Optional[User] = Depends(require_admin)):
    try:
        user = create_user(db, payload.username, payload.password, UserRole(payload.role))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    audit(db, actor, "USER.CREATE", payload.username, f"role={payload.role}")
    return user


@app.put(f"{API_PREFIX}/users/{{user_id}}", response_model=UserOut,
         dependencies=[Depends(require_api_key)])
def update_user(user_id: int, payload: UserUpdate, db: Database = Depends(get_db),
                actor: Optional[User] = Depends(require_admin)):
    """Change a user's password, role, or active flag.

    Refuses any edit that would remove the last active administrator, which
    would otherwise lock every operator out of camera and identity management.
    """
    user = repo.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    demoting = payload.role is not None and payload.role != UserRole.ADMIN.value
    deactivating = payload.is_active is False
    if (demoting or deactivating) and actor is not None and actor.id == user.id:
        # Mirrors the same guard on DELETE /users/{id}: the last-admin count
        # check below only protects against removing the *last* admin, not an
        # admin locking themselves out while a peer is still active.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You cannot deactivate or demote your own account",
        )
    if (demoting or deactivating) and user.role == UserRole.ADMIN:
        if count_active_admins(db, excluding_id=user.id) == 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot remove the last active administrator",
            )

    changes = []
    fields: dict = {}
    if payload.password is not None:
        try:
            user.password_hash = hash_password(payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        fields["password_hash"] = user.password_hash
        changes.append("password")
    if payload.role is not None:
        user.role = UserRole(payload.role)
        fields["role"] = user.role
        changes.append(f"role={payload.role}")
    if payload.is_active is not None:
        user.is_active = payload.is_active
        fields["is_active"] = user.is_active
        changes.append(f"is_active={payload.is_active}")

    repo.update_user_fields(db, user.id, fields)
    audit(db, actor, "USER.UPDATE", user.username, ", ".join(changes))
    return user


@app.delete(f"{API_PREFIX}/users/{{user_id}}", dependencies=[Depends(require_api_key)])
def deactivate_user(user_id: int, db: Database = Depends(get_db),
                    actor: Optional[User] = Depends(require_admin)):
    """Deactivate a user. Accounts are never hard-deleted, so audit rows keep
    pointing at a real identity."""
    user = repo.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    if actor is not None and actor.id == user.id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="You cannot deactivate your own account"
        )
    if user.role == UserRole.ADMIN and count_active_admins(db, excluding_id=user.id) == 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot remove the last active administrator",
        )
    repo.update_user_fields(db, user.id, {"is_active": False})
    audit(db, actor, "USER.DEACTIVATE", user.username)
    return {"success": True, "message": f"User {user.username} deactivated"}


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------

@app.get(f"{API_PREFIX}/dashboard", response_model=DashboardOut, dependencies=READER)
def get_dashboard(db: Database = Depends(get_db)):
    # Local calendar day, not UTC -- Asia/Karachi is UTC+5, so a naive UTC
    # midnight would roll "today" over 5 hours early and undercount/misattribute
    # activity for the first part of the local day (the same distinction
    # geofence.py's to_local/to_utc_naive already exist to get right).
    today_start_local = to_local(datetime.utcnow()).replace(hour=0, minute=0, second=0, microsecond=0)
    today_start = to_utc_naive(today_start_local)

    total_employees = repo.count_active_employees(db)
    cameras = repo.list_cameras(db)
    total_cameras = len(cameras)
    active_cameras = sum(1 for c in cameras if c.status == CameraStatus.ONLINE)

    events_today = repo.count_events(db, ts_gte=today_start)
    unknown_today = repo.count_events(
        db, ts_gte=today_start, event_type=EventType.UNKNOWN_PERSON_DETECTED
    )
    recognized_today = repo.count_events(
        db, ts_gte=today_start, event_type=EventType.EMPLOYEE_RECOGNIZED
    )
    geofence_today = repo.count_events(
        db, ts_gte=today_start, event_type_in=GEOFENCE_EVENT_TYPES
    )
    # Alerts *sent* today, not alerts for events that happened today -- a
    # manually resent alert (POST /events/{id}/notify) for an older event
    # must still count as today's alert activity.
    alerts_today = repo.count_alerts_since(db, today_start)

    live_status = _pipeline_manager.status_snapshot() if _pipeline_manager else {}
    camera_statuses = [
        DashboardCameraStatus(
            camera_id=c.camera_id,
            location=c.location,
            status=c.status.value if hasattr(c.status, "value") else str(c.status),
            connected=live_status.get(c.camera_id, {}).get("connected", False),
            last_heartbeat=c.last_heartbeat,
            last_error=live_status.get(c.camera_id, {}).get("last_error") or c.last_error,
        )
        for c in cameras
    ]

    recent_events = repo.list_events(db, limit=20)
    employees_by_id = repo.get_employees_by_ids(db, [e.person_id for e in recent_events])

    return DashboardOut(
        summary=DashboardSummary(
            total_employees=total_employees,
            active_cameras=active_cameras,
            total_cameras=total_cameras,
            events_today=events_today,
            unknown_events_today=unknown_today,
            alerts_today=alerts_today,
            recognized_today=recognized_today,
            geofence_violations_today=geofence_today,
        ),
        cameras=camera_statuses,
        recent_events=[_event_to_out(e, employees_by_id) for e in recent_events],
    )


# ---------------------------------------------------------------------
# Events (filtering + pagination)
# ---------------------------------------------------------------------

def _event_to_out(e: Event, employees_by_id: Optional[dict] = None) -> EventOut:
    employee = (employees_by_id or {}).get(e.person_id) if e.person_id is not None else None
    return EventOut(
        id=e.id,
        timestamp=e.timestamp,
        camera_id=e.camera_id,
        event_type=e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type),
        person_id=e.person_id,
        person_name=employee.name if employee else None,
        confidence=e.confidence,
        has_face_snapshot=bool(e.snapshot_face_path),
        has_frame_snapshot=bool(e.snapshot_frame_path),
        status=e.status.value if hasattr(e.status, "value") else str(e.status),
        notes=e.notes,
    )


def _build_event_filters(
    camera_id: Optional[str], event_type: Optional[str], status_filter: Optional[str],
    person_id: Optional[int], start_date: Optional[datetime], end_date: Optional[datetime],
) -> dict:
    filters: dict = {}
    if camera_id:
        filters["camera_id"] = camera_id
    if event_type:
        try:
            filters["event_type"] = EventType(event_type)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid event_type: {event_type}",
            )
    if status_filter:
        try:
            filters["status"] = EventStatus(status_filter)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid status: {status_filter}"
            )
    if person_id is not None:
        filters["person_id"] = person_id
    if start_date:
        filters["ts_gte"] = start_date
    if end_date:
        filters["ts_lte"] = end_date
    return filters


@app.get(f"{API_PREFIX}/events", response_model=PaginatedEvents, dependencies=READER)
def list_events(
    db: Database = Depends(get_db),
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(
        default=None, description="EMPLOYEE_RECOGNIZED | UNKNOWN_PERSON_DETECTED | UNAUTHORIZED_ZONE | ..."
    ),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    person_id: Optional[int] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    limit: int = Query(default=settings.PAGINATION_DEFAULT_LIMIT, ge=1,
                       le=settings.PAGINATION_MAX_LIMIT),
    offset: int = Query(default=0, ge=0),
):
    filters = _build_event_filters(camera_id, event_type, status_filter, person_id, start_date, end_date)

    total = repo.count_events(db, **filters)
    items = repo.list_events(db, skip=offset, limit=limit, **filters)
    employees_by_id = repo.get_employees_by_ids(db, [e.person_id for e in items])

    return PaginatedEvents(
        total=total, limit=limit, offset=offset,
        items=[_event_to_out(e, employees_by_id) for e in items],
    )


@app.get(f"{API_PREFIX}/events/{{event_id}}", response_model=EventOut, dependencies=READER)
def get_event(event_id: int, db: Database = Depends(get_db)):
    event = repo.get_event_by_id(db, event_id)
    if not event:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")
    employees_by_id = repo.get_employees_by_ids(db, [event.person_id])
    return _event_to_out(event, employees_by_id)


@app.get(f"{API_PREFIX}/events/{{event_id}}/alerts", response_model=List[AlertOut],
         dependencies=READER)
def get_event_alerts(event_id: int, db: Database = Depends(get_db)):
    return repo.list_alerts_for_event(db, event_id)


@app.post(f"{API_PREFIX}/events/{{event_id}}/notify", dependencies=ADMIN)
def notify_event(event_id: int, db: Database = Depends(get_db)):
    """Manually (re)send the alert for an existing event.

    Lets an operator verify the email/WhatsApp pipeline against a real,
    already-logged detection -- no live camera required. Works for any event
    type, not just UNKNOWN_PERSON_DETECTED.
    """
    event = repo.get_event_by_id(db, event_id)
    if not event:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")

    accepted = resend_alert(event_id)
    if accepted == 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No alert channel accepted the job -- check EMAIL_ENABLED/TWILIO_ENABLED and recipients",
        )
    return {"event_id": event_id, "channels_queued": accepted}


@app.post(f"{API_PREFIX}/events/{{event_id}}/acknowledge", dependencies=[Depends(require_api_key)])
def acknowledge_event(event_id: int, db: Database = Depends(get_db),
                      actor: Optional[User] = Depends(require_admin)):
    """Mark an alert as reviewed so periodic sweeps (e.g. the camera-offline
    rule) stop repeating it for the current incident. Works on any event.
    """
    event = repo.get_event_by_id(db, event_id)
    if not event:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")
    repo.update_event_status(db, event_id, EventStatus.REVIEWED)
    audit(db, actor, "EVENT.ACKNOWLEDGE", str(event_id))
    return {"success": True, "message": f"Event {event_id} acknowledged"}


@app.post(f"{API_PREFIX}/events/acknowledge-all", dependencies=[Depends(require_api_key)])
def acknowledge_all_events(
    db: Database = Depends(get_db),
    actor: Optional[User] = Depends(require_admin),
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    person_id: Optional[int] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
):
    """Bulk version of `acknowledge_event`, scoped by the same filters as
    GET /events -- so acknowledging "all" respects whatever filter an
    operator currently has applied rather than blanket-clearing every alert
    in the system. With no status filter, only outstanding (NEW/ALERTED)
    events are touched.
    """
    filters = _build_event_filters(camera_id, event_type, status_filter, person_id, start_date, end_date)
    count = repo.acknowledge_events(db, **filters)
    audit(db, actor, "EVENT.ACKNOWLEDGE_ALL", "", f"{count} event(s), filters={filters}")
    return {"success": True, "acknowledged": count}


_SNAPSHOT_DIRS = {"face": "SNAPSHOT_FACE_DIR", "frame": "SNAPSHOT_FRAME_DIR"}


def _resolve_snapshot_path(event: Event, kind: str) -> Optional[str]:
    """Return the on-disk path for an event's snapshot, or None if unavailable.

    Defense in depth: even though these paths are only ever written by
    `pipeline.save_snapshots`, the resolved path is still required to fall
    inside the configured snapshot directory before it is served -- so a
    corrupted or tampered row can never be used to read an arbitrary file.
    """
    stored = event.snapshot_face_path if kind == "face" else event.snapshot_frame_path
    if not stored:
        return None
    allowed_root = os.path.abspath(getattr(settings, _SNAPSHOT_DIRS[kind]))
    resolved = os.path.abspath(stored)
    if resolved != allowed_root and not resolved.startswith(allowed_root + os.sep):
        logger.error(
            "Refusing to serve snapshot for event %s: %s escapes %s",
            event.id, stored, allowed_root,
        )
        return None
    if not os.path.isfile(resolved):
        return None
    return resolved


@app.get(f"{API_PREFIX}/events/{{event_id}}/snapshot/{{kind}}", dependencies=READER)
def get_event_snapshot(event_id: int, kind: str, db: Database = Depends(get_db)):
    """Serve the captured face crop or full frame for an event.

    Kept as a separate endpoint (rather than embedding image bytes in the event
    JSON) so the event list stays small and a snapshot is only decoded and sent
    when an operator actually opens it.
    """
    if kind not in ("face", "frame"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="kind must be 'face' or 'frame'"
        )
    event = repo.get_event_by_id(db, event_id)
    if not event:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")

    path = _resolve_snapshot_path(event, kind)
    if not path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Snapshot not available")

    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400, immutable"},
    )


# ---------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------

@app.post(f"{API_PREFIX}/reports/generate", dependencies=READER)
def generate_report_now(payload: ReportRequest):
    try:
        path = generate_report(payload.period)  # type: ignore[arg-type]
    except Exception as exc:
        logger.exception("Manual report generation failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report generation failed: {exc}",
        )
    return {"success": True, "report_path": path, "filename": os.path.basename(path)}


@app.get(f"{API_PREFIX}/reports/download", dependencies=READER)
def download_report(
    period: str = Query(pattern="^(daily|weekly|monthly)$"),
    regenerate: bool = Query(
        default=True, description="Generate a fresh report for the period before downloading"
    ),
):
    if regenerate:
        try:
            path = generate_report(period)  # type: ignore[arg-type]
        except Exception as exc:
            logger.exception("Report generation failed during download request")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Report generation failed: {exc}",
            )
    else:
        import glob

        candidates = sorted(
            glob.glob(
                os.path.join(settings.REPORT_OUTPUT_DIR, f"visionguard_{period}_report_*.pdf")
            ),
            reverse=True,
        )
        if not candidates:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No existing {period} report found; try regenerate=true",
            )
        path = candidates[0]

    return FileResponse(
        path, media_type="application/pdf", filename=os.path.basename(path)
    )


# ---------------------------------------------------------------------
# Employees
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# Employees / enrollment
# ---------------------------------------------------------------------

_ENROLL_STAGE_SUFFIX = ".enrolling.jpg"


def _enrollment_staged_path(final_path: str) -> str:
    """Staging filename OpenCV can write (must end in .jpg)."""
    if final_path.endswith(".jpg"):
        return final_path[:-4] + _ENROLL_STAGE_SUFFIX
    return final_path + _ENROLL_STAGE_SUFFIX


def _unlink_quietly(paths: List[str]) -> None:
    for path in paths:
        try:
            if path and os.path.isfile(path):
                os.unlink(path)
        except OSError:
            logger.warning("Could not remove enrollment file %s", path, exc_info=True)


def _stage_enrollment_images(safe_employee_id: str, images: List[np.ndarray]) -> List[tuple]:
    """Write enrollment photos to staging files next to their final paths.

    Returns a list of (staged_path, final_path). Callers must either promote
    via `_promote_enrollment_images` or delete the staged paths on failure so
    a failed enrollment never leaves orphan files in EMPLOYEE_IMAGE_DIR.
    Previous final images (re-enroll) are left untouched until promotion.
    """
    import cv2

    os.makedirs(settings.EMPLOYEE_IMAGE_DIR, exist_ok=True)
    staged_pairs: List[tuple] = []
    try:
        for index, image_bgr in enumerate(images, start=1):
            final_path = os.path.join(
                settings.EMPLOYEE_IMAGE_DIR, f"{safe_employee_id}_{index}.jpg"
            )
            staged_path = _enrollment_staged_path(final_path)
            if not cv2.imwrite(staged_path, image_bgr):
                raise OSError(f"cv2.imwrite failed for {staged_path}")
            staged_pairs.append((staged_path, final_path))
        return staged_pairs
    except Exception:
        _unlink_quietly([p for p, _ in staged_pairs])
        raise


def _promote_enrollment_images(staged_pairs: List[tuple]) -> List[str]:
    """Atomically replace final enrollment images with staged ones."""
    finals: List[str] = []
    promoted: List[str] = []
    try:
        for staged_path, final_path in staged_pairs:
            os.replace(staged_path, final_path)
            promoted.append(final_path)
            finals.append(final_path)
        return finals
    except Exception:
        # Remaining staged files still need cleanup; already-promoted finals
        # stay (DB already committed). Caller handles the HTTP error.
        remaining = [s for s, f in staged_pairs if f not in promoted]
        _unlink_quietly(remaining)
        raise


@app.get(f"{API_PREFIX}/employees", response_model=List[EmployeeOut], dependencies=READER)
def list_employees(db: Database = Depends(get_db), active_only: bool = Query(default=True)):
    return repo.list_employees(db, active_only=active_only)


@app.post(f"{API_PREFIX}/employees/enroll", response_model=EmployeeEnrollResponse,
          dependencies=[Depends(require_api_key)])
def enroll_employee(
    employee_id: str = Form(...),
    name: str = Form(...),
    department: Optional[str] = Form(default=None),
    wears_glasses: bool = Form(default=False),
    photos: List[UploadFile] = File(
        ..., description="Face photos from different angles (front, left, right, varied lighting)"
    ),
    db: Database = Depends(get_db),
    actor: Optional[User] = Depends(require_enroller),
):
    """Enroll or re-enroll an employee's face from multiple angles.

    The multi-angle standard requires ENROLLMENT_MIN_EMBEDDINGS usable
    embeddings (default 4). Each accepted angle becomes its own row in the
    matching matrix, so recognition succeeds when the subject presents any
    enrolled pose rather than only a frontal one.

    `wears_glasses` doubles both the required and minimum photo counts: an
    employee who sometimes wears glasses needs the standard 4 angles with
    glasses on AND the same 4 without, since ArcFace embeddings for the same
    face differ enough with/without glasses that only enrolling one leaves
    the other condition unrecognised. All embeddings land in the same
    matching matrix regardless -- recognition succeeds if any enrolled row
    (any angle, either condition) clears the match threshold.

    Declared as a plain (sync) route, not `async def`: the body decodes and
    runs SCRFD/ArcFace detection per photo, then writes files -- all
    blocking, CPU/disk-bound work that would otherwise stall the entire
    event loop (every other in-flight request) for the whole call. FastAPI
    runs a sync `def` route in its worker threadpool automatically, which is
    the fix; an `async def` here was pure liability with no upside, since
    nothing in the body actually needed to be awaited.
    """
    import cv2

    employee_id = (employee_id or "").strip()
    name = (name or "").strip()
    department = (department or "").strip() or None
    if not employee_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="employee_id is required"
        )
    if not name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="name is required"
        )

    glasses_multiplier = 2 if wears_glasses else 1
    required = settings.ENROLLMENT_REQUIRED_PHOTOS * glasses_multiplier
    min_embeddings = settings.ENROLLMENT_MIN_EMBEDDINGS * glasses_multiplier
    if len(photos) != required:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Exactly {required} face photos are required for enrollment"
                + (
                    f" ({settings.ENROLLMENT_REQUIRED_PHOTOS} with glasses, "
                    f"{settings.ENROLLMENT_REQUIRED_PHOTOS} without)"
                    if wears_glasses else ""
                )
            ),
        )

    safe_employee_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in employee_id)
    if not safe_employee_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="employee_id is not a usable identifier"
        )

    images = []
    embeddings = []
    photos_without_face = []
    for index, photo in enumerate(photos, start=1):
        contents = photo.file.read()
        if not contents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Photo {index} is empty",
            )
        image_bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Photo {index} is not a valid image",
            )
        try:
            embedding = enroll_employee_face(image_bgr)
        except Exception:
            logger.exception("Face extraction failed for enrollment photo %d", index)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Face recognition model is unavailable; enrollment cannot proceed",
            )
        images.append(image_bgr)
        if embedding is None:
            photos_without_face.append(index)
        else:
            embeddings.append(embedding)

    if len(embeddings) < min_embeddings:
        return EmployeeEnrollResponse(
            success=False,
            employee=None,
            message=(
                f"{min_embeddings} usable face angles are required; "
                f"{len(embeddings)} of {required} photos contained a detectable face"
                + (f" (no face found in photo {', '.join(map(str, photos_without_face))})"
                   if photos_without_face else "")
            ),
        )

    existing = repo.get_employee_by_employee_id(db, employee_id)
    # Stage to disk first so a DB failure never leaves partial final JPEGs, and
    # a re-enroll failure never overwrites the previous enrollment photos.
    try:
        staged_pairs = _stage_enrollment_images(safe_employee_id, images)
    except Exception:
        logger.exception("Failed staging enrollment images for %s", employee_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not persist enrollment images to storage",
        )

    image_paths = [final for _, final in staged_pairs]
    try:
        if existing:
            existing.name = name
            existing.department = department
            existing.image_path = image_paths[0]
            existing.set_embeddings(embeddings)
            existing.is_active = True
            emp = existing
            repo.update_employee(db, emp)
            action = "EMPLOYEE.REENROLL"
        else:
            emp = Employee(
                employee_id=employee_id, name=name, department=department, image_path=image_paths[0]
            )
            emp.set_embeddings(embeddings)
            repo.insert_employee(db, emp)
            action = "EMPLOYEE.ENROLL"

        audit(db, actor, action, employee_id, f"{len(embeddings)} angles enrolled")
    except Exception:
        _unlink_quietly([staged for staged, _ in staged_pairs])
        logger.exception("Enrollment persistence failed for %s", employee_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Enrollment failed while saving employee data; no enrollment files were kept",
        )

    # Recognition uses MongoDB embeddings via the cache -- refresh even if
    # JPEG promotion has not finished yet.
    try:
        if _pipeline_manager:
            _pipeline_manager.embedding_cache.refresh(force=True)
    except Exception:
        logger.exception(
            "Embedding cache refresh failed after enrolling %s; next refresh interval will retry",
            employee_id,
        )

    try:
        _promote_enrollment_images(staged_pairs)
    except Exception:
        logger.exception(
            "Could not finalize enrollment images for %s; embeddings were saved",
            employee_id,
        )
        _unlink_quietly([staged for staged, _ in staged_pairs if os.path.isfile(staged)])

    return EmployeeEnrollResponse(
        success=True,
        employee=EmployeeOut.model_validate(emp),
        message=f"Employee enrolled successfully with {len(embeddings)} face angles.",
    )


@app.delete(f"{API_PREFIX}/employees/{{employee_id}}", dependencies=[Depends(require_api_key)])
def deactivate_employee(employee_id: str, db: Database = Depends(get_db),
                        actor: Optional[User] = Depends(require_admin)):
    """Permanently delete the employee -- not just deactivate them.

    Past events stay in the log (Event.person_id is ON DELETE SET NULL, and
    the recognized name is already baked into each event's notes text), but
    the employee row, their stored embeddings, and their zone/shift schedules
    (CASCADE) are gone. Face matching stops immediately since the embedding
    cache is refreshed right after.
    """
    emp = repo.get_employee_by_employee_id(db, employee_id)
    if not emp:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Employee not found")
    repo.delete_employee(db, emp.id)
    # Remove enrollment photos for this employee (same naming scheme as enroll).
    safe_employee_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in employee_id)
    if safe_employee_id:
        leftovers = []
        try:
            for name in os.listdir(settings.EMPLOYEE_IMAGE_DIR):
                if name.startswith(f"{safe_employee_id}_") and (
                    name.endswith(".jpg") or name.endswith(_ENROLL_STAGE_SUFFIX)
                ):
                    leftovers.append(os.path.join(settings.EMPLOYEE_IMAGE_DIR, name))
        except OSError:
            logger.warning("Could not list enrollment images for cleanup of %s", employee_id)
        _unlink_quietly(leftovers)
    audit(db, actor, "EMPLOYEE.DELETE", employee_id)
    if _pipeline_manager:
        _pipeline_manager.embedding_cache.refresh(force=True)
    return {"success": True, "message": f"Employee {employee_id} permanently removed"}


# ---------------------------------------------------------------------
# Employee schedules / geofence zones
# ---------------------------------------------------------------------

def _schedule_to_out(schedule: EmployeeSchedule, employee: Employee) -> ScheduleOut:
    return ScheduleOut(
        id=schedule.id,
        employee_id=employee.employee_id,
        employee_name=employee.name,
        zone_camera_ids=schedule.zone_camera_id_list(),
        weekdays=schedule.weekday_list(),
        shift_start=schedule.shift_start,
        shift_end=schedule.shift_end,
        lunch_start=schedule.lunch_start,
        lunch_end=schedule.lunch_end,
        grace_minutes=schedule.grace_minutes,
        is_active=schedule.is_active,
    )


@app.get(f"{API_PREFIX}/schedules", response_model=List[ScheduleOut], dependencies=READER)
def list_schedules(db: Database = Depends(get_db),
                   employee_id: Optional[str] = Query(default=None),
                   active_only: bool = Query(default=True)):
    if employee_id:
        employee = repo.get_employee_by_employee_id(db, employee_id)
        if not employee:
            return []
        schedules = repo.list_schedules(db, employee_id_fk=employee.id, active_only=active_only)
        employees_by_id = {employee.id: employee}
    else:
        schedules = repo.list_schedules(db, active_only=active_only)
        employees_by_id = repo.get_employees_by_ids(db, [s.employee_id_fk for s in schedules])

    pairs = [
        (schedule, employees_by_id[schedule.employee_id_fk])
        for schedule in schedules
        if schedule.employee_id_fk in employees_by_id
    ]
    pairs.sort(key=lambda pair: pair[1].name)
    return [_schedule_to_out(schedule, employee) for schedule, employee in pairs]


@app.post(f"{API_PREFIX}/schedules", response_model=ScheduleOut,
          status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_api_key)])
def create_schedule(payload: ScheduleCreate, db: Database = Depends(get_db),
                    actor: Optional[User] = Depends(require_admin)):
    """Assign an employee a shift and the cameras that define their zone."""
    employee = repo.get_employee_by_employee_id(db, payload.employee_id)
    if not employee:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Employee not found")

    known_cameras = repo.list_camera_ids(db)
    unknown = [c for c in payload.zone_camera_ids if c not in known_cameras]
    if unknown:
        # Catching the typo here beats silently creating a zone that can never
        # be satisfied, which would alert "missing from zone" forever.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown camera id(s): {', '.join(unknown)}",
        )

    schedule = EmployeeSchedule(
        employee_id_fk=employee.id,
        zone_camera_ids=json.dumps(payload.zone_camera_ids),
        weekdays=",".join(str(d) for d in payload.weekdays),
        shift_start=payload.shift_start,
        shift_end=payload.shift_end,
        lunch_start=payload.lunch_start,
        lunch_end=payload.lunch_end,
        grace_minutes=payload.grace_minutes,
        is_active=payload.is_active,
    )
    repo.insert_schedule(db, schedule)
    audit(
        db, actor, "SCHEDULE.CREATE", payload.employee_id,
        f"{payload.shift_start}-{payload.shift_end} zones={','.join(payload.zone_camera_ids)}",
    )
    return _schedule_to_out(schedule, employee)


@app.put(f"{API_PREFIX}/schedules/{{schedule_id}}", response_model=ScheduleOut,
         dependencies=[Depends(require_api_key)])
def update_schedule(schedule_id: int, payload: ScheduleCreate, db: Database = Depends(get_db),
                    actor: Optional[User] = Depends(require_admin)):
    schedule = repo.get_schedule_by_id(db, schedule_id)
    if not schedule:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")
    employee = repo.get_employee_by_employee_id(db, payload.employee_id)
    if not employee:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Employee not found")

    known_cameras = repo.list_camera_ids(db)
    unknown = [c for c in payload.zone_camera_ids if c not in known_cameras]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown camera id(s): {', '.join(unknown)}",
        )

    schedule.employee_id_fk = employee.id
    schedule.zone_camera_ids = json.dumps(payload.zone_camera_ids)
    schedule.weekdays = ",".join(str(d) for d in payload.weekdays)
    schedule.shift_start = payload.shift_start
    schedule.shift_end = payload.shift_end
    schedule.lunch_start = payload.lunch_start
    schedule.lunch_end = payload.lunch_end
    schedule.grace_minutes = payload.grace_minutes
    schedule.is_active = payload.is_active
    repo.update_schedule(db, schedule)

    audit(db, actor, "SCHEDULE.UPDATE", payload.employee_id, f"schedule_id={schedule_id}")
    return _schedule_to_out(schedule, employee)


@app.delete(f"{API_PREFIX}/schedules/{{schedule_id}}", dependencies=[Depends(require_api_key)])
def delete_schedule(schedule_id: int, db: Database = Depends(get_db),
                    actor: Optional[User] = Depends(require_admin)):
    schedule = repo.get_schedule_by_id(db, schedule_id)
    if not schedule:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Schedule not found")
    repo.delete_schedule(db, schedule_id)
    audit(db, actor, "SCHEDULE.DELETE", str(schedule_id))
    return {"success": True, "message": f"Schedule {schedule_id} removed"}


# ---------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------

def _endpoint_from_payload(payload) -> StreamEndpoint:
    """Translate a camera payload into a credential-free StreamEndpoint.

    A pasted URL that still embeds a password is rejected rather than stored:
    accepting it would put the secret back into the database and into every
    subsequent API response.
    """
    credential_ref = (payload.credential_ref or "").strip()
    try:
        if payload.stream_host:
            host = payload.stream_host.strip()
            if host.lower() == WEBCAM_HOST:
                device_index = (
                    payload.stream_port if payload.stream_port is not None else 0
                )
                if device_index < 0:
                    raise ValueError("Webcam device index must be >= 0")
                return StreamEndpoint(
                    host=WEBCAM_HOST,
                    port=device_index,
                    path="",
                    credential_ref="",
                )
            endpoint = StreamEndpoint(
                host=host,
                port=payload.stream_port or settings.RTSP_DEFAULT_PORT,
                path=payload.stream_path or settings.RTSP_DEFAULT_PATH,
                credential_ref=credential_ref,
            )
            # Force validation of host/port/path now, not at first connect.
            endpoint.redacted_url()
            return endpoint

        from camera_config import credentials_from_url

        if credentials_from_url(payload.rtsp_url) is not None and not credential_ref:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "The stream URL contains a password. Register the credentials in "
                    "VG_RTSP_CREDENTIALS and supply credential_ref instead; passwords "
                    "are not stored in the database."
                ),
            )
        parsed = parse_rtsp_url(payload.rtsp_url)
        return StreamEndpoint(
            host=parsed.host, port=parsed.port, path=parsed.path, credential_ref=credential_ref
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


def _validate_credential_ref(endpoint: StreamEndpoint) -> None:
    if endpoint.credential_ref and settings.credential(endpoint.credential_ref) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"No RTSP credential is registered under ref '{endpoint.credential_ref}'. "
                "Add it to VG_RTSP_CREDENTIALS and restart before using it."
            ),
        )


@app.get(f"{API_PREFIX}/cameras", response_model=List[CameraOut], dependencies=READER)
def list_cameras(db: Database = Depends(get_db)):
    cameras = repo.list_cameras(db)
    # Belt and braces: redact on the way out even if a legacy row still holds
    # an inline password that the migration could not replace yet.
    for camera in cameras:
        camera.rtsp_url = redact_rtsp_url(camera.rtsp_url)
    return cameras


@app.post(f"{API_PREFIX}/cameras", response_model=CameraOut,
          status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_api_key)])
def add_camera(payload: CameraCreate, db: Database = Depends(get_db),
               actor: Optional[User] = Depends(require_admin),
               verify: bool = Query(default=False,
                                    description="TCP-probe the camera before saving")):
    existing = repo.get_camera_by_camera_id(db, payload.camera_id)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera with this camera_id already exists",
        )

    endpoint = _endpoint_from_payload(payload)
    _validate_credential_ref(endpoint)
    if verify and not endpoint.is_reachable():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Camera did not answer on {endpoint.host}:{endpoint.port}",
        )

    cam = Camera(
        camera_id=payload.camera_id,
        location=payload.location,
        rtsp_url=endpoint.redacted_url(),
        stream_host=endpoint.host,
        stream_port=endpoint.port,
        stream_path=endpoint.path,
        credential_ref=endpoint.credential_ref or None,
        status=CameraStatus.OFFLINE,
    )
    repo.insert_camera(db, cam)
    audit(db, actor, "CAMERA.CREATE", payload.camera_id, f"{endpoint.host}:{endpoint.port}")

    # Start the worker only after the row is committed -- the worker resolves
    # its URL by reading that row back.
    if _pipeline_manager:
        _pipeline_manager.add_camera(cam.camera_id, cam.rtsp_url)
    return cam


@app.put(f"{API_PREFIX}/cameras/{{camera_id}}", response_model=CameraOut,
         dependencies=[Depends(require_api_key)])
def update_camera(camera_id: str, payload: CameraUpdate, db: Database = Depends(get_db),
                  actor: Optional[User] = Depends(require_admin)):
    cam = repo.get_camera_by_camera_id(db, camera_id)
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")

    endpoint = _endpoint_from_payload(payload)
    _validate_credential_ref(endpoint)

    cam.location = payload.location
    cam.rtsp_url = endpoint.redacted_url()
    cam.stream_host = endpoint.host
    cam.stream_port = endpoint.port
    cam.stream_path = endpoint.path
    cam.credential_ref = endpoint.credential_ref or None
    cam.status = CameraStatus.RECONNECTING
    cam.last_error = None
    repo.update_camera(db, cam)
    audit(db, actor, "CAMERA.UPDATE", camera_id, f"{endpoint.host}:{endpoint.port}")

    if _pipeline_manager:
        _pipeline_manager.restart_camera(camera_id, cam.rtsp_url)
    return cam


@app.delete(f"{API_PREFIX}/cameras/{{camera_id}}", dependencies=[Depends(require_api_key)])
def remove_camera(camera_id: str, db: Database = Depends(get_db),
                  actor: Optional[User] = Depends(require_admin)):
    """Stop the camera's worker and permanently delete it.

    Past events stay in the log (Event.camera_id_fk is ON DELETE SET NULL --
    the plain camera_id string on each event is untouched), but the camera
    row itself, and its worker, are gone. If this camera_id is also listed in
    VG_DEFAULT_CAMERAS, it will be recreated on the next restart -- that env
    var is the source of truth for bootstrap cameras, so remove it there too
    for a camera to stay gone across restarts.
    """
    cam = repo.get_camera_by_camera_id(db, camera_id)
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")
    if _pipeline_manager:
        _pipeline_manager.remove_camera(camera_id)
    repo.delete_camera(db, cam.id)
    audit(db, actor, "CAMERA.DELETE", camera_id)
    return {"success": True, "message": f"Camera {camera_id} removed"}


# ---------------------------------------------------------------------
# System health & logs
# ---------------------------------------------------------------------

@app.get(f"{API_PREFIX}/system/health", response_model=SystemHealthOut, dependencies=READER)
def system_health(db: Database = Depends(get_db)):
    database_ok = repo.ping(db)  # lightweight liveness probe

    cameras = repo.list_cameras(db)
    cameras_total = len(cameras)
    cameras_online = sum(1 for c in cameras if c.status == CameraStatus.ONLINE)

    from scheduler import _scheduler
    scheduler_running = bool(_scheduler and _scheduler.running)
    scheduled_jobs = [job.id for job in _scheduler.get_jobs()] if _scheduler else []

    recent_logs = repo.list_recent_logs(db, limit=50)

    dispatcher = get_dispatcher()
    face_angles = (
        _pipeline_manager.embedding_cache.size() if _pipeline_manager else 0
    )

    return SystemHealthOut(
        status="ok" if database_ok else "degraded",
        uptime_seconds=round(time.time() - _APP_START_TIME, 1),
        database_ok=database_ok,
        cameras_online=cameras_online,
        cameras_total=cameras_total,
        pipeline_running=_pipeline_manager is not None,
        scheduler_running=scheduler_running,
        scheduled_jobs=scheduled_jobs,
        recent_logs=[SystemLogOut.model_validate(l) for l in recent_logs],
        alert_queue_pending=dispatcher.pending(),
        alert_stats=dispatcher.stats.snapshot(),
        enrolled_face_angles=face_angles,
        geofence_enabled=settings.GEOFENCE_ENABLED,
        security_warnings=settings.security_warnings(),
    )


@app.get(f"{API_PREFIX}/system/logs", response_model=List[SystemLogOut], dependencies=READER)
def get_system_logs(
    db: Database = Depends(get_db),
    level: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
):
    return repo.list_recent_logs(db, limit=limit, level=level.upper() if level else None)


# ---------------------------------------------------------------------
# Static views
# ---------------------------------------------------------------------

@app.get("/login", include_in_schema=False)
def login_page():
    """Operator sign-in page. Unauthenticated by design."""
    return FileResponse(os.path.join(STATIC_DIR, "login.html"))


@app.get("/", tags=["root"])
def root():
    """Serve the operator dashboard; the REST API remains under /api/v1."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
