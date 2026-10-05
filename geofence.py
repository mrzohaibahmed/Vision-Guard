"""
geofence.py
-----------
Schedule-aware zone policy for CPBM VisionGuard.

Three rules:

  1. UNAUTHORIZED_ZONE (HIGH) -- on shift
     The employee is recognised on a camera that is not in their assigned
     zone while they are on shift. Evaluated in-line, per recognition.

  2. EMPLOYEE_OUT_OF_HOURS_ZONE (HIGH) -- off shift
     The employee is recognised outside their duty hours, on a camera that
     is not one of their assigned zone cameras from ANY of their schedules
     (their own post stays exempt -- working late there is not a
     violation). Evaluated in-line, per recognition.

  3. EMPLOYEE_MISSING_FROM_ZONE (STANDARD) -- on shift
     The employee is on shift (past the arrival grace period, not at lunch)
     but has not been seen on any assigned camera for
     GEOFENCE_ABSENCE_GRACE_MINUTES. Evaluated by a periodic sweep, because
     absence is the absence of an event and nothing triggers it.

  4. CAMERA_OFFLINE (HIGH) -- any time
     A camera assigned to at least one active schedule's zone is disconnected
     (RECONNECTING/OFFLINE, not intentionally DISABLED). Raised immediately,
     then repeated every CAMERA_OFFLINE_ALERT_INTERVAL_MINUTES while it stays
     down and unacknowledged. An admin acknowledging the alert (marking it
     REVIEWED) silences repeats for that outage; a fresh disconnect after the
     camera reconnects always alerts again regardless of a prior
     acknowledgement, since `Camera.last_heartbeat` -- bumped only when the
     camera is confirmed ONLINE -- marks where the current outage began.
     Evaluated by the same periodic sweep as Rule 3.

Time handling: shift times are wall-clock strings in `settings.TIMEZONE`;
event timestamps are naive UTC (matching the rest of the codebase). Every
comparison converts UTC -> local once, at the boundary, so shifts behave
correctly across a daylight-saving change and overnight shifts (22:00-06:00)
work without special-casing at the call sites.

Alert suppression is database-backed rather than in-memory: "have we already
raised this violation recently?" is answered by querying prior events, so a
process restart does not re-alert on an ongoing situation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import List, Optional, Sequence

from pymongo.database import Database

import repositories as repo
from config import settings
from database import session_scope
from logging_utils import db_log, get_logger
from models import Camera, CameraStatus, Employee, EmployeeSchedule, EventStatus, EventType
from notifier import severity_prefix

logger = get_logger("geofence")

try:  # Python 3.9+
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - only on very old interpreters
    ZoneInfo = None  # type: ignore[assignment]


# ---------------------------------------------------------------------
# Time helpers (pure -- no DB, no config side effects)
# ---------------------------------------------------------------------

def local_zone():
    """The configured wall-clock zone, falling back to UTC if it is unknown."""
    if ZoneInfo is None:
        return timezone.utc
    try:
        return ZoneInfo(settings.TIMEZONE)
    except Exception:  # noqa: BLE001 - an unknown tz name must not break policy
        logger.warning("Unknown TIMEZONE %r; falling back to UTC", settings.TIMEZONE)
        return timezone.utc


def to_local(utc_naive: datetime) -> datetime:
    """Convert a naive-UTC timestamp (as stored on events) to local wall time."""
    if utc_naive.tzinfo is None:
        utc_naive = utc_naive.replace(tzinfo=timezone.utc)
    return utc_naive.astimezone(local_zone())


def to_utc_naive(local_dt: datetime) -> datetime:
    """Convert a zone-aware local datetime back to the naive-UTC storage form."""
    if local_dt.tzinfo is None:
        return local_dt
    return local_dt.astimezone(timezone.utc).replace(tzinfo=None)


def parse_hhmm(value: Optional[str]) -> Optional[time]:
    """Parse 'HH:MM'. Returns None for blank/invalid input rather than raising,
    so one malformed schedule row cannot break the sweep for everyone else."""
    if not value:
        return None
    try:
        hour, minute = value.strip().split(":")
        return time(hour=int(hour), minute=int(minute))
    except (ValueError, AttributeError):
        logger.warning("Ignoring malformed shift time %r", value)
        return None


@dataclass(frozen=True)
class ShiftOccurrence:
    """One concrete run of a recurring schedule, in local time."""

    schedule_id: Optional[int]
    start: datetime          # local, zone-aware
    end: datetime            # local, zone-aware
    lunch_start: Optional[datetime] = None
    lunch_end: Optional[datetime] = None

    @property
    def key(self) -> str:
        """Stable identity for this occurrence -- used to scope alerts to one shift."""
        return f"{self.schedule_id}:{self.start.date().isoformat()}"

    def contains(self, moment: datetime) -> bool:
        return self.start <= moment < self.end

    def is_lunch(self, moment: datetime) -> bool:
        if self.lunch_start is None or self.lunch_end is None:
            return False
        return self.lunch_start <= moment < self.lunch_end

    def minutes_since_start(self, moment: datetime) -> float:
        return (moment - self.start).total_seconds() / 60.0


def _build_occurrence(schedule: EmployeeSchedule, start_date: date,
                      zone) -> Optional[ShiftOccurrence]:
    start_time = parse_hhmm(schedule.shift_start)
    end_time = parse_hhmm(schedule.shift_end)
    if start_time is None or end_time is None:
        return None

    start = datetime.combine(start_date, start_time, tzinfo=zone)
    end = datetime.combine(start_date, end_time, tzinfo=zone)
    if end <= start:
        end += timedelta(days=1)  # overnight shift, e.g. 22:00 -> 06:00

    lunch_start = lunch_end = None
    raw_lunch_start = parse_hhmm(schedule.lunch_start)
    raw_lunch_end = parse_hhmm(schedule.lunch_end)
    if raw_lunch_start is not None and raw_lunch_end is not None:
        lunch_start = datetime.combine(start_date, raw_lunch_start, tzinfo=zone)
        if lunch_start < start:
            lunch_start += timedelta(days=1)  # lunch falls after midnight
        lunch_end = datetime.combine(start_date, raw_lunch_end, tzinfo=zone)
        if lunch_end <= lunch_start:
            lunch_end += timedelta(days=1)
        if lunch_start >= end:  # lunch outside the shift: ignore it
            lunch_start = lunch_end = None

    return ShiftOccurrence(
        schedule_id=schedule.id,
        start=start,
        end=end,
        lunch_start=lunch_start,
        lunch_end=lunch_end,
    )


def active_occurrence(schedule: EmployeeSchedule,
                      moment_local: datetime) -> Optional[ShiftOccurrence]:
    """The shift run covering `moment_local`, or None if off shift.

    Yesterday's start date is also considered so an overnight shift that began
    before midnight is still recognised as active at 02:00.
    """
    if not schedule.is_active:
        return None
    weekdays = schedule.weekday_list()
    if not weekdays:
        return None
    zone = moment_local.tzinfo or local_zone()

    for offset in (0, 1):
        start_date = moment_local.date() - timedelta(days=offset)
        if start_date.weekday() not in weekdays:
            continue
        occurrence = _build_occurrence(schedule, start_date, zone)
        if occurrence is not None and occurrence.contains(moment_local):
            return occurrence
    return None


def is_on_shift(schedule: EmployeeSchedule, moment_utc: datetime) -> bool:
    """True when the employee is inside their shift and not at lunch."""
    occurrence = active_occurrence(schedule, to_local(moment_utc))
    if occurrence is None:
        return False
    return not occurrence.is_lunch(to_local(moment_utc))


def is_zone_authorized(schedule: EmployeeSchedule, camera_id: str) -> bool:
    """True when `camera_id` is one of the schedule's assigned zone cameras.

    A schedule with an empty camera list authorises nothing on its own; the
    caller treats "no zone configured" as "no policy", handled upstream.
    """
    return camera_id in set(schedule.zone_camera_id_list())


# ---------------------------------------------------------------------
# Database-backed helpers
# ---------------------------------------------------------------------

def active_schedules_for(db: Database, employee_id: int) -> List[EmployeeSchedule]:
    return repo.list_schedules(db, employee_id_fk=employee_id, active_only=True)


def recently_alerted(db: Database, employee_id: int, event_type: EventType,
                     within_seconds: int, since: Optional[datetime] = None) -> bool:
    """Has this violation already been raised for this employee recently?

    DB-backed so suppression survives a restart. `since` additionally scopes
    the check to the current shift, so a new shift always alerts afresh.
    """
    if within_seconds <= 0:
        return False
    cutoff = datetime.utcnow() - timedelta(seconds=within_seconds)
    if since is not None and since > cutoff:
        cutoff = since
    return repo.exists_recent_event(db, employee_id, event_type, cutoff)


def last_seen_in_zone(db: Database, employee_id: int, camera_ids: Sequence[str],
                      since_utc: datetime) -> Optional[datetime]:
    """Timestamp of the employee's most recent recognition on an assigned camera."""
    return repo.latest_event_timestamp(
        db, employee_id, EventType.EMPLOYEE_RECOGNIZED, camera_ids, since_utc
    )


def _record_violation(db: Database, employee: Employee, camera_id: str,
                      event_type: EventType, notes: str,
                      timestamp: Optional[datetime] = None) -> int:
    """Insert a violation event and return its id."""
    from models import Event

    camera = repo.get_camera_by_camera_id(db, camera_id)
    event = Event(
        timestamp=timestamp or datetime.utcnow(),
        camera_id=camera_id,
        camera_id_fk=camera.id if camera else None,
        event_type=event_type,
        person_id=employee.id,
        status=EventStatus.NEW,
        notes=notes[:4000],
    )
    repo.insert_event(db, event)
    return event.id


# ---------------------------------------------------------------------
# Rules 1 & 2: zone violations (evaluated per recognition)
# ---------------------------------------------------------------------

def evaluate_recognition(employee_id: int, camera_id: str,
                         moment_utc: Optional[datetime] = None) -> Optional[int]:
    """Check a recognition against the employee's zone policy.

    Called from the camera worker right after an EMPLOYEE_RECOGNIZED event.
    Branches on whether the employee is currently on shift: on shift runs
    Rule 1 (wrong camera within the zone policy); off shift runs Rule 2
    (recognised away from every assigned camera outside duty hours).
    Returns the id of the violation event if one was raised, else None.
    Never raises -- a policy error must not disturb frame processing.
    """
    if not settings.GEOFENCE_ENABLED:
        return None
    moment_utc = moment_utc or datetime.utcnow()

    try:
        with session_scope() as db:
            schedules = active_schedules_for(db, employee_id)
            if not schedules:
                return None  # no policy configured for this employee

            on_shift = [s for s in schedules if is_on_shift(s, moment_utc)]
            if on_shift:
                outcome = _evaluate_on_shift_zone(db, employee_id, camera_id, on_shift, moment_utc)
            else:
                outcome = _evaluate_off_shift_zone(db, employee_id, camera_id, schedules, moment_utc)
            if outcome is None:
                return None
            event_id, subject, notes, log_message = outcome
    except Exception:
        logger.exception(
            "Geofence evaluation failed for employee %s on %s", employee_id, camera_id
        )
        return None

    logger.warning("%s (event_id=%s)", log_message, event_id)
    db_log("WARNING", log_message, "geofence")
    _dispatch_violation_alert(event_id, subject=subject, summary=notes)
    return event_id


def _evaluate_on_shift_zone(db: Database, employee_id: int, camera_id: str,
                            on_shift: List[EmployeeSchedule], moment_utc: datetime):
    """Rule 1 (HIGH): recognised on a camera outside the zone while on shift."""
    # Authorised if ANY active schedule covers this camera -- an employee
    # with two concurrent zone assignments is legitimately in either.
    if any(is_zone_authorized(s, camera_id) for s in on_shift):
        return None

    authorized = sorted({c for s in on_shift for c in s.zone_camera_id_list()})
    if not authorized:
        return None  # schedule exists but assigns no zone: nothing to enforce

    employee = repo.get_employee_by_id(db, employee_id)
    if employee is None:
        return None

    occurrence = active_occurrence(on_shift[0], to_local(moment_utc))
    shift_start_utc = to_utc_naive(occurrence.start) if occurrence else None
    if recently_alerted(
        db, employee_id, EventType.UNAUTHORIZED_ZONE,
        settings.GEOFENCE_UNAUTHORIZED_DEDUP_SECONDS, shift_start_utc,
    ):
        return None

    notes = (
        f"{employee.name} ({employee.employee_id}) was recognised on {camera_id}, "
        f"which is outside their assigned zone during an active shift. "
        f"Assigned cameras: {', '.join(authorized)}."
    )
    event_id = _record_violation(
        db, employee, camera_id, EventType.UNAUTHORIZED_ZONE, notes, moment_utc
    )
    subject = (
        f"{severity_prefix(EventType.UNAUTHORIZED_ZONE.value)} "
        f"[CPBM VisionGuard] Unauthorized zone - {employee.name} @ {camera_id}"
    )
    log_message = f"Unauthorized zone entry by {employee.name} on {camera_id}"
    return event_id, subject, notes, log_message


def _evaluate_off_shift_zone(db: Database, employee_id: int, camera_id: str,
                             schedules: List[EmployeeSchedule], moment_utc: datetime):
    """Rule 2 (HIGH): recognised outside duty hours, away from every camera
    assigned to them by any of their schedules. Their own assigned camera(s)
    stay exempt -- being seen at their own post outside the shift window
    (working late, an early arrival) is not itself a violation.
    """
    zone_cameras = sorted({c for s in schedules for c in s.zone_camera_id_list()})
    if not zone_cameras or camera_id in zone_cameras:
        return None  # no zone policy to enforce, or they're at their own post

    employee = repo.get_employee_by_id(db, employee_id)
    if employee is None:
        return None

    if recently_alerted(
        db, employee_id, EventType.EMPLOYEE_OUT_OF_HOURS_ZONE,
        settings.GEOFENCE_OFF_HOURS_DEDUP_SECONDS,
    ):
        return None

    notes = (
        f"{employee.name} ({employee.employee_id}) was recognised on {camera_id} outside "
        f"their duty hours, away from their assigned camera(s): {', '.join(zone_cameras)}."
    )
    event_id = _record_violation(
        db, employee, camera_id, EventType.EMPLOYEE_OUT_OF_HOURS_ZONE, notes, moment_utc
    )
    subject = (
        f"{severity_prefix(EventType.EMPLOYEE_OUT_OF_HOURS_ZONE.value)} "
        f"[CPBM VisionGuard] Off-hours zone violation - {employee.name} @ {camera_id}"
    )
    log_message = f"Off-hours zone violation by {employee.name} on {camera_id}"
    return event_id, subject, notes, log_message


# ---------------------------------------------------------------------
# Rule 2: missing from assigned zone (periodic sweep)
# ---------------------------------------------------------------------

def sweep_absences(moment_utc: Optional[datetime] = None) -> List[int]:
    """Flag on-shift employees who have not appeared in their assigned zone.

    Runs on the scheduler. Returns the ids of any violation events raised.
    Never raises: a failure is logged and the next sweep tries again.
    """
    if not settings.GEOFENCE_ENABLED:
        return []
    moment_utc = moment_utc or datetime.utcnow()
    raised: List[int] = []
    pending_alerts = []

    try:
        with session_scope() as db:
            schedules = repo.list_schedules(db, active_only=True)
            for schedule in schedules:
                outcome = _evaluate_absence(db, schedule, moment_utc)
                if outcome is not None:
                    event_id, subject, summary = outcome
                    raised.append(event_id)
                    pending_alerts.append((event_id, subject, summary))
    except Exception:
        logger.exception("Geofence absence sweep failed")
        return raised

    # Dispatch outside the session so SMTP/HTTP latency never holds a DB
    # connection (the dispatcher is async anyway, but the event must be
    # committed before a worker tries to read it).
    for event_id, subject, summary in pending_alerts:
        _dispatch_violation_alert(event_id, subject, summary)
    if raised:
        logger.info("Geofence sweep raised %d absence violation(s)", len(raised))
    return raised


def _evaluate_absence(db: Database, schedule: EmployeeSchedule, moment_utc: datetime):
    """Absence check for one schedule. Returns (event_id, subject, summary) or None."""
    moment_local = to_local(moment_utc)
    occurrence = active_occurrence(schedule, moment_local)
    if occurrence is None or occurrence.is_lunch(moment_local):
        return None

    # Give them time to arrive and be seen before flagging anything.
    warmup = max(schedule.grace_minutes, settings.GEOFENCE_ABSENCE_GRACE_MINUTES)
    if occurrence.minutes_since_start(moment_local) < warmup:
        return None

    zone_cameras = schedule.zone_camera_id_list()
    if not zone_cameras:
        return None

    employee = repo.get_employee_by_id(db, schedule.employee_id_fk)
    if employee is None or not employee.is_active:
        return None

    shift_start_utc = to_utc_naive(occurrence.start)
    if recently_alerted(
        db, employee.id, EventType.EMPLOYEE_MISSING_FROM_ZONE,
        settings.GEOFENCE_ABSENCE_DEDUP_SECONDS, shift_start_utc,
    ):
        return None

    last_seen = last_seen_in_zone(db, employee.id, zone_cameras, shift_start_utc)
    absence_cutoff = moment_utc - timedelta(minutes=settings.GEOFENCE_ABSENCE_GRACE_MINUTES)
    if last_seen is not None and last_seen >= absence_cutoff:
        return None  # seen recently enough

    if last_seen is None:
        seen_text = "not seen at all during this shift"
    else:
        minutes = int((moment_utc - last_seen).total_seconds() // 60)
        seen_text = f"last seen {minutes} minute(s) ago"

    notes = (
        f"{employee.name} ({employee.employee_id}) is on shift "
        f"({schedule.shift_start}-{schedule.shift_end}) but is {seen_text} on their "
        f"assigned cameras: {', '.join(zone_cameras)}."
    )
    event_id = _record_violation(
        db, employee, zone_cameras[0], EventType.EMPLOYEE_MISSING_FROM_ZONE, notes, moment_utc
    )
    logger.warning(
        "Employee missing from zone: %s (event_id=%s)", employee.name, event_id
    )
    db_log(
        "WARNING", f"{employee.name} missing from assigned zone during shift", "geofence"
    )
    subject = (
        f"{severity_prefix(EventType.EMPLOYEE_MISSING_FROM_ZONE.value)} "
        f"[CPBM VisionGuard] Missing from zone - {employee.name}"
    )
    return event_id, subject, notes


# ---------------------------------------------------------------------
# Rule 4: zoned camera disconnected (periodic sweep)
# ---------------------------------------------------------------------

def zoned_camera_ids(db: Database) -> set:
    """Every camera id assigned to at least one active schedule's zone."""
    return {
        camera_id
        for schedule in repo.list_schedules(db, active_only=True)
        for camera_id in schedule.zone_camera_id_list()
    }


def sweep_camera_health(moment_utc: Optional[datetime] = None) -> List[int]:
    """Flag zoned cameras that are disconnected. Runs on the scheduler
    alongside the absence sweep. Returns the ids of any violation events
    raised. Never raises: a failure is logged and the next sweep tries again.
    """
    if not settings.GEOFENCE_ENABLED:
        return []
    moment_utc = moment_utc or datetime.utcnow()
    raised: List[int] = []
    pending_alerts = []

    try:
        with session_scope() as db:
            zoned = zoned_camera_ids(db)
            if zoned:
                for camera in repo.list_cameras(db):
                    if camera.camera_id not in zoned:
                        continue
                    if camera.status not in (CameraStatus.OFFLINE, CameraStatus.RECONNECTING):
                        continue
                    outcome = _evaluate_camera_offline(db, camera, moment_utc)
                    if outcome is not None:
                        event_id, subject, summary = outcome
                        raised.append(event_id)
                        pending_alerts.append((event_id, subject, summary))
    except Exception:
        logger.exception("Camera health sweep failed")
        return raised

    for event_id, subject, summary in pending_alerts:
        _dispatch_violation_alert(event_id, subject, summary)
    if raised:
        logger.info("Camera health sweep raised %d violation(s)", len(raised))
    return raised


def _evaluate_camera_offline(db: Database, camera: Camera, moment_utc: datetime):
    """Offline check for one camera. Returns (event_id, subject, summary) or None."""
    # Only events since the camera was last confirmed alive belong to the
    # current outage -- an older, already-reviewed event from a past outage
    # must never suppress alerting on a brand new one.
    existing = repo.list_events(
        db, event_type=EventType.CAMERA_OFFLINE, camera_id=camera.camera_id,
        ts_gte=camera.last_heartbeat, limit=1,
    )
    latest = existing[0] if existing else None

    if latest is not None:
        if latest.status == EventStatus.REVIEWED:
            return None  # acknowledged; stay quiet until this outage ends
        age_minutes = (moment_utc - latest.timestamp).total_seconds() / 60.0
        if age_minutes < settings.CAMERA_OFFLINE_ALERT_INTERVAL_MINUTES:
            return None  # too soon to repeat

    is_repeat = latest is not None
    notes = (
        f"Camera {camera.camera_id} ({camera.location or 'no location set'}) is "
        f"disconnected and is assigned to at least one employee's monitoring zone."
        + (
            f" It has now been unreachable for over "
            f"{settings.CAMERA_OFFLINE_ALERT_INTERVAL_MINUTES} minutes and remains unresolved."
            if is_repeat else ""
        )
    )
    event_id = _record_camera_offline(db, camera, notes, moment_utc)
    logger.warning("Camera offline in an assigned zone: %s (event_id=%s)", camera.camera_id, event_id)
    db_log("WARNING", f"Camera {camera.camera_id} offline in an assigned zone", "geofence")
    subject = (
        f"{severity_prefix(EventType.CAMERA_OFFLINE.value)} "
        f"[CPBM VisionGuard] Camera offline - {camera.camera_id}"
    )
    return event_id, subject, notes


def _record_camera_offline(db: Database, camera: Camera, notes: str, timestamp: datetime) -> int:
    """Insert a CAMERA_OFFLINE violation event and return its id."""
    from models import Event

    event = Event(
        timestamp=timestamp,
        camera_id=camera.camera_id,
        camera_id_fk=camera.id,
        event_type=EventType.CAMERA_OFFLINE,
        person_id=None,
        status=EventStatus.NEW,
        notes=notes[:4000],
    )
    repo.insert_event(db, event)
    return event.id


def _dispatch_violation_alert(event_id: int, subject: str, summary: str) -> None:
    """Hand a violation to the async dispatcher; never blocks, never raises."""
    try:
        from alerts import dispatch_event_alert

        dispatch_event_alert(event_id, subject, summary)
    except Exception:
        logger.exception("Failed to dispatch geofence alert for event %s", event_id)
