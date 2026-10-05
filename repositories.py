"""
repositories.py
----------------
Thin data-access layer over the MongoDB collections, replacing the former
SQLAlchemy `db.query(...)` call sites throughout the app. Every function
takes the shared `db` (pymongo `Database`) handle as its first argument --
the same handle `database.get_db()`/`session_scope()` yield -- so call sites
read close to the ORM code they replace: `repositories.get_event_by_id(db, id)`
where it used to be `db.query(Event).filter(Event.id == id).first()`.

IDs are integers, assigned by `next_id()` (a counters collection emulating
SQL autoincrement) rather than Mongo's default ObjectId, so every existing
API path, path param, and FK field keeps working unchanged.

Cascade semantics that used to be declared on the ORM relationships
(`ondelete="CASCADE"` / `"SET NULL"`) are implemented explicitly here:
  - deleting an Employee cascade-deletes their schedules and nulls
    `person_id` on their events
  - deleting a Camera nulls `camera_id_fk` on its events
  - deleting a batch of Events cascade-deletes their alerts
Each of these spans more than one collection, so it runs inside a short
Mongo transaction (requires the single-node replica set called for in the
migration plan).
"""

from __future__ import annotations

import datetime as dt
import enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pymongo import ReturnDocument
from pymongo.database import Database
from pymongo.errors import PyMongoError

from models import (
    Alert,
    AlertChannel,
    AuditLog,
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


def _value(v):
    return v.value if isinstance(v, enum.Enum) else v


# ---------------------------------------------------------------------
# counters (autoincrement emulation)
# ---------------------------------------------------------------------

def next_id(db: Database, name: str) -> int:
    doc = db.counters.find_one_and_update(
        {"_id": name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return doc["seq"]


# ---------------------------------------------------------------------
# users
# ---------------------------------------------------------------------

def insert_user(db: Database, user: User) -> User:
    user.id = next_id(db, "users")
    db.users.insert_one(user.to_doc())
    return user


def get_user_by_id(db: Database, user_id: int) -> Optional[User]:
    return User.from_doc(db.users.find_one({"_id": user_id}))


def get_active_user_by_id(db: Database, user_id: int) -> Optional[User]:
    return User.from_doc(db.users.find_one({"_id": user_id, "is_active": True}))


def get_user_by_username(db: Database, username: str) -> Optional[User]:
    return User.from_doc(db.users.find_one({"username": username}))


def get_active_user_by_username(db: Database, username: str) -> Optional[User]:
    return User.from_doc(db.users.find_one({"username": username, "is_active": True}))


def list_users(db: Database) -> List[User]:
    return [User.from_doc(d) for d in db.users.find().sort("username", 1)]


def update_user_fields(db: Database, user_id: int, fields: dict) -> None:
    """Partial update -- only the given fields are touched."""
    normalized = {k: _value(v) for k, v in fields.items()}
    db.users.update_one({"_id": user_id}, {"$set": normalized})


def count_active_admins(db: Database, excluding_id: Optional[int] = None) -> int:
    query: dict = {"role": UserRole.ADMIN.value, "is_active": True}
    if excluding_id is not None:
        query["_id"] = {"$ne": excluding_id}
    return db.users.count_documents(query)


# ---------------------------------------------------------------------
# audit_logs
# ---------------------------------------------------------------------

def insert_audit_log(db: Database, entry: AuditLog) -> AuditLog:
    entry.id = next_id(db, "audit_logs")
    db.audit_logs.insert_one(entry.to_doc())
    return entry


# ---------------------------------------------------------------------
# employees
# ---------------------------------------------------------------------

def insert_employee(db: Database, employee: Employee) -> Employee:
    employee.id = next_id(db, "employees")
    db.employees.insert_one(employee.to_doc())
    return employee


def get_employee_by_id(db: Database, employee_pk: int) -> Optional[Employee]:
    return Employee.from_doc(db.employees.find_one({"_id": employee_pk}))


def get_employee_by_employee_id(db: Database, employee_id: str) -> Optional[Employee]:
    return Employee.from_doc(db.employees.find_one({"employee_id": employee_id}))


def get_employees_by_ids(db: Database, ids: Iterable[Optional[int]]) -> Dict[int, Employee]:
    """Batch lookup for the person names attached to a page of events."""
    unique_ids = {i for i in ids if i is not None}
    if not unique_ids:
        return {}
    docs = db.employees.find({"_id": {"$in": list(unique_ids)}})
    return {d["_id"]: Employee.from_doc(d) for d in docs}


def list_employees(db: Database, active_only: bool = True) -> List[Employee]:
    query = {"is_active": True} if active_only else {}
    return [Employee.from_doc(d) for d in db.employees.find(query).sort("name", 1)]


def list_active_employees_with_embeddings(db: Database) -> List[Employee]:
    query = {"is_active": True, "face_embedding": {"$ne": None}}
    return [Employee.from_doc(d) for d in db.employees.find(query)]


def count_active_employees(db: Database) -> int:
    return db.employees.count_documents({"is_active": True})


def update_employee(db: Database, employee: Employee) -> None:
    db.employees.replace_one({"_id": employee.id}, employee.to_doc())


def delete_employee(db: Database, employee_pk: int) -> None:
    """Cascade-deletes the employee's schedules; nulls person_id on their events."""
    with db.client.start_session() as session:
        with session.start_transaction():
            db.employee_schedules.delete_many({"employee_id_fk": employee_pk}, session=session)
            db.events.update_many(
                {"person_id": employee_pk}, {"$set": {"person_id": None}}, session=session
            )
            db.employees.delete_one({"_id": employee_pk}, session=session)


# ---------------------------------------------------------------------
# cameras
# ---------------------------------------------------------------------

def insert_camera(db: Database, camera: Camera) -> Camera:
    camera.id = next_id(db, "cameras")
    db.cameras.insert_one(camera.to_doc())
    return camera


def get_camera_by_id(db: Database, camera_pk: int) -> Optional[Camera]:
    return Camera.from_doc(db.cameras.find_one({"_id": camera_pk}))


def get_camera_by_camera_id(db: Database, camera_id: str) -> Optional[Camera]:
    return Camera.from_doc(db.cameras.find_one({"camera_id": camera_id}))


def list_cameras(db: Database) -> List[Camera]:
    return [Camera.from_doc(d) for d in db.cameras.find().sort("camera_id", 1)]


def list_camera_ids(db: Database) -> set:
    return {d["camera_id"] for d in db.cameras.find({}, {"camera_id": 1})}


def list_cameras_excluding_status(db: Database, excluded: CameraStatus) -> List[Camera]:
    docs = db.cameras.find({"status": {"$ne": excluded.value}})
    return [Camera.from_doc(d) for d in docs]


def update_camera(db: Database, camera: Camera) -> None:
    db.cameras.replace_one({"_id": camera.id}, camera.to_doc())


def update_camera_status(
    db: Database, camera_id: str, status: CameraStatus,
    last_heartbeat: Optional[dt.datetime], last_error: Optional[str],
) -> None:
    """`last_heartbeat=None` means "leave it untouched", not "clear it" -- the
    field is meant to track the last time the camera was confirmed connected,
    not the last time its status row was written for any reason (including
    going offline), so a caller reporting a non-ONLINE status omits it."""
    updates: dict = {"status": status.value, "last_error": last_error}
    if last_heartbeat is not None:
        updates["last_heartbeat"] = last_heartbeat
    db.cameras.update_one({"camera_id": camera_id}, {"$set": updates})


def delete_camera(db: Database, camera_pk: int) -> None:
    """Nulls camera_id_fk on the camera's events before deleting the row."""
    with db.client.start_session() as session:
        with session.start_transaction():
            db.events.update_many(
                {"camera_id_fk": camera_pk}, {"$set": {"camera_id_fk": None}}, session=session
            )
            db.cameras.delete_one({"_id": camera_pk}, session=session)


# ---------------------------------------------------------------------
# events
# ---------------------------------------------------------------------

def _events_query(
    *, camera_id=None, event_type=None, event_type_in=None, status=None,
    person_id=None, ts_gte=None, ts_lte=None,
) -> dict:
    query: dict = {}
    if camera_id is not None:
        query["camera_id"] = camera_id
    if event_type is not None:
        query["event_type"] = _value(event_type)
    if event_type_in is not None:
        query["event_type"] = {"$in": [_value(e) for e in event_type_in]}
    if status is not None:
        query["status"] = _value(status)
    if person_id is not None:
        query["person_id"] = person_id
    ts: dict = {}
    if ts_gte is not None:
        ts["$gte"] = ts_gte
    if ts_lte is not None:
        ts["$lte"] = ts_lte
    if ts:
        query["timestamp"] = ts
    return query


def insert_event(db: Database, event: Event) -> Event:
    event.id = next_id(db, "events")
    db.events.insert_one(event.to_doc())
    return event


def get_event_by_id(db: Database, event_pk: int) -> Optional[Event]:
    return Event.from_doc(db.events.find_one({"_id": event_pk}))


def count_events(db: Database, **filters) -> int:
    return db.events.count_documents(_events_query(**filters))


def list_events(
    db: Database, *, sort_desc: bool = True, skip: int = 0, limit: Optional[int] = None, **filters
) -> List[Event]:
    cursor = db.events.find(_events_query(**filters)).sort("timestamp", -1 if sort_desc else 1)
    if skip:
        cursor = cursor.skip(skip)
    if limit is not None:
        cursor = cursor.limit(limit)
    return [Event.from_doc(d) for d in cursor]


def exists_recent_event(db: Database, person_id: int, event_type: EventType, ts_gte: dt.datetime) -> bool:
    doc = db.events.find_one(
        {"person_id": person_id, "event_type": event_type.value, "timestamp": {"$gte": ts_gte}},
        {"_id": 1},
    )
    return doc is not None


def latest_event_timestamp(
    db: Database, person_id: int, event_type: EventType,
    camera_ids: Sequence[str], ts_gte: dt.datetime,
) -> Optional[dt.datetime]:
    if not camera_ids:
        return None
    cursor = db.events.find(
        {
            "person_id": person_id,
            "event_type": event_type.value,
            "camera_id": {"$in": list(camera_ids)},
            "timestamp": {"$gte": ts_gte},
        },
        {"timestamp": 1},
    ).sort("timestamp", -1).limit(1)
    doc = next(cursor, None)
    return doc["timestamp"] if doc else None


def update_event_status(db: Database, event_id: int, status: EventStatus) -> None:
    """Unconditional status set -- used by the admin "acknowledge" action."""
    db.events.update_one({"_id": event_id}, {"$set": {"status": status.value}})


def acknowledge_events(db: Database, **filters) -> int:
    """Bulk "acknowledge all" -- marks every matching event REVIEWED.

    If the filters don't already pin a specific status, only NEW/ALERTED
    events are touched: acknowledging an already RESOLVED/IGNORED/REVIEWED
    event would be a no-op dressed up as an action. Returns how many changed.
    """
    query = _events_query(**filters)
    if "status" not in query:
        query["status"] = {"$in": [EventStatus.NEW.value, EventStatus.ALERTED.value]}
    result = db.events.update_many(query, {"$set": {"status": EventStatus.REVIEWED.value}})
    return result.modified_count


def update_event_status_if(
    db: Database, event_id: int, expected_status: EventStatus, new_status: EventStatus
) -> None:
    """Advance an event's status, but only from the expected one -- so an
    operator's own triage of the event is never overwritten by a delayed
    background update (mirrors the original NEW -> ALERTED guard)."""
    db.events.update_one(
        {"_id": event_id, "status": expected_status.value},
        {"$set": {"status": new_status.value}},
    )


def delete_events_before(db: Database, cutoff: dt.datetime) -> List[Event]:
    """Cascade-deletes the matched events' alerts, then the events themselves.
    Returns the deleted events (so the caller can still remove their snapshot
    files from disk)."""
    events = [Event.from_doc(d) for d in db.events.find({"timestamp": {"$lt": cutoff}})]
    ids = [e.id for e in events]
    if ids:
        with db.client.start_session() as session:
            with session.start_transaction():
                db.alerts.delete_many({"event_id": {"$in": ids}}, session=session)
                db.events.delete_many({"_id": {"$in": ids}}, session=session)
    return events


def aggregate_event_counts_by_camera_and_type(
    db: Database, ts_gte: dt.datetime, ts_lte: dt.datetime
) -> List[Tuple[str, str, int]]:
    pipeline = [
        {"$match": {"timestamp": {"$gte": ts_gte, "$lte": ts_lte}}},
        {"$group": {"_id": {"camera_id": "$camera_id", "event_type": "$event_type"}, "count": {"$sum": 1}}},
    ]
    return [
        (row["_id"]["camera_id"], row["_id"]["event_type"], row["count"])
        for row in db.events.aggregate(pipeline)
    ]


# ---------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------

def insert_alert(db: Database, alert: Alert) -> Alert:
    alert.id = next_id(db, "alerts")
    db.alerts.insert_one(alert.to_doc())
    return alert


def list_alerts_for_event(db: Database, event_id: int) -> List[Alert]:
    docs = db.alerts.find({"event_id": event_id}).sort("alert_time", -1)
    return [Alert.from_doc(d) for d in docs]


def count_alerts_since(db: Database, ts_gte: dt.datetime) -> int:
    return db.alerts.count_documents({"alert_time": {"$gte": ts_gte}})


def count_alerts_for_events_in_range(
    db: Database, ts_gte: dt.datetime, ts_lte: dt.datetime, sent_only: bool = False
) -> int:
    """Reporting helper: alerts whose *event* falls in the range (not the
    alert's own timestamp) -- mirrors the original Alert JOIN Event query."""
    event_ids = [d["_id"] for d in db.events.find(
        {"timestamp": {"$gte": ts_gte, "$lte": ts_lte}}, {"_id": 1}
    )]
    if not event_ids:
        return 0
    query: dict = {"event_id": {"$in": event_ids}}
    if sent_only:
        query["email_sent"] = True
    return db.alerts.count_documents(query)


# ---------------------------------------------------------------------
# employee_schedules
# ---------------------------------------------------------------------

def insert_schedule(db: Database, schedule: EmployeeSchedule) -> EmployeeSchedule:
    schedule.id = next_id(db, "employee_schedules")
    db.employee_schedules.insert_one(schedule.to_doc())
    return schedule


def get_schedule_by_id(db: Database, schedule_pk: int) -> Optional[EmployeeSchedule]:
    return EmployeeSchedule.from_doc(db.employee_schedules.find_one({"_id": schedule_pk}))


def list_schedules(
    db: Database, employee_id_fk: Optional[int] = None, active_only: bool = True
) -> List[EmployeeSchedule]:
    query: dict = {}
    if employee_id_fk is not None:
        query["employee_id_fk"] = employee_id_fk
    if active_only:
        query["is_active"] = True
    return [EmployeeSchedule.from_doc(d) for d in db.employee_schedules.find(query)]


def update_schedule(db: Database, schedule: EmployeeSchedule) -> None:
    db.employee_schedules.replace_one({"_id": schedule.id}, schedule.to_doc())


def delete_schedule(db: Database, schedule_pk: int) -> None:
    db.employee_schedules.delete_one({"_id": schedule_pk})


# ---------------------------------------------------------------------
# system_logs
# ---------------------------------------------------------------------

def insert_system_log(db: Database, log: SystemLog) -> SystemLog:
    log.id = next_id(db, "system_logs")
    db.system_logs.insert_one(log.to_doc())
    return log


def list_recent_logs(db: Database, limit: int = 50, level: Optional[str] = None) -> List[SystemLog]:
    query = {"log_level": level} if level else {}
    docs = db.system_logs.find(query).sort("log_time", -1).limit(limit)
    return [SystemLog.from_doc(d) for d in docs]


def delete_logs_older_than(db: Database, cutoff: dt.datetime) -> int:
    result = db.system_logs.delete_many({"log_time": {"$lt": cutoff}})
    return result.deleted_count


# ---------------------------------------------------------------------
# health
# ---------------------------------------------------------------------

def ping(db: Database) -> bool:
    try:
        db.command("ping")
        return True
    except PyMongoError:
        return False
