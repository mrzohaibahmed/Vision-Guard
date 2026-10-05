"""
migrations.py
-------------
Index setup for the MongoDB-backed schema.

MongoDB is schemaless, so there is no analog of the old SQLite migration
module's "add missing column" step -- a document simply carries whatever
fields it was written with. What still needs doing on every boot is ensuring
every index the application depends on (uniqueness constraints, and the
compound indexes the query patterns in main.py/geofence.py/reporter.py rely
on) actually exists. `create_index` is idempotent: calling it again with the
same key spec is a no-op, so this is safe to run on every startup.

The one-time data-shape fixups that used to live here (splitting a legacy
`rtsp://user:pass@host/path` row into structured columns, then purging the
inline password once a vault replacement exists) ran only once against
whatever data was already in the database at migration time, not on every
boot -- they now live in scripts/migrate_sqlite_to_mongo.py, which runs them
once against the freshly-migrated `cameras` collection.
"""

from __future__ import annotations

from typing import Dict, List

from pymongo.database import Database
from pymongo.errors import PyMongoError

from logging_utils import get_logger

logger = get_logger("migrations")


def ensure_indexes(db: Database) -> Dict[str, List[str]]:
    """Create every index the application relies on. Returns what was ensured.

    Never raises: an index-creation failure degrades to a logged error so the
    API still boots and serves against an unindexed (but functional)
    collection. The caller can inspect the returned dict.
    """
    result: Dict[str, List[str]] = {}
    try:
        result["users"] = _safe_create(
            db.users, [("username", 1)], unique=True, name="uq_users_username"
        )
        result["employees"] = _safe_create(
            db.employees, [("employee_id", 1)], unique=True, name="uq_employees_employee_id"
        )
        result["cameras"] = _safe_create(
            db.cameras, [("camera_id", 1)], unique=True, name="uq_cameras_camera_id"
        )
        result["employee_schedules"] = _safe_create(
            db.employee_schedules,
            [("employee_id_fk", 1), ("is_active", 1)],
            name="ix_employee_schedules_employee_active",
        )
        result["audit_logs"] = _safe_create(
            db.audit_logs, [("created_on", 1), ("actor_user_id", 1)],
            name="ix_audit_logs_time_actor",
        )
        result["system_logs"] = _safe_create(
            db.system_logs, [("log_time", -1), ("log_level", 1)],
            name="ix_system_logs_time_level",
        )
        result["alerts"] = _safe_create(
            db.alerts, [("event_id", 1), ("channel", 1)], name="ix_alerts_event_channel"
        )
        events_indexes = []
        events_indexes += _safe_create(
            db.events, [("timestamp", -1), ("camera_id_fk", 1)],
            name="ix_events_timestamp_camera",
        )
        events_indexes += _safe_create(
            db.events, [("person_id", 1), ("event_type", 1), ("timestamp", 1)],
            name="ix_events_person_type_time",
        )
        events_indexes += _safe_create(db.events, [("camera_id", 1)], name="ix_events_camera_id")
        events_indexes += _safe_create(db.events, [("event_type", 1)], name="ix_events_event_type")
        events_indexes += _safe_create(db.events, [("status", 1)], name="ix_events_status")
        result["events"] = events_indexes
    except PyMongoError:
        logger.exception("Index setup failed; continuing with whatever indexes exist")
        return result

    applied = {k: v for k, v in result.items() if v}
    if applied:
        logger.info("Indexes ensured: %s", applied)
    return result


def _safe_create(collection, keys, *, unique: bool = False, name: str) -> List[str]:
    """Create one index, returning [name] if it was (re)confirmed, else []."""
    try:
        collection.create_index(keys, unique=unique, name=name)
        return [name]
    except PyMongoError:
        logger.exception("Failed to create index %s on %s", name, collection.name)
        return []
