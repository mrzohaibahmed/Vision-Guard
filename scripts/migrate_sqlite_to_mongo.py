#!/usr/bin/env python3
"""
scripts/migrate_sqlite_to_mongo.py
-----------------------------------
One-off migration: copies every row from the legacy SQLite database into the
MongoDB collections the app now reads from, preserving each row's original
integer id as Mongo's `_id` -- so every FK reference and API path keeps
working unchanged after the cutover.

Run this once, after pointing VG_MONGODB_URI/VG_MONGODB_DB_NAME at the target
MongoDB (a single-node replica set, per the migration plan) and before
switching the running app over to it.

Usage (from the `files/` directory):
    ../.venv/bin/python scripts/migrate_sqlite_to_mongo.py [--sqlite-path PATH]

The source SQLite file is opened read-only in spirit -- this script never
writes to it, moves it, or deletes it. Safe to re-run: each table's migrated
rows are replaced by `_id` before being re-inserted, so running it twice
against the same source just re-copies the same data.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from camera_config import credentials_from_url, parse_rtsp_url, redact_rtsp_url  # noqa: E402
from config import settings  # noqa: E402
from database import db  # noqa: E402
from migrations import ensure_indexes  # noqa: E402


def _parse_datetime(value: Optional[str]) -> Optional[dt.datetime]:
    """SQLite/SQLAlchemy DATETIME columns are stored as
    'YYYY-MM-DD HH:MM:SS[.ffffff]' text; Mongo wants a native datetime."""
    if not value:
        return None
    text = value.strip()
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                return dt.datetime.strptime(text, fmt)
            except ValueError:
                continue
        raise


def _parse_bool(value: Any) -> bool:
    return bool(value)


# table -> {column: converter}. Columns not listed pass through unchanged.
_CONVERTERS: Dict[str, Dict[str, Callable[[Any], Any]]] = {
    "users": {
        "is_active": _parse_bool, "created_on": _parse_datetime, "last_login_on": _parse_datetime,
    },
    "employees": {"is_active": _parse_bool, "added_on": _parse_datetime},
    "cameras": {"last_heartbeat": _parse_datetime, "created_on": _parse_datetime},
    "events": {"timestamp": _parse_datetime},
    "alerts": {"email_sent": _parse_bool, "alert_time": _parse_datetime},
    "employee_schedules": {"is_active": _parse_bool},
    "audit_logs": {"created_on": _parse_datetime},
    "system_logs": {"log_time": _parse_datetime},
}

# FK-safe order: parents before children (matters only for readability here --
# Mongo has no FK constraints to violate, unlike the original SQLite schema).
_TABLES = [
    "users", "employees", "cameras", "events", "alerts",
    "employee_schedules", "audit_logs", "system_logs",
]


def _row_to_doc(table: str, row: sqlite3.Row) -> dict:
    converters = _CONVERTERS.get(table, {})
    doc: dict = {}
    for key in row.keys():
        value = row[key]
        if key in converters and value is not None:
            value = converters[key](value)
        doc["_id" if key == "id" else key] = value
    return doc


def migrate(sqlite_path: Path) -> Dict[str, Dict[str, int]]:
    conn = sqlite3.connect(str(sqlite_path))
    conn.row_factory = sqlite3.Row
    results: Dict[str, Dict[str, int]] = {}

    for table in _TABLES:
        rows = conn.execute(f"SELECT * FROM {table}").fetchall()
        docs = [_row_to_doc(table, row) for row in rows]
        migrated_ids = [d["_id"] for d in docs]

        if docs:
            db[table].delete_many({"_id": {"$in": migrated_ids}})
            db[table].insert_many(docs)

        max_id = max(migrated_ids, default=0)
        if max_id:
            # $max (not $set): re-running this script against a target that has
            # already been live and issued new ids past the source's max must
            # never ratchet the counter backward -- that would hand out an id
            # that collides with a row the running app already wrote.
            db.counters.update_one({"_id": table}, {"$max": {"seq": max_id}}, upsert=True)

        target_count = (
            db[table].count_documents({"_id": {"$in": migrated_ids}}) if migrated_ids else 0
        )
        results[table] = {"source_rows": len(docs), "target_docs": target_count}
        print(f"  {table}: {len(docs)} row(s) migrated (verified {target_count} present)")

    conn.close()
    return results


def fixup_camera_endpoints() -> None:
    """One-time pass over the freshly-migrated `cameras` collection: splits a
    legacy `rtsp://user:pass@host/path` row into structured columns, and
    purges the stored password once a vault replacement exists.

    Mirrors what the old SQLite migrations.py did on every boot -- it only
    ever needs to run once, against data that has just been migrated, not on
    every future startup.
    """
    for doc in list(db.cameras.find()):
        camera_id = doc["camera_id"]
        legacy_url = doc.get("rtsp_url") or ""
        if doc.get("stream_host"):
            continue  # already structured
        if not legacy_url:
            continue
        try:
            endpoint = parse_rtsp_url(legacy_url)
        except ValueError:
            print(f"  WARNING: camera {camera_id} has an unparseable stream URL; left untouched")
            continue

        inline = credentials_from_url(legacy_url)
        credential_ref = camera_id if inline is not None else ""
        endpoint = replace(endpoint, credential_ref=credential_ref)
        vault_has_credential = settings.credential(credential_ref) is not None

        if inline is not None and not vault_has_credential:
            print(
                f"  WARNING: camera {camera_id} still carries an inline stream password. "
                f"Add it to VG_RTSP_CREDENTIALS under the key {credential_ref!r}, then "
                "restart the app to purge the secret from the database."
            )
            display_url = legacy_url  # keep it working
        else:
            display_url = endpoint.redacted_url() if credential_ref else legacy_url

        db.cameras.update_one(
            {"_id": doc["_id"]},
            {"$set": {
                "stream_host": endpoint.host,
                "stream_port": endpoint.port,
                "stream_path": endpoint.path,
                "credential_ref": credential_ref,
                "rtsp_url": display_url,
            }},
        )
        print(
            f"  camera {camera_id} split into host={endpoint.host} port={endpoint.port} "
            f"path={endpoint.path} ref={credential_ref!r}"
        )

    # Second pass: once a vault credential exists, drop the inline password.
    for doc in list(db.cameras.find()):
        rtsp_url = doc.get("rtsp_url") or ""
        if credentials_from_url(rtsp_url) is None:
            continue  # nothing sensitive stored
        if settings.credential(doc.get("credential_ref")) is None:
            continue  # no replacement available yet; leave the camera working
        db.cameras.update_one(
            {"_id": doc["_id"]}, {"$set": {"rtsp_url": redact_rtsp_url(rtsp_url)}}
        )
        print(f"  purged stored stream password for camera {doc['camera_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sqlite-path",
        default=str(PROJECT_ROOT / "visionguard.db"),
        help="Path to the legacy SQLite database (default: visionguard.db)",
    )
    args = parser.parse_args()

    sqlite_path = Path(args.sqlite_path)
    if not sqlite_path.is_file():
        print(f"SQLite database not found: {sqlite_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Source (untouched): {sqlite_path}")
    print(f"Target: {settings.MONGODB_URI} (db={settings.MONGODB_DB_NAME})\n")

    ensure_indexes(db)

    print("Copying rows:")
    results = migrate(sqlite_path)

    print("\nApplying one-time camera endpoint fixups:")
    fixup_camera_endpoints()

    print("\nSummary:")
    mismatches: List[str] = []
    for table, counts in results.items():
        ok = counts["source_rows"] == counts["target_docs"]
        if not ok:
            mismatches.append(table)
        print(
            f"  {table:20s} source={counts['source_rows']:6d}  "
            f"target={counts['target_docs']:6d}  {'OK' if ok else 'MISMATCH'}"
        )

    if mismatches:
        print(f"\nWARNING: row count mismatch in: {', '.join(mismatches)}", file=sys.stderr)
        sys.exit(1)
    print("\nMigration complete.")


if __name__ == "__main__":
    main()
