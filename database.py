"""
database.py
-----------
MongoDB connection layer: client, database handle, and small lifecycle helpers.

Replaces the former SQLAlchemy engine/session setup, keeping the same three
entry points the rest of the app relies on:
    init_db()       -- called once at startup (ensures indexes)
    get_db()        -- FastAPI dependency yielding the database handle
    session_scope() -- context manager for use outside of FastAPI (pipeline
                        worker threads, the scheduler)

PyMongo's MongoClient pools connections and is thread-safe internally, so
unlike the SQLAlchemy session there is no per-request/per-thread session
object to open or close here -- both `get_db()` and `session_scope()` simply
hand back the shared database handle. Where a write genuinely needs
atomicity across more than one collection (a handful of cascade-deletes),
that is handled locally inside the specific repository function that needs
it (see repositories.py), using a short-lived Mongo transaction -- which
requires the replica-set deployment called for in the migration plan.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator

from pymongo import MongoClient
from pymongo.database import Database

from config import settings

logger = logging.getLogger("visionguard.database")


def _build_client() -> MongoClient:
    return MongoClient(
        settings.MONGODB_URI,
        serverSelectionTimeoutMS=settings.MONGODB_SERVER_SELECTION_TIMEOUT_MS,
    )


client: MongoClient = _build_client()
db: Database = client[settings.MONGODB_DB_NAME]


def init_db() -> None:
    """Ensure every collection index exists. Safe to call multiple times."""
    from migrations import ensure_indexes

    ensure_indexes(db)
    logger.info(
        "Database initialized at %s (db=%s)", settings.MONGODB_URI, settings.MONGODB_DB_NAME
    )


def get_db() -> Generator[Database, None, None]:
    """FastAPI dependency: yields the shared database handle."""
    yield db


@contextmanager
def session_scope() -> Generator[Database, None, None]:
    """Context manager for use outside of FastAPI (pipeline threads, scheduler jobs)."""
    yield db
