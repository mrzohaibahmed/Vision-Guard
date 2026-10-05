"""
logging_utils.py
-----------------
Shared logging setup for CPBM VisionGuard.

Provides:
- `configure_logging()` — sets up rotating file + console handlers for the
  standard `logging` module (used for stack traces / debug detail).
- `db_log(level, message, source)` — persists a structured entry into the
  `system_logs` table for the `/api/v1/system/health` endpoint and the
  admin dashboard. Failures to write are swallowed (never let logging
  crash the caller) but are surfaced to the console logger.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

from config import settings

_CONFIGURED = False


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    os.makedirs(settings.LOG_DIR, exist_ok=True)
    log_path = os.path.join(settings.LOG_DIR, "visionguard.log")

    root = logging.getLogger("visionguard")
    root.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))
    root.propagate = False

    if root.handlers:
        _CONFIGURED = True
        return

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(threadName)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=settings.LOG_ROTATE_MAX_BYTES,
        backupCount=settings.LOG_ROTATE_BACKUPS,
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    _CONFIGURED = True


def db_log(level: str, message: str, source: str = "system") -> None:
    """Persist a log entry to the system_logs table. Best-effort: never raises."""
    if not settings.LOG_TO_DB:
        return
    try:
        # Local imports to avoid circular import at module load time
        # (database.py imports models.py which does not import this module,
        # but pipeline/reporter/notifier import this module early).
        from database import session_scope
        import repositories as repo
        from models import SystemLog, LogLevel

        norm_level = level.upper()
        if norm_level not in LogLevel.__members__:
            norm_level = "INFO"

        with session_scope() as db:
            repo.insert_system_log(
                db, SystemLog(log_level=LogLevel[norm_level], message=message[:4000], source=source)
            )
    except Exception:
        logging.getLogger("visionguard.logging_utils").exception(
            "Failed to write system log entry to database"
        )


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"visionguard.{name}")
