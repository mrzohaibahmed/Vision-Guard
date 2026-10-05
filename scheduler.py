"""
scheduler.py
------------
APScheduler integration for CPBM VisionGuard.

Registers:
- Daily PDF report generation (cron, configurable hour/minute)
- Weekly PDF report generation (cron, configurable day of week)
- Monthly PDF report generation (cron, configurable day of month)
- Database cleanup job (removes old events/logs beyond retention window,
  and prunes snapshot files that are no longer referenced by any event)
- Camera embedding cache refresh sanity job (keeps face-match cache warm)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

import repositories as repo
from config import settings
from database import session_scope
from logging_utils import db_log, get_logger
from reporter import generate_report

logger = get_logger("scheduler")

_scheduler: BackgroundScheduler | None = None


def _job_generate_daily_report():
    try:
        generate_report("daily")
    except Exception:
        logger.exception("Daily report generation failed")
        db_log("ERROR", "Daily report generation failed", "scheduler")


def _job_generate_weekly_report():
    try:
        generate_report("weekly")
    except Exception:
        logger.exception("Weekly report generation failed")
        db_log("ERROR", "Weekly report generation failed", "scheduler")


def _job_generate_monthly_report():
    try:
        generate_report("monthly")
    except Exception:
        logger.exception("Monthly report generation failed")
        db_log("ERROR", "Monthly report generation failed", "scheduler")


def _job_geofence_sweep():
    """Detect employees absent from their assigned zone, and zoned cameras
    that are disconnected.

    Neither condition produces an event on its own -- absence and a dead
    camera are both "nothing happened", so they can only be found by asking
    periodically. Errors are swallowed: a failed sweep must not stop the
    scheduler from running the next one.
    """
    if not settings.GEOFENCE_ENABLED:
        return
    try:
        from geofence import sweep_absences

        raised = sweep_absences()
        if raised:
            db_log(
                "WARNING",
                f"Geofence sweep raised {len(raised)} absence violation(s)",
                "scheduler",
            )
    except Exception:
        logger.exception("Geofence absence sweep failed")
        db_log("ERROR", "Geofence absence sweep failed", "scheduler")

    try:
        from geofence import sweep_camera_health

        raised = sweep_camera_health()
        if raised:
            db_log(
                "WARNING",
                f"Camera health sweep raised {len(raised)} violation(s)",
                "scheduler",
            )
    except Exception:
        logger.exception("Camera health sweep failed")
        db_log("ERROR", "Camera health sweep failed", "scheduler")


def _job_database_cleanup():
    """Deletes events (and cascaded alerts) older than the retention window,
    removes their snapshot files from disk, and trims old system_logs rows.
    """
    cutoff = datetime.utcnow() - timedelta(days=settings.DB_CLEANUP_RETENTION_DAYS)
    removed_events = 0
    removed_files = 0
    try:
        with session_scope() as db:
            old_events = repo.delete_events_before(db, cutoff)  # cascades to alerts
            for event in old_events:
                for path in (event.snapshot_face_path, event.snapshot_frame_path):
                    if path and os.path.isfile(path):
                        try:
                            os.remove(path)
                            removed_files += 1
                        except OSError:
                            logger.warning("Could not remove snapshot file: %s", path)
                removed_events += 1

            removed_logs = repo.delete_logs_older_than(db, cutoff)

        logger.info(
            "DB cleanup complete: removed %d events, %d snapshot files, %d log rows (cutoff=%s)",
            removed_events, removed_files, removed_logs, cutoff.isoformat(),
        )
        db_log(
            "INFO",
            f"DB cleanup: removed {removed_events} events, {removed_files} files, "
            f"{removed_logs} log rows older than {settings.DB_CLEANUP_RETENTION_DAYS} days",
            "scheduler",
        )
    except Exception:
        logger.exception("Database cleanup job failed")
        db_log("ERROR", "Database cleanup job failed", "scheduler")


def create_scheduler() -> BackgroundScheduler:
    global _scheduler
    if _scheduler is not None:
        return _scheduler

    jobstores = {"default": MemoryJobStore()}
    executors = {"default": ThreadPoolExecutor(max_workers=4)}
    job_defaults = {"coalesce": True, "max_instances": 1, "misfire_grace_time": 3600}

    scheduler = BackgroundScheduler(
        jobstores=jobstores,
        executors=executors,
        job_defaults=job_defaults,
        timezone=settings.SCHEDULER_TIMEZONE,
    )

    scheduler.add_job(
        _job_generate_daily_report,
        trigger=CronTrigger(hour=settings.DAILY_REPORT_HOUR, minute=settings.DAILY_REPORT_MINUTE),
        id="daily_report",
        name="Generate daily PDF security report",
        replace_existing=True,
    )

    scheduler.add_job(
        _job_generate_weekly_report,
        trigger=CronTrigger(
            day_of_week=settings.WEEKLY_REPORT_DAY_OF_WEEK,
            hour=settings.DAILY_REPORT_HOUR,
            minute=settings.DAILY_REPORT_MINUTE,
        ),
        id="weekly_report",
        name="Generate weekly PDF security report",
        replace_existing=True,
    )

    scheduler.add_job(
        _job_generate_monthly_report,
        trigger=CronTrigger(
            day=settings.MONTHLY_REPORT_DAY,
            hour=settings.DAILY_REPORT_HOUR,
            minute=settings.DAILY_REPORT_MINUTE,
        ),
        id="monthly_report",
        name="Generate monthly PDF security report",
        replace_existing=True,
    )

    scheduler.add_job(
        _job_database_cleanup,
        trigger=CronTrigger(hour=3, minute=0),  # nightly at 03:00
        id="db_cleanup",
        name="Purge old events, snapshots, and logs",
        replace_existing=True,
    )

    if settings.GEOFENCE_ENABLED:
        scheduler.add_job(
            _job_geofence_sweep,
            trigger=IntervalTrigger(minutes=settings.GEOFENCE_SWEEP_MINUTES),
            id="geofence_sweep",
            name="Check on-shift employees are present in their assigned zone",
            replace_existing=True,
        )

    _scheduler = scheduler
    return scheduler


def start_scheduler() -> BackgroundScheduler:
    scheduler = create_scheduler()
    if not scheduler.running:
        scheduler.start()
        logger.info("Scheduler started with jobs: %s", [job.id for job in scheduler.get_jobs()])
        db_log("INFO", "Scheduler started", "scheduler")
    return scheduler


def shutdown_scheduler() -> None:
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("Scheduler shut down")
        db_log("INFO", "Scheduler shut down", "scheduler")
