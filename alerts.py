"""
alerts.py
---------
Asynchronous alert dispatcher.

Why this exists: a camera worker thread that calls SMTP or the Twilio REST API
inline stalls for as long as the network takes, and every frame arriving in
that window is dropped. So detection code calls `dispatch_event_alert(...)`,
which does nothing but hand a job to a thread pool and return -- typically in
microseconds. All delivery, retrying and bookkeeping happens off the hot path.

Channels:
  EMAIL     -> notifier.send_unknown_person_alert / send_event_alert (smtplib)
  WHATSAPP  -> Twilio Messages API over HTTPS (plain `requests`, no SDK needed)

Guarantees:
- Bounded: at most ALERT_MAX_PENDING jobs are queued or running. Past that,
  new alerts are dropped with an ERROR rather than growing without limit.
- Never propagates: every failure is caught, logged, and recorded as an Alert
  row, because an exception here must never kill a camera thread.
- Retried: transient failures back off exponentially up to
  ALERT_RETRY_ATTEMPTS before the job is recorded as failed.
"""

from __future__ import annotations

import smtplib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import repositories as repo
from config import settings
from database import session_scope
from logging_utils import db_log, get_logger
from models import Alert, AlertChannel, EventStatus

logger = get_logger("alerts")


class AlertDispatchError(Exception):
    """Raised by a channel sender when delivery failed but may succeed on retry."""


class AlertPermanentError(AlertDispatchError):
    """Delivery failed in a way that will fail identically on every retry.

    Misconfiguration (no recipients, bad credentials) and missing events belong
    here -- retrying them just delays the error record and occupies a worker.
    """


@dataclass
class DispatchStats:
    submitted: int = 0
    delivered: int = 0
    failed: int = 0
    dropped: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def bump(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return {
                "submitted": self.submitted,
                "delivered": self.delivered,
                "failed": self.failed,
                "dropped": self.dropped,
            }


# ---------------------------------------------------------------------
# Channel senders
# ---------------------------------------------------------------------

def _send_email(event_id: int, subject: str, body: str) -> List[str]:
    """Deliver one alert email. Returns the recipient list on success."""
    from notifier import send_event_alert

    recipients = [r for r in settings.ALERT_EMAIL_RECIPIENTS if r.strip()]
    if not recipients:
        raise AlertPermanentError("no ALERT_EMAIL_RECIPIENTS configured")
    try:
        delivered = send_event_alert(event_id, subject, body, recipients)
    except (smtplib.SMTPAuthenticationError, smtplib.SMTPNotSupportedError) as exc:
        raise AlertPermanentError(f"SMTP rejected the configuration: {exc}")
    except smtplib.SMTPRecipientsRefused as exc:
        raise AlertPermanentError(f"SMTP refused every recipient: {exc}")
    except (smtplib.SMTPException, OSError) as exc:
        raise AlertDispatchError(f"SMTP delivery failed: {type(exc).__name__}: {exc}")
    if not delivered:
        # The event is gone or email is switched off -- retrying cannot help.
        raise AlertPermanentError("event is not alertable by email")
    return recipients


def _send_whatsapp(event_id: int, subject: str, body: str) -> List[str]:
    """Deliver one WhatsApp message per configured recipient via Twilio.

    Uses the REST API directly so the deployment needs no extra SDK. Twilio
    5xx and 429 are retryable; a 4xx (bad number, unverified sender) is a
    configuration error that will fail identically on every retry, so it is
    raised as a permanent failure.
    """
    import requests  # imported lazily: only WhatsApp deployments need it

    if not (settings.TWILIO_ACCOUNT_SID and settings.TWILIO_AUTH_TOKEN
            and settings.TWILIO_WHATSAPP_FROM):
        raise AlertPermanentError("Twilio credentials or sender number are not configured")
    recipients = [r for r in settings.TWILIO_WHATSAPP_TO if r.strip()]
    if not recipients:
        raise AlertPermanentError("no TWILIO_WHATSAPP_TO recipients configured")

    url = (
        f"{settings.TWILIO_API_BASE_URL.rstrip('/')}/2010-04-01/Accounts/"
        f"{settings.TWILIO_ACCOUNT_SID}/Messages.json"
    )
    message = f"{subject}\n\n{body}".strip()[:1500]
    delivered: List[str] = []
    permanent_errors: List[str] = []

    for recipient in recipients:
        to = recipient if recipient.startswith("whatsapp:") else f"whatsapp:{recipient}"
        sender = settings.TWILIO_WHATSAPP_FROM
        if not sender.startswith("whatsapp:"):
            sender = f"whatsapp:{sender}"
        try:
            response = requests.post(
                url,
                data={"From": sender, "To": to, "Body": message},
                auth=(settings.TWILIO_ACCOUNT_SID, settings.TWILIO_AUTH_TOKEN),
                timeout=settings.TWILIO_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise AlertDispatchError(f"Twilio request failed: {type(exc).__name__}: {exc}")

        if response.status_code in (200, 201):
            delivered.append(recipient)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            raise AlertDispatchError(
                f"Twilio transient error {response.status_code} for {recipient}"
            )
        permanent_errors.append(f"{recipient}: HTTP {response.status_code}")

    if not delivered:
        raise AlertPermanentError(
            "Twilio rejected every recipient (" + "; ".join(permanent_errors) + ")"
        )
    if permanent_errors:
        logger.warning(
            "WhatsApp alert for event %s partially delivered; failures: %s",
            event_id, "; ".join(permanent_errors),
        )
    return delivered


_SENDERS: Dict[AlertChannel, Callable[[int, str, str], List[str]]] = {
    AlertChannel.EMAIL: _send_email,
    AlertChannel.WHATSAPP: _send_whatsapp,
}


def enabled_channels() -> List[AlertChannel]:
    channels = []
    if settings.EMAIL_ENABLED:
        channels.append(AlertChannel.EMAIL)
    if settings.TWILIO_ENABLED:
        channels.append(AlertChannel.WHATSAPP)
    return channels


# ---------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------

def record_alert(event_id: int, channel: AlertChannel, sent: bool, status_text: str,
                 attempt: int = 0, recipients: Optional[List[str]] = None) -> None:
    """Write the outcome of a delivery attempt-set. Best effort: never raises."""
    try:
        with session_scope() as db:
            repo.insert_alert(
                db,
                Alert(
                    event_id=event_id,
                    channel=channel,
                    email_sent=sent,
                    email_status=(status_text or "")[:256],
                    recipients=", ".join(recipients) if recipients else None,
                    attempt_count=attempt,
                ),
            )
            if sent:
                # Only advance NEW -> ALERTED; never downgrade a triaged event
                # that an operator has already resolved or ignored.
                repo.update_event_status_if(db, event_id, EventStatus.NEW, EventStatus.ALERTED)
    except Exception:
        logger.exception("Failed to record Alert row for event %s", event_id)


# ---------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------

class AlertDispatcher:
    """Bounded thread pool that delivers alerts without blocking callers."""

    def __init__(self, max_workers: Optional[int] = None, max_pending: Optional[int] = None):
        self._max_workers = max_workers or settings.ALERT_WORKER_THREADS
        self._max_pending = max_pending or settings.ALERT_MAX_PENDING
        self._executor: Optional[ThreadPoolExecutor] = None
        self._pending = 0
        self._lock = threading.Lock()
        self._shutdown = False
        self.stats = DispatchStats()

    # -- lifecycle ----------------------------------------------------
    def start(self) -> "AlertDispatcher":
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers, thread_name_prefix="AlertWorker"
                )
                self._shutdown = False
                logger.info(
                    "Alert dispatcher started (%d workers, max %d pending)",
                    self._max_workers, self._max_pending,
                )
        return self

    def shutdown(self, timeout: Optional[float] = None) -> None:
        """Stop accepting work and let in-flight alerts finish."""
        with self._lock:
            executor, self._executor, self._shutdown = self._executor, None, True
        if executor is None:
            return
        deadline = time.monotonic() + (
            settings.ALERT_SHUTDOWN_TIMEOUT_SECONDS if timeout is None else timeout
        )
        executor.shutdown(wait=False)
        while time.monotonic() < deadline:
            with self._lock:
                if self._pending == 0:
                    break
            time.sleep(0.1)
        logger.info("Alert dispatcher shut down (%s)", self.stats.snapshot())

    # -- submission ---------------------------------------------------
    def submit(self, event_id: int, subject: str, body: str,
               channels: Optional[List[AlertChannel]] = None) -> int:
        """Queue delivery on each enabled channel. Returns jobs accepted.

        Returns immediately; never raises. A full queue drops the alert and
        logs an ERROR, which is strictly better than stalling a camera thread.
        """
        targets = channels if channels is not None else enabled_channels()
        if not targets:
            logger.info(
                "No alert channels enabled; event %s recorded without notification", event_id
            )
            return 0

        accepted = 0
        for channel in targets:
            if not self._reserve_slot():
                self.stats.bump("dropped")
                logger.error(
                    "Alert queue full (%d pending); dropped %s alert for event %s",
                    self._max_pending, channel.value, event_id,
                )
                db_log(
                    "ERROR",
                    f"Alert queue saturated; dropped {channel.value} alert for event {event_id}",
                    "alerts",
                )
                record_alert(event_id, channel, False, "dropped: dispatcher queue full")
                continue
            try:
                self._executor.submit(self._deliver, event_id, channel, subject, body)
            except RuntimeError:
                # Executor shut down between the guard and the submit.
                self._release_slot()
                self.stats.bump("dropped")
                logger.warning(
                    "Alert dispatcher is shutting down; dropped %s alert for event %s",
                    channel.value, event_id,
                )
                continue
            self.stats.bump("submitted")
            accepted += 1
        return accepted

    def _reserve_slot(self) -> bool:
        with self._lock:
            if self._shutdown or self._executor is None:
                return False
            if self._pending >= self._max_pending:
                return False
            self._pending += 1
            return True

    def _release_slot(self) -> None:
        with self._lock:
            self._pending = max(0, self._pending - 1)

    def pending(self) -> int:
        with self._lock:
            return self._pending

    # -- delivery -----------------------------------------------------
    def _deliver(self, event_id: int, channel: AlertChannel, subject: str, body: str) -> None:
        """Run one channel's send with retries. Executed on a worker thread."""
        try:
            sender = _SENDERS[channel]
            last_error = "unknown error"
            recipients: List[str] = []
            attempt = 0
            for attempt in range(1, settings.ALERT_RETRY_ATTEMPTS + 1):
                try:
                    recipients = sender(event_id, subject, body)
                    record_alert(event_id, channel, True, "sent", attempt, recipients)
                    self.stats.bump("delivered")
                    logger.info(
                        "%s alert delivered for event %s on attempt %d",
                        channel.value, event_id, attempt,
                    )
                    return
                except AlertPermanentError as exc:
                    # Retrying a misconfiguration only delays the error record.
                    last_error = str(exc)
                    logger.error(
                        "%s alert permanently failed for event %s: %s",
                        channel.value, event_id, last_error,
                    )
                    break
                except AlertDispatchError as exc:
                    last_error = str(exc)
                except Exception as exc:  # noqa: BLE001 - a channel bug must not kill the worker
                    last_error = f"{type(exc).__name__}: {exc}"
                    logger.exception(
                        "Unexpected error sending %s alert for event %s", channel.value, event_id
                    )

                logger.warning(
                    "%s alert attempt %d/%d failed for event %s: %s",
                    channel.value, attempt, settings.ALERT_RETRY_ATTEMPTS, event_id, last_error,
                )
                if attempt < settings.ALERT_RETRY_ATTEMPTS:
                    time.sleep(self._backoff(attempt))

            record_alert(
                event_id, channel, False, f"failed: {last_error}", attempt, recipients or None,
            )
            self.stats.bump("failed")
            db_log(
                "ERROR",
                f"{channel.value} alert FAILED for event {event_id}: {last_error}",
                "alerts",
            )
        finally:
            self._release_slot()

    @staticmethod
    def _backoff(attempt: int) -> float:
        """Exponential backoff, capped so a long outage does not park a worker
        thread for hours."""
        delay = settings.ALERT_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
        return min(delay, settings.ALERT_RETRY_BACKOFF_MAX_SECONDS)


# ---------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------

_dispatcher: Optional[AlertDispatcher] = None
_dispatcher_lock = threading.Lock()


def get_dispatcher() -> AlertDispatcher:
    """The process-wide dispatcher, started on first use."""
    global _dispatcher
    if _dispatcher is None:
        with _dispatcher_lock:
            if _dispatcher is None:
                _dispatcher = AlertDispatcher().start()
    return _dispatcher


def shutdown_dispatcher() -> None:
    global _dispatcher
    with _dispatcher_lock:
        dispatcher, _dispatcher = _dispatcher, None
    if dispatcher is not None:
        dispatcher.shutdown()


def dispatch_event_alert(event_id: int, subject: str, body: str,
                         channels: Optional[List[AlertChannel]] = None) -> int:
    """Fire-and-forget entry point used by the pipeline and the geofence worker.

    Safe to call from any thread; returns the number of channel jobs accepted.
    """
    try:
        return get_dispatcher().submit(event_id, subject, body, channels)
    except Exception:
        # Absolutely never let alerting take down a camera worker.
        logger.exception("Failed to submit alert for event %s", event_id)
        return 0
