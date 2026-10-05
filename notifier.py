"""
notifier.py
-----------
SMTP email delivery for CPBM VisionGuard.

This module builds and sends messages; it does not decide *when* to send or
how often to retry -- that belongs to `alerts.AlertDispatcher`, which calls in
here from a worker thread. Keeping the split means the SMTP code stays
synchronous and simple while the caller stays non-blocking.

Two entry points:
- `send_event_alert(...)`  generic: any event type, used by the dispatcher.
- `send_unknown_person_alert(event_id)` backward-compatible wrapper that
  routes an unknown-person event through the async dispatcher.

Both attach the zoomed face snapshot and the full frame when the event has
them on disk.
"""

from __future__ import annotations

import os
import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid
from typing import Dict, List, Optional

import repositories as repo
from config import settings
from database import session_scope
from logging_utils import get_logger
from models import Event, EventType

logger = get_logger("notifier")

# Per-event-type presentation: banner colour, headline, and alert severity.
# Severity drives the "[HIGH ALERT]" / "[ALERT]" subject-line prefix (see
# `severity_prefix` below) so operators can triage by scanning subjects alone.
_EVENT_PRESENTATION: Dict[str, Dict[str, str]] = {
    EventType.UNKNOWN_PERSON_DETECTED.value: {
        "colour": "#b91c1c",
        "headline": "Unknown Person Alert",
        "status": "UNKNOWN PERSON",
        "severity": "HIGH",
    },
    EventType.UNAUTHORIZED_ZONE.value: {
        "colour": "#c2410c",
        "headline": "Unauthorized Zone Entry",
        "status": "OUTSIDE ASSIGNED ZONE",
        "severity": "HIGH",
    },
    EventType.EMPLOYEE_OUT_OF_HOURS_ZONE.value: {
        "colour": "#b91c1c",
        "headline": "Off-Hours Zone Violation",
        "status": "OUTSIDE DUTY HOURS, OFF POST",
        "severity": "HIGH",
    },
    EventType.EMPLOYEE_MISSING_FROM_ZONE.value: {
        "colour": "#a16207",
        "headline": "Employee Missing From Zone",
        "status": "NOT PRESENT ON SHIFT",
        "severity": "STANDARD",
    },
    EventType.CAMERA_OFFLINE.value: {
        "colour": "#b91c1c",
        "headline": "Camera Offline",
        "status": "CAMERA NOT CONNECTED",
        "severity": "HIGH",
    },
}
_DEFAULT_PRESENTATION = {
    "colour": "#1f2937",
    "headline": "Security Event",
    "status": "REVIEW REQUIRED",
    "severity": "STANDARD",
}


def severity_prefix(event_type: str) -> str:
    """'[HIGH ALERT]' or '[ALERT]', meant to lead every alert subject line."""
    presentation = _EVENT_PRESENTATION.get(event_type, _DEFAULT_PRESENTATION)
    return "[HIGH ALERT]" if presentation["severity"] == "HIGH" else "[ALERT]"


HTML_TEMPLATE = """\
<html>
  <body style="font-family: Arial, Helvetica, sans-serif; background-color:#f4f4f7; padding:24px;">
    <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:640px;margin:auto;background:#ffffff;border-radius:8px;overflow:hidden;border:1px solid #e2e2e8;">
      <tr>
        <td style="background-color:{colour};padding:18px 24px;">
          <h2 style="color:#ffffff;margin:0;font-size:20px;">&#9888; CPBM VisionGuard &mdash; {headline}</h2>
        </td>
      </tr>
      <tr>
        <td style="padding:24px;color:#1f2937;">
          <p style="margin-top:0;">{summary}</p>
          <table role="presentation" width="100%" cellpadding="6" cellspacing="0" style="border-collapse:collapse;margin-top:12px;">
            <tr><td style="color:#6b7280;width:180px;">Event ID</td><td style="font-weight:bold;">{event_id}</td></tr>
            <tr style="background:#f9fafb;"><td style="color:#6b7280;">Date</td><td>{date}</td></tr>
            <tr><td style="color:#6b7280;">Time</td><td>{time}</td></tr>
            <tr style="background:#f9fafb;"><td style="color:#6b7280;">Camera ID</td><td>{camera_id}</td></tr>
            <tr><td style="color:#6b7280;">Location</td><td>{location}</td></tr>
            <tr style="background:#f9fafb;"><td style="color:#6b7280;">Person</td><td>{person}</td></tr>
            <tr><td style="color:#6b7280;">Recognition Status</td><td style="color:{colour};font-weight:bold;">{status}</td></tr>
            <tr style="background:#f9fafb;"><td style="color:#6b7280;">Confidence Score</td><td>{confidence}</td></tr>
          </table>
          <p style="margin-top:20px;font-size:13px;color:#6b7280;">{attachment_note}</p>
        </td>
      </tr>
      <tr>
        <td style="background:#f4f4f7;padding:14px 24px;font-size:12px;color:#9ca3af;">
          This is an automated message from CPBM VisionGuard. Do not reply to this email.
        </td>
      </tr>
    </table>
  </body>
</html>
"""

TEXT_FALLBACK_TEMPLATE = """\
CPBM VisionGuard - {headline}

{summary}

Event ID: {event_id}
Date: {date}
Time: {time}
Camera ID: {camera_id}
Location: {location}
Person: {person}
Recognition Status: {status}
Confidence Score: {confidence}

{attachment_note}
This is an automated message from CPBM VisionGuard.
"""


def _escape(value: object) -> str:
    """Minimal HTML escaping.

    Event notes and employee names reach the template from the database, so
    they are escaped rather than interpolated raw -- an operator-supplied name
    containing '<' must not be able to inject markup into the alert email.
    """
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace('"', "&quot;").replace("'", "&#39;")
    )


def _event_context(db, event: Event, location: str, summary: str) -> Dict[str, str]:
    from geofence import to_local  # local import: geofence imports this module at load time

    timestamp = to_local(event.timestamp or datetime.utcnow())
    event_type = (
        event.event_type.value if hasattr(event.event_type, "value") else str(event.event_type)
    )
    presentation = _EVENT_PRESENTATION.get(event_type, _DEFAULT_PRESENTATION)
    person_name = "Not identified"
    if event.person_id is not None:
        employee = repo.get_employee_by_id(db, event.person_id)
        if employee is not None:
            person_name = employee.name
    return {
        "event_id": str(event.id),
        "date": timestamp.strftime("%Y-%m-%d"),
        "time": timestamp.strftime("%H:%M:%S"),
        "camera_id": _escape(event.camera_id),
        "location": _escape(location or "Unknown"),
        "person": _escape(person_name),
        "confidence": f"{event.confidence:.2%}" if event.confidence is not None else "N/A",
        "colour": presentation["colour"],
        "headline": presentation["headline"],
        "status": presentation["status"],
        "summary": _escape(summary or event.notes or "A security event was recorded."),
        "attachment_note": "",
    }


def _read_snapshots(event: Event) -> List[tuple]:
    """Read whichever snapshots exist on disk as (filename, bytes) pairs.

    A missing or unreadable snapshot degrades the alert to text-only rather
    than failing it -- an alert with no picture still beats no alert.
    """
    payloads: List[tuple] = []
    for path, filename in (
        (event.snapshot_face_path, "zoomed_face.jpg"),
        (event.snapshot_frame_path, "full_frame.jpg"),
    ):
        if not path:
            continue
        if not os.path.isfile(path):
            logger.warning(
                "Snapshot missing for attachment '%s' (event %s): %s", filename, event.id, path
            )
            continue
        try:
            with open(path, "rb") as handle:
                payloads.append((filename, handle.read()))
        except OSError:
            logger.exception("Could not read snapshot %s for event %s", path, event.id)
    return payloads


def build_message(db, event: Event, location: str, recipients: List[str],
                  subject: str, summary: str) -> EmailMessage:
    """Compose the multipart alert email for an event."""
    context = _event_context(db, event, location, summary)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr(("CPBM VisionGuard", settings.ALERT_EMAIL_FROM))
    msg["To"] = ", ".join(recipients)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="cpbm-visionguard.local")
    msg["X-Priority"] = "1"  # high priority
    msg["Importance"] = "High"
    msg["Auto-Submitted"] = "auto-generated"

    # Read the snapshots first so the body can name exactly what is attached.
    snapshots = _read_snapshots(event)
    context["attachment_note"] = (
        "Attached: " + ", ".join(name for name, _ in snapshots)
        if snapshots
        else "No snapshot was captured for this event."
    )

    msg.set_content(TEXT_FALLBACK_TEMPLATE.format(**context))
    msg.add_alternative(HTML_TEMPLATE.format(**context), subtype="html")
    for filename, data in snapshots:
        msg.add_attachment(data, maintype="image", subtype="jpeg", filename=filename)
    return msg


def send_smtp(msg: EmailMessage) -> None:
    """Deliver one message. Raises on failure so the dispatcher can retry.

    Port 465 (Gmail/Outlook's implicit-TLS port) needs the socket encrypted
    from the first byte -- SMTP_SSL. Port 587 (both providers' recommended
    port) starts plaintext and upgrades via STARTTLS. Picking the wrong one
    for a given port just hangs until the connection times out, so branch on
    the configured port rather than making the operator also flip a mode flag.
    """
    context = ssl.create_default_context()
    smtp_cls = smtplib.SMTP_SSL if settings.SMTP_PORT == 465 else smtplib.SMTP
    kwargs = {"timeout": 15}
    if smtp_cls is smtplib.SMTP_SSL:
        kwargs["context"] = context
    with smtp_cls(settings.SMTP_HOST, settings.SMTP_PORT, **kwargs) as server:
        server.ehlo()
        if settings.SMTP_USE_TLS and smtp_cls is smtplib.SMTP:
            server.starttls(context=context)
            server.ehlo()
        if settings.SMTP_USERNAME:
            server.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD)
        server.send_message(msg)


# Retained under the old private name for any existing caller.
_send_smtp = send_smtp


def send_event_alert(event_id: int, subject: str, summary: str,
                     recipients: Optional[List[str]] = None) -> bool:
    """Send one alert email for `event_id`.

    Raises on delivery failure (the dispatcher owns retry policy). Returns
    False only when the event itself is not alertable -- missing row, or
    alerts disabled -- which is a permanent condition retrying cannot fix.
    """
    if not settings.EMAIL_ENABLED:
        logger.info("Email alerts disabled via config; skipping event %s", event_id)
        return False

    recipients = list(recipients or settings.ALERT_EMAIL_RECIPIENTS)
    if not recipients:
        raise RuntimeError("No ALERT_EMAIL_RECIPIENTS configured")

    # Build the message inside the session, then send outside it: holding a DB
    # connection open across an SMTP round trip would tie up the pool.
    with session_scope() as db:
        event = repo.get_event_by_id(db, event_id)
        if event is None:
            logger.error("send_event_alert: event %s not found", event_id)
            return False
        camera = repo.get_camera_by_camera_id(db, event.camera_id)
        location = camera.location if camera else ""
        msg = build_message(db, event, location or "", recipients, subject, summary)

    send_smtp(msg)
    logger.info("Alert email sent for event %s to %d recipient(s)", event_id, len(recipients))
    return True


def send_unknown_person_alert(event_id: int, repeat_count: int = 1) -> bool:
    """Backward-compatible entry point for unknown-person events.

    `repeat_count` is how many times this same individual (by face-embedding
    similarity) has been seen on that camera within the tracking window --
    at or past `UNKNOWN_ESCALATION_SIGHTING_COUNT` the alert is escalated:
    a distinct subject prefix and wording calling out the repeat sighting,
    so it doesn't read as just another routine one-off detection.

    Now non-blocking: the work is handed to the async dispatcher, which fans it
    out to every enabled channel (email and WhatsApp) with retries.
    Returns True if at least one channel accepted the job.
    """
    from alerts import dispatch_event_alert
    from geofence import to_local

    with session_scope() as db:
        event = repo.get_event_by_id(db, event_id)
        if event is None:
            logger.error("send_unknown_person_alert: event %s not found", event_id)
            return False
        if event.event_type != EventType.UNKNOWN_PERSON_DETECTED:
            logger.warning(
                "Event %s is not UNKNOWN_PERSON_DETECTED; skipping alert", event_id
            )
            return False
        camera_id = event.camera_id
        timestamp = to_local(event.timestamp or datetime.utcnow()).strftime("%H:%M:%S")

    prefix = severity_prefix(EventType.UNKNOWN_PERSON_DETECTED.value)
    if repeat_count >= settings.UNKNOWN_ESCALATION_SIGHTING_COUNT:
        subject = f"{prefix} REPEAT SIGHTING - {settings.ALERT_EMAIL_SUBJECT_PREFIX} - {camera_id} @ {timestamp}"
        summary = (
            f"The same unidentified individual has now been seen {repeat_count} times on "
            f"{camera_id} within {settings.UNKNOWN_TRACK_WINDOW_SECONDS // 60} minutes. This "
            "may indicate loitering. Please review the attached snapshots and respond immediately."
        )
    else:
        subject = f"{prefix} {settings.ALERT_EMAIL_SUBJECT_PREFIX} - {camera_id} @ {timestamp}"
        summary = (
            "An unknown person was detected by the security monitoring system. "
            "Please review the attached snapshots and take appropriate action."
        )
    return dispatch_event_alert(event_id, subject, summary) > 0


def resend_alert(event_id: int) -> int:
    """Manually (re)dispatch the alert for an existing event, of any type.

    Backs the operator's "Send notification" button on the event log -- lets
    the email/WhatsApp pipeline be verified end-to-end against a past
    detection already in the database, without needing a live camera in
    frame. Reuses the event's own notes as the alert body rather than
    reconstructing one, so a resend reads the same as the original alert
    would have. Returns the number of channel jobs accepted (0 means no
    channel is enabled, or the event does not exist).
    """
    from alerts import dispatch_event_alert
    from geofence import to_local

    with session_scope() as db:
        event = repo.get_event_by_id(db, event_id)
        if event is None:
            logger.error("resend_alert: event %s not found", event_id)
            return 0
        event_type = (
            event.event_type.value if hasattr(event.event_type, "value") else str(event.event_type)
        )
        camera_id = event.camera_id
        timestamp = to_local(event.timestamp or datetime.utcnow()).strftime("%H:%M:%S")
        notes = event.notes or "A security event was recorded."

    presentation = _EVENT_PRESENTATION.get(event_type, _DEFAULT_PRESENTATION)
    subject = (
        f"{severity_prefix(event_type)} [CPBM VisionGuard] {presentation['headline']} "
        f"- {camera_id} @ {timestamp}"
    )
    return dispatch_event_alert(event_id, subject, notes)
