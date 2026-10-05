"""
reporter.py
-----------
Automated PDF security report generation using ReportLab.

Supports daily / weekly / monthly reports containing:
- Summary KPIs (employees recognized, unknown persons detected, alerts sent)
- Employee absence list (geofence Rule 3 violations), visually flagged
- Unknown-person detection gallery (the actual captured face snapshots)
- Full event timeline table (time, camera, event type, status, confidence)
- Per-camera summary metrics table
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Literal, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import repositories as repo
from config import settings
from database import session_scope
from logging_utils import db_log, get_logger
from models import Event, EventType

logger = get_logger("reporter")

# Matches notifier.py's presentation colour for this event type, so the
# "stands out" amber in an alert email and in the report mean the same thing.
_ABSENCE_COLOUR = "#a16207"
_ABSENCE_ROW_BG = "#fef3c7"

# Max width/height a snapshot is scaled to in the gallery -- large enough to
# actually identify someone, small enough that a busy period's report stays a
# reasonable size and lays out predictably.
_SNAPSHOT_MAX_WIDTH = 140
_SNAPSHOT_MAX_HEIGHT = 140

ReportPeriod = Literal["daily", "weekly", "monthly"]


@dataclass
class ReportRange:
    label: str
    start: datetime
    end: datetime


def compute_range(period: ReportPeriod, as_of: Optional[datetime] = None) -> ReportRange:
    as_of = as_of or datetime.utcnow()
    end = as_of
    if period == "daily":
        start = end - timedelta(days=1)
        label = f"Daily Report — {start.strftime('%Y-%m-%d')}"
    elif period == "weekly":
        start = end - timedelta(days=7)
        label = f"Weekly Report — {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}"
    elif period == "monthly":
        start = end - timedelta(days=30)
        label = f"Monthly Report — {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}"
    else:
        raise ValueError(f"Unknown report period: {period}")
    return ReportRange(label=label, start=start, end=end)


def _fetch_summary(db, rng: ReportRange) -> dict:
    total_recognized = repo.count_events(
        db, event_type=EventType.EMPLOYEE_RECOGNIZED, ts_gte=rng.start, ts_lte=rng.end
    )
    total_unknown = repo.count_events(
        db, event_type=EventType.UNKNOWN_PERSON_DETECTED, ts_gte=rng.start, ts_lte=rng.end
    )

    total_alerts = repo.count_alerts_for_events_in_range(db, rng.start, rng.end)
    # Alert.email_sent means "delivered" for whichever channel the row is on
    # (email or WhatsApp -- see the model's docstring), so this is every
    # successful delivery across both channels, not email-only.
    alerts_sent_ok = repo.count_alerts_for_events_in_range(db, rng.start, rng.end, sent_only=True)

    return {
        "total_recognized": total_recognized,
        "total_unknown": total_unknown,
        "total_alerts": total_alerts,
        "alerts_sent_ok": alerts_sent_ok,
    }


def _fetch_timeline(db, rng: ReportRange, limit: int = 500) -> List[Event]:
    return repo.list_events(db, ts_gte=rng.start, ts_lte=rng.end, sort_desc=False, limit=limit)


def _fetch_camera_summary(db, rng: ReportRange) -> List[dict]:
    rows = repo.aggregate_event_counts_by_camera_and_type(db, rng.start, rng.end)
    per_camera: dict = {}
    for camera_id, event_type, count in rows:
        entry = per_camera.setdefault(camera_id, {"camera_id": camera_id, "recognized": 0, "unknown": 0, "other": 0})
        et = event_type.value if hasattr(event_type, "value") else str(event_type)
        if et == EventType.EMPLOYEE_RECOGNIZED.value:
            entry["recognized"] += count
        elif et == EventType.UNKNOWN_PERSON_DETECTED.value:
            entry["unknown"] += count
        else:
            entry["other"] += count
    return sorted(per_camera.values(), key=lambda e: e["camera_id"])


def _fetch_absences(db, rng: ReportRange) -> List[Event]:
    return repo.list_events(
        db, event_type=EventType.EMPLOYEE_MISSING_FROM_ZONE,
        ts_gte=rng.start, ts_lte=rng.end, sort_desc=False,
    )


def _fetch_unknown_detections(db, rng: ReportRange) -> List[Event]:
    return repo.list_events(
        db, event_type=EventType.UNKNOWN_PERSON_DETECTED,
        ts_gte=rng.start, ts_lte=rng.end, sort_desc=False,
    )


def _scaled_image(path: str, max_width: float, max_height: float) -> Optional[Image]:
    """A ReportLab Image flowable scaled to fit within max_width/max_height,
    preserving aspect ratio. Returns None if the file is missing or unreadable
    -- a snapshot the retention job already cleaned up must degrade the report
    gracefully, not break generation."""
    if not path or not os.path.isfile(path):
        return None
    try:
        native_width, native_height = ImageReader(path).getSize()
    except Exception:
        logger.warning("Could not read snapshot for report: %s", path)
        return None
    scale = min(max_width / native_width, max_height / native_height, 1.0)
    return Image(path, width=native_width * scale, height=native_height * scale)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", fontSize=20, leading=24, spaceAfter=6,
                               textColor=colors.HexColor("#111827"), fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="ReportSubtitle", fontSize=11, leading=14,
                               textColor=colors.HexColor("#6b7280"), spaceAfter=18))
    styles.add(ParagraphStyle(name="SectionHeader", fontSize=14, leading=18, spaceBefore=16,
                               spaceAfter=8, textColor=colors.HexColor("#b91c1c"), fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle(name="Caption", fontSize=9, leading=12, spaceAfter=4,
                               textColor=colors.HexColor("#374151")))
    return styles


def generate_report(period: ReportPeriod, as_of: Optional[datetime] = None) -> str:
    """Generates a PDF report for the given period and returns its file path."""
    rng = compute_range(period, as_of)
    styles = _styles()

    filename = f"visionguard_{period}_report_{rng.end.strftime('%Y%m%d_%H%M%S')}.pdf"
    output_path = os.path.join(settings.REPORT_OUTPUT_DIR, filename)

    with session_scope() as db:
        summary = _fetch_summary(db, rng)
        timeline = _fetch_timeline(db, rng)
        camera_summary = _fetch_camera_summary(db, rng)
        absences = _fetch_absences(db, rng)
        unknown_detections = _fetch_unknown_detections(db, rng)
        employees_by_id = repo.get_employees_by_ids(db, [e.person_id for e in absences])

        # Materialize the fields we need while the session is open
        timeline_rows = [
            (
                e.timestamp.strftime("%Y-%m-%d %H:%M:%S") if e.timestamp else "",
                e.camera_id,
                e.event_type.value if hasattr(e.event_type, "value") else str(e.event_type),
                e.status.value if hasattr(e.status, "value") else str(e.status),
                f"{e.confidence:.2%}" if e.confidence is not None else "N/A",
            )
            for e in timeline
        ]
        absence_rows = [
            (
                e.timestamp.strftime("%Y-%m-%d %H:%M:%S") if e.timestamp else "",
                employees_by_id[e.person_id].name if e.person_id in employees_by_id else "Unknown",
                e.notes or "",
            )
            for e in absences
        ]
        detection_rows = [
            (
                e.timestamp.strftime("%Y-%m-%d %H:%M:%S") if e.timestamp else "",
                e.camera_id,
                f"{e.confidence:.2%}" if e.confidence is not None else "N/A",
                e.snapshot_face_path or e.snapshot_frame_path,
            )
            for e in unknown_detections
        ]

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        topMargin=18 * mm,
        bottomMargin=16 * mm,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        title=f"CPBM VisionGuard — {rng.label}",
    )

    story = []
    story.append(Paragraph("CPBM VisionGuard", styles["ReportTitle"]))
    story.append(Paragraph(rng.label, styles["ReportSubtitle"]))
    story.append(Paragraph(
        f"Generated on {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC", styles["ReportSubtitle"]
    ))

    # --- KPI summary table -------------------------------------------------
    story.append(Paragraph("Summary", styles["SectionHeader"]))
    kpi_data = [
        ["Metric", "Value"],
        ["Total Employees Recognized", str(summary["total_recognized"])],
        ["Unknown Persons Detected", str(summary["total_unknown"])],
        ["Total Alerts Triggered", str(summary["total_alerts"])],
        ["Alerts Successfully Delivered", str(summary["alerts_sent_ok"])],
    ]
    kpi_table = Table(kpi_data, colWidths=[280, 200])
    kpi_table.setStyle(_table_style(header_bg="#111827"))
    story.append(kpi_table)

    # --- Per-camera summary -------------------------------------------------
    story.append(Paragraph("Summary by Camera", styles["SectionHeader"]))
    if camera_summary:
        cam_data = [["Camera ID", "Recognized", "Unknown", "Other Events"]]
        for row in camera_summary:
            cam_data.append([row["camera_id"], str(row["recognized"]), str(row["unknown"]), str(row["other"])])
        cam_table = Table(cam_data, colWidths=[160, 120, 120, 120])
        cam_table.setStyle(_table_style(header_bg="#1f2937"))
        story.append(cam_table)
    else:
        story.append(Paragraph("No camera activity in this period.", styles["Normal"]))

    # --- Employee absences --------------------------------------------------
    # No snapshot exists for an absence (nothing was captured -- that's the
    # point), so these are flagged visually instead: an amber section and row
    # colour matching the same event type's alert-email styling in notifier.py.
    story.append(Paragraph("Employee Absences", styles["SectionHeader"]))
    if absence_rows:
        absence_data = [["Time", "Employee", "Details"]]
        absence_data.extend(list(row) for row in absence_rows)
        absence_table = Table(absence_data, colWidths=[110, 120, 250], repeatRows=1)
        absence_table.setStyle(_table_style(header_bg=_ABSENCE_COLOUR, row_bg=_ABSENCE_ROW_BG))
        story.append(absence_table)
    else:
        story.append(Paragraph("No employees were flagged absent from their zone in this period.", styles["Normal"]))

    # --- Unknown person detections (photo gallery) ---------------------------
    story.append(Paragraph("Unknown Person Detections", styles["SectionHeader"]))
    if detection_rows:
        for ts, camera_id, confidence, snapshot_path in detection_rows:
            caption = Paragraph(
                f"<b>{ts}</b> &middot; {camera_id} &middot; confidence {confidence}", styles["Caption"]
            )
            snapshot = _scaled_image(snapshot_path, _SNAPSHOT_MAX_WIDTH, _SNAPSHOT_MAX_HEIGHT)
            if snapshot is None:
                snapshot = Paragraph("(snapshot no longer available)", styles["Caption"])
            story.append(KeepTogether([caption, snapshot, Spacer(1, 10)]))
    else:
        story.append(Paragraph("No unknown persons were detected in this period.", styles["Normal"]))

    # --- Event timeline -------------------------------------------------
    story.append(Paragraph("Event Timeline", styles["SectionHeader"]))
    if timeline_rows:
        timeline_data = [["Time", "Camera", "Event Type", "Status", "Confidence"]]
        timeline_data.extend(list(row) for row in timeline_rows)
        timeline_table = Table(timeline_data, colWidths=[110, 80, 150, 80, 90], repeatRows=1)
        timeline_table.setStyle(_table_style(header_bg="#b91c1c", font_size=8))
        story.append(timeline_table)
    else:
        story.append(Paragraph("No events recorded in this period.", styles["Normal"]))

    doc.build(story)
    logger.info("Generated %s report: %s", period, output_path)
    db_log("INFO", f"Generated {period} report: {output_path}", "reporter")
    return output_path


def _table_style(header_bg: str, font_size: int = 9, row_bg: Optional[str] = None) -> TableStyle:
    """`row_bg` renders every data row in one flat colour instead of the
    default white/grey zebra stripe -- used to make a table visually stand
    out (e.g. employee absences) rather than blend in with the rest."""
    row_backgrounds = [colors.HexColor(row_bg)] if row_bg else [colors.white, colors.HexColor("#f3f4f6")]
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), row_backgrounds),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ])
