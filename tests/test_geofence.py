"""Geofence schedule, zone-authorisation, and absence-detection tests.

The pure time logic is tested directly against `EmployeeSchedule` rows, which
keeps the awkward cases -- overnight shifts, lunch breaks, DST-agnostic wall
clock times -- fast and deterministic.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

import geofence
from geofence import (
    active_occurrence,
    evaluate_recognition,
    is_on_shift,
    is_zone_authorized,
    last_seen_in_zone,
    local_zone,
    parse_hhmm,
    recently_alerted,
    sweep_absences,
    sweep_camera_health,
    to_local,
    to_utc_naive,
)
import repositories as repo
from models import CameraStatus, EmployeeSchedule, Event, EventStatus, EventType


def make_schedule(**overrides) -> EmployeeSchedule:
    """A day-shift schedule, unattached to a session unless a test adds it."""
    defaults = dict(
        id=1,
        employee_id_fk=1,
        zone_camera_ids=json.dumps(["CAM-01"]),
        weekdays="0,1,2,3,4",
        shift_start="09:00",
        shift_end="17:00",
        lunch_start=None,
        lunch_end=None,
        grace_minutes=10,
        is_active=True,
    )
    defaults.update(overrides)
    return EmployeeSchedule(**defaults)


def local_at(year, month, day, hour, minute=0) -> datetime:
    """A zone-aware local datetime in the configured timezone."""
    return datetime(year, month, day, hour, minute, tzinfo=local_zone())


# 2026-08-24 is a Monday; 2026-08-29 is a Saturday.
MONDAY = (2026, 8, 24)
SATURDAY = (2026, 8, 29)


class TestTimeParsing:
    @pytest.mark.parametrize("value,expected", [("09:00", (9, 0)), ("23:59", (23, 59)), ("00:00", (0, 0))])
    def test_valid_times(self, value, expected):
        parsed = parse_hhmm(value)
        assert (parsed.hour, parsed.minute) == expected

    @pytest.mark.parametrize("value", [None, "", "9am", "25:00", "abc", "09-00"])
    def test_invalid_times_return_none_rather_than_raising(self, value):
        assert parse_hhmm(value) is None

    def test_utc_local_roundtrip_is_lossless(self):
        original = datetime(2026, 8, 24, 12, 30)
        assert to_utc_naive(to_local(original)) == original

    def test_naive_input_is_treated_as_utc(self):
        local = to_local(datetime(2026, 8, 24, 0, 0))
        assert local.utcoffset() is not None
        assert local.astimezone(timezone.utc).hour == 0


class TestShiftWindows:
    def test_inside_the_shift(self):
        schedule = make_schedule()
        assert active_occurrence(schedule, local_at(*MONDAY, 12)) is not None

    @pytest.mark.parametrize("hour", [8, 17, 18, 23])
    def test_outside_the_shift(self, hour):
        """17:00 is the exclusive end, so the shift is over at exactly 17:00."""
        assert active_occurrence(make_schedule(), local_at(*MONDAY, hour)) is None

    def test_shift_start_is_inclusive(self):
        assert active_occurrence(make_schedule(), local_at(*MONDAY, 9)) is not None

    def test_non_working_day_is_never_on_shift(self):
        assert active_occurrence(make_schedule(), local_at(*SATURDAY, 12)) is None

    def test_weekend_schedule_activates_on_saturday(self):
        weekend = make_schedule(weekdays="5,6")
        assert active_occurrence(weekend, local_at(*SATURDAY, 12)) is not None
        assert active_occurrence(weekend, local_at(*MONDAY, 12)) is None

    def test_inactive_schedule_never_matches(self):
        assert active_occurrence(make_schedule(is_active=False), local_at(*MONDAY, 12)) is None

    def test_schedule_with_no_weekdays_never_matches(self):
        assert active_occurrence(make_schedule(weekdays=""), local_at(*MONDAY, 12)) is None

    def test_malformed_times_do_not_raise(self):
        assert active_occurrence(make_schedule(shift_start="oops"), local_at(*MONDAY, 12)) is None


class TestOvernightShifts:
    """22:00-06:00 spans midnight, so the run that covers 02:00 started
    *yesterday* -- the case a naive same-day comparison gets wrong."""

    NIGHT = dict(shift_start="22:00", shift_end="06:00")

    def test_before_midnight_is_on_shift(self):
        assert active_occurrence(make_schedule(**self.NIGHT), local_at(*MONDAY, 23)) is not None

    def test_after_midnight_belongs_to_the_previous_day(self):
        tuesday_2am = local_at(2026, 8, 25, 2)
        occurrence = active_occurrence(make_schedule(**self.NIGHT), tuesday_2am)
        assert occurrence is not None
        assert occurrence.start.date() == datetime(*MONDAY).date()

    def test_after_the_shift_ends(self):
        assert active_occurrence(make_schedule(**self.NIGHT), local_at(2026, 8, 25, 7)) is None

    def test_midday_gap_is_off_shift(self):
        assert active_occurrence(make_schedule(**self.NIGHT), local_at(*MONDAY, 12)) is None

    def test_saturday_night_shift_does_not_leak_into_a_non_working_monday(self):
        """A Friday-only night shift must not be considered active on Sunday."""
        friday_only = make_schedule(weekdays="4", **self.NIGHT)
        assert active_occurrence(friday_only, local_at(2026, 8, 30, 2)) is None  # Sunday 02:00


class TestLunchBreaks:
    LUNCH = dict(lunch_start="13:00", lunch_end="14:00")

    def test_on_shift_excludes_the_lunch_window(self):
        schedule = make_schedule(**self.LUNCH)
        at_lunch = to_utc_naive(local_at(*MONDAY, 13, 30))
        working = to_utc_naive(local_at(*MONDAY, 11, 0))
        assert is_on_shift(schedule, working) is True
        assert is_on_shift(schedule, at_lunch) is False

    def test_occurrence_still_covers_lunch(self):
        """Lunch is inside the shift; it only suppresses policy checks."""
        occurrence = active_occurrence(make_schedule(**self.LUNCH), local_at(*MONDAY, 13, 30))
        assert occurrence is not None and occurrence.is_lunch(local_at(*MONDAY, 13, 30))

    def test_lunch_boundaries(self):
        occurrence = active_occurrence(make_schedule(**self.LUNCH), local_at(*MONDAY, 12))
        assert occurrence.is_lunch(local_at(*MONDAY, 13, 0)) is True    # inclusive start
        assert occurrence.is_lunch(local_at(*MONDAY, 14, 0)) is False   # exclusive end

    def test_half_configured_lunch_is_ignored(self):
        occurrence = active_occurrence(make_schedule(lunch_start="13:00"), local_at(*MONDAY, 13, 30))
        assert occurrence.is_lunch(local_at(*MONDAY, 13, 30)) is False


class TestZoneAuthorization:
    def test_assigned_camera_is_authorized(self):
        assert is_zone_authorized(make_schedule(), "CAM-01") is True

    def test_unassigned_camera_is_not(self):
        assert is_zone_authorized(make_schedule(), "CAM-02") is False

    def test_multiple_zones(self):
        schedule = make_schedule(zone_camera_ids=json.dumps(["CAM-01", "CAM-02"]))
        assert is_zone_authorized(schedule, "CAM-01")
        assert is_zone_authorized(schedule, "CAM-02")
        assert not is_zone_authorized(schedule, "CAM-03")

    def test_legacy_csv_storage_is_accepted(self):
        """Older rows stored the list as CSV rather than JSON."""
        assert is_zone_authorized(make_schedule(zone_camera_ids="CAM-01,CAM-02"), "CAM-02")

    def test_corrupt_json_yields_no_zones(self):
        assert make_schedule(zone_camera_ids="[not json").zone_camera_id_list() == []

    def test_weekday_list_ignores_junk(self):
        assert make_schedule(weekdays="0,x,3,99,-1").weekday_list() == [0, 3]


class TestUnauthorizedZoneRule:
    """End-to-end against the database, using the real evaluate_recognition."""

    def _schedule_now(self, db, employee, cameras, zone, **overrides):
        """Create a schedule guaranteed to be active at this instant."""
        now_local = to_local(datetime.utcnow())
        schedule = EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(zone),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local - timedelta(hours=2)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=2)).strftime("%H:%M"),
            grace_minutes=0,
            is_active=True,
            **overrides,
        )
        repo.insert_schedule(db, schedule)
        return schedule

    def test_recognition_in_the_assigned_zone_raises_nothing(
        self, db, employee, cameras, api_settings
    ):
        self._schedule_now(db, employee, cameras, ["CAM-01"])
        assert evaluate_recognition(employee.id, "CAM-01") is None

    def test_recognition_outside_the_zone_raises_a_violation(
        self, db, employee, cameras, api_settings
    ):
        self._schedule_now(db, employee, cameras, ["CAM-01"])
        event_id = evaluate_recognition(employee.id, "CAM-02")
        assert event_id is not None

        event = repo.get_event_by_id(db, event_id)
        assert event.event_type == EventType.UNAUTHORIZED_ZONE
        assert event.camera_id == "CAM-02"
        assert event.person_id == employee.id
        assert "CAM-01" in event.notes

    def test_employee_without_a_schedule_is_not_geofenced(
        self, db, employee, cameras, api_settings
    ):
        assert evaluate_recognition(employee.id, "CAM-02") is None

    def test_repeat_violations_are_suppressed_within_the_window(
        self, db, employee, cameras, api_settings
    ):
        api_settings.GEOFENCE_UNAUTHORIZED_DEDUP_SECONDS = 900
        self._schedule_now(db, employee, cameras, ["CAM-01"])
        first = evaluate_recognition(employee.id, "CAM-02")
        second = evaluate_recognition(employee.id, "CAM-02")
        assert first is not None
        assert second is None, "an ongoing violation must alert once, not per frame"

    def test_disabled_geofencing_short_circuits(self, db, employee, cameras, api_settings):
        self._schedule_now(db, employee, cameras, ["CAM-01"])
        api_settings.GEOFENCE_ENABLED = False
        assert evaluate_recognition(employee.id, "CAM-02") is None

    def test_off_shift_movement_at_own_post_is_not_a_violation(
        self, db, employee, cameras, api_settings
    ):
        """Being seen at your own assigned camera outside the shift window is
        not itself suspicious (working late, arriving early)."""
        now_local = to_local(datetime.utcnow())
        repo.insert_schedule(db, EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(["CAM-01"]),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local + timedelta(hours=3)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=5)).strftime("%H:%M"),
            grace_minutes=0, is_active=True,
        ))
        assert evaluate_recognition(employee.id, "CAM-01") is None


class TestOffHoursZoneRule:
    """Rule 2: recognised outside duty hours, away from every camera assigned
    to the employee by any of their schedules."""

    def _off_shift_schedule(self, db, employee, zone, **overrides):
        now_local = to_local(datetime.utcnow())
        schedule = EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(zone),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local + timedelta(hours=3)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=5)).strftime("%H:%M"),
            grace_minutes=0,
            is_active=True,
            **overrides,
        )
        repo.insert_schedule(db, schedule)
        return schedule

    def test_off_shift_movement_away_from_post_raises_a_high_alert(
        self, db, employee, cameras, api_settings
    ):
        self._off_shift_schedule(db, employee, ["CAM-01"])
        event_id = evaluate_recognition(employee.id, "CAM-02")
        assert event_id is not None

        event = repo.get_event_by_id(db, event_id)
        assert event.event_type == EventType.EMPLOYEE_OUT_OF_HOURS_ZONE
        assert event.camera_id == "CAM-02"
        assert event.person_id == employee.id
        assert "CAM-01" in event.notes

    def test_off_shift_movement_at_own_post_raises_nothing(
        self, db, employee, cameras, api_settings
    ):
        self._off_shift_schedule(db, employee, ["CAM-01"])
        assert evaluate_recognition(employee.id, "CAM-01") is None

    def test_employee_without_a_schedule_is_not_geofenced_off_shift(
        self, db, employee, cameras, api_settings
    ):
        assert evaluate_recognition(employee.id, "CAM-02") is None

    def test_repeat_off_hours_violations_are_suppressed_within_the_window(
        self, db, employee, cameras, api_settings
    ):
        api_settings.GEOFENCE_OFF_HOURS_DEDUP_SECONDS = 900
        self._off_shift_schedule(db, employee, ["CAM-01"])
        first = evaluate_recognition(employee.id, "CAM-02")
        second = evaluate_recognition(employee.id, "CAM-02")
        assert first is not None
        assert second is None, "an ongoing off-hours violation must alert once, not per frame"

    def test_disabled_geofencing_short_circuits(self, db, employee, cameras, api_settings):
        self._off_shift_schedule(db, employee, ["CAM-01"])
        api_settings.GEOFENCE_ENABLED = False
        assert evaluate_recognition(employee.id, "CAM-02") is None


class TestAlertSeverity:
    """Subject-line severity tagging: HIGH for unknown/zone violations,
    STANDARD for an on-shift absence."""

    def test_unknown_person_is_high(self):
        from notifier import severity_prefix

        assert severity_prefix(EventType.UNKNOWN_PERSON_DETECTED.value) == "[HIGH ALERT]"

    def test_unauthorized_zone_is_high(self):
        from notifier import severity_prefix

        assert severity_prefix(EventType.UNAUTHORIZED_ZONE.value) == "[HIGH ALERT]"

    def test_off_hours_zone_is_high(self):
        from notifier import severity_prefix

        assert severity_prefix(EventType.EMPLOYEE_OUT_OF_HOURS_ZONE.value) == "[HIGH ALERT]"

    def test_missing_from_zone_is_standard(self):
        from notifier import severity_prefix

        assert severity_prefix(EventType.EMPLOYEE_MISSING_FROM_ZONE.value) == "[ALERT]"


class TestAbsenceSweep:
    def _long_shift(self, db, employee, zone, grace=0):
        now_local = to_local(datetime.utcnow())
        schedule = EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(zone),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local - timedelta(hours=4)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=4)).strftime("%H:%M"),
            grace_minutes=grace, is_active=True,
        )
        repo.insert_schedule(db, schedule)
        return schedule

    def test_unseen_employee_on_shift_is_reported(self, db, employee, cameras, api_settings):
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        self._long_shift(db, employee, ["CAM-01"])

        raised = sweep_absences()
        assert len(raised) == 1
        event = repo.get_event_by_id(db, raised[0])
        assert event.event_type == EventType.EMPLOYEE_MISSING_FROM_ZONE
        assert event.person_id == employee.id
        assert "not seen at all" in event.notes

    def test_recently_seen_employee_is_not_reported(self, db, employee, cameras, api_settings):
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        self._long_shift(db, employee, ["CAM-01"])
        repo.insert_event(db, Event(
            timestamp=datetime.utcnow() - timedelta(minutes=2),
            camera_id="CAM-01", event_type=EventType.EMPLOYEE_RECOGNIZED,
            person_id=employee.id,
        ))
        assert sweep_absences() == []

    def test_a_sighting_on_an_unassigned_camera_does_not_count(
        self, db, employee, cameras, api_settings
    ):
        """Being seen somewhere else is not being present in your own zone."""
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        self._long_shift(db, employee, ["CAM-01"])
        repo.insert_event(db, Event(
            timestamp=datetime.utcnow() - timedelta(minutes=1),
            camera_id="CAM-02", event_type=EventType.EMPLOYEE_RECOGNIZED,
            person_id=employee.id,
        ))
        assert len(sweep_absences()) == 1

    def test_stale_sighting_still_triggers(self, db, employee, cameras, api_settings):
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        self._long_shift(db, employee, ["CAM-01"])
        repo.insert_event(db, Event(
            timestamp=datetime.utcnow() - timedelta(minutes=45),
            camera_id="CAM-01", event_type=EventType.EMPLOYEE_RECOGNIZED,
            person_id=employee.id,
        ))
        raised = sweep_absences()
        assert len(raised) == 1
        assert "last seen" in repo.get_event_by_id(db, raised[0]).notes

    def test_absence_is_reported_once_per_window(self, db, employee, cameras, api_settings):
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        api_settings.GEOFENCE_ABSENCE_DEDUP_SECONDS = 3600
        self._long_shift(db, employee, ["CAM-01"])
        assert len(sweep_absences()) == 1
        assert sweep_absences() == [], "the sweep must not alert every five minutes"

    def test_off_shift_employees_are_ignored(self, db, employee, cameras, api_settings):
        now_local = to_local(datetime.utcnow())
        repo.insert_schedule(db, EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(["CAM-01"]),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local + timedelta(hours=2)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=6)).strftime("%H:%M"),
            grace_minutes=0, is_active=True,
        ))
        assert sweep_absences() == []

    def test_grace_period_suppresses_an_early_report(self, db, employee, cameras, api_settings):
        """Someone whose shift just started has not had time to be seen."""
        api_settings.GEOFENCE_ABSENCE_GRACE_MINUTES = 20
        now_local = to_local(datetime.utcnow())
        repo.insert_schedule(db, EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps(["CAM-01"]),
            weekdays=",".join(str(d) for d in range(7)),
            shift_start=(now_local - timedelta(minutes=5)).strftime("%H:%M"),
            shift_end=(now_local + timedelta(hours=4)).strftime("%H:%M"),
            grace_minutes=0, is_active=True,
        ))
        assert sweep_absences() == []

    def test_disabled_geofencing_skips_the_sweep(self, db, employee, cameras, api_settings):
        self._long_shift(db, employee, ["CAM-01"])
        api_settings.GEOFENCE_ENABLED = False
        assert sweep_absences() == []


class TestDatabaseHelpers:
    def test_last_seen_in_zone_returns_the_most_recent(self, db, employee, cameras):
        since = datetime.utcnow() - timedelta(hours=1)
        newest = datetime.utcnow() - timedelta(minutes=5)
        for offset in (50, 30, 5):
            repo.insert_event(db, Event(
                timestamp=datetime.utcnow() - timedelta(minutes=offset),
                camera_id="CAM-01", event_type=EventType.EMPLOYEE_RECOGNIZED,
                person_id=employee.id,
            ))
        found = last_seen_in_zone(db, employee.id, ["CAM-01"], since)
        assert found is not None
        assert abs((found - newest).total_seconds()) < 5

    def test_last_seen_with_no_cameras_is_none(self, db, employee):
        assert last_seen_in_zone(db, employee.id, [], datetime.utcnow()) is None

    def test_recently_alerted_respects_the_window(self, db, employee, cameras):
        repo.insert_event(db, Event(
            timestamp=datetime.utcnow() - timedelta(minutes=30),
            camera_id="CAM-01", event_type=EventType.UNAUTHORIZED_ZONE,
            person_id=employee.id,
        ))
        assert recently_alerted(db, employee.id, EventType.UNAUTHORIZED_ZONE, 3600) is True
        assert recently_alerted(db, employee.id, EventType.UNAUTHORIZED_ZONE, 600) is False
        assert recently_alerted(db, employee.id, EventType.UNAUTHORIZED_ZONE, 0) is False


class TestCameraHealthSweep:
    """Rule 4: a camera assigned to at least one active schedule's zone that
    is disconnected raises an alert, repeats hourly while unacknowledged, and
    goes quiet once reviewed -- until a fresh disconnect starts a new outage.
    """

    def _zone_schedule(self, db, employee, camera_id):
        """An active schedule whose shift window is irrelevant -- Rule 4
        applies regardless of whether anyone is currently on shift."""
        schedule = EmployeeSchedule(
            employee_id_fk=employee.id,
            zone_camera_ids=json.dumps([camera_id]),
            weekdays="0,1,2,3,4,5,6",
            shift_start="00:00",
            shift_end="23:59",
            is_active=True,
        )
        repo.insert_schedule(db, schedule)
        return schedule

    def test_disconnected_zoned_camera_raises_immediately(self, db, employee, cameras):
        self._zone_schedule(db, employee, cameras[0].camera_id)
        raised = sweep_camera_health()
        assert len(raised) == 1
        event = repo.get_event_by_id(db, raised[0])
        assert event.event_type == EventType.CAMERA_OFFLINE
        assert event.camera_id == cameras[0].camera_id
        assert event.person_id is None

    def test_camera_not_in_any_zone_is_ignored(self, db, employee, cameras):
        assert sweep_camera_health() == []

    def test_disabled_camera_is_never_flagged(self, db, employee, cameras):
        repo.update_camera_status(
            db, cameras[0].camera_id, CameraStatus.DISABLED, last_heartbeat=None, last_error=None
        )
        self._zone_schedule(db, employee, cameras[0].camera_id)
        assert sweep_camera_health() == []

    def test_repeat_is_suppressed_within_the_window(self, db, employee, cameras):
        self._zone_schedule(db, employee, cameras[0].camera_id)
        first = sweep_camera_health()
        assert len(first) == 1
        assert sweep_camera_health() == [], "must not repeat before the interval elapses"

    def test_repeat_fires_after_the_interval_elapses(self, db, employee, cameras, api_settings):
        api_settings.CAMERA_OFFLINE_ALERT_INTERVAL_MINUTES = 60
        self._zone_schedule(db, employee, cameras[0].camera_id)
        now = datetime.utcnow()
        first = sweep_camera_health(now)
        assert len(first) == 1
        assert sweep_camera_health(now + timedelta(minutes=30)) == []
        later = sweep_camera_health(now + timedelta(minutes=61))
        assert len(later) == 1
        assert later[0] != first[0]

    def test_acknowledged_alert_suppresses_further_repeats(self, db, employee, cameras):
        self._zone_schedule(db, employee, cameras[0].camera_id)
        now = datetime.utcnow()
        first = sweep_camera_health(now)
        assert len(first) == 1
        repo.update_event_status(db, first[0], EventStatus.REVIEWED)
        assert sweep_camera_health(now + timedelta(hours=5)) == [], (
            "an acknowledged outage must stay quiet no matter how much time passes"
        )

    def test_fresh_disconnect_after_reconnect_alerts_again_despite_prior_review(
        self, db, employee, cameras
    ):
        self._zone_schedule(db, employee, cameras[0].camera_id)
        now = datetime.utcnow()
        first = sweep_camera_health(now)
        repo.update_event_status(db, first[0], EventStatus.REVIEWED)

        # Camera reconnects -- last_heartbeat advances, closing out the outage.
        reconnected_at = now + timedelta(minutes=10)
        repo.update_camera_status(
            db, cameras[0].camera_id, CameraStatus.ONLINE,
            last_heartbeat=reconnected_at, last_error=None,
        )
        assert sweep_camera_health(reconnected_at) == [], "an online camera is never flagged"

        # ...then drops again: a brand new outage, despite the old event being reviewed.
        repo.update_camera_status(
            db, cameras[0].camera_id, CameraStatus.RECONNECTING,
            last_heartbeat=None, last_error="stream did not open",
        )
        second = sweep_camera_health(reconnected_at + timedelta(minutes=5))
        assert len(second) == 1
        assert second[0] != first[0]

    def test_disabled_geofencing_short_circuits(self, db, employee, cameras, api_settings):
        self._zone_schedule(db, employee, cameras[0].camera_id)
        api_settings.GEOFENCE_ENABLED = False
        assert sweep_camera_health() == []
