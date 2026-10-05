"""Asynchronous alert dispatcher tests.

Nothing here touches a real SMTP server or the Twilio API: the channel senders
are replaced with fakes, and the Twilio path is driven through a stub
`requests` module so the exact HTTP payload can be asserted.

The property that matters most is the first one tested: `submit()` returns
immediately even when a channel takes seconds, because a camera worker thread
calls it inline and any blocking there drops frames.
"""

from __future__ import annotations

import threading
import time
import types

import pytest

import alerts
from alerts import (
    AlertDispatcher,
    AlertDispatchError,
    AlertPermanentError,
    _send_whatsapp,
    enabled_channels,
    record_alert,
)
import repositories as repo
from models import Alert, AlertChannel, Camera, Event, EventStatus, EventType


@pytest.fixture
def dispatcher(api_settings):
    """A dispatcher with retry backoff removed so tests stay fast."""
    api_settings.ALERT_RETRY_BACKOFF_SECONDS = 0.0
    api_settings.ALERT_RETRY_ATTEMPTS = 3
    instance = AlertDispatcher(max_workers=2, max_pending=4).start()
    yield instance
    instance.shutdown(timeout=5)


@pytest.fixture
def event(db, cameras):
    row = Event(
        camera_id="CAM-01",
        event_type=EventType.UNKNOWN_PERSON_DETECTED,
        status=EventStatus.NEW,
        confidence=0.91,
    )
    repo.insert_event(db, row)
    return row


def wait_until(predicate, timeout=5.0):
    """Poll until `predicate` holds; returns whether it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class TestNonBlockingSubmission:
    def test_submit_returns_before_the_channel_finishes(self, dispatcher, event, monkeypatch):
        """The whole point of the dispatcher: the caller is never held up."""
        released = threading.Event()

        def slow_sender(event_id, subject, body):
            released.wait(timeout=5)
            return ["ops@example.com"]

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, slow_sender)

        started = time.monotonic()
        accepted = dispatcher.submit(event.id, "subject", "body", [AlertChannel.EMAIL])
        elapsed = time.monotonic() - started

        assert accepted == 1
        assert elapsed < 0.5, "submit() must not wait on delivery"
        released.set()
        assert wait_until(lambda: dispatcher.stats.snapshot()["delivered"] == 1)

    def test_delivery_records_an_alert_row_and_advances_the_event(
        self, dispatcher, db, event, monkeypatch
    ):
        monkeypatch.setitem(
            alerts._SENDERS, AlertChannel.EMAIL, lambda *a: ["ops@example.com"]
        )
        dispatcher.submit(event.id, "subject", "body", [AlertChannel.EMAIL])
        assert wait_until(lambda: db.alerts.count_documents({}) == 1)

        alert = Alert.from_doc(db.alerts.find_one())
        assert alert.email_sent is True
        assert alert.email_status == "sent"
        assert alert.channel == AlertChannel.EMAIL
        assert alert.recipients == "ops@example.com"
        assert repo.get_event_by_id(db, event.id).status == EventStatus.ALERTED

    def test_multiple_channels_each_get_a_job(self, dispatcher, event, monkeypatch):
        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, lambda *a: ["ops@x.com"])
        monkeypatch.setitem(alerts._SENDERS, AlertChannel.WHATSAPP, lambda *a: ["+100"])
        accepted = dispatcher.submit(
            event.id, "s", "b", [AlertChannel.EMAIL, AlertChannel.WHATSAPP]
        )
        assert accepted == 2
        assert wait_until(lambda: dispatcher.stats.snapshot()["delivered"] == 2)

    def test_no_enabled_channels_is_a_no_op(self, dispatcher, event):
        assert dispatcher.submit(event.id, "s", "b", []) == 0


class TestRetryBehaviour:
    def test_transient_failure_is_retried_then_succeeds(self, dispatcher, db, event, monkeypatch):
        calls = {"n": 0}

        def flaky(event_id, subject, body):
            calls["n"] += 1
            if calls["n"] < 3:
                raise AlertDispatchError("SMTP timeout")
            return ["ops@example.com"]

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, flaky)
        dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.stats.snapshot()["delivered"] == 1)
        assert calls["n"] == 3

        alert = Alert.from_doc(db.alerts.find_one())
        assert alert.email_sent is True
        assert alert.attempt_count == 3

    def test_exhausted_retries_record_a_failure(self, dispatcher, db, event, monkeypatch):
        def always_fails(event_id, subject, body):
            raise AlertDispatchError("connection refused")

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, always_fails)
        dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.stats.snapshot()["failed"] == 1)

        alert = Alert.from_doc(db.alerts.find_one())
        assert alert.email_sent is False
        assert "connection refused" in alert.email_status
        assert alert.attempt_count == 3
        assert repo.get_event_by_id(db, event.id).status == EventStatus.NEW

    def test_permanent_failure_is_not_retried(self, dispatcher, db, event, monkeypatch):
        """Retrying a misconfiguration only occupies a worker thread."""
        calls = {"n": 0}

        def misconfigured(event_id, subject, body):
            calls["n"] += 1
            raise AlertPermanentError("no recipients configured")

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, misconfigured)
        dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.stats.snapshot()["failed"] == 1)
        assert calls["n"] == 1, "a permanent error must abort the retry loop"

    def test_unexpected_exception_does_not_kill_the_worker(self, dispatcher, event, monkeypatch):
        def buggy(event_id, subject, body):
            raise KeyError("a channel bug")

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, buggy)
        dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.stats.snapshot()["failed"] == 1)

        # The pool must still deliver afterwards.
        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, lambda *a: ["ops@x.com"])
        dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.stats.snapshot()["delivered"] == 1)

    def test_backoff_grows_but_is_capped(self, api_settings):
        api_settings.ALERT_RETRY_BACKOFF_SECONDS = 2.0
        api_settings.ALERT_RETRY_BACKOFF_MAX_SECONDS = 10.0
        delays = [AlertDispatcher._backoff(n) for n in (1, 2, 3, 4, 10)]
        assert delays[:3] == [2.0, 4.0, 8.0]
        assert all(d <= 10.0 for d in delays)


class TestQueueBounds:
    def test_saturated_queue_drops_rather_than_blocking(self, api_settings, event, monkeypatch):
        """Back-pressure must never propagate to the camera thread."""
        api_settings.ALERT_RETRY_BACKOFF_SECONDS = 0.0
        release = threading.Event()

        def blocked(event_id, subject, body):
            release.wait(timeout=10)
            return ["ops@x.com"]

        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, blocked)
        dispatcher = AlertDispatcher(max_workers=1, max_pending=2).start()
        try:
            accepted = sum(
                dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL]) for _ in range(6)
            )
            assert accepted == 2, "only max_pending jobs may be accepted"
            assert dispatcher.stats.snapshot()["dropped"] == 4
        finally:
            release.set()
            dispatcher.shutdown(timeout=5)

    def test_dropped_alerts_are_still_recorded(self, api_settings, db, event, monkeypatch):
        release = threading.Event()
        monkeypatch.setitem(
            alerts._SENDERS, AlertChannel.EMAIL, lambda *a: (release.wait(10), ["x"])[1]
        )
        dispatcher = AlertDispatcher(max_workers=1, max_pending=1).start()
        try:
            for _ in range(3):
                dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
            assert wait_until(lambda: db.alerts.count_documents({}) >= 2)
            dropped = [Alert.from_doc(d) for d in db.alerts.find({"email_sent": False})]
            assert any("queue full" in a.email_status for a in dropped)
        finally:
            release.set()
            dispatcher.shutdown(timeout=5)

    def test_slots_are_released_after_delivery(self, dispatcher, event, monkeypatch):
        monkeypatch.setitem(alerts._SENDERS, AlertChannel.EMAIL, lambda *a: ["ops@x.com"])
        for _ in range(3):
            dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL])
        assert wait_until(lambda: dispatcher.pending() == 0)

    def test_submitting_after_shutdown_is_refused_not_raised(self, api_settings, event):
        dispatcher = AlertDispatcher(max_workers=1, max_pending=2).start()
        dispatcher.shutdown(timeout=2)
        assert dispatcher.submit(event.id, "s", "b", [AlertChannel.EMAIL]) == 0


class TestChannelSelection:
    def test_enabled_channels_follow_configuration(self, api_settings):
        api_settings.EMAIL_ENABLED = True
        api_settings.TWILIO_ENABLED = False
        assert enabled_channels() == [AlertChannel.EMAIL]

        api_settings.TWILIO_ENABLED = True
        assert set(enabled_channels()) == {AlertChannel.EMAIL, AlertChannel.WHATSAPP}

        api_settings.EMAIL_ENABLED = False
        assert enabled_channels() == [AlertChannel.WHATSAPP]


class _StubResponse:
    def __init__(self, status_code):
        self.status_code = status_code


class _StubRequests(types.ModuleType):
    """Minimal stand-in for the `requests` module."""

    class RequestException(Exception):
        pass

    def __init__(self, status_code=201, raise_exc=None):
        super().__init__("requests")
        self.calls = []
        self._status_code = status_code
        self._raise = raise_exc

    def post(self, url, data=None, auth=None, timeout=None):
        self.calls.append({"url": url, "data": data, "auth": auth, "timeout": timeout})
        if self._raise:
            raise self._raise
        return _StubResponse(self._status_code)


class TestWhatsAppChannel:
    """Twilio's REST API is called directly (no SDK), so the payload is asserted."""

    def _configure(self, api_settings):
        api_settings.TWILIO_ACCOUNT_SID = "AC-test-sid"
        api_settings.TWILIO_AUTH_TOKEN = "test-token"
        api_settings.TWILIO_WHATSAPP_FROM = "+14155238886"
        api_settings.TWILIO_WHATSAPP_TO = ["+923001234567"]

    def test_successful_send_builds_the_expected_request(self, api_settings, monkeypatch):
        self._configure(api_settings)
        stub = _StubRequests(status_code=201)
        monkeypatch.setitem(__import__("sys").modules, "requests", stub)

        recipients = _send_whatsapp(42, "Unknown person", "Detected on CAM-01")
        assert recipients == ["+923001234567"]

        call = stub.calls[0]
        assert "AC-test-sid" in call["url"] and call["url"].endswith("/Messages.json")
        assert call["data"]["From"] == "whatsapp:+14155238886"
        assert call["data"]["To"] == "whatsapp:+923001234567"
        assert "Unknown person" in call["data"]["Body"]
        assert call["auth"] == ("AC-test-sid", "test-token")

    def test_existing_whatsapp_prefix_is_not_doubled(self, api_settings, monkeypatch):
        self._configure(api_settings)
        api_settings.TWILIO_WHATSAPP_TO = ["whatsapp:+923001234567"]
        stub = _StubRequests(status_code=201)
        monkeypatch.setitem(__import__("sys").modules, "requests", stub)

        _send_whatsapp(42, "s", "b")
        assert stub.calls[0]["data"]["To"] == "whatsapp:+923001234567"

    @pytest.mark.parametrize("status_code", [429, 500, 503])
    def test_transient_http_errors_are_retryable(self, api_settings, monkeypatch, status_code):
        self._configure(api_settings)
        monkeypatch.setitem(
            __import__("sys").modules, "requests", _StubRequests(status_code=status_code)
        )
        with pytest.raises(AlertDispatchError) as exc:
            _send_whatsapp(42, "s", "b")
        assert not isinstance(exc.value, AlertPermanentError)

    def test_client_errors_are_permanent(self, api_settings, monkeypatch):
        """A 400 means a bad number or unverified sender -- retrying cannot help."""
        self._configure(api_settings)
        monkeypatch.setitem(__import__("sys").modules, "requests", _StubRequests(status_code=400))
        with pytest.raises(AlertPermanentError):
            _send_whatsapp(42, "s", "b")

    def test_missing_credentials_are_a_permanent_error(self, api_settings, monkeypatch):
        self._configure(api_settings)
        api_settings.TWILIO_ACCOUNT_SID = ""
        monkeypatch.setitem(__import__("sys").modules, "requests", _StubRequests())
        with pytest.raises(AlertPermanentError):
            _send_whatsapp(42, "s", "b")

    def test_missing_recipients_are_a_permanent_error(self, api_settings, monkeypatch):
        self._configure(api_settings)
        api_settings.TWILIO_WHATSAPP_TO = []
        monkeypatch.setitem(__import__("sys").modules, "requests", _StubRequests())
        with pytest.raises(AlertPermanentError):
            _send_whatsapp(42, "s", "b")

    def test_network_failure_is_retryable(self, api_settings, monkeypatch):
        self._configure(api_settings)
        stub = _StubRequests()
        stub._raise = _StubRequests.RequestException("connection reset")
        monkeypatch.setitem(__import__("sys").modules, "requests", stub)
        with pytest.raises(AlertDispatchError):
            _send_whatsapp(42, "s", "b")

    def test_long_bodies_are_truncated(self, api_settings, monkeypatch):
        self._configure(api_settings)
        stub = _StubRequests(status_code=201)
        monkeypatch.setitem(__import__("sys").modules, "requests", stub)
        _send_whatsapp(42, "subject", "x" * 5000)
        assert len(stub.calls[0]["data"]["Body"]) <= 1500


class TestRecordAlert:
    def test_resolved_events_are_not_downgraded(self, db, cameras):
        """An operator who already triaged an event must not see it flip back."""
        row = Event(
            camera_id="CAM-01", event_type=EventType.UNKNOWN_PERSON_DETECTED,
            status=EventStatus.RESOLVED,
        )
        repo.insert_event(db, row)
        record_alert(row.id, AlertChannel.EMAIL, True, "sent", 1, ["ops@x.com"])
        assert repo.get_event_by_id(db, row.id).status == EventStatus.RESOLVED

    def test_recording_for_a_missing_event_does_not_raise(self, db):
        record_alert(999_999, AlertChannel.EMAIL, False, "failed", 1)
