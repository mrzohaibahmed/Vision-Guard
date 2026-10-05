"""RTSP connection-string, redaction, and credential-vault tests.

The password used throughout is the shape that actually breaks naive URL
building: '@wk:w/rd#1' contains the userinfo separator, so an unencoded
concatenation produces a URL pointing at the wrong host entirely.
"""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from camera_config import (
    REDACTED,
    WEBCAM_HOST,
    StreamEndpoint,
    build_anonymous_rtsp_url,
    build_rtsp_url,
    credentials_from_url,
    endpoint_for_camera,
    ffmpeg_capture_options,
    is_webcam_capture_source,
    parse_rtsp_url,
    parse_webcam_device_index,
    redact_rtsp_url,
    resolve_stream_url,
    scrub_secret,
    webcam_capture_source,
    webcam_display_url,
)
from config import RtspCredential

AWKWARD_PASSWORD = "@wk:w/rd#1"
CAM_01_HOST = "192.168.10.29"   # gate pillar
CAM_02_HOST = "192.168.10.56"   # roof top


class TestBuildRtspUrl:
    def test_password_with_at_sign_is_percent_encoded(self):
        """Without encoding, '@' would split the authority at the wrong point."""
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        assert "%40wk%3Aw%2Frd%231" in url
        assert url.count("@") == 1, "only the userinfo separator may be a literal '@'"
        assert urlsplit(url).hostname == CAM_01_HOST
        assert urlsplit(url).port == 554

    @pytest.mark.parametrize("password", ["p@ss:word", "a/b/c", "pa ss", "?query#frag", "100%sure"])
    def test_special_characters_never_corrupt_the_host(self, password):
        url = build_rtsp_url(CAM_02_HOST, "admin", password)
        assert urlsplit(url).hostname == CAM_02_HOST
        assert urlsplit(url).port == 554

    def test_both_project_cameras_build_correctly(self):
        """CAM-01 is the gate pillar (.29); CAM-02 is the roof top (.56)."""
        cam1 = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        cam2 = build_rtsp_url(CAM_02_HOST, "admin", AWKWARD_PASSWORD)
        assert urlsplit(cam1).hostname == CAM_01_HOST
        assert urlsplit(cam2).hostname == CAM_02_HOST
        assert cam1 != cam2

    def test_path_is_normalised(self):
        assert build_rtsp_url(CAM_01_HOST, "u", "p", path="stream2").endswith("/stream2")
        assert build_rtsp_url(CAM_01_HOST, "u", "p", path="/stream2").endswith("/stream2")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"host": "", "username": "u", "password": "p"},
            {"host": "h", "username": "", "password": "p"},
            {"host": "h", "username": "u", "password": ""},
            {"host": "not a host", "username": "u", "password": "p"},
        ],
    )
    def test_missing_or_invalid_inputs_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            build_rtsp_url(**kwargs)

    @pytest.mark.parametrize("port", [0, -1, 65536, 99999])
    def test_out_of_range_port_is_rejected(self, port):
        with pytest.raises(ValueError):
            build_rtsp_url(CAM_01_HOST, "u", "p", port=port)

    def test_newline_injection_in_path_is_rejected(self):
        with pytest.raises(ValueError):
            build_rtsp_url(CAM_01_HOST, "u", "p", path="/stream\r\nDESCRIBE evil")

    def test_anonymous_url_has_no_userinfo(self):
        url = build_anonymous_rtsp_url(CAM_01_HOST)
        assert "@" not in url
        assert urlsplit(url).hostname == CAM_01_HOST


class TestRedaction:
    def test_password_is_replaced(self):
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        redacted = redact_rtsp_url(url)
        assert REDACTED in redacted
        assert "%40wk%3Aw%2Frd%231" not in redacted
        assert AWKWARD_PASSWORD not in redacted
        assert CAM_01_HOST in redacted, "the host stays visible for diagnostics"

    def test_url_without_credentials_is_unchanged(self):
        url = build_anonymous_rtsp_url(CAM_02_HOST)
        assert redact_rtsp_url(url) == url

    @pytest.mark.parametrize("value", ["", None])
    def test_empty_input_is_safe(self, value):
        assert redact_rtsp_url(value) == ""

    def test_unparseable_input_is_redacted_wholesale(self):
        assert redact_rtsp_url("://:::not-a-url") == REDACTED


class TestScrubSecret:
    """scrub_secret handles arbitrary backend error text (not necessarily a
    clean URL) that may echo the password, raw or percent-encoded."""

    def test_strips_raw_password_from_error_text(self):
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        error_text = f"[tcp] Connection to tcp://admin:{AWKWARD_PASSWORD}@{CAM_01_HOST} failed"
        scrubbed = scrub_secret(error_text, url)
        assert AWKWARD_PASSWORD not in scrubbed
        assert REDACTED in scrubbed

    def test_strips_percent_encoded_password_from_error_text(self):
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        encoded_pw = urlsplit(url).password
        error_text = f"open failed for admin:{encoded_pw}@{CAM_01_HOST}"
        scrubbed = scrub_secret(error_text, url)
        assert encoded_pw not in scrubbed
        assert REDACTED in scrubbed

    def test_text_without_the_password_is_unchanged(self):
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        assert scrub_secret("generic timeout error", url) == "generic timeout error"

    def test_url_without_credentials_leaves_text_unchanged(self):
        url = build_anonymous_rtsp_url(CAM_02_HOST)
        assert scrub_secret("some error", url) == "some error"

    @pytest.mark.parametrize("text,url", [("", "irrelevant"), ("error", ""), (None, "x"), ("x", None)])
    def test_empty_input_is_safe(self, text, url):
        assert scrub_secret(text, url) == (text or "")


class TestParsing:
    def test_credentials_are_discarded_on_parse(self):
        """parse_rtsp_url is the migration path; it must not carry the secret."""
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD, path="/stream1")
        endpoint = parse_rtsp_url(url)
        assert endpoint.host == CAM_01_HOST
        assert endpoint.port == 554
        assert endpoint.path == "/stream1"
        assert AWKWARD_PASSWORD not in repr(endpoint)
        assert "admin" not in repr(endpoint)

    def test_credentials_from_url_decodes_percent_encoding(self):
        url = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        credential = credentials_from_url(url)
        assert credential.username == "admin"
        assert credential.password == AWKWARD_PASSWORD

    def test_credentials_from_url_returns_none_when_absent(self):
        assert credentials_from_url(build_anonymous_rtsp_url(CAM_01_HOST)) is None
        assert credentials_from_url("") is None

    @pytest.mark.parametrize("url", ["http://example.com/stream", "not-a-url", "rtsp://"])
    def test_non_rtsp_input_is_rejected(self, url):
        with pytest.raises(ValueError):
            parse_rtsp_url(url)


class TestStreamEndpoint:
    def test_redacted_url_never_exposes_a_secret(self, api_settings):
        api_settings.RTSP_CREDENTIALS = {
            "CAM-01": RtspCredential(username="admin", password=AWKWARD_PASSWORD)
        }
        endpoint = StreamEndpoint(host=CAM_01_HOST, credential_ref="CAM-01")
        display = endpoint.redacted_url()
        assert AWKWARD_PASSWORD not in display
        assert "%40wk%3Aw%2Frd%231" not in display
        assert REDACTED in display

    def test_url_injects_the_vault_credential(self, api_settings):
        credential = RtspCredential(username="admin", password=AWKWARD_PASSWORD)
        endpoint = StreamEndpoint(host=CAM_01_HOST, credential_ref="CAM-01")
        assert "%40wk%3Aw%2Frd%231" in endpoint.url(credential)

    def test_url_without_credential_is_anonymous(self):
        assert "@" not in StreamEndpoint(host=CAM_01_HOST).url(None)

    def test_incomplete_credential_is_treated_as_absent(self):
        partial = RtspCredential(username="admin", password="")
        assert "@" not in StreamEndpoint(host=CAM_01_HOST).url(partial)

    def test_unreachable_host_returns_false_rather_than_raising(self):
        # TEST-NET-1 (RFC 5737) is guaranteed non-routable.
        assert StreamEndpoint(host="192.0.2.1", port=554).is_reachable(timeout_seconds=0.2) is False


class _Row:
    """Stand-in for a Camera ORM row."""

    def __init__(self, **kwargs):
        self.camera_id = kwargs.get("camera_id", "CAM-01")
        self.stream_host = kwargs.get("stream_host", "")
        self.stream_port = kwargs.get("stream_port")
        self.stream_path = kwargs.get("stream_path", "")
        self.credential_ref = kwargs.get("credential_ref", "")
        self.rtsp_url = kwargs.get("rtsp_url", "")


class TestResolveStreamUrl:
    def test_structured_row_with_vault_credential(self, api_settings):
        api_settings.RTSP_CREDENTIALS = {
            "gate": RtspCredential(username="admin", password=AWKWARD_PASSWORD)
        }
        row = _Row(stream_host=CAM_01_HOST, stream_port=554,
                   stream_path="/stream1", credential_ref="gate")
        url = resolve_stream_url(row)
        assert urlsplit(url).hostname == CAM_01_HOST
        assert "%40wk%3Aw%2Frd%231" in url

    def test_missing_vault_entry_raises_a_clear_error(self, api_settings):
        api_settings.RTSP_CREDENTIALS = {}
        row = _Row(stream_host=CAM_01_HOST, credential_ref="absent")
        with pytest.raises(ValueError, match="absent"):
            resolve_stream_url(row)

    def test_legacy_inline_url_still_connects(self, api_settings):
        """A row that predates the migration must keep streaming."""
        api_settings.RTSP_CREDENTIALS = {}
        legacy = build_rtsp_url(CAM_02_HOST, "admin", AWKWARD_PASSWORD)
        assert resolve_stream_url(_Row(rtsp_url=legacy)) == legacy

    def test_mid_migration_row_still_connects_on_its_legacy_password(self, api_settings):
        """`_backfill_camera_endpoints` assigns credential_ref (= camera_id) to a
        legacy row the moment it splits stream_host out, *before* the operator
        has necessarily populated VG_RTSP_CREDENTIALS for that ref -- and
        deliberately leaves rtsp_url holding the still-working inline password
        for exactly this case. A row in that in-between state (structured
        columns set, credential_ref set, vault empty, rtsp_url still inline)
        must keep connecting on the legacy URL rather than raising.
        """
        api_settings.RTSP_CREDENTIALS = {}
        legacy = build_rtsp_url(CAM_01_HOST, "admin", AWKWARD_PASSWORD)
        row = _Row(stream_host=CAM_01_HOST, credential_ref="CAM-01", rtsp_url=legacy)
        assert resolve_stream_url(row) == legacy

    def test_row_with_no_stream_configuration_raises(self):
        with pytest.raises(ValueError):
            endpoint_for_camera(_Row())

    def test_structured_columns_take_precedence_over_legacy_url(self, api_settings):
        api_settings.RTSP_CREDENTIALS = {}
        row = _Row(stream_host=CAM_01_HOST, rtsp_url=f"rtsp://{CAM_02_HOST}:554/old")
        assert endpoint_for_camera(row).host == CAM_01_HOST


class TestWebcamSource:
    def test_display_url(self):
        assert webcam_display_url(0) == "webcam://device/0"
        assert webcam_display_url(2) == "webcam://device/2"

    def test_capture_source_round_trip(self):
        source = webcam_capture_source(1)
        assert source == "webcam:1"
        assert is_webcam_capture_source(source)
        assert parse_webcam_device_index(source) == 1

    def test_endpoint_redacted_url(self):
        endpoint = StreamEndpoint(host=WEBCAM_HOST, port=0, path="")
        assert endpoint.redacted_url() == "webcam://device/0"
        assert endpoint.is_reachable() is True

    def test_resolve_stream_url_for_webcam_row(self):
        row = _Row(stream_host=WEBCAM_HOST, stream_port=0)
        assert resolve_stream_url(row) == "webcam:0"


class TestFfmpegOptions:
    def test_forces_tcp_and_sets_timeouts(self, api_settings):
        options = ffmpeg_capture_options()
        assert "rtsp_transport;tcp" in options
        assert "stimeout;" in options
        assert "timeout;" in options

    def test_unknown_transport_falls_back_to_tcp(self, api_settings):
        original = api_settings.RTSP_TRANSPORT
        api_settings.RTSP_TRANSPORT = "carrier-pigeon"
        try:
            assert "rtsp_transport;tcp" in ffmpeg_capture_options()
        finally:
            api_settings.RTSP_TRANSPORT = original
