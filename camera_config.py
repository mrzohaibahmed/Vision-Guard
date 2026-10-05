"""
camera_config.py
----------------
RTSP stream configuration manager.

Responsibilities:
- Build well-formed RTSP URLs with correctly percent-encoded credentials
  (CCTV passwords routinely contain '@', ':' and '/', which corrupt a naively
  concatenated URL).
- Keep stream passwords out of the database and out of every API response.
  A camera row stores only host / port / path plus a `credential_ref`; the
  matching username+password is resolved from the process environment
  (`VG_RTSP_CREDENTIALS`) at connect time and never persisted.
- Redact any URL before it is logged or serialized.
- Supply the FFmpeg transport options OpenCV needs for a stable RTSP session.

Nothing in this module imports the database or OpenCV, so it stays cheap to
import and trivial to unit test.
"""

from __future__ import annotations

import re
import socket
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import quote, unquote, urlsplit

from config import RtspCredential, settings

REDACTED = "***"

# Local webcam testing: cameras use stream_host="webcam" and stream_port as the
# device index (0 = default camera). The capture layer receives "webcam:N".
WEBCAM_HOST = "webcam"
WEBCAM_CAPTURE_PREFIX = "webcam:"

# Hostname (RFC 1123) or dotted-quad / bracketed IPv6 literal.
_HOSTNAME_RE = re.compile(
    r"^(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*)$"
)


def _validate_host(host: str) -> str:
    host = (host or "").strip()
    if not host:
        raise ValueError("RTSP host is required")
    if len(host) > 255 or not _HOSTNAME_RE.match(host):
        raise ValueError(f"RTSP host is not a valid hostname or IP literal: {host!r}")
    return host


def _validate_port(port: int) -> int:
    try:
        port = int(port)
    except (TypeError, ValueError):
        raise ValueError("RTSP port must be an integer")
    if not (1 <= port <= 65535):
        raise ValueError("RTSP port must be between 1 and 65535")
    return port


def _normalize_path(path: str) -> str:
    path = (path or "").strip() or settings.RTSP_DEFAULT_PATH
    if not path.startswith("/"):
        path = "/" + path
    # A newline or space smuggled into the path would let a caller inject extra
    # lines into the RTSP request; reject rather than silently strip.
    if any(c in path for c in "\r\n \t"):
        raise ValueError("RTSP path must not contain whitespace or newlines")
    return path


def build_rtsp_url(host: str, username: str, password: str,
                   path: str = "/stream1", port: int = 554) -> str:
    """Build an authenticated RTSP URL with percent-encoded credentials.

    `quote(..., safe='')` is what makes a password beginning with '@' usable:
    it becomes %40 so it cannot be mistaken for the userinfo separator, which
    would otherwise point the URL at an entirely different host.
    """
    if not username or not password:
        raise ValueError("RTSP username and password are required")
    host = _validate_host(host)
    port = _validate_port(port)
    path = _normalize_path(path)
    return (
        f"rtsp://{quote(username, safe='')}:{quote(password, safe='')}"
        f"@{host}:{port}{path}"
    )


def build_anonymous_rtsp_url(host: str, path: str = "/stream1", port: int = 554) -> str:
    """Build an RTSP URL for a stream that needs no credentials."""
    return f"rtsp://{_validate_host(host)}:{_validate_port(port)}{_normalize_path(path)}"


def redact_rtsp_url(url: Optional[str]) -> str:
    """Replace the password in an RTSP URL's userinfo with '***'.

    Used everywhere a stream URL is logged or returned to a client. Input that
    does not parse is redacted wholesale rather than echoed back.
    """
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if not parts.hostname:
            return REDACTED
        if parts.username is None:
            return url
        host = parts.hostname
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        authority = f"{parts.username}:{REDACTED}@{host}"
        if parts.port:
            authority = f"{authority}:{parts.port}"
        tail = parts.path or ""
        if parts.query:
            tail = f"{tail}?{parts.query}"
        return f"{parts.scheme}://{authority}{tail}"
    except ValueError:
        return REDACTED


def scrub_secret(text: Optional[str], url: Optional[str]) -> str:
    """Best-effort strip of `url`'s password (raw and percent-decoded forms)
    out of arbitrary text.

    For when a stream-open failure surfaces a backend (FFmpeg/OpenCV) error
    message that may itself echo the URL it just failed to dial, including
    the credentials -- unlike `redact_rtsp_url`, the input here isn't
    guaranteed to *be* a clean URL, so it can't just be reparsed and rebuilt.
    """
    if not text or not url:
        return text or ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return text
    if not parts.password:
        return text
    scrubbed = text.replace(parts.password, REDACTED)
    try:
        decoded = unquote(parts.password)
    except Exception:  # noqa: BLE001 - malformed percent-encoding must not raise
        decoded = parts.password
    if decoded and decoded != parts.password:
        scrubbed = scrubbed.replace(decoded, REDACTED)
    return scrubbed


@dataclass(frozen=True)
class StreamEndpoint:
    """A camera's network location, separated from its credentials."""

    host: str
    port: int = 554
    path: str = "/stream1"
    credential_ref: str = ""

    def url(self, credential: Optional[RtspCredential] = None) -> str:
        """Full connection URL, with credentials only if some were supplied."""
        if credential is not None and credential.is_complete():
            return build_rtsp_url(
                self.host, credential.username, credential.password, self.path, self.port
            )
        return build_anonymous_rtsp_url(self.host, self.path, self.port)

    def redacted_url(self) -> str:
        """Safe-to-display URL: shows where the camera is, never the secret."""
        if self.host.strip().lower() == WEBCAM_HOST:
            return webcam_display_url(self.port)
        if self.credential_ref:
            return (
                f"rtsp://{self.credential_ref}:{REDACTED}"
                f"@{self.host}:{self.port}{self.path}"
            )
        return build_anonymous_rtsp_url(self.host, self.path, self.port)

    def is_reachable(self, timeout_seconds: float = 3.0) -> bool:
        """TCP-connect probe of the RTSP port.

        A cheap pre-flight for the "add camera" form -- it proves the host is
        routable and listening without paying for a full stream negotiation.
        Never raises: an unreachable camera is a False, not an exception.
        """
        if self.host.strip().lower() == WEBCAM_HOST:
            return True
        try:
            with socket.create_connection((self.host, self.port), timeout=timeout_seconds):
                return True
        except (OSError, ValueError, OverflowError):
            return False


def parse_rtsp_url(url: str) -> StreamEndpoint:
    """Split a legacy full RTSP URL into its endpoint parts.

    Any embedded credentials are deliberately discarded -- this is the function
    used to migrate old rows into the credential-ref model, and keeping the
    password would defeat the point.
    """
    parts = urlsplit((url or "").strip())
    if parts.scheme.lower() not in {"rtsp", "rtsps"}:
        raise ValueError(f"Not an RTSP URL: {redact_rtsp_url(url)}")
    host = parts.hostname
    if not host:
        raise ValueError("RTSP URL has no host")
    try:
        port = parts.port or settings.RTSP_DEFAULT_PORT
    except ValueError:
        raise ValueError("RTSP URL has an invalid port")
    path = parts.path or settings.RTSP_DEFAULT_PATH
    if parts.query:
        path = f"{path}?{parts.query}"
    return StreamEndpoint(
        host=host,
        port=_validate_port(port),
        path=_normalize_path(path),
        credential_ref="",
    )


def credentials_from_url(url: str) -> Optional[RtspCredential]:
    """Extract credentials embedded in a legacy URL, if any.

    Only used at migration time to tell the operator which cameras still need a
    `credential_ref` entry in the vault. Callers must not persist the result.
    """
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    if not parts.username or not parts.password:
        return None
    return RtspCredential(
        username=unquote(parts.username), password=unquote(parts.password)
    )


def is_webcam_camera(camera: Any) -> bool:
    host = (getattr(camera, "stream_host", "") or "").strip().lower()
    return host == WEBCAM_HOST


def webcam_device_index(camera: Any) -> int:
    """Device index for a webcam camera (stream_port, default 0)."""
    port = getattr(camera, "stream_port", None)
    idx = 0 if port is None else int(port)
    if idx < 0:
        raise ValueError("Webcam device index must be >= 0")
    return idx


def webcam_display_url(device_index: int = 0) -> str:
    return f"webcam://device/{device_index}"


def webcam_capture_source(device_index: int = 0) -> str:
    if device_index < 0:
        raise ValueError("Webcam device index must be >= 0")
    return f"{WEBCAM_CAPTURE_PREFIX}{device_index}"


def is_webcam_capture_source(source: str) -> bool:
    return (source or "").startswith(WEBCAM_CAPTURE_PREFIX)


def parse_webcam_device_index(source: str) -> int:
    if not is_webcam_capture_source(source):
        raise ValueError(f"Not a webcam capture source: {source!r}")
    idx = int(source[len(WEBCAM_CAPTURE_PREFIX):])
    if idx < 0:
        raise ValueError("Webcam device index must be >= 0")
    return idx


def endpoint_for_camera(camera: Any) -> StreamEndpoint:
    """Build a StreamEndpoint from a Camera ORM row (or any object with the
    same attributes), preferring the structured columns and falling back to a
    legacy `rtsp_url` for rows that predate the migration.
    """
    host = (getattr(camera, "stream_host", "") or "").strip()
    if host:
        return StreamEndpoint(
            host=host,
            port=int(getattr(camera, "stream_port", None) or settings.RTSP_DEFAULT_PORT),
            path=(getattr(camera, "stream_path", "") or settings.RTSP_DEFAULT_PATH),
            credential_ref=(getattr(camera, "credential_ref", "") or ""),
        )
    legacy = getattr(camera, "rtsp_url", "") or ""
    if not legacy:
        raise ValueError(
            f"Camera {getattr(camera, 'camera_id', '?')} has no stream host configured"
        )
    return parse_rtsp_url(legacy)


def resolve_stream_url(camera: Any) -> str:
    """The URL the capture layer should actually dial for this camera.

    Credentials are injected here, at the last possible moment, from the
    environment-backed vault. The returned string is a secret: pass it straight
    to OpenCV and use `redact_rtsp_url` for anything human-visible.

    Webcam cameras return an internal ``webcam:N`` token instead of an RTSP URL.
    """
    if is_webcam_camera(camera):
        return webcam_capture_source(webcam_device_index(camera))
    endpoint = endpoint_for_camera(camera)
    credential = settings.credential(endpoint.credential_ref)
    if credential is not None:
        return endpoint.url(credential)

    # No vault entry (yet). Try the row's own legacy inline URL *before*
    # raising -- `_backfill_camera_endpoints` assigns `credential_ref` the
    # moment it recognises a legacy row, which can run before the operator
    # has populated VG_RTSP_CREDENTIALS. Checking the vault first and
    # raising immediately (the previous order) made that fallback
    # unreachable for every migrated row, so a camera that was still
    # streaming fine on its inline password went offline the instant the
    # migration ran -- exactly what it promises never to do.
    legacy = getattr(camera, "rtsp_url", "") or ""
    inline = credentials_from_url(legacy)
    if inline is not None:
        return legacy

    if endpoint.credential_ref:
        raise ValueError(
            f"No RTSP credential registered under ref {endpoint.credential_ref!r}; "
            f"set VG_RTSP_CREDENTIALS for camera {getattr(camera, 'camera_id', '?')}"
        )
    return endpoint.url(credential)


def ffmpeg_capture_options() -> str:
    """Value for OPENCV_FFMPEG_CAPTURE_OPTIONS.

    Forcing TCP stops the packet loss / green-block tearing that plagues RTSP
    over UDP on congested networks, and the timeouts (microseconds) stop
    `cv2.VideoCapture` from blocking forever on a camera that stops responding
    mid-handshake -- without them a dead camera hangs its grabber thread.
    """
    transport = settings.RTSP_TRANSPORT.strip().lower()
    if transport not in {"tcp", "udp"}:
        transport = "tcp"
    return "|".join(
        [
            f"rtsp_transport;{transport}",
            f"stimeout;{settings.RTSP_OPEN_TIMEOUT_MS * 1000}",
            f"timeout;{settings.RTSP_READ_TIMEOUT_MS * 1000}",
            "reorder_queue_size;0",
        ]
    )
