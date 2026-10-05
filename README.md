# CPBM VisionGuard

AI-powered CCTV monitoring backend: RTSP ingestion -> YOLOv8n person detection
-> SCRFD face detection -> ArcFace 512D recognition -> multi-angle cosine
matching -> geofence policy -> event logging -> asynchronous email/WhatsApp
alerts -> PDF reporting -> REST API with role-based access control.

## Directory structure

```
cpbm_visionguard/
├── config.py           # pydantic-settings configuration (env-driven)
├── database.py         # SQLAlchemy engine/session (SQLite + PostgreSQL)
├── migrations.py       # idempotent, additive schema migrations
├── models.py           # users, employees, schedules, events, cameras, alerts, audit
├── schemas.py          # Pydantic API request/response models
├── auth.py             # sessions, password hashing, rate limiting, RBAC
├── camera_config.py    # RTSP manager: URL building, credential vault, redaction
├── logging_utils.py    # file/console logging + system_logs DB writer
├── pipeline.py         # RTSP ingestion, YOLOv8n, SCRFD, ArcFace, matching
├── geofence.py         # shift/zone policy engine
├── alerts.py           # asynchronous alert dispatcher (email + WhatsApp)
├── notifier.py         # SMTP message construction and delivery
├── reporter.py         # ReportLab PDF report generation
├── scheduler.py        # APScheduler jobs (reports, cleanup, geofence sweep)
├── main.py             # FastAPI app, REST endpoints, lifecycle wiring
├── static/             # operator dashboard + sign-in page
├── tests/              # pytest suite (auth, RTSP, matching, alerts, geofence, API)
└── storage/
    ├── snapshots/faces/
    ├── snapshots/frames/
    ├── reports/
    └── employee_images/
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then fill in secrets
```

On first run, InsightFace downloads the `buffalo_l` model pack (SCRFD detector
+ ArcFace recognizer) to `~/.insightface`. Place `yolov8n.pt` at the path in
`YOLO_MODEL_PATH` (default `models/yolov8n.pt`) or let `ultralytics` fetch it.

## Running

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

- Operator dashboard: `http://localhost:8000/`
- Sign-in page: `http://localhost:8000/login`
- Interactive API docs: `http://localhost:8000/docs`

## Camera credentials

**Stream passwords are never stored in the database and never returned by the
API.** A camera row holds `stream_host`, `stream_port`, `stream_path` and a
`credential_ref`; the matching username/password is resolved from the
environment at connect time and discarded immediately.

```ini
VG_RTSP_CREDENTIALS={"CAM-01":{"username":"admin","password":"..."},"CAM-02":{"username":"admin","password":"..."}}
VG_DEFAULT_CAMERAS=[{"camera_id":"CAM-01","location":"gate pillar","host":"192.168.10.29","port":554,"path":"/stream1","credential_ref":"CAM-01"},{"camera_id":"CAM-02","location":"roof top","host":"192.168.10.56","port":554,"path":"/stream1","credential_ref":"CAM-02"}]
```

`GET /api/v1/cameras` returns the redacted form
(`rtsp://CAM-01:***@192.168.10.29:554/stream1`). Posting a URL that contains an
embedded password is rejected with a 400 telling you to register a
`credential_ref` instead.

### Upgrading an existing deployment

`migrations.py` runs on every boot and is additive only:

1. Adds the new `cameras` / `alerts` columns and indexes.
2. Splits legacy `rtsp://user:pass@host/path` rows into structured columns and
   assigns `credential_ref = <camera_id>`.
3. **Leaves the inline URL intact** until a matching `VG_RTSP_CREDENTIALS`
   entry exists, logging a WARNING with the exact key to configure — a
   migration must never take a live camera offline. On the next boot after you
   add the credential, the stored password is purged automatically.

### Auto-reconnect

`FrameGrabber` resolves the stream URL per connection attempt (so a rotated
password applies without a restart), forces RTSP-over-TCP with open/read
timeouts, backs off exponentially from `RECONNECT_DELAY_SECONDS` up to
`RECONNECT_BACKOFF_MAX_SECONDS`, and runs a `FRAME_STALE_SECONDS` watchdog that
forces a reconnect when a stream goes silent without reporting an error.

## Access control

| Role | Capabilities |
|------|--------------|
| **ADMIN** | Everything: manage users, cameras, employee enrollment, schedules/zones |
| **STANDARD** | Read-only: dashboard, live status, event log, employees, schedules, reports, system logs |

Sessions are signed HMAC-SHA256 tokens in an `HttpOnly; SameSite=strict` cookie
(add `Secure` via `VG_SESSION_SECURE_COOKIE`). They slide: a token past half its
TTL is reissued on the next request, so an active operator is never logged out
mid-incident while an idle session still expires. Passwords are PBKDF2-HMAC-SHA256
with 310,000 rounds and a per-password salt. Login attempts are rate limited on
both source IP and username.

Set `VG_AUTH_REQUIRED=false` for local development only — it disables all route
protection, and `/api/v1/system/health` reports it under `security_warnings`.

Create the first administrator with `VG_BOOTSTRAP_ADMIN_USERNAME` /
`VG_BOOTSTRAP_ADMIN_PASSWORD`; the system never invents a default password.

## Enrolling employees

Four angles are required, each producing its own 512D embedding stored as a row
in the matching matrix — so recognition succeeds on whichever pose the subject
presents, not only a frontal one.

```bash
curl -X POST "http://localhost:8000/api/v1/employees/enroll?employee_id=EMP-001&name=Jane%20Doe&department=Security" \
  -b cookies.txt \
  -F "photos=@jane_front.jpg" \
  -F "photos=@jane_left.jpg" \
  -F "photos=@jane_right.jpg" \
  -F "photos=@jane_lowlight.jpg"
```

Order: front, left profile, right profile, varied lighting. All four must
contain a detectable face (`VG_ENROLLMENT_MIN_EMBEDDINGS`).

## Geofencing

Assign each employee a shift and the cameras that define their zone via
`POST /api/v1/schedules`. Times are wall-clock in `VG_TIMEZONE`, so shifts stay
correct across daylight-saving changes; overnight shifts (22:00–06:00) are
handled natively.

Two rules produce events and alerts:

- **`UNAUTHORIZED_ZONE`** — recognised on a camera outside their assigned zone
  while on shift. Evaluated inline, per recognition.
- **`EMPLOYEE_MISSING_FROM_ZONE`** — on shift (past the grace period, not at
  lunch) but unseen on any assigned camera for
  `VG_GEOFENCE_ABSENCE_GRACE_MINUTES`. Found by a scheduler sweep, since an
  absence generates no event of its own.

Repeat violations are suppressed per shift using database-backed lookups, so
suppression survives a process restart.

## Alert dispatch

Detection threads call `alerts.dispatch_event_alert(...)`, which hands the job
to a `ThreadPoolExecutor` and returns immediately — SMTP or HTTP latency can
never stall frame processing or drop frames. Delivery fans out to every enabled
channel:

- **Email** — HTML + plain-text alternative, with the zoomed face and full
  frame attached.
- **WhatsApp** — Twilio Messages REST API (plain `requests`, no SDK).

Transient failures retry with capped exponential backoff; misconfiguration
(no recipients, bad credentials, rejected number) is classed permanent and
fails fast. The queue is bounded by `VG_ALERT_MAX_PENDING`; past that, alerts
are dropped with an ERROR and an `Alert` row rather than growing without limit.
Live counters are exposed on `/api/v1/system/health`.

## Key endpoints

| Method | Path | Role | Purpose |
|--------|------|------|---------|
| POST | `/api/v1/auth/login` | public | Sign in, set session cookie |
| POST | `/api/v1/auth/logout` | public | Clear the session |
| GET | `/api/v1/auth/session` | reader | Current user and role |
| POST | `/api/v1/auth/refresh` | reader | Extend the session |
| GET | `/api/v1/users` | admin | List users |
| POST | `/api/v1/users` | admin | Create a user |
| PUT | `/api/v1/users/{id}` | admin | Change password / role / active |
| DELETE | `/api/v1/users/{id}` | admin | Deactivate a user |
| GET | `/api/v1/dashboard` | reader | Summary, camera status, recent events |
| GET | `/api/v1/events` | reader | Filterable, paginated event log |
| GET | `/api/v1/events/{id}/alerts` | reader | Delivery history for an event |
| GET | `/api/v1/employees` | reader | List enrolled employees |
| POST | `/api/v1/employees/enroll` | admin | Enroll/update an employee face |
| DELETE | `/api/v1/employees/{id}` | admin | Deactivate an employee |
| GET | `/api/v1/schedules` | reader | List zone/shift assignments |
| POST | `/api/v1/schedules` | admin | Assign a shift and zone cameras |
| PUT | `/api/v1/schedules/{id}` | admin | Update an assignment |
| DELETE | `/api/v1/schedules/{id}` | admin | Remove an assignment |
| GET | `/api/v1/cameras` | reader | List cameras (credentials redacted) |
| POST | `/api/v1/cameras` | admin | Add and start a camera worker |
| PUT | `/api/v1/cameras/{id}` | admin | Update stream settings and reconnect |
| DELETE | `/api/v1/cameras/{id}` | admin | Disable and stop a camera |
| POST | `/api/v1/reports/generate` | reader | Generate a daily/weekly/monthly PDF |
| GET | `/api/v1/reports/download` | reader | Generate (or fetch latest) + download |
| GET | `/api/v1/system/health` | reader | Health, alert queue, security warnings |
| GET | `/api/v1/system/logs` | reader | Recent structured system logs |

An optional `VG_API_KEY` adds an `X-API-Key` check on top of session RBAC.

## Tests

```bash
pip install pytest httpx
python -m pytest tests -q            # from the `files/` directory
```

The suite uses a throwaway SQLite database and temporary storage directories,
and never contacts SMTP, Twilio, or a camera. Coverage:

| File | What it verifies |
|------|------------------|
| `test_auth.py` | Password hashing, token forgery/expiry, rate limiting, last-admin guard |
| `test_camera_config.py` | RTSP URL encoding, redaction, credential vault, endpoint resolution |
| `test_face_matching.py` | Multi-angle embedding storage, cosine scoring, cache refresh |
| `test_alerts.py` | Non-blocking submission, retries, permanent failures, queue bounds, Twilio payload |
| `test_geofence.py` | Shift windows, overnight shifts, lunch, zone rules, absence sweep |
| `test_api_rbac.py` | Login flow, per-route role enforcement, camera credential rejection |

## Notes on production hardening

- Switch `DATABASE_URL` to a PostgreSQL DSN — schema and pooling already branch
  on this. SQLite is for local/dev only; the pipeline writes from many threads.
- Terminate TLS at a reverse proxy, set `VG_SESSION_SECURE_COOKIE=true`, and
  set `VG_TRUST_PROXY_HEADERS=true` only for a proxy you control.
- Replace `VG_CORS_ALLOW_ORIGINS=*` with explicit origins — the API sends
  credentials.
- Set `INSIGHTFACE_PROVIDERS=CUDAExecutionProvider`, `YOLO_DEVICE=cuda:0` and
  `INSIGHTFACE_CTX_ID=0` for GPU inference.
- Point `SNAPSHOT_*_DIR` / `REPORT_OUTPUT_DIR` at durable, backed-up storage.
- Review `/api/v1/system/health` after deployment: `security_warnings` should
  be empty.
