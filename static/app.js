const API = '/api/v1';
const state = { dashboard: null, health: null, demoMode: false, session: null };

// Thrown when the API rejects us for lack of a session, so callers can send the
// operator to the sign-in page instead of rendering an empty dashboard.
class AuthRequiredError extends Error {}
const demoDashboard = {
  summary: { total_employees: 0, active_cameras: 0, total_cameras: 0, events_today: 0, recognized_today: 0, unknown_events_today: 0, alerts_today: 0 },
  cameras: [],
  recent_events: []
};
const demoEmployees = [];
const demoCameraDetails = [];
const demoEvents = [];
function demoResponse(path) {
  const route = path.split('?')[0];
  if (route === '/dashboard') return demoDashboard;
  if (route === '/system/health') return { status: 'ok' };
  if (route === '/cameras') return demoCameraDetails;
  if (route === '/employees') return demoEmployees;
  if (route === '/events') return { items: demoEvents, total: demoEvents.length };
  return null;
}
const $ = (selector) => document.querySelector(selector);
const escapeHtml = (value = '') => String(value).replace(/[&<>'"]/g, char => ({ '&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;' }[char]));

function apiKey() { return localStorage.getItem('visionguardApiKey') || ''; }

/* Light/dark mode. The <head> inline script already applied any saved choice
   before first paint (no flash); this wires up the Light/Dark buttons and
   keeps whichever one is active highlighted. */
function currentTheme() {
  return document.documentElement.getAttribute('data-theme')
    || (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
}
function syncThemeButtons(theme) {
  document.querySelectorAll('.theme-toggle-btn').forEach(
    b => b.classList.toggle('active', b.dataset.themeChoice === theme)
  );
}
function setTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  try { localStorage.setItem('visionguardTheme', theme); } catch (e) { /* private browsing */ }
  syncThemeButtons(theme);
}
function initTheme() {
  const buttons = document.querySelectorAll('.theme-toggle-btn');
  if (!buttons.length) return;
  syncThemeButtons(currentTheme());
  buttons.forEach(b => b.onclick = () => setTheme(b.dataset.themeChoice));
}

/* The session itself is an httpOnly cookie the browser attaches for us --
   `credentials: 'same-origin'` is what makes that happen on every call. Only
   the optional X-API-Key is held client-side. */
async function request(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (apiKey()) headers.set('X-API-Key', apiKey());
  let response;
  try {
    response = await fetch(`${API}${path}`, { ...options, headers, credentials: 'same-origin' });
  } catch (networkError) {
    const demo = options.method ? null : demoResponse(path);
    if (demo) return demo;
    throw new Error('Cannot reach the VisionGuard server.');
  }
  if (response.status === 401) throw new AuthRequiredError('Authentication required');
  if (response.status === 403) throw new Error('Your role does not permit this action.');
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try { const body = await response.json(); if (body && body.detail) detail = typeof body.detail === 'string' ? body.detail : detail; } catch (e) { /* non-JSON error body */ }
    throw new Error(detail);
  }
  if (response.status === 204) return null;
  return response.json();
}

function goToLogin() {
  const next = encodeURIComponent(window.location.pathname + window.location.search);
  window.location.replace(`/login?next=${next}`);
}

/* Wrap a loader so an expired session bounces to /login instead of showing a
   wall of error toasts. */
function handle(error) {
  if (error instanceof AuthRequiredError) { goToLogin(); return true; }
  return false;
}

const isAdmin = () => !state.session || state.session.role === 'ADMIN';
const isEnrollerOnly = () => !!state.session && state.session.role === 'ENROLLER';

/* Standard users get read-only views: the mutating controls are removed from
   the DOM rather than merely disabled. The API enforces this independently.
   The ENROLLER role is more drastic: every nav item but "Enroll" is removed,
   along with the health widget and refresh button -- there is nothing else
   for that role to see, on this page or via the API. */
function applyRoleVisibility() {
  const admin = isAdmin();
  const enrollerOnly = isEnrollerOnly();
  ['#addCameraButton', '#enrollButton', '#addScheduleButton'].forEach(sel => {
    const el = $(sel);
    if (el) el.classList.toggle('hidden', !admin);
  });
  document.querySelectorAll('[data-admin-only]').forEach(el => el.classList.toggle('hidden', !admin));
  document.querySelectorAll('.nav-item').forEach(el => {
    el.classList.toggle('hidden', enrollerOnly ? el.dataset.view !== 'enroll' : el.dataset.view === 'enroll');
  });
  const sidebarFooter = document.querySelector('.sidebar-footer');
  if (sidebarFooter) sidebarFooter.classList.toggle('hidden', enrollerOnly);
  const refreshButton = $('#refreshButton');
  if (refreshButton) refreshButton.classList.toggle('hidden', enrollerOnly);
}

async function loadSession() {
  try {
    state.session = await request('/auth/session');
  } catch (error) {
    if (error instanceof AuthRequiredError) { goToLogin(); return; }
    state.session = null;  // auth disabled (dev mode) or endpoint unreachable
  }
  const badge = $('#sessionBadge');
  const logout = $('#logoutButton');
  if (state.session) {
    badge.innerHTML = `${escapeHtml(state.session.username)}<span class="role">${escapeHtml(state.session.role)}</span>`;
    badge.classList.remove('hidden');
    logout.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
    logout.classList.add('hidden');
  }
  applyRoleVisibility();
}

async function logout() {
  try { await request('/auth/logout', { method: 'POST' }); } catch (e) { /* sign out locally regardless */ }
  window.location.replace('/login');
}
function fmtDate(value) { if (!value) return '—'; return new Intl.DateTimeFormat(undefined,{dateStyle:'medium',timeStyle:'short'}).format(new Date(value.endsWith('Z') ? value : `${value}Z`)); }
function fmtTime(value) { if (!value) return '—'; return new Intl.DateTimeFormat(undefined,{hour:'2-digit',minute:'2-digit'}).format(new Date(value.endsWith('Z') ? value : `${value}Z`)); }
function label(value) { return String(value || '').replaceAll('_', ' ').toLowerCase().replace(/\b\w/g, c => c.toUpperCase()); }
function statusClass(status) {
  if (['ONLINE', 'RESOLVED'].includes(status)) return 'online';
  if (status === 'RECONNECTING') return 'alerted';
  if (['NEW', 'OFFLINE'].includes(status)) return 'offline';
  return 'alerted';
}
function toast(message, error = false) { const el = $('#toast'); el.textContent = message; el.className = `toast${error ? ' error' : ''}`; setTimeout(() => el.classList.add('hidden'), 4200); }
function setLoading(container, message = 'Loading…') { container.innerHTML = `<div class="empty">${message}</div>`; }

function renderDashboard(data) {
  state.dashboard = data; const s = data.summary;
  const liveStreaming = data.cameras.filter(c => c.connected).length;
  $('#metricEmployees').textContent = s.total_employees;
  $('#metricCameras').textContent = liveStreaming;
  $('#metricCamerasSub').textContent = `${s.active_cameras} online in DB · ${s.total_cameras} configured`;
  $('#metricEvents').textContent = s.events_today;
  $('#metricEventsSub').textContent = `${s.recognized_today} recognized`;
  $('#metricUnknown').textContent = s.unknown_events_today;
  $('#metricUnknownSub').textContent = `${s.alerts_today} alerts triggered`;
  $('#metricGeofence').textContent = s.geofence_violations_today ?? 0;
  $('#bannerCameras').textContent = `${liveStreaming} of ${s.total_cameras} cameras streaming live`;
  $('#liveBannerText').textContent = liveStreaming
    ? 'Camera pipeline is receiving live frames.'
    : (s.active_cameras ? 'Cameras are configured but not streaming — check reconnect/offline status.' : 'No cameras are currently connected.');
  $('#dashboardCameras').innerHTML = data.cameras.length ? data.cameras.map(c => `<div class="camera-row"><span class="camera-indicator ${c.connected ? 'online' : ''}"></span><div class="row-main"><strong>${escapeHtml(c.camera_id)}</strong><small>${escapeHtml(c.location || 'No location set')}${c.last_error ? ` · ${escapeHtml(c.last_error)}` : ''}</small></div><span class="tag ${statusClass(c.status)}">${escapeHtml(c.status)}</span></div>`).join('') : '<div class="empty">No cameras configured.</div>';
  $('#recentEvents').innerHTML = data.recent_events.length ? data.recent_events.slice(0,6).map(e => `<div class="activity-row"><div class="metric-icon ${e.event_type === 'UNKNOWN_PERSON_DETECTED' ? 'red' : 'green'}">${e.event_type === 'UNKNOWN_PERSON_DETECTED' ? '!' : '✓'}</div><div class="row-main"><strong>${e.event_type === 'UNKNOWN_PERSON_DETECTED' ? 'Unknown person detected' : escapeHtml(e.person_name || 'Employee recognized')}</strong><small>${escapeHtml(e.camera_id)} · ${fmtTime(e.timestamp)}</small></div><span class="tag ${statusClass(e.status)}">${escapeHtml(e.status)}</span></div>`).join('') : '<div class="empty">No activity has been recorded yet.</div>';
}
async function loadDashboard() { try { renderDashboard(await request('/dashboard')); state.demoMode = false; } catch (error) { if (handle(error)) return; state.demoMode = true; renderDashboard(demoDashboard); $('#liveBannerText').textContent = 'Preview mode — connect the API to receive live updates.'; } }
async function loadHealth() { try { const h = await request('/system/health'); state.health = h; $('#sidebarHealth').textContent = h.status === 'ok' ? 'System operational' : 'System needs attention'; if (h.security_warnings && h.security_warnings.length) { $('#sidebarHealth').textContent = `${h.security_warnings.length} security warning(s)`; } } catch (error) { if (handle(error)) return; $('#sidebarHealth').textContent = 'Preview mode'; } }
function snapshotUrl(eventId, kind) { return `${API}/events/${eventId}/snapshot/${kind}`; }

/* A snapshot is only ever the zoomed face crop or the full frame captured for
   an UNKNOWN_PERSON_DETECTED event -- most rows (recognized employees, plain
   status changes) have neither, so the thumbnail cell degrades to a dash. */
function eventThumbCell(e) {
  if (!e.has_face_snapshot && !e.has_frame_snapshot) return '<span class="thumb-empty">—</span>';
  const kind = e.has_face_snapshot ? 'face' : 'frame';
  return `<button class="thumb-button" data-snapshot-event="${e.id}" data-has-face="${e.has_face_snapshot}" data-has-frame="${e.has_frame_snapshot}" data-event-type="${escapeHtml(e.event_type)}" data-camera="${escapeHtml(e.camera_id)}" data-timestamp="${escapeHtml(e.timestamp)}" data-person="${escapeHtml(e.person_name || '')}" aria-label="View captured snapshot"><img class="thumb" src="${snapshotUrl(e.id, kind)}" alt="Captured snapshot" loading="lazy" onerror="this.parentElement.replaceWith(document.createTextNode('—'))"></button>`;
}

function openSnapshotModal(button) {
  const id = button.dataset.snapshotEvent;
  const hasFace = button.dataset.hasFace === 'true';
  const hasFrame = button.dataset.hasFrame === 'true';
  const captionParts = [label(button.dataset.eventType), button.dataset.camera, fmtDate(button.dataset.timestamp)];
  if (button.dataset.person) captionParts.push(button.dataset.person);
  const caption = escapeHtml(captionParts.filter(Boolean).join(' · '));
  const blocks = [];
  if (hasFace) blocks.push(`<div class="snapshot-block"><small>Zoomed face</small><img class="snapshot-full" src="${snapshotUrl(id,'face')}" alt="Zoomed face capture"></div>`);
  if (hasFrame) blocks.push(`<div class="snapshot-block"><small>Full camera frame</small><img class="snapshot-full" src="${snapshotUrl(id,'frame')}" alt="Full camera frame"></div>`);
  openModal(`<h2>Captured snapshot</h2><p class="description">${caption}</p><div class="snapshot-grid">${blocks.join('')}</div><div class="form-actions"><button class="secondary" type="button" id="modalCancel">Close</button></div>`);
  $('#modalCancel').onclick = closeModal;
}

async function loadEvents() { const params = new URLSearchParams({ limit: '100' }); if ($('#eventTypeFilter').value) params.set('event_type',$('#eventTypeFilter').value); if ($('#eventStatusFilter').value) params.set('status',$('#eventStatusFilter').value); const tbody = $('#eventsTable'); setLoading(tbody); try { const d = await request(`/events?${params}`); $('#eventCount').textContent = `${d.total} event${d.total === 1 ? '' : 's'} found`; tbody.innerHTML = d.items.length ? d.items.map(e => `<tr><td>${eventThumbCell(e)}</td><td>${fmtDate(e.timestamp)}</td><td>${escapeHtml(e.camera_id)}</td><td>${escapeHtml(label(e.event_type))}</td><td>${escapeHtml(e.person_name || 'Unknown')}</td><td class="confidence">${e.confidence == null ? '—' : `${(e.confidence * 100).toFixed(1)}%`}</td><td><span class="tag ${statusClass(e.status)}">${escapeHtml(e.status)}</span></td><td><button class="secondary admin-only" data-notify-event="${e.id}" data-admin-only>Send notification</button>${['NEW','ALERTED'].includes(e.status) ? `<button class="secondary admin-only" data-acknowledge-event="${e.id}" data-admin-only>Acknowledge</button>` : ''}</td></tr>`).join('') : '<tr><td colspan="8"><div class="empty">No matching events.</div></td></tr>'; applyRoleVisibility(); } catch (e) { if (!handle(e)) toast(e.message,true); } }

/* Manually (re)fires the alert for an already-logged event -- lets an
   operator verify the email/WhatsApp pipeline against a real past detection
   without needing a live camera in frame. */
async function notifyEvent(button) {
  const id = button.dataset.notifyEvent;
  const original = button.textContent;
  button.disabled = true; button.textContent = 'Sending…';
  try {
    const result = await request(`/events/${id}/notify`, { method: 'POST' });
    toast(`Notification queued on ${result.channels_queued} channel${result.channels_queued === 1 ? '' : 's'}`);
  } catch (e) {
    if (!handle(e)) toast(e.message, true);
  } finally {
    button.disabled = false; button.textContent = original;
  }
}

/* Marks an alert reviewed -- stops the periodic sweeps (e.g. the
   camera-offline rule) from repeating it for the current incident. */
async function acknowledgeEvent(button) {
  const id = button.dataset.acknowledgeEvent;
  button.disabled = true; button.textContent = 'Acknowledging…';
  try {
    await request(`/events/${id}/acknowledge`, { method: 'POST' });
    toast('Alert acknowledged');
    loadEvents();
  } catch (e) {
    button.disabled = false; button.textContent = 'Acknowledge';
    if (!handle(e)) toast(e.message, true);
  }
}

/* Bulk-acknowledges every outstanding alert matching whatever event type /
   status filter is currently applied on this page -- not the whole system. */
async function acknowledgeAllEvents() {
  const params = new URLSearchParams();
  if ($('#eventTypeFilter').value) params.set('event_type', $('#eventTypeFilter').value);
  if ($('#eventStatusFilter').value) params.set('status', $('#eventStatusFilter').value);
  const scopeNote = params.toString() ? ' matching the current filters' : '';
  if (!confirm(`Acknowledge all outstanding alerts${scopeNote}?`)) return;

  const button = $('#eventAcknowledgeAll');
  const original = button.textContent;
  button.disabled = true; button.textContent = 'Acknowledging…';
  try {
    const result = await request(`/events/acknowledge-all?${params}`, { method: 'POST' });
    toast(`Acknowledged ${result.acknowledged} alert${result.acknowledged === 1 ? '' : 's'}`);
    loadEvents();
  } catch (e) {
    if (!handle(e)) toast(e.message, true);
  } finally {
    button.disabled = false; button.textContent = original;
  }
}
async function loadCameras() { const grid = $('#camerasGrid'); setLoading(grid); try { const cameras = await request('/cameras'); grid.innerHTML = cameras.length ? cameras.map(c => { const sourceLabel = (c.stream_host || '').toLowerCase() === 'webcam' ? 'Webcam' : 'RTSP stream'; return `<article class="camera-card"><div class="camera-card-top"><div class="camera-glyph">▣</div><span class="tag ${statusClass(c.status)}">${escapeHtml(c.status)}</span></div><h3>${escapeHtml(c.camera_id)}</h3><p>${escapeHtml(c.location || 'Location not specified')}</p><div class="camera-meta">${sourceLabel}<br>${escapeHtml(c.rtsp_url)}${c.last_error ? `<br><span style="color:var(--red)">${escapeHtml(c.last_error)}</span>` : ''}</div><div class="camera-actions"><button class="secondary admin-only" data-edit-camera="${escapeHtml(c.camera_id)}" data-camera-location="${escapeHtml(c.location || '')}" data-camera-host="${escapeHtml(c.stream_host || '')}" data-camera-port="${escapeHtml(c.stream_port ?? 554)}" data-camera-path="${escapeHtml(c.stream_path || '/stream1')}" data-camera-ref="${escapeHtml(c.credential_ref || '')}" data-admin-only>Edit camera</button><button class="danger-link admin-only" data-remove-camera="${escapeHtml(c.camera_id)}" data-admin-only>Remove camera</button></div></article>`; }).join('') : '<div class="empty">No cameras configured.</div>'; applyRoleVisibility(); } catch (e) { if (!handle(e)) toast(e.message,true); } }
async function loadEmployees() { const tbody = $('#employeesTable'); setLoading(tbody); try { const employees = await request('/employees'); $('#employeeCount').textContent = `${employees.length} active employee${employees.length === 1 ? '' : 's'}`; tbody.innerHTML = employees.length ? employees.map(e => `<tr><td><div class="employee"><span class="avatar">${escapeHtml(e.name.slice(0,2).toUpperCase())}</span><div><strong>${escapeHtml(e.name)}</strong><small>${escapeHtml(e.employee_id)}</small></div></div></td><td>${escapeHtml(e.department || '—')}</td><td>${fmtDate(e.added_on)}</td><td><span class="tag online">ACTIVE</span></td><td><button class="danger-link" data-deactivate="${escapeHtml(e.employee_id)}">Remove</button></td></tr>`).join('') : '<tr><td colspan="5"><div class="empty">No enrolled employees yet.</div></td></tr>'; } catch (e) { if (!handle(e)) toast(e.message,true); } }
const WEEKDAY_NAMES = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];
const formatWeekdays = (days = []) => days.length === 7 ? 'Every day' : days.map(d => WEEKDAY_NAMES[d]).join(', ');

async function loadSchedules() {
  const tbody = $('#schedulesTable'); setLoading(tbody);
  try {
    const schedules = await request('/schedules?active_only=false');
    window._cachedSchedules = schedules;
    $('#scheduleCount').textContent = `${schedules.length} zone assignment${schedules.length === 1 ? '' : 's'}`;
    tbody.innerHTML = schedules.length ? schedules.map(s => `<tr>
      <td><div class="employee"><span class="avatar">${escapeHtml(s.employee_name.slice(0,2).toUpperCase())}</span><div><strong>${escapeHtml(s.employee_name)}</strong><small>${escapeHtml(s.employee_id)}</small></div></div></td>
      <td>${escapeHtml(s.shift_start)} – ${escapeHtml(s.shift_end)}<br><small class="muted-cell">${s.grace_minutes} min grace</small></td>
      <td>${escapeHtml(formatWeekdays(s.weekdays))}</td>
      <td class="${s.lunch_start ? '' : 'muted-cell'}">${s.lunch_start ? `${escapeHtml(s.lunch_start)} – ${escapeHtml(s.lunch_end)}` : 'None'}</td>
      <td><div class="zone-chips">${s.zone_camera_ids.map(c => `<span class="zone-chip">${escapeHtml(c)}</span>`).join('')}</div></td>
      <td><button class="secondary admin-only" data-edit-schedule="${s.id}" data-admin-only style="margin-right:6px">Edit</button><button class="danger-link admin-only" data-delete-schedule="${s.id}" data-admin-only>Remove</button></td>
    </tr>`).join('') : '<tr><td colspan="6"><div class="empty">No zone assignments yet. Employees without a schedule are not geofenced.</div></td></tr>';
    applyRoleVisibility();
  } catch (e) { if (!handle(e)) toast(e.message,true); }
}

async function scheduleModal(existing = null) {
  let employees = [], cameras = [];
  try { [employees, cameras] = await Promise.all([request('/employees'), request('/cameras')]); }
  catch (e) { if (!handle(e)) toast(e.message, true); return; }
  if (!employees.length) { toast('Enroll an employee before assigning a zone.', true); return; }
  if (!cameras.length) { toast('Add a camera before assigning a zone.', true); return; }

  const isEdit = !!existing;
  const selectedEmpId = isEdit ? existing.employee_id : employees[0].employee_id;
  const shiftStart = isEdit ? existing.shift_start : '09:00';
  const shiftEnd = isEdit ? existing.shift_end : '17:00';
  const lunchStart = isEdit ? (existing.lunch_start || '') : '';
  const lunchEnd = isEdit ? (existing.lunch_end || '') : '';
  const graceMins = isEdit ? existing.grace_minutes : 10;
  const activeDays = isEdit ? new Set(existing.weekdays) : new Set([0, 1, 2, 3, 4]);
  const activeZones = isEdit ? new Set(existing.zone_camera_ids) : new Set();

  openModal(`<h2>${isEdit ? 'Edit' : 'Assign'} zone &amp; shift</h2><p class="description">Working hours and the cameras that define this employee's authorised zone. Violations raise an alert automatically.</p><form id="scheduleForm" class="form-grid">
    <label>Employee<select name="employee_id" required ${isEdit ? 'disabled' : ''}>${employees.map(e => `<option value="${escapeHtml(e.employee_id)}" ${e.employee_id === selectedEmpId ? 'selected' : ''}>${escapeHtml(e.name)} (${escapeHtml(e.employee_id)})</option>`).join('')}</select></label>
    <label>Shift start<input name="shift_start" type="time" required value="${escapeHtml(shiftStart)}"></label>
    <label>Shift end<input name="shift_end" type="time" required value="${escapeHtml(shiftEnd)}"></label>
    <label>Lunch start<input name="lunch_start" type="time" value="${escapeHtml(lunchStart)}"><small>Optional — leave both lunch fields blank for no break.</small></label>
    <label>Lunch end<input name="lunch_end" type="time" value="${escapeHtml(lunchEnd)}"></label>
    <label>Grace period (minutes)<input name="grace_minutes" type="number" min="0" max="120" value="${graceMins}"><small>Time after shift start before absence is reported.</small></label>
    <fieldset class="angle-fieldset"><legend>Working days</legend><div class="angle-grid">${WEEKDAY_NAMES.map((d,i) => `<label class="angle-upload" style="flex-direction:row"><input type="checkbox" name="weekdays" value="${i}" ${activeDays.has(i) ? 'checked' : ''}> <strong>${d}</strong></label>`).join('')}</div></fieldset>
    <fieldset class="angle-fieldset"><legend>Assigned zone cameras <span>at least 1</span></legend><div class="angle-grid">${cameras.map(c => `<label class="angle-upload" style="flex-direction:row"><input type="checkbox" name="zone_camera_ids" value="${escapeHtml(c.camera_id)}" ${activeZones.has(c.camera_id) ? 'checked' : ''}> <strong>${escapeHtml(c.camera_id)}</strong><small>${escapeHtml(c.location || 'No location')}</small></label>`).join('')}</div></fieldset>
    <div class="form-actions"><button class="secondary" type="button" id="modalCancel">Cancel</button><button class="primary">${isEdit ? 'Update' : 'Save'} assignment</button></div></form>`);

  $('#scheduleForm').onsubmit = async e => {
    e.preventDefault();
    const data = new FormData(e.target);
    const weekdays = data.getAll('weekdays').map(Number);
    const zones = data.getAll('zone_camera_ids');
    if (!weekdays.length) { toast('Select at least one working day.', true); return; }
    if (!zones.length) { toast('Select at least one zone camera.', true); return; }
    const lStart = data.get('lunch_start') || null, lEnd = data.get('lunch_end') || null;
    if (!!lStart !== !!lEnd) { toast('Provide both lunch start and lunch end, or neither.', true); return; }
    const empId = isEdit ? existing.employee_id : data.get('employee_id');
    const endpoint = isEdit ? `/schedules/${existing.id}` : '/schedules';
    const method = isEdit ? 'PUT' : 'POST';
    try {
      await request(endpoint, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
        employee_id: empId, zone_camera_ids: zones, weekdays,
        shift_start: data.get('shift_start'), shift_end: data.get('shift_end'),
        lunch_start: lStart, lunch_end: lEnd,
        grace_minutes: Number(data.get('grace_minutes') || 10), is_active: true
      })});
      closeModal(); toast(isEdit ? 'Zone assignment updated' : 'Zone assignment saved'); await loadSchedules();
    } catch (err) { if (!handle(err)) toast(err.message, true); }
  };
  $('#modalCancel').onclick = closeModal;
}

async function editScheduleModal(scheduleId) {
  const cached = (window._cachedSchedules || []).find(s => s.id === scheduleId);
  if (cached) { scheduleModal(cached); return; }
  try {
    const list = await request('/schedules?active_only=false');
    const target = list.find(s => s.id === scheduleId);
    if (target) scheduleModal(target);
    else toast('Schedule not found', true);
  } catch (e) { if (!handle(e)) toast(e.message, true); }
}

async function deleteSchedule(id) {
  if (!confirm('Remove this zone assignment? Geofence alerts will stop for this shift.')) return;
  try { await request(`/schedules/${id}`, { method: 'DELETE' }); toast('Zone assignment removed'); await loadSchedules(); }
  catch (e) { if (!handle(e)) toast(e.message, true); }
}

function openModal(content) { $('#modalContent').innerHTML = content; $('#modalBackdrop').classList.remove('hidden'); }
function closeModal() { $('#modalBackdrop').classList.add('hidden'); }
function settingsModal() { openModal(`<h2>API connection</h2><p class="description">Leave this blank for local development. If <code>VG_API_KEY</code> is enabled, enter its value here; it is stored only in this browser.</p><form id="settingsForm" class="form-grid"><label>API key<input name="key" value="${escapeHtml(apiKey())}" type="password" autocomplete="off" placeholder="Optional X-API-Key"></label><div class="form-actions"><button class="secondary" type="button" id="modalCancel">Cancel</button><button class="primary">Save connection</button></div></form>`); $('#settingsForm').onsubmit = e => { e.preventDefault(); localStorage.setItem('visionguardApiKey', new FormData(e.target).get('key')); closeModal(); refreshAll(); toast('Connection settings saved'); }; $('#modalCancel').onclick = closeModal; }
/* Camera stream credentials are NEVER entered or displayed here. The operator
   supplies a credential_ref naming a username/password pair that lives only in
   the server's environment (VG_RTSP_CREDENTIALS); the API rejects a URL with an
   embedded password outright. Set source type to Webcam for local USB testing. */
const CAMERA_STREAM_FIELDS = (values = {}) => {
  const isWebcam = (values.stream_host || '').toLowerCase() === 'webcam';
  return `
  <label>Location<input name="location" value="${escapeHtml(values.location || '')}" placeholder="e.g. Reception"></label>
  <label>Source type
    <select name="source_type" id="cameraSourceType">
      <option value="rtsp"${isWebcam ? '' : ' selected'}>RTSP (IP camera)</option>
      <option value="webcam"${isWebcam ? ' selected' : ''}>Webcam (local test)</option>
    </select>
  </label>
  <div id="cameraRtspFields"${isWebcam ? ' class="hidden"' : ''}>
    <label>Camera host / IP<input name="stream_host" value="${escapeHtml(isWebcam ? '' : (values.stream_host || ''))}" placeholder="e.g. 192.168.10.29"></label>
    <label>RTSP port<input name="stream_port" type="number" min="1" max="65535" value="${escapeHtml(isWebcam ? 554 : (values.stream_port || 554))}"></label>
    <label>Stream path<input name="stream_path" value="${escapeHtml(values.stream_path || '/stream1')}" placeholder="/stream1"></label>
    <label>Credential reference<input name="credential_ref" value="${escapeHtml(values.credential_ref || '')}" placeholder="e.g. CAM-01">
      <small>Names an entry in the server's RTSP credential vault. Leave blank for an unauthenticated stream.</small>
    </label>
  </div>
  <div id="cameraWebcamFields"${isWebcam ? '' : ' class="hidden"'}>
    <label>Webcam device index<input name="webcam_device" type="number" min="0" max="9" value="${escapeHtml(isWebcam ? (values.stream_port ?? 0) : 0)}">
      <small>0 = default camera, 1 = second camera, etc.</small>
    </label>
  </div>`;
};

function wireCameraSourceToggle() {
  const select = $('#cameraSourceType');
  if (!select) return;
  const sync = () => {
    const webcam = select.value === 'webcam';
    $('#cameraRtspFields')?.classList.toggle('hidden', webcam);
    $('#cameraWebcamFields')?.classList.toggle('hidden', !webcam);
  };
  select.onchange = sync;
  sync();
}

function cameraPayload(target) {
  const form = Object.fromEntries(new FormData(target));
  if (form.source_type === 'webcam') {
    return {
      location: form.location || null,
      stream_host: 'webcam',
      stream_port: form.webcam_device !== undefined && form.webcam_device !== '' ? Number(form.webcam_device) : 0,
      ...(form.camera_id ? { camera_id: form.camera_id.trim() } : {})
    };
  }
  return {
    location: form.location || null,
    stream_host: form.stream_host.trim(),
    stream_port: form.stream_port ? Number(form.stream_port) : 554,
    stream_path: form.stream_path || '/stream1',
    credential_ref: form.credential_ref ? form.credential_ref.trim() : null,
    ...(form.camera_id ? { camera_id: form.camera_id.trim() } : {})
  };
}

function cameraModal() {
  openModal(`<h2>Add camera</h2><p class="description">The stream worker starts as soon as the camera is saved. Choose <strong>Webcam</strong> to test with your laptop/USB camera.</p><form id="cameraForm" class="form-grid"><label>Camera ID<input name="camera_id" required pattern="[A-Za-z0-9_.\\-]+" placeholder="e.g. WEBCAM-01"></label>${CAMERA_STREAM_FIELDS()}<div class="form-actions"><button class="secondary" type="button" id="modalCancel">Cancel</button><button class="primary">Add camera</button></div></form>`);
  wireCameraSourceToggle();
  $('#cameraForm').onsubmit = async e => {
    e.preventDefault();
    try {
      await request('/cameras', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cameraPayload(e.target)) });
      closeModal(); toast('Camera added and pipeline started');
      await Promise.all([loadCameras(), loadDashboard()]);
    } catch (err) { if (!handle(err)) toast(err.message, true); }
  };
  $('#modalCancel').onclick = closeModal;
}

function editCameraModal(button) {
  const cameraId = button.dataset.editCamera;
  const values = {
    location: button.dataset.cameraLocation,
    stream_host: button.dataset.cameraHost,
    stream_port: button.dataset.cameraPort,
    stream_path: button.dataset.cameraPath,
    credential_ref: button.dataset.cameraRef
  };
  openModal(`<h2>Edit camera</h2><p class="description">Saving restarts this camera using the updated stream settings.</p><form id="editCameraForm" class="form-grid"><label>Camera ID<input value="${escapeHtml(cameraId)}" disabled></label>${CAMERA_STREAM_FIELDS(values)}<div class="form-actions"><button class="secondary" type="button" id="modalCancel">Cancel</button><button class="primary">Save and reconnect</button></div></form>`);
  wireCameraSourceToggle();
  $('#editCameraForm').onsubmit = async e => {
    e.preventDefault();
    try {
      await request(`/cameras/${encodeURIComponent(cameraId)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cameraPayload(e.target)) });
      closeModal(); toast(`${cameraId} updated and reconnecting`);
      await Promise.all([loadCameras(), loadDashboard()]);
    } catch (err) { if (!handle(err)) toast(err.message, true); }
  };
  $('#modalCancel').onclick = closeModal;
}
/* Base 4 angles. When the subject wears glasses, ArcFace embeddings differ
   enough with/without that recognition needs both conditions enrolled --
   these same 4 angles get asked for twice (with, then without). */
const ANGLE_LABELS = [
  ['Front', 'Face directly toward the camera.'],
  ['Left profile', "Show the employee's left side."],
  ['Right profile', "Show the employee's right side."],
  ['Top / crown', 'Capture the top of the head from above.'],
];
const angleSlot = (n, title, hint) => `<label class="angle-upload"><strong>${n}. ${title}</strong><small>${hint}</small><input name="photos" required type="file" accept="image/jpeg,image/png"></label>`;
function angleFieldset(withGlasses) {
  const count = withGlasses ? 8 : 4;
  const slots = withGlasses
    ? [
        ...ANGLE_LABELS.map(([t, h], i) => angleSlot(i + 1, `${t} (with glasses)`, h)),
        ...ANGLE_LABELS.map(([t, h], i) => angleSlot(i + 5, `${t} (no glasses)`, h)),
      ]
    : ANGLE_LABELS.map(([t, h], i) => angleSlot(i + 1, t, h));
  return `<fieldset class="angle-fieldset" id="angleFieldset"><legend>Required face angles <span>${count} of ${count} required</span></legend><div class="angle-grid">${slots.join('')}</div></fieldset>`;
}

function employeeFormHTML(showCancel) {
  const cancelButton = showCancel ? '<button class="secondary" type="button" id="modalCancel">Cancel</button>' : '';
  return `<form id="employeeForm" class="form-grid" novalidate><label>Employee ID<input name="employee_id" required placeholder="e.g. EMP-001"></label><label>Full name<input name="name" required placeholder="Employee name"></label><label>Department<input name="department" placeholder="Optional"></label><label class="angle-upload" style="flex-direction:row;align-items:center;gap:8px"><input type="checkbox" id="wearsGlasses" name="wears_glasses" value="true"> <strong>Employee wears glasses</strong><small>Requires 4 photos with glasses + 4 without.</small></label>${angleFieldset(false)}<div class="form-actions">${cancelButton}<button class="primary" id="employeeSubmitBtn">Enroll 4 angles</button></div></form>`;
}

/* Wires the glasses toggle and submit handler for whichever container the
   enrollment form was rendered into (the admin's modal, or the dedicated
   enroll-only page) -- `onSuccess(form)` decides what happens next. */
function wireEmployeeForm(onSuccess) {
  $('#wearsGlasses').onchange = e => {
    $('#angleFieldset').outerHTML = angleFieldset(e.target.checked);
    $('#employeeSubmitBtn').textContent = e.target.checked ? 'Enroll 8 angles' : 'Enroll 4 angles';
  };
  $('#employeeForm').onsubmit = async e => {
    e.preventDefault();
    const submitBtn = $('#employeeSubmitBtn');
    const originalLabel = submitBtn.textContent;
    try {
      const form = e.target;
      if (!form.employee_id.value.trim()) { toast('Employee ID is required.', true); return; }
      if (!form.name.value.trim()) { toast('Full name is required.', true); return; }
      const angleInputs = [...form.querySelectorAll('input[name="photos"]')];
      const emptySlots = angleInputs.filter(input => input.files.length !== 1).length;
      if (emptySlots > 0) { toast(`${emptySlots} of ${angleInputs.length} required photo slots are still empty.`, true); return; }

      submitBtn.disabled = true; submitBtn.textContent = 'Enrolling…';
      const result = await request('/employees/enroll', { method: 'POST', body: new FormData(form) });
      if (!result || result.success !== true) {
        throw new Error((result && result.message) || 'Enrollment was rejected by the server.');
      }
      toast(result.message || 'Employee enrolled successfully.');
      await onSuccess(form);
    } catch (err) {
      if (!handle(err)) toast(err.message || 'Enrollment failed unexpectedly -- check the browser console.', true);
    } finally {
      submitBtn.disabled = false; submitBtn.textContent = originalLabel;
    }
  };
}

function employeeModal() {
  openModal(`<h2>Enroll employee</h2><p class="description">Capture the same person from all four required views. Use a clear, well-lit photo with only one face in every slot.</p>${employeeFormHTML(true)}`);
  wireEmployeeForm(async () => { closeModal(); await Promise.all([loadEmployees(), loadDashboard()]); });
  $('#modalCancel').onclick = closeModal;
}

/* The enroll-only role's entire page: same form, no modal to close -- it
   resets in place so the operator can enroll the next person right away. */
function renderEnrollView() {
  $('#enrollViewContent').innerHTML = `<div class="section-actions"><p class="section-intro">Capture the same person from all four required views. Use a clear, well-lit photo with only one face in every slot.</p></div><section class="panel"><div class="panel-header"><h2>Enroll employee</h2></div>${employeeFormHTML(false)}</section>`;
  wireEmployeeForm(form => { form.reset(); $('#angleFieldset').outerHTML = angleFieldset(false); $('#employeeSubmitBtn').textContent = 'Enroll 4 angles'; });
}
async function deactivate(employeeId) { if (!confirm(`Permanently remove ${employeeId}? Their face data and zone/shift assignments are deleted -- past events stay in the log, but you'll need to re-enroll them to bring them back.`)) return; try { const result = await request(`/employees/${encodeURIComponent(employeeId)}`,{method:'DELETE'}); toast(result.message || `${employeeId} removed`); await Promise.all([loadEmployees(),loadDashboard()]); } catch(e) { if (!handle(e)) toast(e.message,true); } }
async function removeCamera(cameraId) { if (!confirm(`Permanently remove ${cameraId}? Its stream worker stops immediately and the camera is deleted -- past events stay in the log, but you'll need to add it again to bring it back.`)) return; try { const result = await request(`/cameras/${encodeURIComponent(cameraId)}`,{method:'DELETE'}); toast(result.message || `${cameraId} removed`); await Promise.all([loadCameras(),loadDashboard()]); } catch(e) { if (!handle(e)) toast(e.message,true); } }
async function generateReport(period) { try { toast(`Generating ${period} report…`); const response = await fetch(`${API}/reports/download?period=${period}&regenerate=true`,{headers: apiKey() ? {'X-API-Key':apiKey()} : {}}); if (!response.ok) throw new Error('Report generation failed'); const blob = await response.blob(); const url = URL.createObjectURL(blob); const a = Object.assign(document.createElement('a'),{href:url,download:`visionguard_${period}_report.pdf`}); a.click(); URL.revokeObjectURL(url); toast('Report downloaded'); } catch(e) { toast(e.message,true); } }
function navigate(view) { document.querySelectorAll('.view').forEach(x=>x.classList.toggle('active',x.id===`${view}View`)); document.querySelectorAll('.nav-item').forEach(x=>x.classList.toggle('active',x.dataset.view===view)); const titles={dashboard:['CONTROL CENTER','Security overview'],events:['MONITORING','Event log'],cameras:['CAMERA MANAGEMENT','Cameras'],employees:['IDENTITY MANAGEMENT','Employees'],schedules:['GEOFENCE POLICY','Zones & shifts'],reports:['REPORTING CENTER','Reports'],enroll:['ENROLLMENT','Enroll employee']}; $('#breadcrumb').textContent=titles[view][0]; $('#pageTitle').textContent=titles[view][1]; ({events:loadEvents,cameras:loadCameras,employees:loadEmployees,schedules:loadSchedules,enroll:renderEnrollView}[view]||loadDashboard)(); }
async function refreshAll() { if (isEnrollerOnly()) return; await Promise.all([loadDashboard(),loadHealth()]); if ($('#eventsView').classList.contains('active')) loadEvents(); if ($('#camerasView').classList.contains('active')) loadCameras(); if ($('#employeesView').classList.contains('active')) loadEmployees(); if ($('#schedulesView').classList.contains('active')) loadSchedules(); }
document.addEventListener('click', e => { const nav=e.target.closest('[data-view]'); if(nav) navigate(nav.dataset.view); const goto=e.target.closest('[data-goto]'); if(goto) navigate(goto.dataset.goto); const editCameraButton=e.target.closest('[data-edit-camera]'); if(editCameraButton) editCameraModal(editCameraButton); const removeCameraButton=e.target.closest('[data-remove-camera]'); if(removeCameraButton) removeCamera(removeCameraButton.dataset.removeCamera); const deactivateButton=e.target.closest('[data-deactivate]'); if(deactivateButton) deactivate(deactivateButton.dataset.deactivate); const scheduleButton=e.target.closest('[data-delete-schedule]'); if(scheduleButton) deleteSchedule(scheduleButton.dataset.deleteSchedule); const snapshotButton=e.target.closest('[data-snapshot-event]'); if(snapshotButton) openSnapshotModal(snapshotButton); const notifyButton=e.target.closest('[data-notify-event]'); if(notifyButton) notifyEvent(notifyButton); const acknowledgeButton=e.target.closest('[data-acknowledge-event]'); if(acknowledgeButton) acknowledgeEvent(acknowledgeButton); const card=e.target.closest('[data-period]'); if(card) generateReport(card.dataset.period); });
$('#refreshButton').onclick=refreshAll; $('#eventRefresh').onclick=loadEvents; $('#eventAcknowledgeAll').onclick=acknowledgeAllEvents; $('#eventTypeFilter').onchange=loadEvents; $('#eventStatusFilter').onchange=loadEvents; $('#addCameraButton').onclick=cameraModal; $('#enrollButton').onclick=employeeModal; $('#addScheduleButton').onclick=scheduleModal; $('#settingsButton').onclick=settingsModal; $('#logoutButton').onclick=logout; $('#modalClose').onclick=closeModal; $('#modalBackdrop').onclick=e=>{if(e.target===$('#modalBackdrop'))closeModal()};
initTheme();
setInterval(()=>$('#liveClock').textContent=new Intl.DateTimeFormat(undefined,{weekday:'short',hour:'2-digit',minute:'2-digit'}).format(new Date()),1000); setInterval(refreshAll,30000);
/* Resolve the session first so role-gated controls never flash before we know
   who is signed in, then load the dashboard. */
loadSession().then(() => {
  if (isEnrollerOnly()) navigate('enroll'); else { navigate('dashboard'); refreshAll(); }
  document.body.classList.remove('booting');
});
