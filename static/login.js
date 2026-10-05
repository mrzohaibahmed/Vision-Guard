/*
 * login.js -- operator sign-in.
 *
 * The session lives in an httpOnly cookie set by the server, so this script
 * never sees, stores, or forwards a token: it posts credentials, and the
 * browser carries the cookie from then on. Nothing is written to
 * localStorage, which is why an XSS bug elsewhere cannot lift a session.
 */
(function () {
  'use strict';

  var API = '/api/v1';
  var form = document.getElementById('loginForm');
  var errorBox = document.getElementById('loginError');
  var submitButton = document.getElementById('submitButton');

  // Mirrors the server-side pattern in schemas.LoginRequest. Client-side
  // validation is a convenience for the operator, never a security control --
  // the API re-validates everything.
  var USERNAME_RE = /^[A-Za-z0-9_.-]{3,64}$/;

  function showError(message) {
    errorBox.textContent = message;      // textContent, never innerHTML
    errorBox.classList.add('visible');
  }

  function clearError() {
    errorBox.textContent = '';
    errorBox.classList.remove('visible');
  }

  function setBusy(busy) {
    submitButton.disabled = busy;
    submitButton.textContent = busy ? 'Signing in…' : 'Sign in';
  }

  /* Only same-origin relative paths are ever followed, so a crafted
     ?next=https://evil.example cannot turn this page into an open redirect. */
  function safeRedirectTarget() {
    var next = new URLSearchParams(window.location.search).get('next');
    if (next && /^\/(?!\/)/.test(next)) {
      return next;
    }
    return '/';
  }

  async function submit(event) {
    event.preventDefault();
    clearError();

    var username = document.getElementById('username').value.trim();
    var password = document.getElementById('password').value;

    if (!USERNAME_RE.test(username)) {
      showError('Enter a valid username (3-64 characters, letters, digits, . _ - only).');
      return;
    }
    if (!password) {
      showError('Enter your password.');
      return;
    }

    setBusy(true);
    try {
      var response = await fetch(API + '/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ username: username, password: password })
      });

      if (response.ok) {
        window.location.replace(safeRedirectTarget());
        return;
      }

      if (response.status === 429) {
        var retry = parseInt(response.headers.get('Retry-After') || '0', 10);
        showError(
          retry > 0
            ? 'Too many attempts. Try again in about ' + Math.ceil(retry / 60) + ' minute(s).'
            : 'Too many attempts. Try again later.'
        );
      } else if (response.status === 401) {
        // Deliberately identical for unknown user and wrong password.
        showError('Invalid username or password.');
      } else if (response.status === 503) {
        showError('Authentication is not configured on the server. Contact your administrator.');
      } else {
        showError('Sign-in failed (error ' + response.status + '). Please try again.');
      }
    } catch (err) {
      showError('Cannot reach the VisionGuard server. Check your connection and try again.');
    } finally {
      setBusy(false);
      document.getElementById('password').value = '';
    }
  }

  form.addEventListener('submit', submit);
})();
