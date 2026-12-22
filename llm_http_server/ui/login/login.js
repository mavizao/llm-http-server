/**
 * @file Behavior of the token page (`GET /login`).
 *
 * Responsibilities:
 * - Send the token to `POST /api/session` and, once it is accepted, open the page that asked for the login.
 * - Show the reason of a refusal and give the focus back to the field.
 *
 * @package llm_http_server.ui.login
 * @llmdoc The token only lives in the field and in the request body: it is never stored, logged or put in a URL.
 */
'use strict';

(() => {
  const DESTINOS = ['/', '/chat'];
  const form = document.getElementById('form');
  const field = document.getElementById('token');
  const button = document.getElementById('signIn');
  const error = document.getElementById('error');

  /**
   * Return the page to open after the login.
   * @returns {string} `next` of the URL when it is one of `DESTINOS`, or `/`.
   * @llmdoc The closed list keeps a link from sending the user to another site after the login.
   */
  function target() {
    const request = new URLSearchParams(location.search).get('next');
    return DESTINOS.includes(request) ? request : '/';
  }

  /**
   * Show or clear the error message.
   * @param {string} message Text; an empty string clears it.
   * @returns {void}
   * @llmdoc Marks the field as invalid for screen readers, and selects its content so the next key replaces it.
   */
  function showError(message) {
    error.textContent = message;
    if (message) {
      field.setAttribute('aria-invalid', 'true');
      field.focus();
      field.select();
    } else {
      field.removeAttribute('aria-invalid');
    }
  }

  /**
   * Lock the form while the request is in progress.
   * @param {boolean} active True while waiting for the server.
   * @returns {void}
   * @llmdoc The field stays editable, because disabling it would take the focus away.
   */
  function setSending(active) {
    button.disabled = active;
    button.textContent = active ? 'Signing in…' : 'Sign in';
  }

  /**
   * Exchange the token for a session cookie and leave the page.
   * @returns {Promise<void>}
   * @llmdoc Calls `fetch` directly: here a 401 means a wrong token, not an expired session. After success the button stays
   *         locked until the next page opens, and `replace` keeps the login out of the browser history.
   */
  async function signIn() {
    if (button.disabled) return;
    const token = field.value.trim();
    if (!token) {
      showError('Enter the access token.');
      return;
    }
    showError('');
    setSending(true);
    try {
      const answer = await fetch('/api/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token }),
      });
      if (answer.ok) {
        field.value = '';
        location.replace(target());
        return;
      }
      const body = await answer.json().catch(() => null);
      showError(answer.status === 401 ? 'Invalid token. Check it and try again.'
        : `Could not sign in: ${(body && body.error) || `HTTP ${answer.status}`}.`);
    } catch (failure) {
      showError('Could not reach the server. Check that it is running and try again.');
    }
    setSending(false);
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    signIn();
  });
  field.addEventListener('input', () => { if (error.textContent) showError(''); });
  field.focus();
})();
