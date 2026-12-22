/**
 * @file Page context shared by the dashboard, the chat and the login page: brand, theme and token session.
 *
 * Responsibilities:
 * - Read the brand the server wrote in the attributes of `<html>` and offer it to the other scripts, with a sample brand
 *   when the page was opened as a local file and the placeholders were not filled.
 * - Build the browser storage keys from the storage prefix, migrate what an older version saved and apply the saved
 *   theme before the first paint.
 * - Send the browser to the login page when the server answers 401, returning to the current page afterwards.
 * - Show the sign out buttons (`data-sign-out`) only when the session was opened with a token, and close the session.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.SessionApp`. Load it in `<head>`, after `legacy.js`, before the other scripts and without `defer`, so
 *         the theme is set in time. No script ever stores or reads the token: the session is an `HttpOnly` cookie.
 */
'use strict';

(() => {
  const root = document.documentElement;
  const EXAMPLE_BRAND = { brand: 'Sample', brandLetter: 'S', storagePrefix: 'sample', extensionKey: 'x_sample' };
  let leavingPage = false;

  /**
   * Read an attribute the server fills on `<html>`.
   * @param {string} name Name in `dataset`, one of the keys of `EXAMPLE_BRAND`.
   * @returns {string} Value written by the server, or the sample one.
   * @llmdoc A placeholder that is still `{{...}}` means the file was opened without the server.
   */
  function readBrand(name) {
    const value = root.dataset[name];
    return !value || /^\{\{.*\}\}$/.test(value) ? EXAMPLE_BRAND[name] : value;
  }

  const brand = Object.freeze({
    name: readBrand('brand'),
    letter: readBrand('brandLetter'),
    prefix: readBrand('storagePrefix'),
    extensionKey: readBrand('extensionKey'),
  });

  /**
   * Build a browser storage key of this product.
   * @param {string} suffix Suffix, for example `chat.conversations` or `theme`.
   * @returns {string} Key such as `<prefix>.theme`.
   * @llmdoc The suffixes are part of the saved data: renaming one needs a migration in `legacy.js`.
   */
  function key(suffix) {
    return `${brand.prefix}.${suffix}`;
  }

  /**
   * Go to the login page, which returns to the current page once the token is accepted.
   * @returns {void}
   * @llmdoc Does nothing in a local file or on the login page itself. `next` only takes `/` or `/chat`.
   */
  function goToInput() {
    if (leavingPage || location.protocol === 'file:' || location.pathname === '/login') return;
    leavingPage = true;
    location.assign(`/login?next=${location.pathname === '/chat' ? '/chat' : '/'}`);
  }

  /**
   * `fetch` for the server routes: a 401 sends the browser to the login page.
   * @param {string} url Path under `/api` or `/v1`.
   * @param {RequestInit} [options] Options of `fetch`.
   * @returns {Promise<Response>} The response, 401 included, so the caller can stop its own work.
   * @throws {TypeError} Network failure, as in `fetch`.
   * @llmdoc Calls `window.fetch` at the time of the request, because the sample mode of the dashboard replaces it.
   */
  async function fetch(url, options) {
    const answer = await window.fetch(url, options);
    if (answer.status === 401) goToInput();
    return answer;
  }

  /**
   * Close the token session and go to the login page.
   * @param {HTMLButtonElement} button Sign out button that was pressed.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the page and says so on the button, since the session may still be open.
   */
  async function signOut(button) {
    button.disabled = true;
    try {
      const answer = await window.fetch('/api/session/logout', { method: 'POST' });
      if (!answer.ok && answer.status !== 401) throw new Error(`HTTP ${answer.status}`);
      goToInput();
    } catch (error) {
      button.disabled = false;
      button.textContent = 'Sign out failed, try again';
      button.title = `The session may still be open: ${error.message}`;
    }
  }

  /**
   * Fill the brand of a page opened without the server and prepare the sign out buttons.
   * @returns {void}
   * @llmdoc The server fills the text of `[data-brand-text]` by itself; this only replaces placeholders that are still there.
   */
  function preparePage() {
    if (document.title.includes('{{')) document.title = document.title.replace(/\{\{BRAND_NAME\}\}/g, brand.name);
    document.querySelectorAll('[data-brand-text]').forEach((element) => {
      element.textContent = element.dataset.brandText === 'letter' ? brand.letter : brand.name;
    });
    document.querySelectorAll('[data-sign-out]').forEach((button) => {
      button.hidden = root.dataset.auth !== 'token';
      button.addEventListener('click', () => signOut(button));
    });
  }

  window.LegacyStorage.migrate(brand.prefix);
  try {
    const theme = localStorage.getItem(key('theme'));
    if (theme === 'light' || theme === 'dark') root.dataset.theme = theme;
  } catch (error) { /* no local storage: the theme of <html> stays */ }

  window.SessionApp = Object.freeze({ brand, key, fetch, goToInput });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', preparePage);
  else preparePage();
})();
