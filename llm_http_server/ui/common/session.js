/**
 * @file Page context shared by the dashboard, the chat and the login page: brand, theme and token session.
 *
 * Responsibilities:
 * - Read the brand the server wrote in the attributes of `<html>` and offer it to the other scripts, with a sample brand
 *   when the page was opened as a local file and the placeholders were not filled.
 * - Build the browser storage keys from the storage prefix and apply the saved theme before the first paint.
 * - Send the browser to the login page when the server answers 401, returning to the current page afterwards.
 * - Show the sign out buttons (`data-sair`) only when the session was opened with a token, and close the session.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.SessaoApp`. Load it in `<head>`, before the other scripts and without `defer`, so the theme is
 *         set in time. No script ever stores or reads the token: the session is an `HttpOnly` cookie.
 */
'use strict';

(() => {
  const raiz = document.documentElement;
  const MARCA_EXEMPLO = { brand: 'Sample', brandLetter: 'S', storagePrefix: 'sample', extensionKey: 'x_sample' };
  let saindoDaPagina = false;

  /**
   * Read an attribute the server fills on `<html>`.
   * @param {string} nome Name in `dataset`, one of the keys of `MARCA_EXEMPLO`.
   * @returns {string} Value written by the server, or the sample one.
   * @llmdoc A placeholder that is still `{{...}}` means the file was opened without the server.
   */
  function lerMarca(nome) {
    const valor = raiz.dataset[nome];
    return !valor || /^\{\{.*\}\}$/.test(valor) ? MARCA_EXEMPLO[nome] : valor;
  }

  const marca = Object.freeze({
    nome: lerMarca('brand'),
    letra: lerMarca('brandLetter'),
    prefixo: lerMarca('storagePrefix'),
    chaveExtensao: lerMarca('extensionKey'),
  });

  /**
   * Build a browser storage key of this product.
   * @param {string} sufixo Suffix, for example `chat.conversas` or `tema`.
   * @returns {string} Key such as `<prefix>.tema`.
   * @llmdoc The suffixes are part of the saved data: renaming one hides what the browser already holds.
   */
  function chave(sufixo) {
    return `${marca.prefixo}.${sufixo}`;
  }

  /**
   * Go to the login page, which returns to the current page once the token is accepted.
   * @returns {void}
   * @llmdoc Does nothing in a local file or on the login page itself. `next` only takes `/` or `/chat`.
   */
  function irParaEntrada() {
    if (saindoDaPagina || location.protocol === 'file:' || location.pathname === '/login') return;
    saindoDaPagina = true;
    location.assign(`/login?next=${location.pathname === '/chat' ? '/chat' : '/'}`);
  }

  /**
   * `fetch` for the server routes: a 401 sends the browser to the login page.
   * @param {string} url Path under `/api` or `/v1`.
   * @param {RequestInit} [opcoes] Options of `fetch`.
   * @returns {Promise<Response>} The response, 401 included, so the caller can stop its own work.
   * @throws {TypeError} Network failure, as in `fetch`.
   * @llmdoc Calls `window.fetch` at the time of the request, because the sample mode of the dashboard replaces it.
   */
  async function buscar(url, opcoes) {
    const resposta = await window.fetch(url, opcoes);
    if (resposta.status === 401) irParaEntrada();
    return resposta;
  }

  /**
   * Close the token session and go to the login page.
   * @param {HTMLButtonElement} botao Sign out button that was pressed.
   * @returns {Promise<void>}
   * @llmdoc A failure keeps the page and says so on the button, since the session may still be open.
   */
  async function sair(botao) {
    botao.disabled = true;
    try {
      const resposta = await window.fetch('/api/session/logout', { method: 'POST' });
      if (!resposta.ok && resposta.status !== 401) throw new Error(`HTTP ${resposta.status}`);
      irParaEntrada();
    } catch (erro) {
      botao.disabled = false;
      botao.textContent = 'Sign out failed, try again';
      botao.title = `The session may still be open: ${erro.message}`;
    }
  }

  /**
   * Fill the brand of a page opened without the server and prepare the sign out buttons.
   * @returns {void}
   * @llmdoc The server fills the text of `[data-marca]` by itself; this only replaces placeholders that are still there.
   */
  function prepararPagina() {
    if (document.title.includes('{{')) document.title = document.title.replace(/\{\{BRAND_NAME\}\}/g, marca.nome);
    document.querySelectorAll('[data-marca]').forEach((elemento) => {
      elemento.textContent = elemento.dataset.marca === 'letra' ? marca.letra : marca.nome;
    });
    document.querySelectorAll('[data-sair]').forEach((botao) => {
      botao.hidden = raiz.dataset.auth !== 'token';
      botao.addEventListener('click', () => sair(botao));
    });
  }

  try {
    const tema = localStorage.getItem(chave('tema'));
    if (tema === 'claro' || tema === 'escuro') raiz.dataset.tema = tema;
  } catch (erro) { /* no local storage: the theme of <html> stays */ }

  window.SessaoApp = Object.freeze({ marca, chave, buscar, irParaEntrada });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', prepararPagina);
  else prepararPagina();
})();
