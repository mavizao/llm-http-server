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
  const formulario = document.getElementById('formulario');
  const campo = document.getElementById('token');
  const botao = document.getElementById('entrar');
  const erro = document.getElementById('erro');

  /**
   * Return the page to open after the login.
   * @returns {string} `next` of the URL when it is one of `DESTINOS`, or `/`.
   * @llmdoc The closed list keeps a link from sending the user to another site after the login.
   */
  function destino() {
    const pedido = new URLSearchParams(location.search).get('next');
    return DESTINOS.includes(pedido) ? pedido : '/';
  }

  /**
   * Show or clear the error message.
   * @param {string} mensagem Text; an empty string clears it.
   * @returns {void}
   * @llmdoc Marks the field as invalid for screen readers, and selects its content so the next key replaces it.
   */
  function mostrarErro(mensagem) {
    erro.textContent = mensagem;
    if (mensagem) {
      campo.setAttribute('aria-invalid', 'true');
      campo.focus();
      campo.select();
    } else {
      campo.removeAttribute('aria-invalid');
    }
  }

  /**
   * Lock the form while the request is in progress.
   * @param {boolean} ativo True while waiting for the server.
   * @returns {void}
   * @llmdoc The field stays editable, because disabling it would take the focus away.
   */
  function definirEnviando(ativo) {
    botao.disabled = ativo;
    botao.textContent = ativo ? 'Signing in…' : 'Sign in';
  }

  /**
   * Exchange the token for a session cookie and leave the page.
   * @returns {Promise<void>}
   * @llmdoc Calls `fetch` directly: here a 401 means a wrong token, not an expired session. After success the button stays
   *         locked until the next page opens, and `replace` keeps the login out of the browser history.
   */
  async function entrar() {
    if (botao.disabled) return;
    const token = campo.value.trim();
    if (!token) {
      mostrarErro('Enter the access token.');
      return;
    }
    mostrarErro('');
    definirEnviando(true);
    try {
      const resposta = await fetch('/api/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token }),
      });
      if (resposta.ok) {
        campo.value = '';
        location.replace(destino());
        return;
      }
      const corpo = await resposta.json().catch(() => null);
      mostrarErro(resposta.status === 401 ? 'Invalid token. Check it and try again.'
        : `Could not sign in: ${(corpo && corpo.error) || `HTTP ${resposta.status}`}.`);
    } catch (falha) {
      mostrarErro('Could not reach the server. Check that it is running and try again.');
    }
    definirEnviando(false);
  }

  formulario.addEventListener('submit', (evento) => {
    evento.preventDefault();
    entrar();
  });
  campo.addEventListener('input', () => { if (erro.textContent) mostrarErro(''); });
  campo.focus();
})();
