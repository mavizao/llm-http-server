/**
 * @file Dialog shared by the dashboard (`GET /`) and the chat (`GET /chat`): confirmations and notices use it, never the
 * native boxes of the browser.
 *
 * Responsibilities:
 * - Open a native `<dialog>` (no library) with title, content and buttons; Esc and a click outside only cancel while the
 *   dialog is at a step that can be canceled.
 * - Simple confirmation (`confirmar`), for example to delete a chat.
 * - Model or profile switch (`trocarModelo`): confirmation with origin, target and the production that will load;
 *   `POST /api/modelo/trocar`; a refusal of the server (400, 409, 501) in the same dialog; and, after the 202, the
 *   progress by the phases of `switch` in `GET /api/modelos`, with elapsed time, tolerance to the HTTP server going down
 *   while it restarts, and an end that is either "done" or an error with its reason.
 * - Follow a switch that was already running when the page found it (`acompanharTroca`), with the same progress.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.ModalApp`; needs `session.js`. All server data enters through `textContent`, never through
 *         `innerHTML`. One dialog at a time: asking for another while one is open is an explicit error, except in
 *         `acompanharTroca`, which just does not open.
 */
'use strict';

(() => {
  // Steps by the public phase the server reports in `switch.phase` and `model_switch.phase`. Engines name their phases in
  // two ways; FASES_EQUIVALENTES maps the second one. `waiting_for_health` is known and does not move the highlight.
  const ETAPAS_TROCA = [
    { fase: 'starting', rotulo: 'Request accepted' },
    { fase: 'preparing', rotulo: 'Preparing the switch' },
    { fase: 'pausing_current', rotulo: 'Pausing the current engine' },
    { fase: 'installing_target', rotulo: 'Loading the new model' },
    { fase: 'starting_target', rotulo: 'Starting the new engine and restarting the HTTP server' },
    { fase: 'done', rotulo: 'Done' },
  ];
  const FASES_EQUIVALENTES = {
    preparing_config: 'preparing',
    restarting_worker: 'pausing_current',
    waiting_for_worker: 'installing_target',
    restarting_http: 'starting_target',
  };
  const FASES_DE_ERRO = { error: 'failed', expired: 'expired' };
  const INTERVALO_SONDAGEM_MS = 1000;
  const PRAZO_REQUISICAO_SONDAGEM_MS = 4000;
  const PRAZO_POST_TROCA_MS = 30000;
  // Longest time the server may answer without this switch in its state (file being rewritten) before it is an error.
  const LIMITE_SEM_TROCA_MS = 15000;
  // Longest wait for the end of a switch: `switch_timeout_s` of `/api/modelos`; this value holds until it is read.
  let prazoTrocaMs = 5 * 60 * 1000;

  let modalAberto = null;
  let progressoDesde = null;
  const rotulosAcompanhados = new Set();

  /**
   * Convert a phase reported by the server into its index in `ETAPAS_TROCA`.
   * @param {string|null|undefined} fase Phase of `switch.phase`.
   * @returns {number} Index in `ETAPAS_TROCA`, or `-1` for a phase that does not move the highlight.
   * @llmdoc Accepts both vocabularies (see FASES_EQUIVALENTES).
   */
  function indiceEtapaPorFase(fase) {
    const canonica = Object.prototype.hasOwnProperty.call(FASES_EQUIVALENTES, fase) ? FASES_EQUIVALENTES[fase] : fase;
    return ETAPAS_TROCA.findIndex((e) => e.fase === canonica);
  }

  /**
   * Set the time limit of a switch from `switch_timeout_s` of `/api/modelos`.
   * @param {*} segundos Value read from the server; anything that is not a positive number is ignored.
   * @returns {boolean} True when the limit changed.
   * @llmdoc The pages call it whenever they load the catalog, and the progress on every poll, so the limit of the
   *         engine is known before the switch starts.
   */
  function definirPrazo(segundos) {
    const ms = typeof segundos === 'number' && Number.isFinite(segundos) && segundos > 0 ? segundos * 1000 : prazoTrocaMs;
    if (ms === prazoTrocaMs) return false;
    prazoTrocaMs = ms;
    return true;
  }

  /**
   * Create an element with an optional class and text.
   * @param {string} etiqueta Tag name.
   * @param {string} [classe] CSS class.
   * @param {string} [texto] Text, set through `textContent`.
   * @returns {HTMLElement} New element, still outside the document.
   * @llmdoc The only way for server text to reach the screen: nothing goes through `innerHTML`.
   */
  function criar(etiqueta, classe, texto) {
    const elemento = document.createElement(etiqueta);
    if (classe) elemento.className = classe;
    if (texto !== undefined && texto !== null) elemento.textContent = String(texto);
    return elemento;
  }

  /**
   * Format a duration in milliseconds as `m:ss`.
   * @param {number} ms Duration.
   * @returns {string} Text such as `1:05`.
   * @llmdoc Used by the elapsed time of the switch and by the note about the server being down.
   */
  function formatarDuracao(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  }

  /**
   * Join model and profile in one text.
   * @param {string|null} modelo Model ID.
   * @param {string|null} perfilRotulo Profile label (`4 slots × 65,536 tokens`), or null.
   * @returns {string} Text such as `my-model · 1 slot × 262,144 tokens`.
   * @llmdoc A missing model shows as "unknown model", never as empty.
   */
  function descreverModeloPerfil(modelo, perfilRotulo) {
    return (modelo || 'unknown model') + (perfilRotulo ? ` · ${perfilRotulo}` : '');
  }

  /**
   * Open a new dialog with title, content area and button bar.
   * @param {{titulo: string, aoCancelar: (function(): void|null)}} opcoes Title, and what Esc and a click outside do at the
   *        start (null: nothing, the dialog cannot be canceled).
   * @returns {{dialogo: HTMLDialogElement, titulo: HTMLElement, conteudo: HTMLElement, acoes: HTMLElement,
   *           definirCancelamento: function((function(): void|null)): void, focar: function(): void,
   *           fechar: function(): void}} Parts of the open dialog.
   * @throws {Error} When a dialog is already open.
   * @llmdoc Uses `showModal`, which makes the rest of the page inert. Esc is handled only here, in a capturing `keydown` on
   *         `window` while the dialog exists: `preventDefault` stops the close request of the browser (CloseWatcher in
   *         Chrome) whatever the target is, and `stopPropagation` keeps the key away from the shortcuts of the page (stop
   *         the generation, close the drawer). A `cancel` that arrives by another way is stopped too, and a `close` that did
   *         not come from `fechar()` cancels, or reopens the dialog when it cannot be canceled, so it never disappears with
   *         its promise pending. A click outside only counts when the button went down and up on the backdrop, so dragging a
   *         text selection does not close it. Each step changes the action with `definirCancelamento`, and `focar` returns
   *         the focus to the box when the focused button goes away.
   */
  function abrirModal(opcoes) {
    if (modalAberto) throw new Error('A dialog is already open.');
    const focoAnterior = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const dialogo = criar('dialog', 'modal-app');
    const caixa = criar('div', 'modal-app-caixa');
    caixa.tabIndex = -1;
    const titulo = criar('h2', 'modal-app-titulo', opcoes.titulo);
    titulo.id = `modal-app-titulo-${Date.now()}`;
    dialogo.setAttribute('aria-labelledby', titulo.id);
    const conteudo = criar('div', 'modal-app-conteudo');
    const acoes = criar('div', 'modal-app-acoes');
    caixa.append(titulo, conteudo, acoes);
    dialogo.appendChild(caixa);
    let aoCancelar = null;
    let desceuNoFundo = false;
    let fechando = false;
    const tratarEsc = (evento) => {
      if (evento.key !== 'Escape') return;
      evento.preventDefault();
      evento.stopPropagation();
      if (aoCancelar) aoCancelar();
    };
    window.addEventListener('keydown', tratarEsc, true);
    dialogo.addEventListener('cancel', (evento) => {
      evento.preventDefault();
      if (aoCancelar) aoCancelar();
    });
    dialogo.addEventListener('close', () => {
      if (fechando) return;
      if (aoCancelar) aoCancelar();
      else dialogo.showModal();
    });
    dialogo.addEventListener('mousedown', (evento) => { desceuNoFundo = evento.target === dialogo; });
    dialogo.addEventListener('click', (evento) => {
      if (evento.target === dialogo && desceuNoFundo && aoCancelar) aoCancelar();
      desceuNoFundo = false;
    });
    const modal = {
      dialogo, titulo, conteudo, acoes,
      definirCancelamento(acao) { aoCancelar = acao; dialogo.dataset.cancelavel = acao ? 'sim' : 'nao'; },
      focar() { caixa.focus(); },
      fechar() {
        fechando = true;
        window.removeEventListener('keydown', tratarEsc, true);
        if (modalAberto === modal) modalAberto = null;
        if (dialogo.open) dialogo.close();
        dialogo.remove();
        if (focoAnterior && focoAnterior.isConnected && !focoAnterior.disabled) {
          try {
            focoAnterior.focus({ preventScroll: true });
          } catch (ignorado) {
            /* Element that cannot take the focus while the dialog closes. */
          }
        }
      },
    };
    modal.definirCancelamento(opcoes.aoCancelar);
    document.body.appendChild(dialogo);
    dialogo.showModal();
    modalAberto = modal;
    return modal;
  }

  /**
   * Put the Close button of an ending in the dialog, and make Esc and a click outside close it too.
   * @param {Object} modal Open dialog (`abrirModal`).
   * @param {function(): void} aoFechar What to do after closing (deliver the result).
   * @returns {void}
   * @llmdoc Shared by every ending of the switch (refusal, already active, "done" and error).
   */
  function oferecerFechar(modal, aoFechar) {
    const fechar = () => { modal.fechar(); aoFechar(); };
    modal.acoes.textContent = '';
    const botao = criarBotao('Close', 'primario', fechar);
    modal.acoes.appendChild(botao);
    modal.definirCancelamento(fechar);
    botao.focus();
  }

  /**
   * Create a button of the dialog.
   * @param {string} rotulo Text of the button.
   * @param {string} tipo `primario`, `perigo` or `secundario`.
   * @param {function(): void} acao Click action.
   * @returns {HTMLButtonElement} Button.
   * @llmdoc Always `type="button"`, so no button submits a form of the page.
   */
  function criarBotao(rotulo, tipo, acao) {
    const botao = criar('button', `modal-app-botao modal-app-botao-${tipo}`, rotulo);
    botao.type = 'button';
    botao.addEventListener('click', acao);
    return botao;
  }

  /**
   * Ask for a simple confirmation.
   * @param {{titulo: string, mensagem: string, rotuloConfirmar?: string, perigo?: boolean}} opcoes Title, message, text of
   *        the confirm button ("OK" by default) and whether the action is destructive (button in the danger color).
   * @returns {Promise<boolean>} True when confirmed; false on Cancel, Esc or a click outside.
   * @throws {Error} When a dialog is already open.
   * @llmdoc The focus starts on the confirm button, as in the confirmation boxes of the system.
   */
  function confirmar(opcoes) {
    return new Promise((resolver) => {
      const modal = abrirModal({ titulo: opcoes.titulo, aoCancelar: () => responder(false) });
      /**
       * Close the dialog and deliver the answer.
       * @param {boolean} resposta Answer of the user.
       * @returns {void}
       * @llmdoc Called by both buttons and by the cancellation.
       */
      function responder(resposta) {
        modal.fechar();
        resolver(resposta);
      }
      modal.conteudo.appendChild(criar('p', 'modal-app-mensagem', opcoes.mensagem));
      const confirmarBotao = criarBotao(opcoes.rotuloConfirmar || 'OK', opcoes.perigo ? 'perigo' : 'primario',
        () => responder(true));
      modal.acoes.append(criarBotao('Cancel', 'secundario', () => responder(false)), confirmarBotao);
      confirmarBotao.focus();
    });
  }

  /**
   * Make a request and read its JSON body, all within a time limit.
   * @param {string} url Address.
   * @param {RequestInit} opcoes Options of `fetch`.
   * @param {number} prazoMs Limit in milliseconds, valid until the body has been read.
   * @returns {Promise<{resposta: Response, corpo: (Object|null)}>} Response and body; `corpo` is null when the body arrived
   *          whole but is not JSON.
   * @throws {Error} Network failure, or "no response in N s" when the limit expires before the whole body.
   * @llmdoc While the HTTP server restarts, the connection may hang after the headers. The same `AbortController` cuts the
   *         reading of the body, which turns the hang into a tolerated failure.
   */
  async function buscarJSONComPrazo(url, opcoes, prazoMs) {
    const controlador = new AbortController();
    const temporizador = setTimeout(() => controlador.abort(), prazoMs);
    try {
      const resposta = await window.SessaoApp.buscar(url, { ...opcoes, signal: controlador.signal });
      const texto = await resposta.text();
      let corpo = null;
      try {
        corpo = JSON.parse(texto);
      } catch (erroJSON) {
        corpo = null;
      }
      return { resposta, corpo };
    } catch (erro) {
      if (erro && erro.name === 'AbortError') throw new Error(`no response in ${Math.round(prazoMs / 1000)} s`);
      throw erro;
    } finally {
      clearTimeout(temporizador);
    }
  }

  /**
   * Build the list with origin, target and production of the switch confirmation.
   * @param {{origem: Object, destino: Object}} opcoes Origin and target of the switch (see `trocarModelo`).
   * @returns {HTMLElement} `<dl>` list.
   * @llmdoc The production that will load is the one of the chosen profile in `/api/modelos` (the server only confirms it
   *         after the POST); a profile outside the list shows as "not listed by the server".
   */
  function montarRotaTroca(opcoes) {
    const lista = criar('dl', 'modal-app-rota');
    const linhas = [
      ['From', descreverModeloPerfil(opcoes.origem.modelo, opcoes.origem.perfilRotulo),
        opcoes.origem.producao ? `production ${opcoes.origem.producao}` : 'production not identified'],
      ['To', descreverModeloPerfil(opcoes.destino.modelo, opcoes.destino.perfilRotulo), null],
      ['Loads', opcoes.destino.producao || 'not listed by the server', null],
    ];
    linhas.forEach(([rotulo, principal, detalhe]) => {
      const valor = criar('dd', '', null);
      valor.appendChild(criar('strong', '', principal));
      if (detalhe) valor.appendChild(criar('span', 'modal-app-detalhe', detalhe));
      lista.append(criar('dt', '', rotulo), valor);
    });
    return lista;
  }

  /**
   * Confirm and request a model or profile switch, and follow its progress in the same dialog.
   * @param {{titulo: string, origem: {modelo: string, perfilRotulo: (string|null), producao: (string|null)},
   *          destino: {modelo: string, perfil: (string|null), perfilRotulo: (string|null), producao: (string|null)},
   *          observacao?: string}} opcoes Title ("Switch model" or "Switch profile"), live origin, chosen target (`perfil`
   *        null asks for the default profile of the model) and an extra remark of the page.
   * @returns {Promise<{resultado: string, erro?: string}>} Resolves when the dialog closes: `cancelado`, `ja_ativo`,
   *          `recusado`, `concluido` or `erro` (with the reason).
   * @throws {Error} When a dialog is already open.
   * @llmdoc Esc and a click outside only cancel the confirmation; after Switch, the dialog closes only through the Close
   *         button of the ending. A refusal of the POST (400, 409, 501 and any other status outside 2xx) shows the message
   *         of the server. The 202 moves on to the progress (`acompanharNoModal`) with the `label` of the switch. Without a
   *         confirmed answer (network, POST limit or 202 without `label`) the client cannot know whether the switch started:
   *         the progress goes on without a label and decides from the server state (adopts the switch in progress, or ends in
   *         an error that says it did not start).
   */
  function trocarModelo(opcoes) {
    return new Promise((resolver) => {
      const desistir = () => { modal.fechar(); resolver({ resultado: 'cancelado' }); };
      const modal = abrirModal({ titulo: opcoes.titulo, aoCancelar: desistir });
      modal.conteudo.appendChild(montarRotaTroca(opcoes));
      modal.conteudo.appendChild(criar('p', 'modal-app-aviso', 'The current engine pauses, the new production ' +
        `loads and the HTTP server restarts (time limit: ${formatarDuracao(prazoTrocaMs)}). Requests in progress must ` +
        'finish first, and new requests are refused until the switch ends.'));
      if (opcoes.observacao) modal.conteudo.appendChild(criar('p', 'modal-app-mensagem', opcoes.observacao));
      const situacao = criar('p', 'modal-app-situacao', null);
      situacao.setAttribute('role', 'status');
      modal.conteudo.appendChild(situacao);
      const cancelar = criarBotao('Cancel', 'secundario', desistir);
      const trocar = criarBotao('Switch', 'primario', () => pedirTroca());
      modal.acoes.append(cancelar, trocar);
      trocar.focus();

      /**
       * Replace the content of the dialog with an ending (refusal, already active or failed request) and the Close button.
       * @param {string} titulo New title.
       * @param {string} mensagem Main text.
       * @param {string} tipo `erro` or `sucesso`.
       * @param {{resultado: string, erro?: string}} retorno Value delivered when it closes.
       * @returns {void}
       * @llmdoc After the ending, Esc and a click outside also close it.
       */
      function encerrarSemProgresso(titulo, mensagem, tipo, retorno) {
        modal.titulo.textContent = titulo;
        modal.conteudo.textContent = '';
        modal.conteudo.appendChild(criar('p', `modal-app-resultado modal-app-resultado-${tipo}`, mensagem));
        oferecerFechar(modal, () => resolver(retorno));
      }

      /**
       * Send `POST /api/modelo/trocar` and choose the next step from the answer.
       * @returns {Promise<void>}
       * @llmdoc `perfil` only goes in the body when the target chose one; without it the server loads the default profile.
       */
      async function pedirTroca() {
        const inicio = Date.now();
        modal.definirCancelamento(null);
        cancelar.disabled = true;
        trocar.disabled = true;
        trocar.textContent = 'Switching…';
        modal.focar();
        situacao.textContent = 'Sending the switch request to the server…';
        const corpoPedido = { modelo: opcoes.destino.modelo };
        if (opcoes.destino.perfil) corpoPedido.perfil = opcoes.destino.perfil;
        const semConfirmacao = {
          rotulo: null, modelo: opcoes.destino.modelo, perfil: opcoes.destino.perfil,
          perfilRotulo: opcoes.destino.perfilRotulo, producao: opcoes.destino.producao, fase: 'starting',
        };
        let resposta;
        let corpo;
        try {
          ({ resposta, corpo } = await buscarJSONComPrazo('/api/modelo/trocar', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Solicitacao-Local': '1' },
            body: JSON.stringify(corpoPedido),
          }, PRAZO_POST_TROCA_MS));
        } catch (erro) {
          acompanharNoModal(modal, semConfirmacao, inicio, 'Elapsed',
            `The server did not confirm the request (${erro.message})`).then(resolver);
          return;
        }
        // The label, the profile label and the production come at the top level or inside `switch`, depending on the engine.
        const troca = (corpo && corpo.switch) || {};
        const rotuloTroca = (corpo && corpo.label) || troca.label;
        const perfilRotuloTroca = (corpo && corpo.profile_label) || troca.profile_label;
        if (resposta.status === 200 && corpo && corpo.already_active) {
          encerrarSemProgresso('Already active', `${descreverModeloPerfil(corpo.model, perfilRotuloTroca)} is ` +
            'already the active model and profile. Nothing was switched.', 'sucesso', { resultado: 'ja_ativo' });
          return;
        }
        if (resposta.status === 202 && !rotuloTroca) {
          acompanharNoModal(modal, semConfirmacao, inicio, 'Elapsed',
            'The server accepted the request (HTTP 202) without the switch label').then(resolver);
          return;
        }
        if (resposta.status !== 202) {
          const motivo = corpo && corpo.error ? corpo.error
            : `The server answered HTTP ${resposta.status} without a reason.`;
          encerrarSemProgresso(`Switch refused (HTTP ${resposta.status})`, motivo, 'erro',
            { resultado: 'recusado', erro: motivo });
          return;
        }
        rotulosAcompanhados.add(rotuloTroca);
        acompanharNoModal(modal, {
          rotulo: rotuloTroca, modelo: corpo.model || troca.model || opcoes.destino.modelo,
          perfil: corpo.profile || troca.profile || opcoes.destino.perfil || null, perfilRotulo: perfilRotuloTroca,
          producao: corpo.production || troca.production, fase: 'starting',
        }, inicio, 'Elapsed', null).then(resolver);
      }
    });
  }

  /**
   * Open the progress of a switch the page found running (started in another tab, or before a reload).
   * @param {Object} troca `model_switch` of `/api/estado` or `switch` of `/api/modelos`.
   * @returns {Promise<{resultado: string, erro?: string}>|null} Resolves when it closes; null when it does not open (switch
   *          not in progress or without `label`, already followed by this page, or another dialog open).
   * @llmdoc Each `label` is followed only once: after closing an error by time limit, the same switch still running on the
   *         server does not reopen the dialog. The time counts from when the page started to follow it.
   */
  function acompanharTroca(troca) {
    if (!troca || !troca.in_progress || !troca.label || modalAberto) return null;
    if (rotulosAcompanhados.has(troca.label)) return null;
    rotulosAcompanhados.add(troca.label);
    const modal = abrirModal({ titulo: 'Switch in progress', aoCancelar: null });
    return acompanharNoModal(modal, {
      rotulo: troca.label, modelo: troca.model || null, perfil: troca.profile || null,
      perfilRotulo: troca.profile_label || null, producao: troca.production || null, fase: troca.phase,
    }, Date.now(), 'Watching for', null);
  }

  /**
   * Show the progress of the switch in the dialog and poll `GET /api/modelos` until the end, the error or the time limit.
   * @param {Object} modal Open dialog (`abrirModal`).
   * @param {{rotulo: (string|null), modelo: (string|null), perfil: (string|null), perfilRotulo: (string|null),
   *          producao: (string|null), fase: string}} troca Followed switch.
   * @param {number} inicio Instant (`Date.now()`) from which the time and the time limit count.
   * @param {string} rotuloTempo Label of the time ("Elapsed" or "Watching for").
   * @param {string|null} semConfirmacao Why the request was not confirmed (the switch has no `rotulo`), or null.
   * @returns {Promise<{resultado: string, erro?: string}>} Resolves on the Close button of the ending.
   * @llmdoc It ends as "done" only with `switch.phase` `done` and the live model and profile (`active_model` and
   *         `active_profile` of the same body) equal to the target; `error` and `expired` end with the `error` of `switch`.
   *         A network failure, the time limit of one request, a 5xx and an unreadable body mean the HTTP server is
   *         restarting and only show the discreet note. A 4xx, another switch in the state (different `label` or target),
   *         the switch missing from the state for LIMITE_SEM_TROCA_MS and the overall limit (its own timer, which fires even
   *         with a poll hanging) end in an error with the reason. A 401 stops the polling: the browser is already on its way
   *         to the login page. Without `rotulo`, the switch in progress with the same target is adopted; with none for
   *         LIMITE_SEM_TROCA_MS, the error says it did not start or already ended, with the last state of the server.
   *         While it follows, `progressoDesde` holds `inicio` for `trocaEmProgressoDesde`.
   */
  function acompanharNoModal(modal, troca, inicio, rotuloTempo, semConfirmacao) {
    return new Promise((resolver) => {
      progressoDesde = inicio;
      modal.definirCancelamento(null);
      modal.titulo.textContent = `Switching to ${descreverModeloPerfil(troca.modelo, troca.perfilRotulo)}`;
      modal.conteudo.textContent = '';
      modal.acoes.textContent = '';
      modal.focar();
      const cabecalho = criar('div', 'modal-app-cabecalho-progresso');
      const producao = criar('span', 'modal-app-detalhe',
        troca.producao ? `Production ${troca.producao}` : 'Production not reported');
      const tempo = criar('span', 'modal-app-tempo');
      cabecalho.append(producao, tempo);
      const lista = criar('ol', 'modal-app-etapas');
      const itens = ETAPAS_TROCA.map((etapa) => {
        const item = criar('li', '', null);
        item.appendChild(criar('span', 'modal-app-marca'));
        item.appendChild(criar('span', 'modal-app-etapa-texto', etapa.rotulo));
        lista.appendChild(item);
        return item;
      });
      const nota = criar('p', 'modal-app-nota');
      nota.setAttribute('role', 'status');
      nota.hidden = true;
      const naoConfirmado = criar('p', 'modal-app-nota', semConfirmacao
        ? `${semConfirmacao}; watching the server state to find out whether the switch started.` : null);
      naoConfirmado.hidden = !semConfirmacao;
      const resultado = criar('p', 'modal-app-resultado');
      resultado.setAttribute('role', 'status');
      resultado.hidden = true;
      modal.conteudo.append(cabecalho, lista, naoConfirmado, nota, resultado);
      modal.acoes.appendChild(criar('span', 'modal-app-dica', 'This dialog stays open until the switch ends.'));

      let indiceAtual = Math.max(0, indiceEtapaPorFase(troca.fase));
      let falhaDesde = null;
      let semTrocaDesde = null;
      let terminado = false;
      let temporizadorSondagem = null;
      let temporizadorPrazo = null;

      /**
       * Start, or start again, the timer of the overall time limit.
       * @returns {void}
       * @llmdoc Runs again when a poll brings a different `switch_timeout_s`; the time already spent still counts.
       */
      function armarPrazo() {
        clearTimeout(temporizadorPrazo);
        temporizadorPrazo = setTimeout(() => encerrar('erro', `No confirmation from the server after ` +
          `${formatarDuracao(prazoTrocaMs)} (last phase: ${ETAPAS_TROCA[indiceAtual].rotulo.toLowerCase()}). The ` +
          'switch may still be running; check the engine state on the dashboard.'),
        Math.max(0, prazoTrocaMs - (Date.now() - inicio)));
      }

      armarPrazo();

      /**
       * Mark the steps: previous ones done, the current one highlighted (or failed) and the next ones pending.
       * @param {boolean} falhou Marks the current step as the one that failed.
       * @returns {void}
       * @llmdoc At the "done" ending every step is done, including the last one.
       */
      function marcarEtapas(falhou) {
        itens.forEach((item, indice) => {
          const ultima = indice === ETAPAS_TROCA.length - 1;
          item.dataset.situacao = indice < indiceAtual || (ultima && indice === indiceAtual) ? 'feita'
            : indice === indiceAtual ? (falhou ? 'falhou' : 'atual') : 'pendente';
          if (indice === indiceAtual && !ultima) item.setAttribute('aria-current', 'step');
          else item.removeAttribute('aria-current');
        });
      }

      /**
       * Update the elapsed time and the note about the server not answering.
       * @returns {void}
       * @llmdoc Runs every half second until the end, and stops together with the polling.
       */
      function atualizarTempo() {
        tempo.textContent = `${rotuloTempo} ${formatarDuracao(Date.now() - inicio)}`;
        if (falhaDesde !== null) {
          nota.hidden = false;
          nota.textContent = `Server restarting… no response for ${formatarDuracao(Date.now() - falhaDesde)}. ` +
            'This is expected while the HTTP server restarts.';
        } else {
          nota.hidden = true;
        }
      }

      const relogio = setInterval(atualizarTempo, 500);
      atualizarTempo();
      marcarEtapas(false);

      /**
       * End the progress with "done" or with an error and show the Close button.
       * @param {string} tipo `sucesso` or `erro`.
       * @param {string} mensagem Text of the ending (the reason, for an error).
       * @returns {void}
       * @llmdoc Stops the polling, the time limit and the clock and clears `progressoDesde`; after that, Esc and a click outside
       *         close the dialog too.
       */
      function encerrar(tipo, mensagem) {
        if (terminado) return;
        terminado = true;
        progressoDesde = null;
        clearTimeout(temporizadorSondagem);
        clearTimeout(temporizadorPrazo);
        clearInterval(relogio);
        falhaDesde = null;
        atualizarTempo();
        if (tipo === 'sucesso') indiceAtual = ETAPAS_TROCA.length - 1;
        marcarEtapas(tipo === 'erro');
        modal.titulo.textContent = tipo === 'sucesso' ? 'Switch done' : 'Switch failed';
        resultado.hidden = false;
        resultado.className = `modal-app-resultado modal-app-resultado-${tipo}`;
        resultado.textContent = mensagem;
        const retorno = tipo === 'sucesso' ? { resultado: 'concluido' } : { resultado: 'erro', erro: mensagem };
        oferecerFechar(modal, () => resolver(retorno));
      }

      /**
       * Apply a good answer of `/api/modelos` to the progress.
       * @param {Object} catalogo Body of `/api/modelos` (`switch`, `active_model`, `active_profile`, `switch_timeout_s`).
       * @returns {void}
       * @llmdoc The steps only move forward; a phase outside the known ones does not move the highlight. Without `rotulo`
       *         (request not confirmed), only a switch in progress is adopted; an idle state, the end of a previous switch
       *         included, only counts for LIMITE_SEM_TROCA_MS.
       */
      function aplicar(catalogo) {
        if (definirPrazo(catalogo && catalogo.switch_timeout_s)) armarPrazo();
        const estadoTroca = catalogo && catalogo.switch;
        if (!estadoTroca || typeof estadoTroca !== 'object') {
          encerrar('erro', 'The server answered without the switch state (switch in /api/modelos).');
          return;
        }
        if (!troca.rotulo) {
          if (!(estadoTroca.in_progress && estadoTroca.label)) {
            contarSemTroca(catalogo, estadoTroca, `${semConfirmacao}, and the server reports no switch in progress ` +
              `(last switch state: "${estadoTroca.phase}"${estadoTroca.label ? `, ${estadoTroca.label}` : ''}). ` +
              'The switch did not start or already ended');
            return;
          }
          const outroModelo = String(estadoTroca.model || '').toLowerCase() !== String(troca.modelo || '').toLowerCase();
          const outroPerfil = Boolean(troca.perfil && estadoTroca.profile && estadoTroca.profile !== troca.perfil);
          if (outroModelo || outroPerfil) {
            encerrar('erro', `${semConfirmacao}, and the server reports another switch in progress (` +
              `${estadoTroca.label}, to ${descreverModeloPerfil(estadoTroca.model, estadoTroca.profile_label)}).`);
            return;
          }
          troca.rotulo = estadoTroca.label;
          troca.perfil = estadoTroca.profile || troca.perfil;
          rotulosAcompanhados.add(troca.rotulo);
          naoConfirmado.hidden = true;
        }
        if (estadoTroca.label && estadoTroca.label !== troca.rotulo) {
          encerrar('erro', `The server now reports another switch (${estadoTroca.label}, to ` +
            `${descreverModeloPerfil(estadoTroca.model, estadoTroca.profile_label)}) in place of this one.`);
          return;
        }
        const indice = indiceEtapaPorFase(estadoTroca.phase);
        if (indice > indiceAtual && estadoTroca.phase !== 'done') indiceAtual = indice;
        marcarEtapas(false);
        if (Object.prototype.hasOwnProperty.call(FASES_DE_ERRO, estadoTroca.phase)) {
          encerrar('erro', estadoTroca.error || `The switch ${FASES_DE_ERRO[estadoTroca.phase]} without a reason ` +
            'from the server.');
          return;
        }
        if (estadoTroca.phase === 'done') {
          const perfilVivo = catalogo.active_profile || {};
          const vivo = descreverModeloPerfil(catalogo.active_model, perfilVivo.label);
          const mesmoModelo = String(catalogo.active_model || '').toLowerCase() === String(troca.modelo || '').toLowerCase();
          if (mesmoModelo && (!troca.perfil || perfilVivo.id === troca.perfil)) {
            encerrar('sucesso', `Done. Now serving ${vivo}` +
              (perfilVivo.production ? ` (production ${perfilVivo.production}).` : '.'));
          } else {
            encerrar('erro', `The switch ended, but the engine now reports ${vivo} instead of ` +
              `${descreverModeloPerfil(troca.modelo, troca.perfilRotulo)}.`);
          }
          return;
        }
        if (!estadoTroca.in_progress) {
          contarSemTroca(catalogo, estadoTroca, `The server stopped reporting this switch (state ` +
            `"${estadoTroca.phase}")`);
          return;
        }
        semTrocaDesde = null;
      }

      /**
       * Count how long the server answers without this switch in progress, and end in an error at the limit.
       * @param {Object} catalogo Body of `/api/modelos`.
       * @param {Object} estadoTroca `switch` of that body.
       * @param {string} motivo Start of the reason.
       * @returns {void}
       * @llmdoc The error says for how long and what the engine serves now; the limit is LIMITE_SEM_TROCA_MS.
       */
      function contarSemTroca(catalogo, estadoTroca, motivo) {
        if (semTrocaDesde === null) semTrocaDesde = Date.now();
        if (Date.now() - semTrocaDesde < LIMITE_SEM_TROCA_MS) return;
        encerrar('erro', `${motivo}, for ${formatarDuracao(Date.now() - semTrocaDesde)}; the engine reports ` +
          `${descreverModeloPerfil(catalogo.active_model, (catalogo.active_profile || {}).label)}.`);
      }

      /**
       * Poll `/api/modelos` once and schedule the next poll.
       * @returns {Promise<void>}
       * @llmdoc The request and the reading of its body share the limit PRAZO_REQUISICAO_SONDAGEM_MS; the overall limit runs on
       *         its own timer.
       */
      async function sondar() {
        if (terminado) return;
        try {
          const { resposta, corpo } = await buscarJSONComPrazo('/api/modelos', { cache: 'no-store' },
            PRAZO_REQUISICAO_SONDAGEM_MS);
          if (terminado || resposta.status === 401) return;
          if (resposta.status >= 400 && resposta.status < 500) {
            encerrar('erro', `GET /api/modelos answered HTTP ${resposta.status} while following the switch.`);
            return;
          }
          if (!resposta.ok || corpo === null) throw new Error(`HTTP ${resposta.status}`);
          falhaDesde = null;
          aplicar(corpo);
        } catch (erro) {
          if (terminado) return;
          if (falhaDesde === null) falhaDesde = Date.now();
        }
        atualizarTempo();
        if (!terminado) temporizadorSondagem = setTimeout(sondar, INTERVALO_SONDAGEM_MS);
      }

      sondar();
    });
  }

  /**
   * Tell whether a dialog is open.
   * @returns {boolean} True with a dialog on the screen.
   * @llmdoc Lets the pages avoid asking for a second one.
   */
  function aberto() {
    return modalAberto !== null;
  }

  /**
   * Tell since when the dialog follows a switch.
   * @returns {number|null} Instant (`Date.now()`) of the request or of the start of the watch; null outside the progress
   *          (confirmation, refusal or ending already shown).
   * @llmdoc Lets the page show "restarting" only while there is a switch, with the same clock as the dialog.
   */
  function trocaEmProgressoDesde() {
    return progressoDesde;
  }

  window.ModalApp = { confirmar, trocarModelo, acompanharTroca, aberto, trocaEmProgressoDesde, definirPrazo };
})();
