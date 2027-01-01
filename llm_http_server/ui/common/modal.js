/**
 * @file Dialog shared by the dashboard (`GET /`) and the chat (`GET /chat`): confirmations and notices use it, never the
 * native boxes of the browser.
 *
 * Responsibilities:
 * - Open a native `<dialog>` (no library) with title, content and buttons; Esc and a click outside only cancel while the
 *   dialog is at a step that can be canceled.
 * - Simple confirmation (`confirm`), for example to delete a chat.
 * - Model or profile switch (`switchModel`): confirmation with origin, target and the production that will load;
 *   `POST /api/model/switch`; a refusal of the server (400, 409, 501) in the same dialog; and, after the 202, the
 *   progress by the phases of `switch` in `GET /api/models`, with elapsed time, tolerance to the HTTP server going down
 *   while it restarts, and an end that is either "done" or an error with its reason.
 * - Follow a switch that was already running when the page found it (`followSwitch`), with the same progress.
 * - Load (next to the others or in place of one), resize (`loadModel`) and unload (`unloadModel`) a model in a server with
 *   several models: the choice, the request with the elapsed time, and its ending or the reason of the server.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.ModalApp`; needs `session.js`. All server data enters through `textContent`, never through
 *         `innerHTML`. One dialog at a time: asking for another while one is open is an explicit error, except in
 *         `followSwitch`, which just does not open.
 */
'use strict';

(() => {
  // Steps by the public phase the server reports in `switch.phase` and `model_switch.phase`. Engines name their phases in
  // two ways; EQUIVALENT_PHASES maps the second one. `waiting_for_health` is known and does not move the highlight.
  const SWITCH_STEPS = [
    { phase: 'starting', label: 'Request accepted' },
    { phase: 'preparing', label: 'Preparing the switch' },
    { phase: 'pausing_current', label: 'Pausing the current engine' },
    { phase: 'installing_target', label: 'Loading the new model' },
    { phase: 'starting_target', label: 'Starting the new engine and restarting the HTTP server' },
    { phase: 'done', label: 'Done' },
  ];
  const EQUIVALENT_PHASES = {
    preparing_config: 'preparing',
    restarting_worker: 'pausing_current',
    waiting_for_worker: 'installing_target',
    restarting_http: 'starting_target',
  };
  const ERROR_PHASES = { error: 'failed', expired: 'expired' };
  const POLL_INTERVAL_MS = 1000;
  const POLL_REQUEST_DEADLINE_MS = 4000;
  const SWITCH_POST_DEADLINE_MS = 30000;
  // `POST /api/model/load` only answers after the weights are in memory and the engine session is open.
  const LOAD_POST_DEADLINE_MS = 15 * 60 * 1000;
  // Longest time the server may answer without this switch in its state (file being rewritten) before it is an error.
  const NO_SWITCH_LIMIT_MS = 15000;
  // Longest wait for the end of a switch: `switch_timeout_s` of `/api/models`; this value holds until it is read.
  let switchDeadlineMs = 5 * 60 * 1000;

  let modalOpen = null;
  let progressSince = null;
  const followedLabels = new Set();

  /**
   * Convert a phase reported by the server into its index in `SWITCH_STEPS`.
   * @param {string|null|undefined} phase Phase of `switch.phase`.
   * @returns {number} Index in `SWITCH_STEPS`, or `-1` for a phase that does not move the highlight.
   * @llmdoc Accepts both vocabularies (see EQUIVALENT_PHASES).
   */
  function stepIndexByPhase(phase) {
    const canonical = Object.prototype.hasOwnProperty.call(EQUIVALENT_PHASES, phase) ? EQUIVALENT_PHASES[phase] : phase;
    return SWITCH_STEPS.findIndex((e) => e.phase === canonical);
  }

  /**
   * Set the time limit of a switch from `switch_timeout_s` of `/api/models`.
   * @param {*} seconds Value read from the server; anything that is not a positive number is ignored.
   * @returns {boolean} True when the limit changed.
   * @llmdoc The pages call it whenever they load the catalog, and the progress on every poll, so the limit of the
   *         engine is known before the switch starts.
   */
  function setDeadline(seconds) {
    const ms = typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : switchDeadlineMs;
    if (ms === switchDeadlineMs) return false;
    switchDeadlineMs = ms;
    return true;
  }

  /**
   * Create an element with an optional class and text.
   * @param {string} tag Tag name.
   * @param {string} [cssClass] CSS class.
   * @param {string} [text] Text, set through `textContent`.
   * @returns {HTMLElement} New element, still outside the document.
   * @llmdoc The only way for server text to reach the screen: nothing goes through `innerHTML`.
   */
  function create(tag, cssClass, text) {
    const element = document.createElement(tag);
    if (cssClass) element.className = cssClass;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  /**
   * Format a duration in milliseconds as `m:ss`.
   * @param {number} ms Duration.
   * @returns {string} Text such as `1:05`.
   * @llmdoc Used by the elapsed time of the switch and by the note about the server being down.
   */
  function formatDuration(ms) {
    const total = Math.max(0, Math.floor(ms / 1000));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
  }

  /**
   * Join model and profile in one text.
   * @param {string|null} model Model ID.
   * @param {string|null} profileLabel Profile label (`4 slots × 65,536 tokens`), or null.
   * @returns {string} Text such as `my-model · 1 slot × 262,144 tokens`.
   * @llmdoc A missing model shows as "unknown model", never as empty.
   */
  function describeModelProfile(model, profileLabel) {
    return (model || 'unknown model') + (profileLabel ? ` · ${profileLabel}` : '');
  }

  /**
   * Open a new dialog with title, content area and button bar.
   * @param {{title: string, onCancel: (function(): void|null)}} options Title, and what Esc and a click outside do at the
   *        start (null: nothing, the dialog cannot be canceled).
   * @returns {{dialog: HTMLDialogElement, title: HTMLElement, content: HTMLElement, actions: HTMLElement,
   *           setCancel: function((function(): void|null)): void, focus: function(): void,
   *           close: function(): void}} Parts of the open dialog.
   * @throws {Error} When a dialog is already open.
   * @llmdoc Uses `showModal`, which makes the rest of the page inert. Esc is handled only here, in a capturing `keydown` on
   *         `window` while the dialog exists: `preventDefault` stops the close request of the browser (CloseWatcher in
   *         Chrome) whatever the target is, and `stopPropagation` keeps the key away from the shortcuts of the page (stop
   *         the generation, close the drawer). A `cancel` that arrives by another way is stopped too, and a `close` that did
   *         not come from `close()` cancels, or reopens the dialog when it cannot be canceled, so it never disappears with
   *         its promise pending. A click outside only counts when the button went down and up on the backdrop, so dragging a
   *         text selection does not close it. Each step changes the action with `setCancel`, and `focus` returns
   *         the focus to the box when the focused button goes away.
   */
  function openModal(options) {
    if (modalOpen) throw new Error('A dialog is already open.');
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const dialog = create('dialog', 'modal-app');
    const box = create('div', 'modal-app-box');
    box.tabIndex = -1;
    const title = create('h2', 'modal-app-title', options.title);
    title.id = `modal-app-title-${Date.now()}`;
    dialog.setAttribute('aria-labelledby', title.id);
    const content = create('div', 'modal-app-content');
    const actions = create('div', 'modal-app-actions');
    box.append(title, content, actions);
    dialog.appendChild(box);
    let onCancel = null;
    let reachedBottom = false;
    let closing = false;
    const handleEsc = (event) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      event.stopPropagation();
      if (onCancel) onCancel();
    };
    window.addEventListener('keydown', handleEsc, true);
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      if (onCancel) onCancel();
    });
    dialog.addEventListener('close', () => {
      if (closing) return;
      if (onCancel) onCancel();
      else dialog.showModal();
    });
    dialog.addEventListener('mousedown', (event) => { reachedBottom = event.target === dialog; });
    dialog.addEventListener('click', (event) => {
      if (event.target === dialog && reachedBottom && onCancel) onCancel();
      reachedBottom = false;
    });
    const modal = {
      dialog, title, content, actions,
      setCancel(action) { onCancel = action; dialog.dataset.cancelable = action ? 'yes' : 'no'; },
      focus() { box.focus(); },
      close() {
        closing = true;
        window.removeEventListener('keydown', handleEsc, true);
        if (modalOpen === modal) modalOpen = null;
        if (dialog.open) dialog.close();
        dialog.remove();
        if (previousFocus && previousFocus.isConnected && !previousFocus.disabled) {
          try {
            previousFocus.focus({ preventScroll: true });
          } catch (ignored) {
            /* Element that cannot take the focus while the dialog closes. */
          }
        }
      },
    };
    modal.setCancel(options.onCancel);
    document.body.appendChild(dialog);
    dialog.showModal();
    modalOpen = modal;
    return modal;
  }

  /**
   * Put the Close button of an ending in the dialog, and make Esc and a click outside close it too.
   * @param {Object} modal Open dialog (`openModal`).
   * @param {function(): void} onClose What to do after closing (deliver the result).
   * @returns {void}
   * @llmdoc Shared by every ending of the switch (refusal, already active, "done" and error).
   */
  function offerClose(modal, onClose) {
    const close = () => { modal.close(); onClose(); };
    modal.actions.textContent = '';
    const button = createButton('Close', 'primary', close);
    modal.actions.appendChild(button);
    modal.setCancel(close);
    button.focus();
  }

  /**
   * Create a button of the dialog.
   * @param {string} label Text of the button.
   * @param {string} type `primary`, `danger` or `secondary`.
   * @param {function(): void} action Click action.
   * @returns {HTMLButtonElement} Button.
   * @llmdoc Always `type="button"`, so no button submits a form of the page.
   */
  function createButton(label, type, action) {
    const button = create('button', `modal-app-button modal-app-button-${type}`, label);
    button.type = 'button';
    button.addEventListener('click', action);
    return button;
  }

  /**
   * Ask for a simple confirmation.
   * @param {{title: string, message: string, confirmLabel?: string, danger?: boolean}} options Title, message, text of
   *        the confirm button ("OK" by default) and whether the action is destructive (button in the danger color).
   * @returns {Promise<boolean>} True when confirmed; false on Cancel, Esc or a click outside.
   * @throws {Error} When a dialog is already open.
   * @llmdoc The focus starts on the confirm button, as in the confirmation boxes of the system.
   */
  function confirm(options) {
    return new Promise((resolve) => {
      const modal = openModal({ title: options.title, onCancel: () => answer(false) });
      /**
       * Close the dialog and deliver the answer.
       * @param {boolean} answer Answer of the user.
       * @returns {void}
       * @llmdoc Called by both buttons and by the cancellation.
       */
      function answer(answer) {
        modal.close();
        resolve(answer);
      }
      modal.content.appendChild(create('p', 'modal-app-message', options.message));
      const confirmButton = createButton(options.confirmLabel || 'OK', options.danger ? 'danger' : 'primary',
        () => answer(true));
      modal.actions.append(createButton('Cancel', 'secondary', () => answer(false)), confirmButton);
      confirmButton.focus();
    });
  }

  /**
   * Make a request and read its JSON body, all within a time limit.
   * @param {string} url Address.
   * @param {RequestInit} options Options of `fetch`.
   * @param {number} deadlineMs Limit in milliseconds, valid until the body has been read.
   * @returns {Promise<{answer: Response, body: (Object|null)}>} Response and body; `body` is null when the body arrived
   *          whole but is not JSON.
   * @throws {Error} Network failure, or "no response in N s" when the limit expires before the whole body.
   * @llmdoc While the HTTP server restarts, the connection may hang after the headers. The same `AbortController` cuts the
   *         reading of the body, which turns the hang into a tolerated failure.
   */
  async function fetchJSONWithDeadline(url, options, deadlineMs) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), deadlineMs);
    try {
      const answer = await window.SessionApp.fetch(url, { ...options, signal: controller.signal });
      const text = await answer.text();
      let body = null;
      try {
        body = JSON.parse(text);
      } catch (jsonError) {
        body = null;
      }
      return { answer, body };
    } catch (error) {
      if (error && error.name === 'AbortError') throw new Error(`no response in ${Math.round(deadlineMs / 1000)} s`);
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Build the list with origin, target and production of the switch confirmation.
   * @param {{origin: Object, target: Object}} options Origin and target of the switch (see `switchModel`).
   * @returns {HTMLElement} `<dl>` list.
   * @llmdoc The production that will load is the one of the chosen profile in `/api/models` (the server only confirms it
   *         after the POST); a profile outside the list shows as "not listed by the server".
   */
  function buildSwitchRoute(options) {
    const list = create('dl', 'modal-app-route');
    const lines = [
      ['From', describeModelProfile(options.origin.model, options.origin.profileLabel),
        options.origin.production ? `production ${options.origin.production}` : 'production not identified'],
      ['To', describeModelProfile(options.target.model, options.target.profileLabel), null],
      ['Loads', options.target.production || 'not listed by the server', null],
    ];
    lines.forEach(([label, main, detail]) => {
      const value = create('dd', '', null);
      value.appendChild(create('strong', '', main));
      if (detail) value.appendChild(create('span', 'modal-app-detail', detail));
      list.append(create('dt', '', label), value);
    });
    return list;
  }

  /**
   * Confirm and request a model or profile switch, and follow its progress in the same dialog.
   * @param {{title: string, origin: {model: string, profileLabel: (string|null), production: (string|null)},
   *          target: {model: string, profile: (string|null), profileLabel: (string|null), production: (string|null)},
   *          observation?: string}} options Title ("Switch model" or "Switch profile"), live origin, chosen target (`profile`
   *        null asks for the default profile of the model) and an extra remark of the page.
   * @returns {Promise<{result: string, error?: string}>} Resolves when the dialog closes: `cancelled`, `already_active`,
   *          `refused`, `done` or `error` (with the reason).
   * @throws {Error} When a dialog is already open.
   * @llmdoc Esc and a click outside only cancel the confirmation; after Switch, the dialog closes only through the Close
   *         button of the ending. A refusal of the POST (400, 409, 501 and any other status outside 2xx) shows the message
   *         of the server. The 202 moves on to the progress (`followInModal`) with the `label` of the switch. Without a
   *         confirmed answer (network, POST limit or 202 without `label`) the client cannot know whether the switch started:
   *         the progress goes on without a label and decides from the server state (adopts the switch in progress, or ends in
   *         an error that says it did not start).
   */
  function switchModel(options) {
    return new Promise((resolve) => {
      const giveUp = () => { modal.close(); resolve({ result: 'cancelled' }); };
      const modal = openModal({ title: options.title, onCancel: giveUp });
      modal.content.appendChild(buildSwitchRoute(options));
      modal.content.appendChild(create('p', 'modal-app-warning', 'The current engine pauses, the new production ' +
        `loads and the HTTP server restarts (time limit: ${formatDuration(switchDeadlineMs)}). Requests in progress must ` +
        'finish first, and new requests are refused until the switch ends.'));
      if (options.observation) modal.content.appendChild(create('p', 'modal-app-message', options.observation));
      const status = create('p', 'modal-app-status', null);
      status.setAttribute('role', 'status');
      modal.content.appendChild(status);
      const cancel = createButton('Cancel', 'secondary', giveUp);
      const change = createButton('Switch', 'primary', () => requestSwitch());
      modal.actions.append(cancel, change);
      change.focus();

      /**
       * Replace the content of the dialog with an ending (refusal, already active or failed request) and the Close button.
       * @param {string} title New title.
       * @param {string} message Main text.
       * @param {string} type `error` or `success`.
       * @param {{result: string, error?: string}} feedback Value delivered when it closes.
       * @returns {void}
       * @llmdoc After the ending, Esc and a click outside also close it.
       */
      function finishWithoutProgress(title, message, type, feedback) {
        modal.title.textContent = title;
        modal.content.textContent = '';
        modal.content.appendChild(create('p', `modal-app-result modal-app-result-${type}`, message));
        offerClose(modal, () => resolve(feedback));
      }

      /**
       * Send `POST /api/model/switch` and choose the next step from the answer.
       * @returns {Promise<void>}
       * @llmdoc `profile` only goes in the body when the target chose one; without it the server loads the default profile.
       */
      async function requestSwitch() {
        const start = Date.now();
        modal.setCancel(null);
        cancel.disabled = true;
        change.disabled = true;
        change.textContent = 'Switching…';
        modal.focus();
        status.textContent = 'Sending the switch request to the server…';
        const requestBody = { model: options.target.model };
        if (options.target.profile) requestBody.profile = options.target.profile;
        const unconfirmedReason = {
          label: null, model: options.target.model, profile: options.target.profile,
          profileLabel: options.target.profileLabel, production: options.target.production, phase: 'starting',
        };
        let answer;
        let body;
        try {
          ({ answer, body } = await fetchJSONWithDeadline('/api/model/switch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Local-Request': '1' },
            body: JSON.stringify(requestBody),
          }, SWITCH_POST_DEADLINE_MS));
        } catch (error) {
          followInModal(modal, unconfirmedReason, start, 'Elapsed',
            `The server did not confirm the request (${error.message})`).then(resolve);
          return;
        }
        // The label, the profile label and the production come at the top level or inside `switch`, depending on the engine.
        const modelSwitch = (body && body.switch) || {};
        const switchLabel = (body && body.label) || modelSwitch.label;
        const switchProfileLabel = (body && body.profile_label) || modelSwitch.profile_label;
        if (answer.status === 200 && body && body.already_active) {
          finishWithoutProgress('Already active', `${describeModelProfile(body.model, switchProfileLabel)} is ` +
            'already the active model and profile. Nothing was switched.', 'success', { result: 'already_active' });
          return;
        }
        if (answer.status === 202 && !switchLabel) {
          followInModal(modal, unconfirmedReason, start, 'Elapsed',
            'The server accepted the request (HTTP 202) without the switch label').then(resolve);
          return;
        }
        if (answer.status !== 202) {
          const reason = body && body.error ? body.error
            : `The server answered HTTP ${answer.status} without a reason.`;
          finishWithoutProgress(`Switch refused (HTTP ${answer.status})`, reason, 'error',
            { result: 'refused', error: reason });
          return;
        }
        followedLabels.add(switchLabel);
        followInModal(modal, {
          label: switchLabel, model: body.model || modelSwitch.model || options.target.model,
          profile: body.profile || modelSwitch.profile || options.target.profile || null, profileLabel: switchProfileLabel,
          production: body.production || modelSwitch.production, phase: 'starting',
        }, start, 'Elapsed', null).then(resolve);
      }
    });
  }

  /**
   * Send a load or unload request from an open dialog and show the elapsed time and the ending.
   * @param {Object} modal Open dialog (`openModal`), whose content and buttons are replaced.
   * @param {{url: string, body: Object, title: string, doing: string, doneTitle: string, failedTitle: string,
   *          describe: function(Object): string}} request Route and body, texts, and the message of the success from the
   *        answer of the server.
   * @returns {Promise<{result: string, body?: Object, error?: string}>} Resolves when the dialog closes: `done` (with the
   *          answer) or `error` (with the reason).
   * @llmdoc The routes have no phases, so the only progress is the elapsed time. The dialog closes only through the Close
   *         button of the ending: the server does not cancel the work. Without an answer (network or
   *         LOAD_POST_DEADLINE_MS), the message says that it may still be running.
   */
  async function runModelRequest(modal, request) {
    const start = Date.now();
    modal.setCancel(null);
    modal.title.textContent = request.title;
    modal.content.textContent = '';
    modal.actions.textContent = '';
    const header = create('div', 'modal-app-progress-header');
    const doing = create('span', 'modal-app-detail', request.doing);
    const time = create('span', 'modal-app-time');
    header.append(doing, time);
    modal.content.appendChild(header);
    modal.actions.appendChild(create('span', 'modal-app-hint', 'This dialog stays open until it ends.'));
    modal.focus();
    const updateTime = () => { time.textContent = `Elapsed ${formatDuration(Date.now() - start)}`; };
    updateTime();
    const clock = setInterval(updateTime, 500);
    let feedback;
    let message;
    try {
      const { answer, body } = await fetchJSONWithDeadline(request.url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Local-Request': '1' },
        body: JSON.stringify(request.body),
      }, LOAD_POST_DEADLINE_MS);
      if (answer.ok && body) {
        message = request.describe(body);
        feedback = { result: 'done', body };
      } else {
        message = body && body.error ? body.error : `The server answered HTTP ${answer.status} without a reason.`;
        feedback = { result: 'error', error: message };
      }
    } catch (error) {
      message = `The server did not confirm the request (${error.message}). It may still be running; the model list shows ` +
        'which models are in memory.';
      feedback = { result: 'error', error: message };
    }
    clearInterval(clock);
    updateTime();
    doing.textContent = '';
    const done = feedback.result === 'done';
    modal.title.textContent = done ? request.doneTitle : request.failedTitle;
    const ending = create('p', `modal-app-result modal-app-result-${done ? 'success' : 'error'}`, message);
    ending.setAttribute('role', 'status');
    modal.content.appendChild(ending);
    return new Promise((resolve) => offerClose(modal, () => resolve(feedback)));
  }

  /**
   * Ask how to load a model in a server with several models, and load it: next to the others, in place of one of them, or
   * again with another profile.
   * @param {{model: string, loaded: string[], models: Object[], profile?: string, profileLabel?: string}} options ID of the
   *        model, IDs of the models in memory, catalog of `/api/models` and, to change the profile of a loaded model, the
   *        ID and the label of the new one.
   * @returns {Promise<{result: string, model?: string, error?: string}>} Resolves when the dialog closes: `cancelled`,
   *          `done` (with the ID that the server loaded) or `error` (with the reason).
   * @throws {Error} When a dialog is already open.
   * @llmdoc Two modes of one model (same `family` in the catalog) never stay together, so the only choice is to replace.
   *         Asks the server to open the engine session too, so "done" means ready to answer.
   */
  function loadModel(options) {
    return new Promise((resolve) => {
      const resizing = options.loaded.includes(options.model);
      const familyOf = (id) => (options.models.find((m) => m.id === id) || {}).family;
      const family = familyOf(options.model);
      const sibling = resizing || !family ? null : options.loaded.find((id) => familyOf(id) === family);
      const giveUp = () => { modal.close(); resolve({ result: 'cancelled' }); };
      const modal = openModal({ title: resizing ? 'Change slots and context' : 'Load model', onCancel: giveUp });
      const lines = resizing ? [['Model', options.model], ['Profile', options.profileLabel || options.profile]]
        : [['Load', options.model], ['In memory', options.loaded.join(', ') || 'none']];
      const route = create('dl', 'modal-app-route');
      lines.forEach(([label, text]) => {
        const value = create('dd');
        value.appendChild(create('strong', '', text));
        route.append(create('dt', '', label), value);
      });
      const warning = resizing
        ? 'The weights stay in memory. The engine starts again and drops the context it keeps for the chats.'
        : sibling
          ? `Loading the weights can take a few minutes. ${sibling} uses the same weights in another mode, so it leaves the memory.`
          : 'Loading the weights can take a few minutes.' + (options.loaded.length
            ? ' Alongside keeps the other models, and unloads nothing if the new one does not fit. Replace unloads the ' +
              'one you choose first.' : '');
      modal.content.append(route, create('p', 'modal-app-warning', warning));

      /**
       * Load with the choice of the button.
       * @param {string|null} replace Loaded model to unload first, or null.
       * @returns {Promise<void>}
       * @llmdoc The dialog delivers the ID that the server reports, which may differ from an alias.
       */
      async function request(replace) {
        const body = { model: options.model, start_session: true };
        if (replace) body.replace = replace;
        if (options.profile) body.profile = options.profile;
        const feedback = await runModelRequest(modal, {
          url: '/api/model/load', body,
          title: resizing ? `Changing ${options.model}` : `Loading ${options.model}`,
          doing: resizing ? 'Starting the engine again…' : 'Loading the weights and starting the engine…',
          doneTitle: resizing ? 'Profile changed' : 'Model loaded', failedTitle: resizing ? 'Change failed' : 'Load failed',
          describe: (answer) => `${answer.model} is loaded and ready.` +
            (answer.replaced ? ` ${answer.replaced} was unloaded.` : ''),
        });
        resolve(feedback.result === 'done' ? { result: 'done', model: feedback.body.model } : feedback);
      }

      modal.actions.appendChild(createButton('Cancel', 'secondary', giveUp));
      const replaceable = resizing ? [] : sibling ? [sibling] : options.loaded;
      replaceable.forEach((id) => modal.actions.appendChild(
        createButton(`Replace ${id}`, sibling ? 'primary' : 'secondary', () => request(id))));
      if (!sibling) {
        modal.actions.appendChild(createButton(resizing ? 'Change' : options.loaded.length ? 'Load alongside' : 'Load',
          'primary', () => request(null)));
      }
      modal.actions.lastChild.focus();
    });
  }

  /**
   * Confirm and unload a model in a server with several models.
   * @param {string} model ID of the loaded model.
   * @returns {Promise<{result: string, error?: string}>} Resolves when the dialog closes: `cancelled`, `done` or `error`.
   * @throws {Error} When a dialog is already open.
   * @llmdoc The server refuses while the model has requests in progress, and the dialog shows the reason.
   */
  function unloadModel(model) {
    return new Promise((resolve) => {
      const giveUp = () => { modal.close(); resolve({ result: 'cancelled' }); };
      const modal = openModal({ title: 'Unload model', onCancel: giveUp });
      modal.content.appendChild(create('p', 'modal-app-message', `Unload ${model} from memory? Requests for it are refused ` +
        'until it is loaded again.'));
      const unload = createButton('Unload', 'primary', async () => resolve(await runModelRequest(modal, {
        url: '/api/model/unload', body: { model }, title: `Unloading ${model}`, doing: 'Freeing the memory…',
        doneTitle: 'Model unloaded', failedTitle: 'Unload failed', describe: () => `${model} is no longer in memory.`,
      })));
      modal.actions.append(createButton('Cancel', 'secondary', giveUp), unload);
      unload.focus();
    });
  }

  /**
   * Open the progress of a switch the page found running (started in another tab, or before a reload).
   * @param {Object} modelSwitch `model_switch` of `/api/state` or `switch` of `/api/models`.
   * @returns {Promise<{result: string, error?: string}>|null} Resolves when it closes; null when it does not open (switch
   *          not in progress or without `label`, already followed by this page, or another dialog open).
   * @llmdoc Each `label` is followed only once: after closing an error by time limit, the same switch still running on the
   *         server does not reopen the dialog. The time counts from when the page started to follow it.
   */
  function followSwitch(modelSwitch) {
    if (!modelSwitch || !modelSwitch.in_progress || !modelSwitch.label || modalOpen) return null;
    if (followedLabels.has(modelSwitch.label)) return null;
    followedLabels.add(modelSwitch.label);
    const modal = openModal({ title: 'Switch in progress', onCancel: null });
    return followInModal(modal, {
      label: modelSwitch.label, model: modelSwitch.model || null, profile: modelSwitch.profile || null,
      profileLabel: modelSwitch.profile_label || null, production: modelSwitch.production || null, phase: modelSwitch.phase,
    }, Date.now(), 'Watching for', null);
  }

  /**
   * Show the progress of the switch in the dialog and poll `GET /api/models` until the end, the error or the time limit.
   * @param {Object} modal Open dialog (`openModal`).
   * @param {{label: (string|null), model: (string|null), profile: (string|null), profileLabel: (string|null),
   *          production: (string|null), phase: string}} modelSwitch Followed switch.
   * @param {number} start Instant (`Date.now()`) from which the time and the time limit count.
   * @param {string} timeLabel Label of the time ("Elapsed" or "Watching for").
   * @param {string|null} unconfirmedReason Why the request was not confirmed (the switch has no `label`), or null.
   * @returns {Promise<{result: string, error?: string}>} Resolves on the Close button of the ending.
   * @llmdoc It ends as "done" only with `switch.phase` `done` and the live model and profile (`active_model` and
   *         `active_profile` of the same body) equal to the target; `error` and `expired` end with the `error` of `switch`.
   *         A network failure, the time limit of one request, a 5xx and an unreadable body mean the HTTP server is
   *         restarting and only show the discreet note. A 4xx, another switch in the state (different `label` or target),
   *         the switch missing from the state for NO_SWITCH_LIMIT_MS and the overall limit (its own timer, which fires even
   *         with a poll hanging) end in an error with the reason. A 401 stops the polling: the browser is already on its way
   *         to the login page. Without `label`, the switch in progress with the same target is adopted; with none for
   *         NO_SWITCH_LIMIT_MS, the error says it did not start or already ended, with the last state of the server.
   *         While it follows, `progressSince` holds `start` for `switchInProgressSince`.
   */
  function followInModal(modal, modelSwitch, start, timeLabel, unconfirmedReason) {
    return new Promise((resolve) => {
      progressSince = start;
      modal.setCancel(null);
      modal.title.textContent = `Switching to ${describeModelProfile(modelSwitch.model, modelSwitch.profileLabel)}`;
      modal.content.textContent = '';
      modal.actions.textContent = '';
      modal.focus();
      const header = create('div', 'modal-app-progress-header');
      const production = create('span', 'modal-app-detail',
        modelSwitch.production ? `Production ${modelSwitch.production}` : 'Production not reported');
      const time = create('span', 'modal-app-time');
      header.append(production, time);
      const list = create('ol', 'modal-app-steps');
      const items = SWITCH_STEPS.map((step) => {
        const item = create('li', '', null);
        item.appendChild(create('span', 'modal-app-mark'));
        item.appendChild(create('span', 'modal-app-step-text', step.label));
        list.appendChild(item);
        return item;
      });
      const note = create('p', 'modal-app-note');
      note.setAttribute('role', 'status');
      note.hidden = true;
      const unconfirmed = create('p', 'modal-app-note', unconfirmedReason
        ? `${unconfirmedReason}; watching the server state to find out whether the switch started.` : null);
      unconfirmed.hidden = !unconfirmedReason;
      const result = create('p', 'modal-app-result');
      result.setAttribute('role', 'status');
      result.hidden = true;
      modal.content.append(header, list, unconfirmed, note, result);
      modal.actions.appendChild(create('span', 'modal-app-hint', 'This dialog stays open until the switch ends.'));

      let currentIndex = Math.max(0, stepIndexByPhase(modelSwitch.phase));
      let failingSince = null;
      let noSwitchSince = null;
      let finished = false;
      let pollTimer = null;
      let deadlineTimer = null;

      /**
       * Start, or start again, the timer of the overall time limit.
       * @returns {void}
       * @llmdoc Runs again when a poll brings a different `switch_timeout_s`; the time already spent still counts.
       */
      function startDeadline() {
        clearTimeout(deadlineTimer);
        deadlineTimer = setTimeout(() => finish('error', `No confirmation from the server after ` +
          `${formatDuration(switchDeadlineMs)} (last phase: ${SWITCH_STEPS[currentIndex].label.toLowerCase()}). The ` +
          'switch may still be running; check the engine state on the dashboard.'),
        Math.max(0, switchDeadlineMs - (Date.now() - start)));
      }

      startDeadline();

      /**
       * Mark the steps: previous ones done, the current one highlighted (or failed) and the next ones pending.
       * @param {boolean} failed Marks the current step as the one that failed.
       * @returns {void}
       * @llmdoc At the "done" ending every step is done, including the last one.
       */
      function markSteps(failed) {
        items.forEach((item, index) => {
          const last = index === SWITCH_STEPS.length - 1;
          item.dataset.status = index < currentIndex || (last && index === currentIndex) ? 'done'
            : index === currentIndex ? (failed ? 'failed' : 'current') : 'pending';
          if (index === currentIndex && !last) item.setAttribute('aria-current', 'step');
          else item.removeAttribute('aria-current');
        });
      }

      /**
       * Update the elapsed time and the note about the server not answering.
       * @returns {void}
       * @llmdoc Runs every half second until the end, and stops together with the polling.
       */
      function updateTime() {
        time.textContent = `${timeLabel} ${formatDuration(Date.now() - start)}`;
        if (failingSince !== null) {
          note.hidden = false;
          note.textContent = `Server restarting… no response for ${formatDuration(Date.now() - failingSince)}. ` +
            'This is expected while the HTTP server restarts.';
        } else {
          note.hidden = true;
        }
      }

      const clock = setInterval(updateTime, 500);
      updateTime();
      markSteps(false);

      /**
       * End the progress with "done" or with an error and show the Close button.
       * @param {string} type `success` or `error`.
       * @param {string} message Text of the ending (the reason, for an error).
       * @returns {void}
       * @llmdoc Stops the polling, the time limit and the clock and clears `progressSince`; after that, Esc and a click outside
       *         close the dialog too.
       */
      function finish(type, message) {
        if (finished) return;
        finished = true;
        progressSince = null;
        clearTimeout(pollTimer);
        clearTimeout(deadlineTimer);
        clearInterval(clock);
        failingSince = null;
        updateTime();
        if (type === 'success') currentIndex = SWITCH_STEPS.length - 1;
        markSteps(type === 'error');
        modal.title.textContent = type === 'success' ? 'Switch done' : 'Switch failed';
        result.hidden = false;
        result.className = `modal-app-result modal-app-result-${type}`;
        result.textContent = message;
        const feedback = type === 'success' ? { result: 'done' } : { result: 'error', error: message };
        offerClose(modal, () => resolve(feedback));
      }

      /**
       * Apply a good answer of `/api/models` to the progress.
       * @param {Object} catalog Body of `/api/models` (`switch`, `active_model`, `active_profile`, `switch_timeout_s`).
       * @returns {void}
       * @llmdoc The steps only move forward; a phase outside the known ones does not move the highlight. Without `label`
       *         (request not confirmed), only a switch in progress is adopted; an idle state, the end of a previous switch
       *         included, only counts for NO_SWITCH_LIMIT_MS.
       */
      function apply(catalog) {
        if (setDeadline(catalog && catalog.switch_timeout_s)) startDeadline();
        const switchState = catalog && catalog.switch;
        if (!switchState || typeof switchState !== 'object') {
          finish('error', 'The server answered without the switch state (switch in /api/models).');
          return;
        }
        if (!modelSwitch.label) {
          if (!(switchState.in_progress && switchState.label)) {
            countWithoutSwitch(catalog, switchState, `${unconfirmedReason}, and the server reports no switch in progress ` +
              `(last switch state: "${switchState.phase}"${switchState.label ? `, ${switchState.label}` : ''}). ` +
              'The switch did not start or already ended');
            return;
          }
          const otherModel = String(switchState.model || '').toLowerCase() !== String(modelSwitch.model || '').toLowerCase();
          const otherProfile = Boolean(modelSwitch.profile && switchState.profile && switchState.profile !== modelSwitch.profile);
          if (otherModel || otherProfile) {
            finish('error', `${unconfirmedReason}, and the server reports another switch in progress (` +
              `${switchState.label}, to ${describeModelProfile(switchState.model, switchState.profile_label)}).`);
            return;
          }
          modelSwitch.label = switchState.label;
          modelSwitch.profile = switchState.profile || modelSwitch.profile;
          followedLabels.add(modelSwitch.label);
          unconfirmed.hidden = true;
        }
        if (switchState.label && switchState.label !== modelSwitch.label) {
          finish('error', `The server now reports another switch (${switchState.label}, to ` +
            `${describeModelProfile(switchState.model, switchState.profile_label)}) in place of this one.`);
          return;
        }
        const index = stepIndexByPhase(switchState.phase);
        if (index > currentIndex && switchState.phase !== 'done') currentIndex = index;
        markSteps(false);
        if (Object.prototype.hasOwnProperty.call(ERROR_PHASES, switchState.phase)) {
          finish('error', switchState.error || `The switch ${ERROR_PHASES[switchState.phase]} without a reason ` +
            'from the server.');
          return;
        }
        if (switchState.phase === 'done') {
          const liveProfile = catalog.active_profile || {};
          const live = describeModelProfile(catalog.active_model, liveProfile.label);
          const sameModel = String(catalog.active_model || '').toLowerCase() === String(modelSwitch.model || '').toLowerCase();
          if (sameModel && (!modelSwitch.profile || liveProfile.id === modelSwitch.profile)) {
            finish('success', `Done. Now serving ${live}` +
              (liveProfile.production ? ` (production ${liveProfile.production}).` : '.'));
          } else {
            finish('error', `The switch ended, but the engine now reports ${live} instead of ` +
              `${describeModelProfile(modelSwitch.model, modelSwitch.profileLabel)}.`);
          }
          return;
        }
        if (!switchState.in_progress) {
          countWithoutSwitch(catalog, switchState, `The server stopped reporting this switch (state ` +
            `"${switchState.phase}")`);
          return;
        }
        noSwitchSince = null;
      }

      /**
       * Count how long the server answers without this switch in progress, and end in an error at the limit.
       * @param {Object} catalog Body of `/api/models`.
       * @param {Object} switchState `switch` of that body.
       * @param {string} reason Start of the reason.
       * @returns {void}
       * @llmdoc The error says for how long and what the engine serves now; the limit is NO_SWITCH_LIMIT_MS.
       */
      function countWithoutSwitch(catalog, switchState, reason) {
        if (noSwitchSince === null) noSwitchSince = Date.now();
        if (Date.now() - noSwitchSince < NO_SWITCH_LIMIT_MS) return;
        finish('error', `${reason}, for ${formatDuration(Date.now() - noSwitchSince)}; the engine reports ` +
          `${describeModelProfile(catalog.active_model, (catalog.active_profile || {}).label)}.`);
      }

      /**
       * Poll `/api/models` once and schedule the next poll.
       * @returns {Promise<void>}
       * @llmdoc The request and the reading of its body share the limit POLL_REQUEST_DEADLINE_MS; the overall limit runs on
       *         its own timer.
       */
      async function poll() {
        if (finished) return;
        try {
          const { answer, body } = await fetchJSONWithDeadline('/api/models', { cache: 'no-store' },
            POLL_REQUEST_DEADLINE_MS);
          if (finished || answer.status === 401) return;
          if (answer.status >= 400 && answer.status < 500) {
            finish('error', `GET /api/models answered HTTP ${answer.status} while following the switch.`);
            return;
          }
          if (!answer.ok || body === null) throw new Error(`HTTP ${answer.status}`);
          failingSince = null;
          apply(body);
        } catch (error) {
          if (finished) return;
          if (failingSince === null) failingSince = Date.now();
        }
        updateTime();
        if (!finished) pollTimer = setTimeout(poll, POLL_INTERVAL_MS);
      }

      poll();
    });
  }

  /**
   * Tell whether a dialog is open.
   * @returns {boolean} True with a dialog on the screen.
   * @llmdoc Lets the pages avoid asking for a second one.
   */
  function isOpen() {
    return modalOpen !== null;
  }

  /**
   * Tell since when the dialog follows a switch.
   * @returns {number|null} Instant (`Date.now()`) of the request or of the start of the watch; null outside the progress
   *          (confirmation, refusal or ending already shown).
   * @llmdoc Lets the page show "restarting" only while there is a switch, with the same clock as the dialog.
   */
  function switchInProgressSince() {
    return progressSince;
  }

  window.ModalApp = { confirm, switchModel, loadModel, unloadModel, followSwitch, isOpen, switchInProgressSince, setDeadline };
})();
