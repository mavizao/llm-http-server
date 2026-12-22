/**
 * @file Custom dropdown shared by the dashboard (`GET /`) and the chat (`GET /chat`). It replaces the native `<select>` of
 * model and profile with an accessible menu styled in the palette of both themes.
 *
 * Responsibilities:
 * - Build the trigger button (`aria-haspopup="listbox"`) with an optional state dot, a truncated label and an arrow.
 * - Render the floating menu (`role="listbox"`) directly in `document.body`, which avoids the clipping and the
 *   `position: fixed` trap caused by `backdrop-filter` and `overflow: hidden` in the headers.
 * - Support plain and grouped lists, and keep the DOM of an open menu between periodic updates when the options did not
 *   change.
 * - Offer full keyboard navigation (`ArrowDown`, `ArrowUp`, `Home`, `End`, `Enter`, `Space`, `Tab` and `Escape`) and close
 *   on a click outside, when the trigger scrolls out of the window or when the control is disabled.
 *
 * @package llm_http_server.ui.common
 * @llmdoc Exposed as `window.SeletorApp`. The visible texts come from the callers. No server data goes through `innerHTML`:
 *         everything is created with `document.createElement` / `createElementNS` and filled with `textContent`.
 */
'use strict';

(() => {
  const NS_SVG = 'http://www.w3.org/2000/svg';
  const instancias = new Set();
  let abertoAtual = null;
  let contadorMenu = 0;

  /**
   * Create the SVG arrow of the trigger.
   * @returns {SVGElement} `<svg>` element of the arrow.
   * @llmdoc Inline icon, without an external sprite.
   */
  function criarIconeSeta() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'seletor-app-seta');
    svg.setAttribute('viewBox', '0 0 12 12');
    svg.setAttribute('aria-hidden', 'true');
    const traco = document.createElementNS(NS_SVG, 'path');
    traco.setAttribute('d', 'M2.5 4.5L6 8l3.5-3.5');
    svg.appendChild(traco);
    return svg;
  }

  /**
   * Create the SVG check mark shown next to the active option.
   * @returns {SVGElement} `<svg>` element of the mark.
   * @llmdoc Its visibility is controlled in CSS through `[aria-selected="true"]`.
   */
  function criarIconeMarca() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'seletor-app-marca');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('aria-hidden', 'true');
    const traco = document.createElementNS(NS_SVG, 'path');
    traco.setAttribute('d', 'M3.2 8.4l3.1 3.1 6.5-6.8');
    svg.appendChild(traco);
    return svg;
  }

  /**
   * Normalize an option list (plain or grouped) to the canonical form `[{ rotulo, opcoes }]`.
   * @param {Array<Object>} entrada Options `{ valor, texto, ... }` or groups `{ rotulo, opcoes }`.
   * @returns {Array<{rotulo: string, opcoes: Array<{valor: string, texto: string, detalhe: string, dica: string,
   *          desligada: boolean}>}>} Normalized groups.
   * @llmdoc Guarantees strings that are safe to serialize and compare, without changing the objects of the caller.
   */
  function normalizarGrupos(entrada) {
    if (!Array.isArray(entrada) || !entrada.length) return [];
    const ehAgrupado = entrada.some((item) => item && Array.isArray(item.opcoes));
    const bruto = ehAgrupado ? entrada : [{ rotulo: '', opcoes: entrada }];
    return bruto.map((grupo) => ({
      rotulo: grupo && typeof grupo.rotulo === 'string' ? grupo.rotulo : '',
      opcoes: Array.isArray(grupo && grupo.opcoes)
        ? grupo.opcoes.filter((o) => o && typeof o === 'object').map((o) => ({
          valor: o.valor !== undefined && o.valor !== null ? String(o.valor) : '',
          texto: o.texto !== undefined && o.texto !== null ? String(o.texto) : '',
          detalhe: typeof o.detalhe === 'string' ? o.detalhe : '',
          dica: typeof o.dica === 'string' ? o.dica : '',
          desligada: Boolean(o.desligada),
        }))
        : [],
    })).filter((grupo) => grupo.opcoes.length > 0);
  }

  /**
   * Close the menu that is open on the page, if any.
   * @param {{devolverFoco?: boolean}} [opcoes] With `devolverFoco`, the trigger gets the focus back.
   * @returns {void}
   * @llmdoc At most one floating menu is visible at a time.
   */
  function fecharTodos(opcoes) {
    if (abertoAtual) abertoAtual.fechar(opcoes);
  }

  /**
   * Tell whether a menu is open.
   * @returns {boolean} `true` while a dropdown is expanded.
   * @llmdoc Lets the pages coordinate global shortcuts, such as `Escape` and typing redirected to the chat composer.
   */
  function algumAberto() {
    return abertoAtual !== null;
  }

  window.addEventListener('pointerdown', (evento) => {
    if (!abertoAtual) return;
    const alvo = evento.target;
    if (abertoAtual.conteiner.contains(alvo) || abertoAtual.menu.contains(alvo)) return;
    abertoAtual.fechar({ devolverFoco: false });
  }, true);

  window.addEventListener('keydown', (evento) => {
    if (!abertoAtual) return;
    if (window.ModalApp && typeof window.ModalApp.aberto === 'function' && window.ModalApp.aberto()) {
      abertoAtual.fechar({ devolverFoco: false });
      return;
    }
    if (evento.key === 'Escape') {
      evento.preventDefault();
      evento.stopPropagation();
      abertoAtual.fechar({ devolverFoco: true });
    }
  }, true);

  window.addEventListener('resize', () => {
    if (abertoAtual) abertoAtual.reposicionar();
  });

  window.addEventListener('scroll', (evento) => {
    if (!abertoAtual) return;
    if (evento.target && abertoAtual.menu.contains(evento.target)) return;
    abertoAtual.reposicionar();
  }, true);

  /**
   * Create a dropdown inside `conteiner`.
   * @param {HTMLElement} conteiner Host element (for example `#selo-modelo` or `#topo-modelo`).
   * @param {{ariaLabel?: string, comPonto?: boolean, textoVazio?: string, larguraMinMenu?: number,
   *         aoEscolher?: function(string): void}} [config] Options of the dropdown.
   * @returns {{definirOpcoes: function(Array): void, definirValor: function(string, string=): void,
   *           obterValor: function(): string, definirDesabilitado: function(boolean): void,
   *           definirEstadoVisual: function(Object): void, estaAberto: function(): boolean,
   *           fechar: function(Object=): void, reposicionar: function(): void, destruir: function(): void}} Controller of
   *           the new instance.
   * @throws {Error} When `conteiner` is not a valid DOM element.
   * @llmdoc Replaces the native `<select>` and keeps the ARIA semantics (`listbox` / `option`).
   */
  function criar(conteiner, config = {}) {
    if (!conteiner || !(conteiner instanceof HTMLElement)) {
      throw new Error('Invalid container for SeletorApp.criar');
    }
    contadorMenu += 1;
    const idMenu = `seletor-app-menu-${contadorMenu}`;
    const textoVazio = typeof config.textoVazio === 'string' ? config.textoVazio : '—';
    const comPonto = config.comPonto !== undefined ? Boolean(config.comPonto) : conteiner.dataset.comPonto === 'sim';
    const larguraMinMenu = Number.isFinite(config.larguraMinMenu) ? config.larguraMinMenu : 220;
    const aoEscolher = typeof config.aoEscolher === 'function' ? config.aoEscolher : null;

    conteiner.classList.add('seletor-app');
    conteiner.textContent = '';

    const gatilho = document.createElement('button');
    gatilho.type = 'button';
    gatilho.className = 'seletor-app-gatilho';
    gatilho.setAttribute('aria-haspopup', 'listbox');
    gatilho.setAttribute('aria-expanded', 'false');
    gatilho.setAttribute('aria-controls', idMenu);
    const rotuloAria = config.ariaLabel || conteiner.getAttribute('aria-label') || conteiner.dataset.ariaLabel || '';
    if (rotuloAria) {
      conteiner.removeAttribute('aria-label');
    }

    if (comPonto) {
      const ponto = document.createElement('span');
      ponto.className = 'seletor-app-ponto';
      ponto.setAttribute('aria-hidden', 'true');
      gatilho.appendChild(ponto);
    }

    const textoGatilho = document.createElement('span');
    textoGatilho.className = 'seletor-app-texto';
    textoGatilho.textContent = textoVazio;
    if (rotuloAria) {
      gatilho.setAttribute('aria-label', `${rotuloAria}: ${textoVazio}`);
    }
    gatilho.appendChild(textoGatilho);
    gatilho.appendChild(criarIconeSeta());
    conteiner.appendChild(gatilho);

    const menu = document.createElement('div');
    menu.id = idMenu;
    menu.className = 'seletor-app-menu';
    menu.setAttribute('role', 'listbox');
    if (rotuloAria) menu.setAttribute('aria-label', rotuloAria);
    menu.tabIndex = -1;
    menu.hidden = true;
    document.body.appendChild(menu);

    let gruposAtuais = [];
    let opcoesPlanas = [];
    let opcoesBotoes = [];
    let assinaturaAtual = '';
    let valorAtual = '';
    let textoFallbackAtual = '';
    let aberto = false;

    /**
     * Compute and apply the fixed position of the menu, keeping it inside the window.
     * @returns {void}
     * @llmdoc Opens below the trigger and flips above it when there is no room; closes when the trigger scrolls out of view.
     */
    function reposicionar() {
      if (!aberto || menu.hidden) return;
      const ret = gatilho.getBoundingClientRect();
      const largJanela = window.innerWidth || document.documentElement.clientWidth || 1024;
      const altJanela = window.innerHeight || document.documentElement.clientHeight || 768;
      if (ret.width === 0 && ret.height === 0) return;
      if (ret.bottom <= 0 || ret.top >= altJanela || ret.right <= 0 || ret.left >= largJanela) {
        fechar({ devolverFoco: false });
        return;
      }

      const largMax = Math.max(160, Math.min(360, largJanela - 16));
      const largMin = Math.min(largMax, Math.max(Math.round(ret.width), larguraMinMenu));
      menu.style.minWidth = `${largMin}px`;
      menu.style.maxWidth = `${largMax}px`;
      menu.style.maxHeight = `${Math.max(140, Math.min(360, altJanela - 24))}px`;

      const medido = menu.getBoundingClientRect();
      const largMenu = medido.width || largMin;
      const altMenu = medido.height || 180;

      const espacoAbaixo = altJanela - ret.bottom - 10;
      const espacoAcima = ret.top - 10;
      const abrirAcima = espacoAbaixo < Math.min(altMenu, 220) && espacoAcima > espacoAbaixo;

      if (abrirAcima) {
        const altDisp = Math.max(120, Math.min(360, espacoAcima - 4));
        menu.style.maxHeight = `${altDisp}px`;
        const altFinal = Math.min(altMenu, altDisp);
        menu.style.top = `${Math.max(8, Math.round(ret.top - altFinal - 6))}px`;
      } else {
        const altDisp = Math.max(120, Math.min(360, espacoAbaixo - 4));
        menu.style.maxHeight = `${altDisp}px`;
        menu.style.top = `${Math.max(8, Math.round(ret.bottom + 6))}px`;
      }

      const esq = Math.max(8, Math.min(Math.round(ret.left), Math.round(largJanela - largMenu - 8)));
      menu.style.left = `${esq}px`;
    }

    /**
     * Sync the trigger label and the `aria-selected` of the options with `valorAtual`.
     * @returns {void}
     * @llmdoc Never closes an open menu, so periodic updates are smooth.
     */
    function sincronizarSelecaoVisual() {
      let encontrada = null;
      for (let i = 0; i < opcoesPlanas.length; i += 1) {
        const op = opcoesPlanas[i];
        const btn = opcoesBotoes[i];
        const selecionada = op.valor === valorAtual && valorAtual !== '';
        if (selecionada && !encontrada) encontrada = op;
        if (btn) btn.setAttribute('aria-selected', selecionada ? 'true' : 'false');
      }
      if (encontrada) {
        textoGatilho.textContent = encontrada.texto;
      } else if (textoFallbackAtual) {
        textoGatilho.textContent = textoFallbackAtual;
      } else if (opcoesPlanas.length === 1 && opcoesPlanas[0].valor === '') {
        textoGatilho.textContent = opcoesPlanas[0].texto || textoVazio;
      } else {
        textoGatilho.textContent = valorAtual || textoVazio;
      }
      if (rotuloAria) {
        gatilho.setAttribute('aria-label', `${rotuloAria}: ${textoGatilho.textContent}`);
      }
    }

    /**
     * Return the indexes of the enabled buttons of the current menu.
     * @returns {Array<number>} Ordered list of navigable indexes.
     * @llmdoc Leaves out options with `disabled === true`.
     */
    function indicesHabilitados() {
      const lista = [];
      for (let i = 0; i < opcoesBotoes.length; i += 1) {
        if (!opcoesBotoes[i].disabled) lista.push(i);
      }
      return lista;
    }

    /**
     * Move the keyboard focus to the option button at `indice`.
     * @param {number} indice Index in `opcoesBotoes`.
     * @returns {void}
     * @llmdoc Keeps the focused option visible in the scrolling area of the menu.
     */
    function focarOpcao(indice) {
      const btn = opcoesBotoes[indice];
      if (!btn || btn.disabled) return;
      btn.focus({ preventScroll: true });
      if (typeof btn.scrollIntoView === 'function') {
        btn.scrollIntoView({ block: 'nearest' });
      }
    }

    /**
     * Close the menu of this instance.
     * @param {{devolverFoco?: boolean}} [opcoes] With `devolverFoco`, focuses the trigger after closing.
     * @returns {void}
     * @llmdoc Clears `abertoAtual` when this instance was the open one.
     */
    function fechar(opcoes = {}) {
      if (!aberto) return;
      aberto = false;
      menu.hidden = true;
      delete conteiner.dataset.aberto;
      gatilho.setAttribute('aria-expanded', 'false');
      if (abertoAtual === controlador) abertoAtual = null;
      if (opcoes.devolverFoco && !gatilho.disabled) {
        gatilho.focus({ preventScroll: true });
      }
    }

    /**
     * Open the menu of this instance and focus the selected option (or the first or last one).
     * @param {'selecionada'|'primeira'|'ultima'} [alvoFoco='selecionada'] Which option gets the focus.
     * @returns {void}
     * @llmdoc Closes any other open dropdown first, and does not open while the trigger is disabled or empty.
     */
    function abrir(alvoFoco = 'selecionada') {
      if (gatilho.disabled || !opcoesBotoes.length) return;
      if (window.ModalApp && typeof window.ModalApp.aberto === 'function' && window.ModalApp.aberto()) return;
      if (abertoAtual && abertoAtual !== controlador) {
        abertoAtual.fechar({ devolverFoco: false });
      }
      aberto = true;
      abertoAtual = controlador;
      conteiner.dataset.aberto = 'sim';
      gatilho.setAttribute('aria-expanded', 'true');
      menu.hidden = false;
      reposicionar();

      const hab = indicesHabilitados();
      if (!hab.length) return;
      let idx = -1;
      if (alvoFoco === 'ultima') {
        idx = hab[hab.length - 1];
      } else if (alvoFoco === 'primeira') {
        idx = hab[0];
      } else {
        const atualIdx = opcoesPlanas.findIndex((o, i) => o.valor === valorAtual && !opcoesBotoes[i].disabled);
        idx = atualIdx >= 0 ? atualIdx : hab[0];
      }
      focarOpcao(idx);
    }

    /**
     * Handle the choice of an option by click or keyboard.
     * @param {number} indice Index of the option in `opcoesPlanas`.
     * @returns {void}
     * @llmdoc The focus goes back to the trigger before `aoEscolher` runs, so a dialog opened by the action remembers the
     *         trigger and gives the focus back to it when it closes.
     */
    function escolherOpcao(indice) {
      const op = opcoesPlanas[indice];
      const btn = opcoesBotoes[indice];
      if (!op || !btn || btn.disabled) return;
      const mudou = op.valor !== valorAtual;
      fechar({ devolverFoco: true });
      if (mudou && aoEscolher) {
        aoEscolher(op.valor);
      }
    }

    /**
     * Rebuild the DOM of the menu from `gruposAtuais`.
     * @returns {void}
     * @llmdoc Runs only when the serialized options change. With the menu open, it restores the focus on the matching option,
     *         or closes when no option is enabled any more.
     */
    function reconstruirMenuDOM() {
      const focoDentroMenu = aberto && menu.contains(document.activeElement);
      const idxFocadoAntes = focoDentroMenu ? opcoesBotoes.indexOf(document.activeElement) : -1;
      const valorFocadoAntes = idxFocadoAntes >= 0 && opcoesPlanas[idxFocadoAntes]
        ? opcoesPlanas[idxFocadoAntes].valor
        : null;
      menu.textContent = '';
      opcoesPlanas = [];
      opcoesBotoes = [];

      gruposAtuais.forEach((grupo, idxGrupo) => {
        let hospedeiro = menu;
        if (grupo.rotulo) {
          const caixaGrupo = document.createElement('div');
          caixaGrupo.className = 'seletor-app-caixa-grupo' + (idxGrupo > 0 ? ' seletor-app-grupo-divisor' : '');
          caixaGrupo.setAttribute('role', 'group');
          const idRotulo = `${idMenu}-grp-${idxGrupo}`;
          caixaGrupo.setAttribute('aria-labelledby', idRotulo);
          const cab = document.createElement('div');
          cab.id = idRotulo;
          cab.className = 'seletor-app-grupo';
          cab.setAttribute('role', 'presentation');
          cab.textContent = grupo.rotulo;
          caixaGrupo.appendChild(cab);
          menu.appendChild(caixaGrupo);
          hospedeiro = caixaGrupo;
        }
        grupo.opcoes.forEach((op) => {
          const idxOpcao = opcoesPlanas.length;
          opcoesPlanas.push(op);

          const btn = document.createElement('button');
          btn.type = 'button';
          btn.id = `${idMenu}-op-${idxOpcao}`;
          btn.className = 'seletor-app-opcao';
          btn.setAttribute('role', 'option');
          btn.setAttribute('aria-selected', op.valor === valorAtual && valorAtual !== '' ? 'true' : 'false');
          btn.disabled = op.desligada;
          if (op.dica) btn.title = op.dica;

          const corpo = document.createElement('span');
          corpo.className = 'seletor-app-opcao-corpo';
          const linhaTexto = document.createElement('span');
          linhaTexto.className = 'seletor-app-opcao-texto';
          linhaTexto.textContent = op.texto;
          corpo.appendChild(linhaTexto);

          if (op.detalhe) {
            const linhaDetalhe = document.createElement('span');
            linhaDetalhe.className = 'seletor-app-opcao-detalhe';
            linhaDetalhe.textContent = op.detalhe;
            corpo.appendChild(linhaDetalhe);
          }

          btn.appendChild(corpo);
          btn.appendChild(criarIconeMarca());
          btn.addEventListener('click', () => escolherOpcao(idxOpcao));
          hospedeiro.appendChild(btn);
          opcoesBotoes.push(btn);
        });
      });

      sincronizarSelecaoVisual();
      if (aberto) {
        const hab = indicesHabilitados();
        if (!hab.length) {
          fechar({ devolverFoco: false });
          return;
        }
        reposicionar();
        if (aberto && (focoDentroMenu || document.activeElement === document.body)) {
          let idxNovo = -1;
          if (valorFocadoAntes !== null) {
            idxNovo = opcoesPlanas.findIndex((o, i) => o.valor === valorFocadoAntes && !opcoesBotoes[i].disabled);
          }
          if (idxNovo < 0) {
            idxNovo = opcoesPlanas.findIndex((o, i) => o.valor === valorAtual && !opcoesBotoes[i].disabled);
          }
          focarOpcao(idxNovo >= 0 ? idxNovo : hab[0]);
        }
      }
    }

    gatilho.addEventListener('click', () => {
      if (aberto) fechar({ devolverFoco: true });
      else abrir('selecionada');
    });

    gatilho.addEventListener('keydown', (evento) => {
      if (gatilho.disabled) return;
      if (evento.key === 'ArrowDown') {
        evento.preventDefault();
        abrir('selecionada');
      } else if (evento.key === 'ArrowUp') {
        evento.preventDefault();
        abrir('ultima');
      }
    });

    menu.addEventListener('keydown', (evento) => {
      if (!aberto) return;
      const hab = indicesHabilitados();
      if (!hab.length) return;
      const atualEl = document.activeElement;
      const posAtual = hab.indexOf(opcoesBotoes.indexOf(atualEl));

      if (evento.key === 'ArrowDown') {
        evento.preventDefault();
        const prox = posAtual >= 0 ? hab[(posAtual + 1) % hab.length] : hab[0];
        focarOpcao(prox);
      } else if (evento.key === 'ArrowUp') {
        evento.preventDefault();
        const ant = posAtual >= 0 ? hab[(posAtual - 1 + hab.length) % hab.length] : hab[hab.length - 1];
        focarOpcao(ant);
      } else if (evento.key === 'Home') {
        evento.preventDefault();
        focarOpcao(hab[0]);
      } else if (evento.key === 'End') {
        evento.preventDefault();
        focarOpcao(hab[hab.length - 1]);
      } else if (evento.key === 'Tab') {
        fechar({ devolverFoco: true });
      }
    });

    /**
     * Update the option list (plain or grouped), keeping the DOM when nothing changed.
     * @param {Array<Object>} itens Options or groups `{ rotulo, opcoes }`.
     * @returns {void}
     * @llmdoc Safe to call once per second from the event stream: an open menu neither blinks nor closes.
     */
    function definirOpcoes(itens) {
      const normalizados = normalizarGrupos(itens);
      const assinatura = JSON.stringify(normalizados);
      if (assinatura === assinaturaAtual) return;
      assinaturaAtual = assinatura;
      gruposAtuais = normalizados;
      reconstruirMenuDOM();
    }

    /**
     * Set the selected value, shown on the trigger and marked in the menu.
     * @param {string|null|undefined} valor Value of the active option.
     * @param {string} [textoFallback] Label used while `valor` is not in the option list.
     * @returns {void}
     * @llmdoc Neither calls `aoEscolher` nor closes an open menu.
     */
    function definirValor(valor, textoFallback = '') {
      valorAtual = valor !== undefined && valor !== null ? String(valor) : '';
      textoFallbackAtual = typeof textoFallback === 'string' ? textoFallback : '';
      sincronizarSelecaoVisual();
    }

    /**
     * Return the selected value.
     * @returns {string} Current value.
     * @llmdoc Synchronous read of the instance state.
     */
    function obterValor() {
      return valorAtual;
    }

    /**
     * Enable or disable the trigger, closing the menu when it becomes disabled.
     * @param {boolean} desabilitado `true` to lock the control.
     * @returns {void}
     * @llmdoc Closes without stealing the focus, because the change comes from the event stream.
     */
    function definirDesabilitado(desabilitado) {
      const travado = Boolean(desabilitado);
      if (travado && aberto) fechar({ devolverFoco: false });
      gatilho.disabled = travado;
      conteiner.dataset.desabilitado = travado ? 'sim' : 'nao';
    }

    /**
     * Update the auxiliary visual attributes (`trocando`, `catalogado`, `ponto`, `titulo`).
     * @param {{trocando?: boolean, catalogado?: boolean, ponto?: string, titulo?: string}} [visual] Visual state.
     * @returns {void}
     * @llmdoc The tooltip stays only on the trigger, so native tooltips are not duplicated.
     */
    function definirEstadoVisual(visual = {}) {
      if (visual.trocando !== undefined) {
        conteiner.dataset.trocando = visual.trocando ? 'sim' : 'nao';
      }
      if (visual.catalogado !== undefined) {
        conteiner.dataset.catalogado = visual.catalogado ? 'sim' : 'nao';
      }
      if (visual.ponto !== undefined) {
        conteiner.dataset.ponto = visual.ponto || 'padrao';
      }
      if (visual.titulo !== undefined) {
        gatilho.title = visual.titulo || '';
        conteiner.removeAttribute('title');
      }
    }

    /**
     * Tell whether the menu of this instance is open.
     * @returns {boolean} `true` while expanded.
     * @llmdoc Used to coordinate the keyboard shortcuts of the page.
     */
    function estaAberto() {
      return aberto;
    }

    /**
     * Remove the menu from `document.body` and unregister the instance.
     * @returns {void}
     * @llmdoc Explicit cleanup for a container that is discarded.
     */
    function destruir() {
      fechar({ devolverFoco: false });
      menu.remove();
      instancias.delete(controlador);
    }

    const controlador = {
      conteiner,
      gatilho,
      menu,
      definirOpcoes,
      definirValor,
      obterValor,
      definirDesabilitado,
      definirEstadoVisual,
      estaAberto,
      fechar,
      reposicionar,
      destruir,
    };

    instancias.add(controlador);
    return controlador;
  }

  window.SeletorApp = Object.freeze({
    criar,
    fecharTodos,
    algumAberto,
  });
})();
