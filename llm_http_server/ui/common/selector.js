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
 * @llmdoc Exposed as `window.SelectorApp`. The visible texts come from the callers. No server data goes through `innerHTML`:
 *         everything is created with `document.createElement` / `createElementNS` and filled with `textContent`.
 */
'use strict';

(() => {
  const NS_SVG = 'http://www.w3.org/2000/svg';
  const instances = new Set();
  let currentOpen = null;
  let menuCounter = 0;

  /**
   * Create the SVG arrow of the trigger.
   * @returns {SVGElement} `<svg>` element of the arrow.
   * @llmdoc Inline icon, without an external sprite.
   */
  function createArrowIcon() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'selector-app-arrow');
    svg.setAttribute('viewBox', '0 0 12 12');
    svg.setAttribute('aria-hidden', 'true');
    const stroke = document.createElementNS(NS_SVG, 'path');
    stroke.setAttribute('d', 'M2.5 4.5L6 8l3.5-3.5');
    svg.appendChild(stroke);
    return svg;
  }

  /**
   * Create the SVG check mark shown next to the active option.
   * @returns {SVGElement} `<svg>` element of the mark.
   * @llmdoc Its visibility is controlled in CSS through `[aria-selected="true"]`.
   */
  function createBrandIcon() {
    const svg = document.createElementNS(NS_SVG, 'svg');
    svg.setAttribute('class', 'selector-app-mark');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('aria-hidden', 'true');
    const stroke = document.createElementNS(NS_SVG, 'path');
    stroke.setAttribute('d', 'M3.2 8.4l3.1 3.1 6.5-6.8');
    svg.appendChild(stroke);
    return svg;
  }

  /**
   * Normalize an option list (plain or grouped) to the canonical form `[{ label, options }]`.
   * @param {Array<Object>} input Options `{ value, text, ... }` or groups `{ label, options }`.
   * @returns {Array<{label: string, options: Array<{value: string, text: string, detail: string, tooltip: string,
   *          off: boolean}>}>} Normalized groups.
   * @llmdoc Guarantees strings that are safe to serialize and compare, without changing the objects of the caller.
   */
  function normalizeGroups(input) {
    if (!Array.isArray(input) || !input.length) return [];
    const isGrouped = input.some((item) => item && Array.isArray(item.options));
    const raw = isGrouped ? input : [{ label: '', options: input }];
    return raw.map((group) => ({
      label: group && typeof group.label === 'string' ? group.label : '',
      options: Array.isArray(group && group.options)
        ? group.options.filter((o) => o && typeof o === 'object').map((o) => ({
          value: o.value !== undefined && o.value !== null ? String(o.value) : '',
          text: o.text !== undefined && o.text !== null ? String(o.text) : '',
          detail: typeof o.detail === 'string' ? o.detail : '',
          tooltip: typeof o.tooltip === 'string' ? o.tooltip : '',
          off: Boolean(o.off),
        }))
        : [],
    })).filter((group) => group.options.length > 0);
  }

  /**
   * Close the menu that is open on the page, if any.
   * @param {{restoreFocus?: boolean}} [options] With `restoreFocus`, the trigger gets the focus back.
   * @returns {void}
   * @llmdoc At most one floating menu is visible at a time.
   */
  function closeAll(options) {
    if (currentOpen) currentOpen.close(options);
  }

  /**
   * Tell whether a menu is open.
   * @returns {boolean} `true` while a dropdown is expanded.
   * @llmdoc Lets the pages coordinate global shortcuts, such as `Escape` and typing redirected to the chat composer.
   */
  function anyOpen() {
    return currentOpen !== null;
  }

  window.addEventListener('pointerdown', (event) => {
    if (!currentOpen) return;
    const target = event.target;
    if (currentOpen.container.contains(target) || currentOpen.menu.contains(target)) return;
    currentOpen.close({ restoreFocus: false });
  }, true);

  window.addEventListener('keydown', (event) => {
    if (!currentOpen) return;
    if (window.ModalApp && typeof window.ModalApp.isOpen === 'function' && window.ModalApp.isOpen()) {
      currentOpen.close({ restoreFocus: false });
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      currentOpen.close({ restoreFocus: true });
    }
  }, true);

  window.addEventListener('resize', () => {
    if (currentOpen) currentOpen.reposition();
  });

  window.addEventListener('scroll', (event) => {
    if (!currentOpen) return;
    if (event.target && currentOpen.menu.contains(event.target)) return;
    currentOpen.reposition();
  }, true);

  /**
   * Create a dropdown inside `container`.
   * @param {HTMLElement} container Host element (for example `#model-badge` or `#top-model`).
   * @param {{ariaLabel?: string, withDot?: boolean, emptyText?: string, menuMinWidth?: number,
   *         onChoose?: function(string): void}} [config] Options of the dropdown.
   * @returns {{setOptions: function(Array): void, setValue: function(string, string=): void,
   *           getValue: function(): string, setDisabled: function(boolean): void,
   *           setVisualState: function(Object): void, isOpen: function(): boolean,
   *           close: function(Object=): void, reposition: function(): void, destroy: function(): void}} Controller of
   *           the new instance.
   * @throws {Error} When `container` is not a valid DOM element.
   * @llmdoc Replaces the native `<select>` and keeps the ARIA semantics (`listbox` / `option`).
   */
  function create(container, config = {}) {
    if (!container || !(container instanceof HTMLElement)) {
      throw new Error('Invalid container for SelectorApp.create');
    }
    menuCounter += 1;
    const menuId = `selector-app-menu-${menuCounter}`;
    const emptyText = typeof config.emptyText === 'string' ? config.emptyText : '—';
    const withDot = config.withDot !== undefined ? Boolean(config.withDot) : container.dataset.withDot === 'yes';
    const menuMinWidth = Number.isFinite(config.menuMinWidth) ? config.menuMinWidth : 220;
    const onChoose = typeof config.onChoose === 'function' ? config.onChoose : null;

    container.classList.add('selector-app');
    container.textContent = '';

    const trigger = document.createElement('button');
    trigger.type = 'button';
    trigger.className = 'selector-app-trigger';
    trigger.setAttribute('aria-haspopup', 'listbox');
    trigger.setAttribute('aria-expanded', 'false');
    trigger.setAttribute('aria-controls', menuId);
    const ariaLabelText = config.ariaLabel || container.getAttribute('aria-label') || container.dataset.ariaLabel || '';
    if (ariaLabelText) {
      container.removeAttribute('aria-label');
    }

    if (withDot) {
      const dot = document.createElement('span');
      dot.className = 'selector-app-dot';
      dot.setAttribute('aria-hidden', 'true');
      trigger.appendChild(dot);
    }

    const triggerText = document.createElement('span');
    triggerText.className = 'selector-app-text';
    triggerText.textContent = emptyText;
    if (ariaLabelText) {
      trigger.setAttribute('aria-label', `${ariaLabelText}: ${emptyText}`);
    }
    trigger.appendChild(triggerText);
    trigger.appendChild(createArrowIcon());
    container.appendChild(trigger);

    const menu = document.createElement('div');
    menu.id = menuId;
    menu.className = 'selector-app-menu';
    menu.setAttribute('role', 'listbox');
    if (ariaLabelText) menu.setAttribute('aria-label', ariaLabelText);
    menu.tabIndex = -1;
    menu.hidden = true;
    document.body.appendChild(menu);

    let currentGroups = [];
    let flatOptions = [];
    let buttonOptions = [];
    let currentSignature = '';
    let currentValue = '';
    let currentFallbackText = '';
    let expanded = false;

    /**
     * Compute and apply the fixed position of the menu, keeping it inside the window.
     * @returns {void}
     * @llmdoc Opens below the trigger and flips above it when there is no room; closes when the trigger scrolls out of view.
     */
    function reposition() {
      if (!expanded || menu.hidden) return;
      const rect = trigger.getBoundingClientRect();
      const windowWidth = window.innerWidth || document.documentElement.clientWidth || 1024;
      const windowHeight = window.innerHeight || document.documentElement.clientHeight || 768;
      if (rect.width === 0 && rect.height === 0) return;
      if (rect.bottom <= 0 || rect.top >= windowHeight || rect.right <= 0 || rect.left >= windowWidth) {
        close({ restoreFocus: false });
        return;
      }

      const widthMax = Math.max(160, Math.min(360, windowWidth - 16));
      const widthMin = Math.min(widthMax, Math.max(Math.round(rect.width), menuMinWidth));
      menu.style.minWidth = `${widthMin}px`;
      menu.style.maxWidth = `${widthMax}px`;
      menu.style.maxHeight = `${Math.max(140, Math.min(360, windowHeight - 24))}px`;

      const measured = menu.getBoundingClientRect();
      const menuWidth = measured.width || widthMin;
      const menuHeight = measured.height || 180;

      const spaceBelow = windowHeight - rect.bottom - 10;
      const spaceAbove = rect.top - 10;
      const openAbove = spaceBelow < Math.min(menuHeight, 220) && spaceAbove > spaceBelow;

      if (openAbove) {
        const availableHeight = Math.max(120, Math.min(360, spaceAbove - 4));
        menu.style.maxHeight = `${availableHeight}px`;
        const altFinal = Math.min(menuHeight, availableHeight);
        menu.style.top = `${Math.max(8, Math.round(rect.top - altFinal - 6))}px`;
      } else {
        const availableHeight = Math.max(120, Math.min(360, spaceBelow - 4));
        menu.style.maxHeight = `${availableHeight}px`;
        menu.style.top = `${Math.max(8, Math.round(rect.bottom + 6))}px`;
      }

      const left = Math.max(8, Math.min(Math.round(rect.left), Math.round(windowWidth - menuWidth - 8)));
      menu.style.left = `${left}px`;
    }

    /**
     * Sync the trigger label and the `aria-selected` of the options with `currentValue`.
     * @returns {void}
     * @llmdoc Never closes an open menu, so periodic updates are smooth.
     */
    function syncVisualSelection() {
      let found = null;
      for (let i = 0; i < flatOptions.length; i += 1) {
        const op = flatOptions[i];
        const btn = buttonOptions[i];
        const selected = op.value === currentValue && currentValue !== '';
        if (selected && !found) found = op;
        if (btn) btn.setAttribute('aria-selected', selected ? 'true' : 'false');
      }
      if (found) {
        triggerText.textContent = found.text;
      } else if (currentFallbackText) {
        triggerText.textContent = currentFallbackText;
      } else if (flatOptions.length === 1 && flatOptions[0].value === '') {
        triggerText.textContent = flatOptions[0].text || emptyText;
      } else {
        triggerText.textContent = currentValue || emptyText;
      }
      if (ariaLabelText) {
        trigger.setAttribute('aria-label', `${ariaLabelText}: ${triggerText.textContent}`);
      }
    }

    /**
     * Return the indexes of the enabled buttons of the current menu.
     * @returns {Array<number>} Ordered list of navigable indexes.
     * @llmdoc Leaves out options with `disabled === true`.
     */
    function enabledIndexes() {
      const list = [];
      for (let i = 0; i < buttonOptions.length; i += 1) {
        if (!buttonOptions[i].disabled) list.push(i);
      }
      return list;
    }

    /**
     * Move the keyboard focus to the option button at `index`.
     * @param {number} index Index in `buttonOptions`.
     * @returns {void}
     * @llmdoc Keeps the focused option visible in the scrolling area of the menu.
     */
    function focusOption(index) {
      const btn = buttonOptions[index];
      if (!btn || btn.disabled) return;
      btn.focus({ preventScroll: true });
      if (typeof btn.scrollIntoView === 'function') {
        btn.scrollIntoView({ block: 'nearest' });
      }
    }

    /**
     * Close the menu of this instance.
     * @param {{restoreFocus?: boolean}} [options] With `restoreFocus`, focuses the trigger after closing.
     * @returns {void}
     * @llmdoc Clears `currentOpen` when this instance was the open one.
     */
    function close(options = {}) {
      if (!expanded) return;
      expanded = false;
      menu.hidden = true;
      delete container.dataset.open;
      trigger.setAttribute('aria-expanded', 'false');
      if (currentOpen === controller) currentOpen = null;
      if (options.restoreFocus && !trigger.disabled) {
        trigger.focus({ preventScroll: true });
      }
    }

    /**
     * Open the menu of this instance and focus the selected option (or the first or last one).
     * @param {'selected'|'first'|'last'} [focusTarget='selected'] Which option gets the focus.
     * @returns {void}
     * @llmdoc Closes any other open dropdown first, and does not open while the trigger is disabled or empty.
     */
    function open(focusTarget = 'selected') {
      if (trigger.disabled || !buttonOptions.length) return;
      if (window.ModalApp && typeof window.ModalApp.isOpen === 'function' && window.ModalApp.isOpen()) return;
      if (currentOpen && currentOpen !== controller) {
        currentOpen.close({ restoreFocus: false });
      }
      expanded = true;
      currentOpen = controller;
      container.dataset.open = 'yes';
      trigger.setAttribute('aria-expanded', 'true');
      menu.hidden = false;
      reposition();

      const hab = enabledIndexes();
      if (!hab.length) return;
      let idx = -1;
      if (focusTarget === 'last') {
        idx = hab[hab.length - 1];
      } else if (focusTarget === 'first') {
        idx = hab[0];
      } else {
        const currentIdx = flatOptions.findIndex((o, i) => o.value === currentValue && !buttonOptions[i].disabled);
        idx = currentIdx >= 0 ? currentIdx : hab[0];
      }
      focusOption(idx);
    }

    /**
     * Handle the choice of an option by click or keyboard.
     * @param {number} index Index of the option in `flatOptions`.
     * @returns {void}
     * @llmdoc The focus goes back to the trigger before `onChoose` runs, so a dialog opened by the action remembers the
     *         trigger and gives the focus back to it when it closes.
     */
    function chooseOption(index) {
      const op = flatOptions[index];
      const btn = buttonOptions[index];
      if (!op || !btn || btn.disabled) return;
      const changed = op.value !== currentValue;
      close({ restoreFocus: true });
      if (changed && onChoose) {
        onChoose(op.value);
      }
    }

    /**
     * Rebuild the DOM of the menu from `currentGroups`.
     * @returns {void}
     * @llmdoc Runs only when the serialized options change. With the menu open, it restores the focus on the matching option,
     *         or closes when no option is enabled any more.
     */
    function rebuildMenuDOM() {
      const focusInsideMenu = expanded && menu.contains(document.activeElement);
      const previousFocusedIdx = focusInsideMenu ? buttonOptions.indexOf(document.activeElement) : -1;
      const previousFocusedValue = previousFocusedIdx >= 0 && flatOptions[previousFocusedIdx]
        ? flatOptions[previousFocusedIdx].value
        : null;
      menu.textContent = '';
      flatOptions = [];
      buttonOptions = [];

      currentGroups.forEach((group, groupIdx) => {
        let host = menu;
        if (group.label) {
          const groupBox = document.createElement('div');
          groupBox.className = 'selector-app-group-box' + (groupIdx > 0 ? ' selector-app-group-divider' : '');
          groupBox.setAttribute('role', 'group');
          const labelId = `${menuId}-grp-${groupIdx}`;
          groupBox.setAttribute('aria-labelledby', labelId);
          const header = document.createElement('div');
          header.id = labelId;
          header.className = 'selector-app-group';
          header.setAttribute('role', 'presentation');
          header.textContent = group.label;
          groupBox.appendChild(header);
          menu.appendChild(groupBox);
          host = groupBox;
        }
        group.options.forEach((op) => {
          const optionIdx = flatOptions.length;
          flatOptions.push(op);

          const btn = document.createElement('button');
          btn.type = 'button';
          btn.id = `${menuId}-op-${optionIdx}`;
          btn.className = 'selector-app-option';
          btn.setAttribute('role', 'option');
          btn.setAttribute('aria-selected', op.value === currentValue && currentValue !== '' ? 'true' : 'false');
          btn.disabled = op.off;
          if (op.tooltip) btn.title = op.tooltip;

          const body = document.createElement('span');
          body.className = 'selector-app-option-body';
          const textLine = document.createElement('span');
          textLine.className = 'selector-app-option-text';
          textLine.textContent = op.text;
          body.appendChild(textLine);

          if (op.detail) {
            const detailLine = document.createElement('span');
            detailLine.className = 'selector-app-option-detail';
            detailLine.textContent = op.detail;
            body.appendChild(detailLine);
          }

          btn.appendChild(body);
          btn.appendChild(createBrandIcon());
          btn.addEventListener('click', () => chooseOption(optionIdx));
          host.appendChild(btn);
          buttonOptions.push(btn);
        });
      });

      syncVisualSelection();
      if (expanded) {
        const hab = enabledIndexes();
        if (!hab.length) {
          close({ restoreFocus: false });
          return;
        }
        reposition();
        if (expanded && (focusInsideMenu || document.activeElement === document.body)) {
          let newIdx = -1;
          if (previousFocusedValue !== null) {
            newIdx = flatOptions.findIndex((o, i) => o.value === previousFocusedValue && !buttonOptions[i].disabled);
          }
          if (newIdx < 0) {
            newIdx = flatOptions.findIndex((o, i) => o.value === currentValue && !buttonOptions[i].disabled);
          }
          focusOption(newIdx >= 0 ? newIdx : hab[0]);
        }
      }
    }

    trigger.addEventListener('click', () => {
      if (expanded) close({ restoreFocus: true });
      else open('selected');
    });

    trigger.addEventListener('keydown', (event) => {
      if (trigger.disabled) return;
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        open('selected');
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        open('last');
      }
    });

    menu.addEventListener('keydown', (event) => {
      if (!expanded) return;
      const hab = enabledIndexes();
      if (!hab.length) return;
      const currentEl = document.activeElement;
      const currentPos = hab.indexOf(buttonOptions.indexOf(currentEl));

      if (event.key === 'ArrowDown') {
        event.preventDefault();
        const following = currentPos >= 0 ? hab[(currentPos + 1) % hab.length] : hab[0];
        focusOption(following);
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        const prev = currentPos >= 0 ? hab[(currentPos - 1 + hab.length) % hab.length] : hab[hab.length - 1];
        focusOption(prev);
      } else if (event.key === 'Home') {
        event.preventDefault();
        focusOption(hab[0]);
      } else if (event.key === 'End') {
        event.preventDefault();
        focusOption(hab[hab.length - 1]);
      } else if (event.key === 'Tab') {
        close({ restoreFocus: true });
      }
    });

    /**
     * Update the option list (plain or grouped), keeping the DOM when nothing changed.
     * @param {Array<Object>} items Options or groups `{ label, options }`.
     * @returns {void}
     * @llmdoc Safe to call once per second from the event stream: an open menu neither blinks nor closes.
     */
    function setOptions(items) {
      const normalized = normalizeGroups(items);
      const signature = JSON.stringify(normalized);
      if (signature === currentSignature) return;
      currentSignature = signature;
      currentGroups = normalized;
      rebuildMenuDOM();
    }

    /**
     * Set the selected value, shown on the trigger and marked in the menu.
     * @param {string|null|undefined} value Value of the active option.
     * @param {string} [fallbackText] Label used while `value` is not in the option list.
     * @returns {void}
     * @llmdoc Neither calls `onChoose` nor closes an open menu.
     */
    function setValue(value, fallbackText = '') {
      currentValue = value !== undefined && value !== null ? String(value) : '';
      currentFallbackText = typeof fallbackText === 'string' ? fallbackText : '';
      syncVisualSelection();
    }

    /**
     * Return the selected value.
     * @returns {string} Current value.
     * @llmdoc Synchronous read of the instance state.
     */
    function getValue() {
      return currentValue;
    }

    /**
     * Enable or disable the trigger, closing the menu when it becomes disabled.
     * @param {boolean} disabled `true` to lock the control.
     * @returns {void}
     * @llmdoc Closes without stealing the focus, because the change comes from the event stream.
     */
    function setDisabled(disabled) {
      const locked = Boolean(disabled);
      if (locked && expanded) close({ restoreFocus: false });
      trigger.disabled = locked;
      container.dataset.disabled = locked ? 'yes' : 'no';
    }

    /**
     * Update the auxiliary visual attributes (`switching`, `cataloged`, `dot`, `title`).
     * @param {{switching?: boolean, cataloged?: boolean, dot?: string, title?: string}} [visual] Visual state.
     * @returns {void}
     * @llmdoc The tooltip stays only on the trigger, so native tooltips are not duplicated.
     */
    function setVisualState(visual = {}) {
      if (visual.switching !== undefined) {
        container.dataset.switching = visual.switching ? 'yes' : 'no';
      }
      if (visual.cataloged !== undefined) {
        container.dataset.cataloged = visual.cataloged ? 'yes' : 'no';
      }
      if (visual.dot !== undefined) {
        container.dataset.dot = visual.dot || 'default';
      }
      if (visual.title !== undefined) {
        trigger.title = visual.title || '';
        container.removeAttribute('title');
      }
    }

    /**
     * Tell whether the menu of this instance is open.
     * @returns {boolean} `true` while expanded.
     * @llmdoc Used to coordinate the keyboard shortcuts of the page.
     */
    function isOpen() {
      return expanded;
    }

    /**
     * Remove the menu from `document.body` and unregister the instance.
     * @returns {void}
     * @llmdoc Explicit cleanup for a container that is discarded.
     */
    function destroy() {
      close({ restoreFocus: false });
      menu.remove();
      instances.delete(controller);
    }

    const controller = {
      container,
      trigger,
      menu,
      setOptions,
      setValue,
      getValue,
      setDisabled,
      setVisualState,
      isOpen,
      close,
      reposition,
      destroy,
    };

    instances.add(controller);
    return controller;
  }

  window.SelectorApp = Object.freeze({
    create,
    closeAll,
    anyOpen,
  });
})();
