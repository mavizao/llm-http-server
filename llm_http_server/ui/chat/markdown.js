/**
 * Minimal and safe Markdown renderer for the chat page.
 *
 * Responsibilities:
 * - Turn the model text into HTML, escaping the whole content before any markup is applied, so no tag written by the
 *   model ever reaches the DOM.
 * - Support fenced code blocks (including the one still open while streaming), GFM tables with alignment, headings,
 *   lists, quotes, rules, paragraphs, inline code, bold, italics, strikethrough and http/https links.
 * - Build the header of each code block with its language and the copy button (the click is handled by delegation in
 *   `chat.js`).
 *
 * @package llm_http_server.ui.chat
 * @llmdoc Exposes `window.MarkdownRenderer`: `render(text)`, and `advanceBoundary(text, start)` for whoever
 *         renders a growing text in parts. No dependencies, no `innerHTML` of raw text.
 */
(function () {
  'use strict';

  const COPY_ICON = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>';
  const FENCE = /^\s*(```|~~~)\s*([\w+#.-]*)\s*$/;
  const TABLE_SEPARATOR = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  /**
   * Escape the HTML special characters.
   *
   * @param {string} text Raw text.
   * @return {string} Text that is safe to insert as HTML.
   * @llmdoc Foundation of the renderer's safety: everything goes through here before it gets markup.
   */
  function escapeHTML(text) {
    return text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /**
   * Apply inline markup (code, links, bold, italics and strikethrough) to a piece of raw text.
   *
   * @param {string} text Raw piece of a line or paragraph.
   * @return {string} Safe HTML.
   * @llmdoc Inline code and links are replaced by markers first (`\u0000C…\u0001` and `\u0000L…\u0001`), so emphasis never
   *         acts inside them. Links are restored before code, which allows code in the label of a link. The two control
   *         characters are removed from the text of the model, and a marker opens and closes with different ones, so
   *         neither the text nor the space between two markers can be taken for a marker.
   */
  function renderInline(text) {
    const codeSpans = [];
    const linkSpans = [];
    let html = escapeHTML(text).replace(/[\u0000\u0001]/g, '').replace(/`([^`]+)`/g, function (_, content) {
      codeSpans.push('<code>' + content + '</code>');
      return '\u0000C' + (codeSpans.length - 1) + '\u0001';
    });
    html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)\u0000]+)\)/g, function (_, label, address) {
      linkSpans.push('<a href="' + address + '" target="_blank" rel="noopener noreferrer">' + label + '</a>');
      return '\u0000L' + (linkSpans.length - 1) + '\u0001';
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    html = html.replace(/~~([^~]+)~~/g, '<del>$1</del>');
    html = html.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
    html = html.replace(/(^|[^\w_])_([^_\s][^_]*)_(?!\w)/g, '$1<em>$2</em>');
    html = html.replace(/\u0000L(\d+)\u0001/g, function (_, index) {
      return linkSpans[Number(index)];
    });
    return html.replace(/\u0000C(\d+)\u0001/g, function (_, index) {
      return codeSpans[Number(index)];
    });
  }

  /**
   * Build the HTML of a fenced code block, with its header and copy button.
   *
   * @param {string} language Language written after the fence (may be empty).
   * @param {string} content Raw code.
   * @return {string} Safe HTML of the block.
   * @llmdoc The button has the class `copy-code` and its label in `.label`; `chat.js` copies the sibling `<code>`.
   */
  function buildCodeBlock(language, content) {
    return '<div class="code-block"><div class="code-header"><span class="language">' +
      escapeHTML(language || 'text') +
      '</span><button type="button" class="button-mini copy-code" title="Copy code">' + COPY_ICON +
      '<span class="label">Copy</span></button></div><pre><code>' +
      escapeHTML(content) + '</code></pre></div>';
  }

  /**
   * Split a GFM table line into cells, accepting optional border pipes and an escaped `\|`.
   *
   * @param {string} line Raw table line.
   * @return {Array<string>} Raw content of each cell, trimmed.
   * @llmdoc An escaped pipe becomes a literal pipe inside the cell.
   */
  function splitTableRow(line) {
    let content = line.trim();
    if (content.startsWith('|')) content = content.slice(1);
    if (content.endsWith('|') && !content.endsWith('\\|')) content = content.slice(0, -1);
    return content.split(/(?<!\\)\|/).map(function (cell) {
      return cell.trim().replace(/\\\|/g, '|');
    });
  }

  /**
   * Build the HTML of a table from its header, separator line and body lines.
   *
   * @param {string} header Raw header line.
   * @param {string} separator Raw line with the dashes and the alignment colons.
   * @param {Array<string>} bodyLines Raw body lines.
   * @return {string} Safe HTML of the table, inside a container that scrolls sideways.
   * @llmdoc The header sets the number of columns: short lines get empty cells and long ones are cut.
   */
  function buildTable(header, separator, bodyLines) {
    const titles = splitTableRow(header);
    const alignments = splitTableRow(separator).map(function (cell) {
      if (cell.startsWith(':') && cell.endsWith(':')) return ' class="align-center"';
      if (cell.endsWith(':')) return ' class="align-right"';
      return '';
    });
    const cells = function (values, brand) {
      return titles.map(function (_, index) {
        return '<' + brand + (alignments[index] || '') + '>' + renderInline(values[index] || '') + '</' + brand + '>';
      }).join('');
    };
    const body = bodyLines.map(function (line) {
      return '<tr>' + cells(splitTableRow(line), 'td') + '</tr>';
    }).join('');
    return '<div class="scrollable-table"><table><thead><tr>' + cells(titles, 'th') + '</tr></thead><tbody>' +
      body + '</tbody></table></div>';
  }

  /**
   * Turn a whole Markdown text into safe HTML.
   *
   * @param {string} text Markdown text, possibly incomplete (streaming).
   * @return {string} Safe HTML.
   * @llmdoc Goes line by line. A code block without a closing fence is rendered up to the end of the text. A table is only
   *         recognized once its separator line has arrived. A list number has at most nine digits, as in CommonMark; a longer
   *         one is plain text.
   */
  function render(text) {
    const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
    const output = [];
    let paragraph = [];
    let list = null;

    /**
     * Emit the paragraph collected so far, if any.
     *
     * @return {void}
     * @llmdoc Consecutive lines become one `<p>` with `<br>` between them.
     */
    function closeParagraph() {
      if (paragraph.length) {
        output.push('<p>' + paragraph.map(renderInline).join('<br>') + '</p>');
        paragraph = [];
      }
    }
    /**
     * Emit the list collected so far, if any.
     *
     * @return {void}
     * @llmdoc Produces `<ul>` or `<ol>` according to the first item of the run; an `<ol>` keeps the number it starts at.
     */
    function closeList() {
      if (list) {
        const start = list.start === 1 ? '' : ' start="' + list.start + '"';
        output.push('<' + list.type + start + '>' + list.items.map(function (item) {
          return '<li>' + renderInline(item) + '</li>';
        }).join('') + '</' + list.type + '>');
        list = null;
      }
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const fence = line.match(FENCE);
      if (fence) {
        closeParagraph();
        closeList();
        const code = [];
        let j = i + 1;
        while (j < lines.length && lines[j].trim() !== fence[1]) {
          code.push(lines[j]);
          j++;
        }
        output.push(buildCodeBlock(fence[2], code.join('\n')));
        i = j;
        continue;
      }
      if (/^\s*$/.test(line)) {
        closeParagraph();
        closeList();
        continue;
      }
      if (line.includes('|') && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1]) &&
          (lines[i + 1].includes('|') || line.trim().startsWith('|'))) {
        closeParagraph();
        closeList();
        const body = [];
        let j = i + 2;
        while (j < lines.length && lines[j].includes('|') && !/^\s*$/.test(lines[j])) {
          body.push(lines[j]);
          j++;
        }
        output.push(buildTable(line, lines[i + 1], body));
        i = j - 1;
        continue;
      }
      const title = line.match(/^(#{1,6})\s+(.*)$/);
      if (title) {
        closeParagraph();
        closeList();
        const level = Math.min(title[1].length, 4);
        output.push('<h' + level + '>' + renderInline(title[2]) + '</h' + level + '>');
        continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
        closeParagraph();
        closeList();
        output.push('<hr>');
        continue;
      }
      const quote = line.match(/^\s*>\s?(.*)$/);
      if (quote) {
        closeParagraph();
        closeList();
        output.push('<blockquote>' + renderInline(quote[1]) + '</blockquote>');
        continue;
      }
      const unorderedItem = line.match(/^\s*[-*+]\s+(.*)$/);
      const orderedItem = line.match(/^\s*(\d{1,9})[.)]\s+(.*)$/);
      if (unorderedItem || orderedItem) {
        closeParagraph();
        const type = orderedItem ? 'ol' : 'ul';
        if (list && list.type !== type) {
          closeList();
        }
        if (!list) {
          list = { type: type, start: orderedItem ? Number(orderedItem[1]) : 1, items: [] };
        }
        list.items.push(orderedItem ? orderedItem[2] : unorderedItem[1]);
        continue;
      }
      if (list && /^\s{2,}\S/.test(line)) {
        list.items[list.items.length - 1] += ' ' + line.trim();
        continue;
      }
      closeList();
      paragraph.push(line);
    }
    closeParagraph();
    closeList();
    return output.join('');
  }

  /**
   * Find how much of a growing text is made of finished blocks.
   *
   * @param {string} text Markdown text received so far, with `\n` line breaks.
   * @param {number} start Boundary returned by the previous call, or 0.
   * @return {number} Index right after the last blank line outside a code block, or `start` when there is no new one.
   * @llmdoc A blank line outside a fence closes any paragraph, list or table, so rendering the text before the boundary and
   *         the text after it gives the same HTML as rendering everything at once. Only whole lines count: the last one may
   *         still change. What is before `start` is not read again.
   */
  function advanceBoundary(text, start) {
    let boundary = start;
    let brand = null;
    let position = start;
    for (let end = text.indexOf('\n', position); end !== -1; end = text.indexOf('\n', position)) {
      const line = text.slice(position, end);
      position = end + 1;
      if (brand !== null) {
        if (line.trim() === brand) brand = null;
        continue;
      }
      const fence = line.match(FENCE);
      if (fence) {
        brand = fence[1];
      } else if (!line.trim()) {
        boundary = position;
      }
    }
    return boundary;
  }

  window.MarkdownRenderer = { render: render, advanceBoundary: advanceBoundary, escapeHTML: escapeHTML };
})();
