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
 * @llmdoc Exposes `window.RenderizadorMarkdown`: `renderizar(texto)`, and `avancarFronteira(texto, inicio)` for whoever
 *         renders a growing text in parts. No dependencies, no `innerHTML` of raw text.
 */
(function () {
  'use strict';

  const ICONE_COPIAR = '<svg class="icone" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>';
  const CERCA = /^\s*(```|~~~)\s*([\w+#.-]*)\s*$/;
  const SEPARADOR_TABELA = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  /**
   * Escape the HTML special characters.
   *
   * @param {string} texto Raw text.
   * @return {string} Text that is safe to insert as HTML.
   * @llmdoc Foundation of the renderer's safety: everything goes through here before it gets markup.
   */
  function escaparHTML(texto) {
    return texto
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /**
   * Apply inline markup (code, links, bold, italics and strikethrough) to a piece of raw text.
   *
   * @param {string} texto Raw piece of a line or paragraph.
   * @return {string} Safe HTML.
   * @llmdoc Inline code and links are replaced by markers first (`\u0000C…\u0001` and `\u0000L…\u0001`), so emphasis never
   *         acts inside them. Links are restored before code, which allows code in the label of a link. The two control
   *         characters are removed from the text of the model, and a marker opens and closes with different ones, so
   *         neither the text nor the space between two markers can be taken for a marker.
   */
  function renderizarEmLinha(texto) {
    const trechosCodigo = [];
    const trechosLinks = [];
    let html = escaparHTML(texto).replace(/[\u0000\u0001]/g, '').replace(/`([^`]+)`/g, function (_, conteudo) {
      trechosCodigo.push('<code>' + conteudo + '</code>');
      return '\u0000C' + (trechosCodigo.length - 1) + '\u0001';
    });
    html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)\u0000]+)\)/g, function (_, rotulo, endereco) {
      trechosLinks.push('<a href="' + endereco + '" target="_blank" rel="noopener noreferrer">' + rotulo + '</a>');
      return '\u0000L' + (trechosLinks.length - 1) + '\u0001';
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    html = html.replace(/~~([^~]+)~~/g, '<del>$1</del>');
    html = html.replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>');
    html = html.replace(/(^|[^\w_])_([^_\s][^_]*)_(?!\w)/g, '$1<em>$2</em>');
    html = html.replace(/\u0000L(\d+)\u0001/g, function (_, indice) {
      return trechosLinks[Number(indice)];
    });
    return html.replace(/\u0000C(\d+)\u0001/g, function (_, indice) {
      return trechosCodigo[Number(indice)];
    });
  }

  /**
   * Build the HTML of a fenced code block, with its header and copy button.
   *
   * @param {string} linguagem Language written after the fence (may be empty).
   * @param {string} conteudo Raw code.
   * @return {string} Safe HTML of the block.
   * @llmdoc The button has the class `copiar-codigo` and its label in `.rotulo`; `chat.js` copies the sibling `<code>`.
   */
  function montarBlocoCodigo(linguagem, conteudo) {
    return '<div class="bloco-codigo"><div class="cabecalho-codigo"><span class="linguagem">' +
      escaparHTML(linguagem || 'text') +
      '</span><button type="button" class="botao-mini copiar-codigo" title="Copy code">' + ICONE_COPIAR +
      '<span class="rotulo">Copy</span></button></div><pre><code>' +
      escaparHTML(conteudo) + '</code></pre></div>';
  }

  /**
   * Split a GFM table line into cells, accepting optional border pipes and an escaped `\|`.
   *
   * @param {string} linha Raw table line.
   * @return {Array<string>} Raw content of each cell, trimmed.
   * @llmdoc An escaped pipe becomes a literal pipe inside the cell.
   */
  function dividirLinhaTabela(linha) {
    let conteudo = linha.trim();
    if (conteudo.startsWith('|')) conteudo = conteudo.slice(1);
    if (conteudo.endsWith('|') && !conteudo.endsWith('\\|')) conteudo = conteudo.slice(0, -1);
    return conteudo.split(/(?<!\\)\|/).map(function (celula) {
      return celula.trim().replace(/\\\|/g, '|');
    });
  }

  /**
   * Build the HTML of a table from its header, separator line and body lines.
   *
   * @param {string} cabecalho Raw header line.
   * @param {string} separador Raw line with the dashes and the alignment colons.
   * @param {Array<string>} linhasCorpo Raw body lines.
   * @return {string} Safe HTML of the table, inside a container that scrolls sideways.
   * @llmdoc The header sets the number of columns: short lines get empty cells and long ones are cut.
   */
  function montarTabela(cabecalho, separador, linhasCorpo) {
    const titulos = dividirLinhaTabela(cabecalho);
    const alinhamentos = dividirLinhaTabela(separador).map(function (celula) {
      if (celula.startsWith(':') && celula.endsWith(':')) return ' class="alinhar-centro"';
      if (celula.endsWith(':')) return ' class="alinhar-direita"';
      return '';
    });
    const celulas = function (valores, marca) {
      return titulos.map(function (_, indice) {
        return '<' + marca + (alinhamentos[indice] || '') + '>' + renderizarEmLinha(valores[indice] || '') + '</' + marca + '>';
      }).join('');
    };
    const corpo = linhasCorpo.map(function (linha) {
      return '<tr>' + celulas(dividirLinhaTabela(linha), 'td') + '</tr>';
    }).join('');
    return '<div class="tabela-rolavel"><table><thead><tr>' + celulas(titulos, 'th') + '</tr></thead><tbody>' +
      corpo + '</tbody></table></div>';
  }

  /**
   * Turn a whole Markdown text into safe HTML.
   *
   * @param {string} texto Markdown text, possibly incomplete (streaming).
   * @return {string} Safe HTML.
   * @llmdoc Goes line by line. A code block without a closing fence is rendered up to the end of the text. A table is only
   *         recognized once its separator line has arrived. A list number has at most nine digits, as in CommonMark; a longer
   *         one is plain text.
   */
  function renderizar(texto) {
    const linhas = String(texto || '').replace(/\r\n?/g, '\n').split('\n');
    const saida = [];
    let paragrafo = [];
    let lista = null;

    /**
     * Emit the paragraph collected so far, if any.
     *
     * @return {void}
     * @llmdoc Consecutive lines become one `<p>` with `<br>` between them.
     */
    function fecharParagrafo() {
      if (paragrafo.length) {
        saida.push('<p>' + paragrafo.map(renderizarEmLinha).join('<br>') + '</p>');
        paragrafo = [];
      }
    }
    /**
     * Emit the list collected so far, if any.
     *
     * @return {void}
     * @llmdoc Produces `<ul>` or `<ol>` according to the first item of the run; an `<ol>` keeps the number it starts at.
     */
    function fecharLista() {
      if (lista) {
        const inicio = lista.inicio === 1 ? '' : ' start="' + lista.inicio + '"';
        saida.push('<' + lista.tipo + inicio + '>' + lista.itens.map(function (item) {
          return '<li>' + renderizarEmLinha(item) + '</li>';
        }).join('') + '</' + lista.tipo + '>');
        lista = null;
      }
    }

    for (let i = 0; i < linhas.length; i++) {
      const linha = linhas[i];
      const cerca = linha.match(CERCA);
      if (cerca) {
        fecharParagrafo();
        fecharLista();
        const codigo = [];
        let j = i + 1;
        while (j < linhas.length && linhas[j].trim() !== cerca[1]) {
          codigo.push(linhas[j]);
          j++;
        }
        saida.push(montarBlocoCodigo(cerca[2], codigo.join('\n')));
        i = j;
        continue;
      }
      if (/^\s*$/.test(linha)) {
        fecharParagrafo();
        fecharLista();
        continue;
      }
      if (linha.includes('|') && i + 1 < linhas.length && SEPARADOR_TABELA.test(linhas[i + 1]) &&
          (linhas[i + 1].includes('|') || linha.trim().startsWith('|'))) {
        fecharParagrafo();
        fecharLista();
        const corpo = [];
        let j = i + 2;
        while (j < linhas.length && linhas[j].includes('|') && !/^\s*$/.test(linhas[j])) {
          corpo.push(linhas[j]);
          j++;
        }
        saida.push(montarTabela(linha, linhas[i + 1], corpo));
        i = j - 1;
        continue;
      }
      const titulo = linha.match(/^(#{1,6})\s+(.*)$/);
      if (titulo) {
        fecharParagrafo();
        fecharLista();
        const nivel = Math.min(titulo[1].length, 4);
        saida.push('<h' + nivel + '>' + renderizarEmLinha(titulo[2]) + '</h' + nivel + '>');
        continue;
      }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(linha)) {
        fecharParagrafo();
        fecharLista();
        saida.push('<hr>');
        continue;
      }
      const citacao = linha.match(/^\s*>\s?(.*)$/);
      if (citacao) {
        fecharParagrafo();
        fecharLista();
        saida.push('<blockquote>' + renderizarEmLinha(citacao[1]) + '</blockquote>');
        continue;
      }
      const itemNaoOrdenado = linha.match(/^\s*[-*+]\s+(.*)$/);
      const itemOrdenado = linha.match(/^\s*(\d{1,9})[.)]\s+(.*)$/);
      if (itemNaoOrdenado || itemOrdenado) {
        fecharParagrafo();
        const tipo = itemOrdenado ? 'ol' : 'ul';
        if (lista && lista.tipo !== tipo) {
          fecharLista();
        }
        if (!lista) {
          lista = { tipo: tipo, inicio: itemOrdenado ? Number(itemOrdenado[1]) : 1, itens: [] };
        }
        lista.itens.push(itemOrdenado ? itemOrdenado[2] : itemNaoOrdenado[1]);
        continue;
      }
      if (lista && /^\s{2,}\S/.test(linha)) {
        lista.itens[lista.itens.length - 1] += ' ' + linha.trim();
        continue;
      }
      fecharLista();
      paragrafo.push(linha);
    }
    fecharParagrafo();
    fecharLista();
    return saida.join('');
  }

  /**
   * Find how much of a growing text is made of finished blocks.
   *
   * @param {string} texto Markdown text received so far, with `\n` line breaks.
   * @param {number} inicio Boundary returned by the previous call, or 0.
   * @return {number} Index right after the last blank line outside a code block, or `inicio` when there is no new one.
   * @llmdoc A blank line outside a fence closes any paragraph, list or table, so rendering the text before the boundary and
   *         the text after it gives the same HTML as rendering everything at once. Only whole lines count: the last one may
   *         still change. What is before `inicio` is not read again.
   */
  function avancarFronteira(texto, inicio) {
    let fronteira = inicio;
    let marca = null;
    let posicao = inicio;
    for (let fim = texto.indexOf('\n', posicao); fim !== -1; fim = texto.indexOf('\n', posicao)) {
      const linha = texto.slice(posicao, fim);
      posicao = fim + 1;
      if (marca !== null) {
        if (linha.trim() === marca) marca = null;
        continue;
      }
      const cerca = linha.match(CERCA);
      if (cerca) {
        marca = cerca[1];
      } else if (!linha.trim()) {
        fronteira = posicao;
      }
    }
    return fronteira;
  }

  window.RenderizadorMarkdown = { renderizar: renderizar, avancarFronteira: avancarFronteira, escaparHTML: escaparHTML };
})();
