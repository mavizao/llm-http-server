/**
 * Behavior of the chat page (`GET /chat`).
 *
 * Responsibilities:
 * - Keep several chats in the `localStorage`, each one with its own system instruction and settings (output limit,
 *   temperature, stop sequences and thinking preference), listed on the side by date; thinking and output limit also have
 *   quick selectors below the composer.
 * - Bring the chats saved by older versions to the current format when they are loaded.
 * - Show the thinking collapsed and apart from the answer, in the stream and in the history, from the
 *   `reasoning_content` the server already separates; only the final answer of each turn goes back to the engine.
 * - Send `POST /v1/chat/completions` with `stream: true` and `stream_options.include_usage`, read the events through the
 *   `ReadableStream` of `fetch` and render the text as safe Markdown as it arrives.
 * - Offer attachments: text, code and PDF files, extracted by the server, and images, videos and scanned PDF files, sent
 *   inline and only when `capabilities.media` declares them.
 * - Offer stop (button or Esc), regenerate the last answer and edit the last message of the user.
 * - Show the prefill and decode rates measured by the engine in a discreet line per answer, with the details collapsed;
 *   read `GET /api/estado` for the engine state and the prefill progress.
 * - Scroll by itself only while the user is at the end of the chat, with a button to go back to the latest message.
 * - Always show the active model and profile, and let the user switch them, with confirmation and progress in the shared
 *   dialog.
 * - With `?demo=1`, load sample chats in memory and simulate the stream, without calling the server or writing to the
 *   `localStorage`.
 *
 * @package llm_http_server.ui.chat
 * @llmdoc Depends on `markdown.js` (`window.RenderizadorMarkdown`), `../common/session.js` (`window.SessaoApp`: brand,
 *         storage keys and 401), `../common/selector.js` (`window.SeletorApp`) and `../common/modal.js`
 *         (`window.ModalApp`). The keys of the saved chats are in Portuguese because the history of every user is already
 *         written that way.
 */
(function () {
  'use strict';

  const MARCA = window.SessaoApp.marca;
  const CHAVE_CONVERSAS = window.SessaoApp.chave('chat.conversas');
  const CHAVE_ATIVA = window.SessaoApp.chave('chat.ativa');
  const CHAVE_TEMA = window.SessaoApp.chave('tema');
  const CHAVE_VERSAO_PADROES = window.SessaoApp.chave('chat.versao_padroes');
  const VERSAO_PADROES_ATUAL = '3';
  // Defaults that older versions wrote in every chat, by the version recorded in the browser ('' = none).
  const MAX_TOKENS_ANTIGO = { '': 1024, 2: 16384 };
  const TEMPERATURA_ANTIGA = 0.0;
  const TEMPERATURAS_FIXAS_ANTIGAS = { pensando: 1.0, direto: 0.7 };
  const PARAMETROS_PADRAO = {
    sistema: '',
    max_tokens: null,
    temperatura: 0.7,
    temperatura_personalizada: false,
    parar: []
  };
  const TITULO_PADRAO = 'New chat';
  const TITULO_PADRAO_LEGADO = 'Nova conversa';
  const LOCALIDADE = 'en-US';
  const ROTULOS_MODO_MOTOR = {
    continuous_session: 'continuous session',
    session_per_request: 'session per request',
    open_session: 'open session',
    batch: 'batch'
  };
  const ROTULO_MODO_MOTOR_DESCONHECIDO = 'other';
  // Separator between model ID and profile ID in the options of the profile dropdown (`<model>|<profile>`); no model or
  // profile ID has this character.
  const SEPARADOR_MODELO_PERFIL = '|';
  const INTERVALO_ESTADO_OCIOSO_MS = 3000;
  const INTERVALO_ESTADO_ATIVO_MS = 400;
  const DISTANCIA_FIM_PX = 80;
  const LARGURA_GAVETA = window.matchMedia('(max-width: 899px)');
  const ICONES = {
    copiar: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>',
    regenerar: '<path d="M20 12a8 8 0 1 1-2.34-5.66"/><path d="M20 4v5h-5"/>',
    editar: '<path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>',
    apagar: '<path d="M5 7h14M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/>',
    alerta: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>'
  };
  const SUGESTOES = [
    ['Explain a concept', 'How does prefix caching work in a language model?',
      'Explain, with a simple example, how prefix caching works in language models.'],
    ['Write code', 'Python function that summarizes a CSV',
      'Write a Python function that reads a CSV and returns the mean of each numeric column.'],
    ['Compare options', 'Table with SQLite, PostgreSQL and MySQL',
      'Build a table comparing SQLite, PostgreSQL and MySQL for a small system.'],
    ['Review a text', 'Grammar, clarity and tone',
      'Review the following text, fixing the grammar and making it clearer:\n\n']
  ];
  const LIMITES_RAPIDOS = [1024, 2048, 4096, 8192, 16384];
  const ORDEM_ESFORCOS = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
  const ROTULOS_ESFORCO = { minimal: 'Minimal', low: 'Low', medium: 'Medium', high: 'High', xhigh: 'Extra-high', max: 'Maximum' };
  const DISTANCIA_FIM_RACIOCINIO_PX = 24;

  const { renderizar: renderizarMarkdown, avancarFronteira } = window.RenderizadorMarkdown;
  // What each Markdown region shows: `{texto, prefixo, nosFixos, emCurso}` (see `atualizarMarkdown`).
  const markdownDesenhado = new WeakMap();
  // Copy buttons showing a result: button to `{rotulo, temporizador}` (see `copiarTexto`).
  const avisosCopia = new WeakMap();
  const elementos = {
    principal: document.getElementById('area-principal'),
    zonaSoltar: document.getElementById('zona-soltar'),
    mensagens: document.getElementById('mensagens'),
    rolagem: document.getElementById('rolagem-chat'),
    irFim: document.getElementById('ir-fim'),
    painelConversas: document.getElementById('painel-conversas'),
    veuLateral: document.getElementById('veu-lateral'),
    painelParametros: document.getElementById('painel-parametros'),
    tituloConversa: document.getElementById('titulo-conversa'),
    seloDemo: document.getElementById('selo-demo'),
    seloModelo: document.getElementById('selo-modelo'),
    seloPerfil: document.getElementById('selo-perfil'),
    resumoCache: document.getElementById('resumo-cache'),
    abrirConversas: document.getElementById('abrir-conversas'),
    abrirParametros: document.getElementById('abrir-parametros'),
    resumoParametros: document.getElementById('resumo-parametros'),
    rapidoRaciocinio: document.getElementById('rapido-raciocinio'),
    rapidoMaxTokens: document.getElementById('rapido-max-tokens'),
    lista: document.getElementById('lista-conversas'),
    entrada: document.getElementById('entrada'),
    compositor: document.getElementById('compositor'),
    botaoAnexar: document.getElementById('botao-anexar'),
    entradaArquivos: document.getElementById('entrada-arquivos'),
    listaAnexos: document.getElementById('lista-anexos'),
    erroAnexo: document.getElementById('erro-anexo'),
    atalhoTeclado: document.getElementById('atalho-teclado'),
    ajudaSoltar: document.getElementById('ajuda-soltar'),
    dicaLimite: document.getElementById('dica-limite'),
    enviar: document.getElementById('botao-enviar'),
    parar: document.getElementById('botao-parar'),
    nova: document.getElementById('botao-nova'),
    tema: document.getElementById('botao-tema'),
    estadoMotor: document.getElementById('estado-motor'),
    estadoTexto: document.getElementById('estado-texto'),
    progresso: document.getElementById('progresso-motor'),
    progressoRotulo: document.getElementById('progresso-rotulo'),
    progressoTempo: document.getElementById('progresso-tempo'),
    progressoTrilho: document.getElementById('progresso-trilho'),
    progressoBarra: document.getElementById('progresso-barra'),
    sistema: document.getElementById('param-sistema'),
    maxTokens: document.getElementById('param-max-tokens'),
    raciocinio: document.getElementById('param-raciocinio'),
    temperatura: document.getElementById('param-temperatura'),
    saidaTemperatura: document.getElementById('saida-temperatura'),
    parada: document.getElementById('param-parar')
  };
  const TEXTO_ATALHOS = elementos.atalhoTeclado.innerHTML;
  const ACEITE_DOCUMENTOS = elementos.entradaArquivos.accept;
  const seletorModeloUI = elementos.seloModelo ? window.SeletorApp.criar(elementos.seloModelo, {
    ariaLabel: 'Active model',
    comPonto: true,
    textoVazio: 'Model…',
    larguraMinMenu: 240,
    aoEscolher: function (escolhido) {
      solicitarTrocaModelo(escolhido);
    }
  }) : null;
  const seletorPerfilUI = elementos.seloPerfil ? window.SeletorApp.criar(elementos.seloPerfil, {
    ariaLabel: 'Slots and context profile',
    comPonto: false,
    textoVazio: 'Profile…',
    larguraMinMenu: 260,
    aoEscolher: function (escolhido) {
      const posicao = escolhido.indexOf(SEPARADOR_MODELO_PERFIL);
      if (posicao > 0) {
        solicitarTrocaModelo(escolhido.slice(0, posicao), escolhido.slice(posicao + 1));
      }
    }
  }) : null;
  const LIMITE_ANEXO_BYTES = 25 * 1024 * 1024;
  const LIMITE_MIDIA_BYTES = 24 * 1024 * 1024;
  const LIMITE_MIDIA_TOTAL_BYTES = 42 * 1024 * 1024;
  const ORCAMENTO_MIDIA_HISTORICO_BYTES = 32 * 1024 * 1024;
  const MIMES_IMAGEM = {
    'image/png': '.png',
    'image/jpeg': '.jpg',
    'image/jpg': '.jpg',
    'image/webp': '.webp',
    'image/gif': '.gif'
  };
  const EXTS_IMAGEM = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif'
  };
  const MIMES_VIDEO = {
    'video/mp4': '.mp4',
    'video/webm': '.webm',
    'video/quicktime': '.mov'
  };
  const EXTS_VIDEO = {
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime'
  };
  // Name in `capabilities.media` of each attachment category sent inline.
  const MIDIA_DA_CATEGORIA = { imagem: 'images', video: 'video', pdf_visual: 'pdf' };
  const NOMES_MIDIA = { images: 'images', video: 'videos', pdf: 'scanned PDF files' };

  const estado = {
    conversas: [],
    ativaId: null,
    controlador: null,
    gerando: false,
    envio: null,
    modelo: '',
    modeloNome: '',
    idModeloEstadoReal: '',
    modeloAtivo: null,
    capacidades: null,
    midias: new Set(),
    esforcos: null,
    saidaMaxima: 32000,
    modelosCatalogo: [],
    ultimoCatalogoMs: 0,
    trocaRemotaAtiva: false,
    perfilAtivo: null,
    trocaHabilitada: false,
    trocandoModelo: null,
    anexosPendentes: [],
    arrastandoProfundidade: 0,
    cachePrefixo: null,
    temporizadorEstado: null,
    editandoIndice: -1,
    colado: true,
    demo: new URLSearchParams(window.location.search).has('demo')
  };

  /**
   * Generate a short and unique identifier for a chat.
   *
   * @return {string} Random identifier with a time prefix.
   * @llmdoc Not cryptographic; it only tells the chats of one browser apart.
   */
  function gerarId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  /**
   * Create a stroke SVG icon from the `ICONES` catalog.
   *
   * @param {string} nome Key in `ICONES`.
   * @return {SVGElement} Decorative icon (`aria-hidden`).
   * @throws {Error} When the name is not in the catalog.
   * @llmdoc The drawings are constants of this script; no external text enters the `innerHTML`.
   */
  function criarIcone(nome) {
    if (!ICONES[nome]) {
      throw new Error('Unknown icon: ' + nome);
    }
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    svg.classList.add('icone');
    svg.innerHTML = ICONES[nome];
    return svg;
  }

  /**
   * Return the temperature the server uses when the request does not send one.
   *
   * @param {string|undefined} modoRaciocinio Thinking preference (`desligado`, an effort or empty).
   * @return {number|null} Default from `capabilities.default_sampling`; null until the capabilities arrive.
   * @llmdoc With an empty preference, `capabilities.default_thinking` decides which of the two defaults applies.
   */
  function temperaturaPadraoModo(modoRaciocinio) {
    const capacidades = estado.capacidades || {};
    const pensa = modoRaciocinio === 'desligado' ? false : Boolean(modoRaciocinio || capacidades.default_thinking);
    const bloco = (capacidades.default_sampling || {})[pensa ? 'thinking' : 'non_thinking'];
    return bloco && Number.isFinite(bloco.temperature) ? bloco.temperature : null;
  }

  /**
   * Return the temperature text shown next to the slider.
   *
   * @param {Object} conversa Chat.
   * @return {string} Value with two decimals, or `server default` while the server has not reported its default.
   * @llmdoc The slider still needs a position, so only the text tells that the value is not known yet.
   */
  function descreverTemperatura(conversa) {
    if (!conversa.temperatura_personalizada && temperaturaPadraoModo(modoRaciocinioEfetivo(conversa)) === null) {
      return 'server default';
    }
    return Number(conversa.temperatura).toFixed(2);
  }

  /**
   * Return the thinking preference of a chat that the loaded engine accepts.
   *
   * @param {Object} conversa Chat.
   * @return {string} `desligado`, an effort, or `''` for the server default.
   * @llmdoc An effort saved with another engine and missing from `capabilities.thinking_efforts` counts as the default.
   *         Before the capabilities arrive, the saved value is kept.
   */
  function modoRaciocinioEfetivo(conversa) {
    const modo = conversa.modo_raciocinio || '';
    if (!modo || modo === 'desligado' || !estado.esforcos) return modo;
    return estado.esforcos.includes(modo) ? modo : '';
  }

  /**
   * Normalize an output limit read from the storage or from the settings.
   *
   * @param {*} valor Raw value.
   * @return {number|null} Integer from 1 up, or null for the server default (also for an invalid value).
   * @llmdoc The upper limit depends on the loaded engine and is applied by `limiteSaidaEfetivo`.
   */
  function normalizarMaxTokens(valor) {
    const inteiro = valor === null || valor === undefined || valor === '' ? NaN : Number(valor);
    return Number.isInteger(inteiro) && inteiro >= 1 ? inteiro : null;
  }

  /**
   * Return the output limit a chat sends to the loaded engine.
   *
   * @param {Object} conversa Chat.
   * @return {number|null} Limit, reduced to `capabilities.max_output_tokens`; null for the server default.
   * @llmdoc The saved limit stays as it is, so it is whole again with an engine that accepts it.
   */
  function limiteSaidaEfetivo(conversa) {
    const limite = normalizarMaxTokens(conversa.max_tokens);
    return limite === null ? null : Math.min(limite, estado.saidaMaxima);
  }

  /**
   * Fill a thinking selector with the server default, "off" and the efforts the engine accepts.
   *
   * @param {HTMLSelectElement} seletor Quick selector or the one of the settings.
   * @param {boolean} curto True for the short labels of the quick selector.
   * @param {Object} conversa Chat whose preference is selected.
   * @return {void}
   * @llmdoc The efforts come from `capabilities.thinking_efforts`. Until they arrive, the saved effort is offered alone, so
   *         reading the settings back does not erase it. An engine may name its efforts in
   *         `capabilities.thinking_effort_labels`. The options are only rebuilt when they change.
   */
  function preencherOpcoesRaciocinio(seletor, curto, conversa) {
    const capacidades = estado.capacidades;
    const salvo = conversa.modo_raciocinio;
    const esforcos = (estado.esforcos || (salvo && salvo !== 'desligado' ? [salvo] : [])).slice()
      .sort(function (a, b) { return ORDEM_ESFORCOS.indexOf(a) - ORDEM_ESFORCOS.indexOf(b); });
    const padrao = !capacidades ? (curto ? 'Default' : 'Server default')
      : curto ? (capacidades.default_thinking ? 'Default (thinking)' : 'Default (no thinking)')
        : (capacidades.default_thinking ? 'Server default (on)' : 'Server default (off)');
    const rotulosMotor = (capacidades && capacidades.thinking_effort_labels) || {};
    const opcoes = [['', padrao], ['desligado', curto ? 'No thinking' : 'Off']].concat(esforcos.map(function (esforco) {
      if (rotulosMotor[esforco]) return [esforco, rotulosMotor[esforco] + (curto ? ' thinking' : '')];
      const rotulo = ROTULOS_ESFORCO[esforco] || esforco;
      return [esforco, curto ? rotulo + ' thinking' : rotulo + ' (' + esforco + ')'];
    }));
    const assinatura = JSON.stringify(opcoes);
    if (seletor.dataset.assinatura !== assinatura) {
      seletor.dataset.assinatura = assinatura;
      seletor.replaceChildren.apply(seletor, opcoes.map(function ([valor, texto]) { return new Option(texto, valor); }));
    }
    seletor.value = modoRaciocinioEfetivo(conversa);
  }

  /**
   * Tell whether the loaded engine reads an attachment category.
   *
   * @param {string} categoria `imagem`, `video` or `pdf_visual`.
   * @return {boolean} True when `capabilities.media` declares its type.
   * @llmdoc False until the capabilities arrive: nothing is offered before the engine says it can read it.
   */
  function suportaMidia(categoria) {
    return estado.midias.has(MIDIA_DA_CATEGORIA[categoria]);
  }

  /**
   * Return the keyboard and attachment hint below the composer.
   *
   * @return {string} HTML built only from constants.
   * @llmdoc The attachment part follows `capabilities.media`.
   */
  function textoAtalhos() {
    const itens = ['images', 'video'].filter(function (midia) { return estado.midias.has(midia); });
    return TEXTO_ATALHOS + (itens.length
      ? ' · drop or paste ' + itens.join(', ') + ', PDF or text' : ' · drag or attach text, code or PDF');
  }

  /**
   * Adjust everything that offers attachments to the media the engine reads.
   *
   * @return {void}
   * @llmdoc Covers the `accept` of the file picker, the button, the drop area and the hint. Paste and drop are checked
   *         file by file in `anexarArquivos`.
   */
  function atualizarControlesMidia() {
    const imagens = estado.midias.has('images');
    const videos = estado.midias.has('video');
    const aceite = [];
    if (imagens) aceite.push.apply(aceite, Object.keys(MIMES_IMAGEM).concat(Object.keys(EXTS_IMAGEM)));
    if (videos) aceite.push.apply(aceite, Object.keys(MIMES_VIDEO).concat(Object.keys(EXTS_VIDEO)));
    elementos.entradaArquivos.accept = aceite.concat(ACEITE_DOCUMENTOS).join(',');
    const visuais = [imagens ? 'Images' : '', videos ? (imagens ? 'videos' : 'Videos') : ''].filter(Boolean);
    const comMidia = visuais.length > 0 || estado.midias.has('pdf');
    elementos.ajudaSoltar.textContent = (visuais.length ? visuais.join(', ') + ', text' : 'Text') +
      ', source code or PDF files' + (comMidia
      ? ' (up to 24 MiB per media file, 42 MiB of media in total, 25 MiB per document)' : ' (up to 25 MiB)');
    elementos.botaoAnexar.title = 'Attach ' + (imagens ? 'an image, ' : 'a ') + (videos ? 'video, ' : '') + 'text, code or PDF file';
    if (!estado.gerando) elementos.atalhoTeclado.innerHTML = textoAtalhos();
  }

  /**
   * Apply the `capabilities` of the engine state to the page.
   *
   * @param {Object|undefined} capacidades Block `{media, thinking_efforts, thinking_effort_labels, default_thinking,
   *        default_max_tokens, max_output_tokens, default_sampling}`.
   * @return {void}
   * @llmdoc The state is read several times per second and the capabilities are fixed for the life of the engine, so the
   *         page is only touched when they change (first read, or another engine after a switch).
   */
  function aplicarCapacidades(capacidades) {
    if (!capacidades || typeof capacidades !== 'object') return;
    if (JSON.stringify(capacidades) === JSON.stringify(estado.capacidades)) return;
    estado.capacidades = capacidades;
    estado.midias = new Set(Array.isArray(capacidades.media) ? capacidades.media : []);
    estado.esforcos = Array.isArray(capacidades.thinking_efforts) ? capacidades.thinking_efforts : [];
    if (Number.isInteger(capacidades.max_output_tokens)) estado.saidaMaxima = capacidades.max_output_tokens;
    elementos.maxTokens.max = String(estado.saidaMaxima);
    const padrao = capacidades.default_max_tokens;
    if (Number.isInteger(padrao)) {
      elementos.maxTokens.placeholder = 'Server default (up to ' + formatarNumero(padrao, 0) + ')';
      elementos.dicaLimite.textContent = 'Total output tokens, thinking included. Leave blank for the server default (up to ' +
        formatarNumero(padrao, 0) + ', capped to free context). The largest limit is ' +
        formatarNumero(estado.saidaMaxima, 0) + '.';
    }
    atualizarControlesMidia();
    if (obterConversaAtiva()) renderizarParametros();
  }

  /**
   * Bring a saved chat to the current format.
   *
   * @param {Object} salva Chat as it is in the local storage.
   * @param {string|null} versao Version of the defaults recorded in the browser; null skips the change of defaults.
   * @return {Object} Chat with every field the page uses.
   * @llmdoc Older versions wrote their default values in every chat, so a value equal to one of them was not a choice of
   *         the user: the output limit goes back to null and the temperature to the server default. Without the
   *         `temperatura_personalizada` mark, any other temperature was chosen and is kept.
   */
  function migrarConversa(salva, versao) {
    const modo = typeof salva.modo_raciocinio === 'string' ? salva.modo_raciocinio : '';
    const maxTokens = normalizarMaxTokens(salva.max_tokens);
    const maxEraPadrao = versao !== null && maxTokens !== null && maxTokens === MAX_TOKENS_ANTIGO[versao];
    const temperatura = typeof salva.temperatura === 'number' ? salva.temperatura : NaN;
    const igual = function (valor) { return Math.abs(temperatura - valor) <= 1e-6; };
    let personalizada = Number.isFinite(temperatura);
    if (typeof salva.temperatura_personalizada === 'boolean') {
      personalizada = personalizada && salva.temperatura_personalizada;
    } else if (igual(TEMPERATURAS_FIXAS_ANTIGAS.direto) || (versao === '' && igual(TEMPERATURA_ANTIGA)) ||
        (modo && modo !== 'desligado' && igual(TEMPERATURAS_FIXAS_ANTIGAS.pensando))) {
      personalizada = false;
    }
    const conversa = Object.assign({}, PARAMETROS_PADRAO, salva, {
      id: typeof salva.id === 'string' && salva.id ? salva.id : gerarId(),
      titulo: typeof salva.titulo === 'string' && salva.titulo && salva.titulo !== TITULO_PADRAO_LEGADO ? salva.titulo : TITULO_PADRAO,
      sistema: typeof salva.sistema === 'string' ? salva.sistema : '',
      max_tokens: maxEraPadrao ? null : maxTokens,
      temperatura: personalizada ? Math.min(2, Math.max(0, temperatura)) : PARAMETROS_PADRAO.temperatura,
      temperatura_personalizada: personalizada,
      parar: Array.isArray(salva.parar) ? salva.parar : [],
      mensagens: Array.isArray(salva.mensagens) ? salva.mensagens : []
    });
    if (modo) {
      conversa.modo_raciocinio = modo;
    } else {
      delete conversa.modo_raciocinio;
    }
    return conversa;
  }

  /**
   * Load the chats and the active one from the `localStorage`, or the sample ones in demo mode.
   *
   * @return {void}
   * @llmdoc Unreadable content is reported on the console and the list starts empty. Without a saved chat it creates one.
   *         The version in `CHAVE_VERSAO_PADROES` makes the change of defaults happen only once.
   */
  function carregarConversas() {
    if (estado.demo) {
      estado.conversas = montarConversasDemo();
      estado.ativaId = estado.conversas[0].id;
      return;
    }
    const versaoGravada = localStorage.getItem(CHAVE_VERSAO_PADROES) || '';
    const migrar = versaoGravada !== VERSAO_PADROES_ATUAL;
    const bruto = localStorage.getItem(CHAVE_CONVERSAS);
    if (bruto) {
      try {
        const lido = JSON.parse(bruto);
        if (Array.isArray(lido)) {
          const validas = lido.filter(function (c) { return c && typeof c === 'object'; });
          // A null limit only exists where "blank = server default" already worked: the other limits and temperatures of
          // that browser were chosen by the user, even without a recorded version.
          const semPadraoGravado = !versaoGravada && validas.some(function (c) { return c.max_tokens === null; });
          const versao = migrar && !semPadraoGravado ? versaoGravada : null;
          estado.conversas = validas.map(function (c) { return migrarConversa(c, versao); });
        } else {
          estado.conversas = [];
        }
      } catch (erro) {
        console.error('Saved chats are unreadable; starting from scratch.', erro);
        estado.conversas = [];
      }
    }
    try {
      localStorage.setItem(CHAVE_VERSAO_PADROES, VERSAO_PADROES_ATUAL);
    } catch (_erroQuota) {
      // Without quota for one more key, the migration runs again on the next load; salvarConversas handles the compaction.
    }
    estado.ativaId = localStorage.getItem(CHAVE_ATIVA);
    if (!estado.conversas.length) {
      criarConversa();
    } else {
      if (!obterConversaAtiva()) {
        estado.ativaId = estado.conversas[0].id;
      }
      if (migrar) {
        salvarConversas();
      }
    }
  }

  /**
   * Save the chats and the active one in the `localStorage`.
   *
   * @return {void}
   * @llmdoc Called on every change. When the quota is exceeded, it saves the attachments without their media and with
   *         shorter text, and says so. Writes nothing in demo mode, so sample chats never mix with the real history.
   */
  function salvarConversas() {
    if (estado.demo) return;
    try {
      localStorage.setItem(CHAVE_CONVERSAS, JSON.stringify(estado.conversas));
      localStorage.setItem(CHAVE_ATIVA, estado.ativaId || '');
    } catch (erro) {
      try {
        const compacto = estado.conversas.map(function (c) {
          return Object.assign({}, c, {
            mensagens: (c.mensagens || []).map(function (m) {
              if (!Array.isArray(m.anexos) || !m.anexos.length) return m;
              return Object.assign({}, m, {
                anexos: m.anexos.map(function (a) {
                  if (a.categoria === 'imagem' || a.categoria === 'video' || a.categoria === 'pdf_visual') {
                    const semDados = Object.assign({}, a, { compactado: true });
                    delete semDados.data_url;
                    return semDados;
                  }
                  return Object.assign({}, a, { texto: (a.texto || '').slice(0, 8000), truncado: true });
                })
              });
            })
          });
        });
        localStorage.setItem(CHAVE_CONVERSAS, JSON.stringify(compacto));
        localStorage.setItem(CHAVE_ATIVA, estado.ativaId || '');
        mostrarErroAnexo('The storage of the browser is full. The attachments of every chat, the newest included, were saved without their media and with shortened text; this page keeps them until it is reloaded.');
      } catch (erro2) {
        console.warn('Could not save the whole history to localStorage:', erro2);
        mostrarErroAnexo('The storage of the browser is full and this chat could not be saved. Delete older chats to free space.');
      }
    }
  }

  /**
   * Return the open chat.
   *
   * @return {Object|undefined} Active chat, or `undefined` when the identifier does not exist.
   * @llmdoc Looks for `estado.ativaId`.
   */
  function obterConversaAtiva() {
    return estado.conversas.find(function (conversa) { return conversa.id === estado.ativaId; });
  }

  /**
   * Create a chat at the top of the list and open it.
   *
   * @return {Object} New chat.
   * @llmdoc Inherits the settings of the active chat; thinking starts without a preference.
   */
  function criarConversa() {
    const base = obterConversaAtiva() || PARAMETROS_PADRAO;
    const conversa = {
      id: gerarId(),
      titulo: TITULO_PADRAO,
      criada: Date.now(),
      sistema: base.sistema,
      max_tokens: normalizarMaxTokens(base.max_tokens),
      temperatura: base.temperatura,
      temperatura_personalizada: base.temperatura_personalizada,
      parar: base.parar.slice(),
      mensagens: []
    };
    estado.conversas.unshift(conversa);
    estado.ativaId = conversa.id;
    estado.editandoIndice = -1;
    salvarConversas();
    return conversa;
  }

  /**
   * Delete a chat and open another one, or create one when the list becomes empty.
   *
   * @param {string} id Identifier of the chat.
   * @return {void}
   * @llmdoc Does nothing during a generation, so the answer in progress is not lost. Deleting another chat redraws only the
   *         list, so a message being edited in the open one keeps its draft.
   */
  function apagarConversa(id) {
    if (estado.gerando) {
      return;
    }
    estado.conversas = estado.conversas.filter(function (conversa) { return conversa.id !== id; });
    if (estado.ativaId !== id) {
      salvarConversas();
      renderizarLista();
      return;
    }
    estado.editandoIndice = -1;
    estado.ativaId = estado.conversas.length ? estado.conversas[0].id : null;
    if (!estado.conversas.length) {
      criarConversa();
    }
    salvarConversas();
    renderizarTudo();
  }

  /**
   * Return the date group of a chat in the side list.
   *
   * @param {number} criada Creation time in milliseconds since the epoch.
   * @return {string} "Today", "Yesterday", "Previous 7 days", "Previous 30 days" or "Older".
   * @llmdoc A chat without a date (old history) goes to "Older".
   */
  function rotularGrupo(criada) {
    if (!Number.isFinite(criada)) return 'Older';
    const hoje = new Date();
    hoje.setHours(0, 0, 0, 0);
    const dias = Math.floor((hoje.getTime() - new Date(criada).setHours(0, 0, 0, 0)) / 86400000);
    if (dias <= 0) return 'Today';
    if (dias === 1) return 'Yesterday';
    if (dias < 7) return 'Previous 7 days';
    if (dias < 30) return 'Previous 30 days';
    return 'Older';
  }

  /**
   * Redraw the side list of chats, grouped by creation date.
   *
   * @return {void}
   * @llmdoc The titles enter as `textContent`. Deleting asks for confirmation in the shared dialog.
   */
  function renderizarLista() {
    elementos.lista.replaceChildren();
    elementos.tituloConversa.textContent = obterConversaAtiva()?.titulo || TITULO_PADRAO;
    document.title = (obterConversaAtiva()?.titulo || 'Chat') + ' · ' + MARCA.nome;
    let grupoAnterior = '';
    estado.conversas.forEach(function (conversa) {
      const grupo = rotularGrupo(conversa.criada);
      if (grupo !== grupoAnterior) {
        const rotulo = document.createElement('li');
        rotulo.className = 'grupo-conversas';
        rotulo.setAttribute('role', 'presentation');
        rotulo.textContent = grupo;
        elementos.lista.appendChild(rotulo);
        grupoAnterior = grupo;
      }
      const item = document.createElement('li');
      item.className = 'item-conversa' + (conversa.id === estado.ativaId ? ' ativa' : '');
      const titulo = document.createElement('button');
      titulo.type = 'button';
      titulo.className = 'titulo-conversa';
      titulo.disabled = estado.gerando;
      titulo.textContent = conversa.titulo;
      titulo.title = conversa.titulo;
      if (conversa.id === estado.ativaId) titulo.setAttribute('aria-current', 'true');
      const apagar = document.createElement('button');
      apagar.type = 'button';
      apagar.className = 'apagar';
      apagar.title = 'Delete chat';
      apagar.setAttribute('aria-label', 'Delete chat: ' + conversa.titulo);
      apagar.disabled = estado.gerando;
      apagar.appendChild(criarIcone('apagar'));
      apagar.addEventListener('click', function (evento) {
        evento.stopPropagation();
        window.ModalApp.confirmar({
          titulo: 'Delete chat',
          mensagem: 'Delete the chat "' + conversa.titulo + '"? Its messages are removed from this browser.',
          rotuloConfirmar: 'Delete',
          perigo: true
        }).then(function (confirmado) {
          if (confirmado) apagarConversa(conversa.id);
        });
      });
      item.append(titulo, apagar);
      titulo.addEventListener('click', function () {
        if (estado.gerando) return;
        mostrarPainel('');
        if (conversa.id === estado.ativaId) return;
        estado.ativaId = conversa.id;
        estado.editandoIndice = -1;
        salvarConversas();
        renderizarTudo();
      });
      elementos.lista.appendChild(item);
    });
  }

  /**
   * Describe in one line the settings that have no quick selector.
   *
   * @param {Object} conversa Active chat.
   * @return {string} Summary such as "temperature 0.70 · system instruction set", or "More settings" when all are default.
   * @llmdoc Only what differs from the default. The button opens the settings dialog.
   */
  function descreverParametros(conversa) {
    const partes = [];
    if (conversa.temperatura_personalizada) {
      partes.push('temperature ' + formatarNumero(conversa.temperatura, 2));
    }
    if (conversa.sistema.trim()) partes.push('system instruction set');
    if (conversa.parar.length) partes.push(conversa.parar.length + (conversa.parar.length === 1 ? ' stop sequence' : ' stop sequences'));
    return partes.length ? partes.join(' · ') : 'More settings';
  }

  /**
   * Sync the quick selectors of thinking and output limit with the chat.
   *
   * @param {Object} conversa Active chat.
   * @return {void}
   * @llmdoc The first limit (`""`) is the server default and sends nothing. The others are `LIMITES_RAPIDOS`, the largest
   *         output of the engine and the value typed in the settings, if any.
   */
  function renderizarControlesRapidos(conversa) {
    preencherOpcoesRaciocinio(elementos.rapidoRaciocinio, true, conversa);
    const limiteEfetivo = limiteSaidaEfetivo(conversa);
    const limites = Array.from(new Set(LIMITES_RAPIDOS.concat(estado.saidaMaxima, limiteEfetivo === null ? [] : limiteEfetivo)))
      .filter(function (limite) { return limite <= estado.saidaMaxima; })
      .sort(function (a, b) { return a - b; });
    const padrao = estado.capacidades && estado.capacidades.default_max_tokens;
    const opcaoPadrao = document.createElement('option');
    opcaoPadrao.value = '';
    opcaoPadrao.textContent = Number.isInteger(padrao) ? 'Default (up to ' + formatarNumero(padrao, 0) + ' tokens)' : 'Default limit';
    const opcoes = [opcaoPadrao].concat(limites.map(function (limite) {
      const opcao = document.createElement('option');
      opcao.value = String(limite);
      opcao.textContent = formatarNumero(limite, 0) + ' tokens';
      return opcao;
    }));
    elementos.rapidoMaxTokens.replaceChildren.apply(elementos.rapidoMaxTokens, opcoes);
    elementos.rapidoMaxTokens.value = limiteEfetivo !== null ? String(limiteEfetivo) : '';
  }

  /**
   * Fill the settings dialog with the values of the active chat.
   *
   * @return {void}
   * @llmdoc The stop sequences show one per line, and a blank limit means the server default.
   */
  function renderizarParametros() {
    const conversa = obterConversaAtiva();
    if (!conversa.temperatura_personalizada) {
      conversa.temperatura = temperaturaPadraoModo(modoRaciocinioEfetivo(conversa)) ?? PARAMETROS_PADRAO.temperatura;
    }
    const limite = limiteSaidaEfetivo(conversa);
    elementos.sistema.value = conversa.sistema;
    elementos.maxTokens.value = limite !== null ? String(limite) : '';
    preencherOpcoesRaciocinio(elementos.raciocinio, false, conversa);
    elementos.temperatura.value = conversa.temperatura;
    elementos.saidaTemperatura.textContent = descreverTemperatura(conversa);
    elementos.parada.value = conversa.parar.join('\n');
    elementos.resumoParametros.textContent = descreverParametros(conversa);
    renderizarControlesRapidos(conversa);
  }

  /**
   * Read the settings dialog and save its values in the active chat.
   *
   * @param {Event} [evento] Input event of one of the controls.
   * @return {void}
   * @llmdoc A blank limit goes back to the server default; one outside `1..max_output_tokens` is refused and the field shows
   *         the last valid value. The temperature only becomes a choice of the user when the slider itself moves; until then
   *         it follows the default of the thinking mode.
   */
  function lerParametros(evento) {
    const conversa = obterConversaAtiva();
    conversa.sistema = elementos.sistema.value;
    const textoLimite = elementos.maxTokens.value.trim();
    const entradaRuim = Boolean(elementos.maxTokens.validity && elementos.maxTokens.validity.badInput);
    if (!entradaRuim && textoLimite === '') {
      conversa.max_tokens = null;
    } else if (/^\d+$/.test(textoLimite)) {
      const maxTokens = Number(textoLimite);
      if (maxTokens >= 1 && maxTokens <= estado.saidaMaxima) {
        if (maxTokens !== limiteSaidaEfetivo(conversa)) conversa.max_tokens = maxTokens;
      } else {
        elementos.maxTokens.value = conversa.max_tokens !== null ? String(conversa.max_tokens) : '';
      }
    } else {
      elementos.maxTokens.value = conversa.max_tokens !== null ? String(conversa.max_tokens) : '';
    }
    if (elementos.raciocinio.value) {
      conversa.modo_raciocinio = elementos.raciocinio.value;
    } else {
      delete conversa.modo_raciocinio;
    }
    const tempPadrao = temperaturaPadraoModo(modoRaciocinioEfetivo(conversa));
    if (evento && evento.target === elementos.temperatura) {
      const lida = parseFloat(elementos.temperatura.value);
      if (Number.isFinite(lida)) {
        conversa.temperatura = Math.min(2, Math.max(0, lida));
        conversa.temperatura_personalizada = tempPadrao === null || Math.abs(conversa.temperatura - tempPadrao) > 1e-6;
      }
    } else if (!conversa.temperatura_personalizada && tempPadrao !== null) {
      conversa.temperatura = tempPadrao;
      elementos.temperatura.value = tempPadrao;
    }
    elementos.saidaTemperatura.textContent = descreverTemperatura(conversa);
    conversa.parar = elementos.parada.value.split('\n').filter(function (linha) { return linha.length > 0; });
    elementos.resumoParametros.textContent = descreverParametros(conversa);
    renderizarControlesRapidos(conversa);
    salvarConversas();
  }

  /**
   * Format a number with fixed decimals in the `LOCALIDADE` format.
   *
   * @param {number} valor Number.
   * @param {number} casas Decimals.
   * @return {string} Formatted number (for example "311.6" or "4,096"), or a dash when it is missing.
   * @llmdoc Never invents a value: a missing one becomes "—".
   */
  function formatarNumero(valor, casas) {
    if (valor === null || valor === undefined || !Number.isFinite(Number(valor))) {
      return '—';
    }
    return Number(valor).toLocaleString(LOCALIDADE, { minimumFractionDigits: casas, maximumFractionDigits: casas });
  }

  /**
   * Format a duration in milliseconds as "850 ms" or "3.42 s".
   *
   * @param {number} ms Duration in milliseconds.
   * @return {string} Readable duration, or a dash when it is missing.
   * @llmdoc Below 1 s it shows whole milliseconds.
   */
  function formatarDuracao(ms) {
    if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) {
      return '—';
    }
    return ms < 1000 ? formatarNumero(ms, 0) + ' ms' : formatarNumero(ms / 1000, 2) + ' s';
  }

  /**
   * Create the "Name value" piece of a metric in the summary line.
   *
   * @param {string} nome Short name of the metric.
   * @param {string} valor Formatted value.
   * @param {string} explicacao Text of the `title`, with the meaning of the measurement.
   * @param {boolean} [principal=false] Highlights the value (engine rates).
   * @return {HTMLElement} `span.metrica` element.
   * @llmdoc Used only by `montarMetricas`.
   */
  function criarTrechoMetrica(nome, valor, explicacao, principal = false) {
    const trecho = document.createElement('span');
    trecho.className = 'metrica' + (principal ? ' taxa-principal' : '');
    trecho.title = explicacao;
    const negrito = document.createElement('b');
    negrito.textContent = valor;
    trecho.append(nome + ' ', negrito);
    return trecho;
  }

  /**
   * Build the metrics line shown below an answer.
   *
   * @param {Object} metricas Metrics saved in the message.
   * @return {HTMLElement} `details` with the summary line and the grid of details, or a `div` without details.
   * @llmdoc Sums up prefill, decode, total time and MTP acceptance; tokens, TTFT and cache stay in the collapsed grid. A
   *         missing rate shows "—" with the explanation in the `title`, never an estimate.
   */
  function montarMetricas(metricas) {
    const campos = [
      ['Prompt tokens', formatarNumero(metricas.tokens_prompt, 0)],
      ['Prefix cache', metricas.cache_prefixo_disponivel === false || estado.cachePrefixo === false ? 'not available' : formatarNumero(metricas.tokens_reaproveitados, 0)],
      ['Output tokens', formatarNumero(metricas.tokens_saida, 0)],
      ['Setup', formatarDuracao(metricas.preparo_ms)],
      [metricas.medicao_separada ? 'Prefill → 1st token' : 'Initial time (legacy)', formatarDuracao(metricas.ttft_ms)],
      ['Engine → 1st token', formatarDuracao(metricas.ttft_com_preparo_ms)],
      ['Send → 1st chunk', formatarDuracao(metricas.primeiro_trecho_ms)],
      ['Send → answer shown', formatarDuracao(metricas.primeira_resposta_ms)]
    ].filter((campo) => campo[1] !== '—');
    const motivos = { stop: 'Completed', length: 'Output limit', interrompida: 'Stopped' };
    if (metricas.motivo) {
      campos.push(['Finish', motivos[metricas.motivo] || metricas.motivo]);
    }

    const recipiente = document.createElement(campos.length ? 'details' : 'div');
    recipiente.className = 'metricas';
    const linha = document.createElement(campos.length ? 'summary' : 'div');
    if (!campos.length) linha.className = 'linha-metricas';
    linha.title = 'Metrics for this response';
    for (const [nome, medida, explicacao] of [
      ['Prefill', metricas.prefill_tok_s, 'Prompt reading by the engine, without the request setup.'],
      ['Decode', metricas.decode_tok_s, 'Generation by the engine after the first token.']
    ]) {
      const disponivel = Number.isFinite(medida) && medida > 0;
      linha.appendChild(criarTrechoMetrica(nome, disponivel ? formatarNumero(medida, 1) + ' tok/s' : '—',
        disponivel ? explicacao : 'No measurement recorded for this response.', disponivel));
    }
    if (metricas.mtp_aceitacao !== undefined && metricas.mtp_aceitacao !== null) {
      linha.appendChild(criarTrechoMetrica('MTP', formatarNumero(metricas.mtp_aceitacao * 100, 0) + '%',
        'Acceptance rate of the tokens proposed by MTP.'));
    }
    if (Number.isFinite(metricas.duracao_ms) && metricas.duracao_ms >= 0) {
      linha.appendChild(criarTrechoMetrica('Total', formatarDuracao(metricas.duracao_ms), 'From sending to the end of the stream in this browser.'));
    }
    if (metricas.motivo === 'length' || metricas.motivo === 'interrompida') {
      const selo = document.createElement('span');
      selo.className = 'selo-fim';
      selo.textContent = metricas.motivo === 'length' ? 'cut at the limit' : 'stopped';
      linha.appendChild(selo);
    }
    recipiente.appendChild(linha);
    if (campos.length) {
      const grade = document.createElement('div');
      grade.className = 'grade-metricas';
      campos.forEach(function (campo) {
        const trecho = document.createElement('span');
        const valor = document.createElement('b');
        valor.textContent = campo[1];
        trecho.append(campo[0], valor);
        grade.appendChild(trecho);
      });
      recipiente.appendChild(grade);
      recipiente.addEventListener('toggle', function () {
        if (recipiente.open) grade.scrollIntoView({ block: 'nearest' });
      });
    }
    return recipiente;
  }

  /**
   * Create a small action button of a message.
   *
   * @param {string} rotulo Text of the button.
   * @param {Function} acao Function called on click.
   * @param {string} [icone] Optional key of `ICONES`, shown before the label.
   * @return {HTMLButtonElement} Button, with its label in `span.rotulo`.
   * @llmdoc Used by copy, regenerate, edit and the actions of the edit box.
   */
  function criarBotaoMini(rotulo, acao, icone) {
    const botao = document.createElement('button');
    botao.type = 'button';
    botao.className = 'botao-mini';
    if (icone) botao.appendChild(criarIcone(icone));
    const texto = document.createElement('span');
    texto.className = 'rotulo';
    texto.textContent = rotulo;
    botao.appendChild(texto);
    botao.addEventListener('click', acao);
    return botao;
  }

  /**
   * Append rendered Markdown to an element without touching the nodes it already has.
   *
   * @param {HTMLElement} elemento Target.
   * @param {string} texto Markdown text.
   * @return {void}
   * @llmdoc The nodes become direct children of the element, as with `innerHTML`: the styles select them that way.
   */
  function anexarMarkdown(elemento, texto) {
    const modelo = document.createElement('template');
    modelo.innerHTML = renderizarMarkdown(texto);
    elemento.appendChild(modelo.content);
  }

  /**
   * Show a Markdown text in an element, redrawing only what may have changed while it streams.
   *
   * @param {HTMLElement} elemento Region of the thinking or of the answer.
   * @param {string} texto Whole text received so far.
   * @param {boolean} emCurso The text is still growing.
   * @return {void}
   * @llmdoc While it streams, the nodes of the finished blocks stay in the page (and keep the user's selection) and only the
   *         last block is rendered again, so the cost of a frame does not grow with the answer. A text that did not change
   *         costs nothing. The end of the stream renders everything once more.
   */
  function atualizarMarkdown(elemento, texto, emCurso) {
    const anterior = markdownDesenhado.get(elemento);
    if (anterior && anterior.texto === texto && anterior.emCurso === emCurso) return;
    const completo = texto.replace(/\r\n?/g, '\n');
    const continua = emCurso && anterior && anterior.emCurso && completo.startsWith(anterior.prefixo);
    const inicio = continua ? anterior.prefixo.length : 0;
    let nosFixos = continua ? anterior.nosFixos : 0;
    while (elemento.childNodes.length > nosFixos) elemento.lastChild.remove();
    const fronteira = emCurso ? avancarFronteira(completo, inicio) : 0;
    if (fronteira > inicio) {
      anexarMarkdown(elemento, completo.slice(inicio, fronteira));
      nosFixos = elemento.childNodes.length;
    }
    anexarMarkdown(elemento, completo.slice(fronteira));
    markdownDesenhado.set(elemento, { texto: texto, prefixo: completo.slice(0, fronteira), nosFixos: nosFixos, emCurso: emCurso });
  }

  /**
   * Update the separate regions of answer and thinking.
   *
   * @param {HTMLElement} corpo Body of the message, with the `details` and the region of the answer.
   * @param {{resposta: string, raciocinio: string}} partes Answer (`content`) and thinking (`reasoning_content`), already
   *        separated by the server.
   * @param {boolean} [emCurso=false] The answer is still arriving; without a final answer the label becomes "Thinking…".
   * @return {void}
   * @llmdoc Keeps the same `details`, so the user's choice to expand it survives the stream. While it streams, the thinking
   *         box follows its own end until the user scrolls it up, and again when the user goes back to the end. The box is
   *         only measured while it is open and its text changed, because reading `scrollHeight` forces a layout.
   */
  function renderizarPartesResposta(corpo, partes, emCurso = false) {
    const secao = corpo.querySelector('details');
    const caixa = secao.querySelector('.texto-raciocinio');
    const acompanhar = emCurso && secao.open && markdownDesenhado.get(caixa)?.texto !== partes.raciocinio &&
      caixa.scrollHeight - caixa.scrollTop - caixa.clientHeight < DISTANCIA_FIM_RACIOCINIO_PX;
    const pensando = emCurso && !partes.resposta.trim();
    secao.hidden = !partes.raciocinio.trim();
    secao.classList.toggle('pensando', pensando);
    secao.querySelector('summary').textContent = pensando ? 'Thinking…' : 'Thoughts';
    atualizarMarkdown(caixa, partes.raciocinio, emCurso);
    if (acompanhar) caixa.scrollTop = caixa.scrollHeight;
    atualizarMarkdown(corpo.querySelector('.texto-resposta'), partes.resposta, emCurso);
  }

  /**
   * Build the element of a message.
   *
   * @param {Object} mensagem Message `{papel, conteudo, raciocinio?, metricas?, erro?}`; for the assistant, `conteudo` is the
   *        final answer and `raciocinio` the `reasoning_content` of the server.
   * @param {number} indice Position of the message in the chat.
   * @param {number} total Number of messages of the chat.
   * @return {HTMLElement} Element with avatar (assistant) and a column with the body and the footer of actions and metrics.
   * @llmdoc Only the last message of the user can be edited, and only the last answer can be regenerated. `.corpo` is what
   *         `pedirResposta` updates during the stream.
   */
  function montarMensagem(mensagem, indice, total) {
    const bloco = document.createElement('div');
    bloco.className = 'mensagem ' + mensagem.papel + (mensagem.erro ? ' erro' : '');
    const autor = document.createElement('div');
    autor.className = 'autor';
    autor.textContent = mensagem.papel === 'user' ? 'You' : (mensagem.erro ? 'Error' : MARCA.nome);
    bloco.appendChild(autor);
    if (mensagem.papel === 'assistant') {
      const avatar = document.createElement('span');
      avatar.className = 'avatar';
      avatar.setAttribute('aria-hidden', 'true');
      avatar.textContent = mensagem.erro ? '!' : MARCA.letra;
      bloco.appendChild(avatar);
    }
    const coluna = document.createElement('div');
    coluna.className = 'coluna-mensagem';
    const corpo = document.createElement('div');
    corpo.className = 'corpo';
    coluna.appendChild(corpo);
    bloco.appendChild(coluna);

    const ultimaUsuario = ultimoIndiceUsuario();
    if (mensagem.papel === 'user' && indice === estado.editandoIndice) {
      corpo.classList.add('edicao');
      const campo = document.createElement('textarea');
      campo.rows = 4;
      campo.value = mensagem.conteudo;
      campo.setAttribute('aria-label', 'Edit message');
      campo.addEventListener('keydown', function (evento) {
        if (evento.key === 'Enter' && !evento.shiftKey && !evento.isComposing) {
          evento.preventDefault();
          salvarEdicao(indice, campo.value);
        } else if (evento.key === 'Escape') {
          estado.editandoIndice = -1;
          renderizarMensagens();
        }
      });
      const acoes = document.createElement('div');
      acoes.className = 'acoes';
      const salvar = criarBotaoMini('Save and resend', function () { salvarEdicao(indice, campo.value); });
      salvar.classList.add('primario');
      acoes.append(
        criarBotaoMini('Cancel', function () { estado.editandoIndice = -1; renderizarMensagens(); }),
        salvar
      );
      corpo.append(campo, acoes);
      setTimeout(function () { campo.focus(); campo.setSelectionRange(campo.value.length, campo.value.length); }, 0);
      return bloco;
    }

    const partes = mensagem.papel === 'assistant' && !mensagem.erro
      ? { resposta: mensagem.conteudo, raciocinio: mensagem.raciocinio || '' } : null;
    if (partes === null) {
      if (mensagem.erro) corpo.appendChild(criarIcone('alerta'));
      if (mensagem.papel === 'user' && Array.isArray(mensagem.anexos) && mensagem.anexos.length) {
        corpo.appendChild(montarAnexosMensagem(mensagem.anexos));
      }
      if (mensagem.conteudo) {
        const texto = document.createElement('span');
        texto.textContent = mensagem.conteudo;
        corpo.appendChild(texto);
      }
    } else {
      const secao = document.createElement('details');
      secao.className = 'raciocinio';
      const textoRaciocinio = document.createElement('div');
      textoRaciocinio.className = 'texto-raciocinio';
      secao.append(document.createElement('summary'), textoRaciocinio);
      secao.addEventListener('toggle', function () {
        if (secao.open && secao.closest('.em-curso')) textoRaciocinio.scrollTop = textoRaciocinio.scrollHeight;
      });
      const resposta = document.createElement('div');
      resposta.className = 'texto-resposta';
      corpo.append(secao, resposta);
      renderizarPartesResposta(corpo, partes);
      if (!partes.resposta.trim() && ['length', 'max_tokens'].includes(mensagem.metricas?.motivo)) {
        resposta.classList.add('aviso-limite');
        resposta.textContent = 'The output limit was reached before a final answer. In Settings, raise the token limit or turn thinking off. Then regenerate the response.';
      } else if (!estado.gerando && !partes.resposta.trim() && !partes.raciocinio.trim()) {
        resposta.textContent = mensagem.metricas?.motivo === 'interrompida' ? 'Stopped before the answer arrived.' : 'The engine finished without sending text.';
        resposta.classList.add('sem-resposta');
      }
    }

    const acoes = document.createElement('div');
    acoes.className = 'acoes';
    if (!estado.gerando) {
      if (mensagem.papel === 'user' && indice === ultimaUsuario) {
        acoes.appendChild(criarBotaoMini('Edit', function () {
          estado.editandoIndice = indice;
          renderizarMensagens();
        }, 'editar'));
      }
      if (mensagem.papel === 'assistant' && indice === total - 1) {
        if (partes && partes.resposta) {
          acoes.appendChild(criarBotaoMini('Copy', function (evento) {
            copiarTexto(partes.resposta, evento.currentTarget);
          }, 'copiar'));
        }
        acoes.appendChild(criarBotaoMini('Regenerate', regenerar, 'regenerar'));
      }
    }
    if (acoes.childNodes.length || mensagem.metricas) {
      const rodape = document.createElement('div');
      rodape.className = 'rodape-mensagem';
      if (acoes.childNodes.length) rodape.appendChild(acoes);
      if (mensagem.metricas) rodape.appendChild(montarMetricas(mensagem.metricas));
      coluna.appendChild(rodape);
    }
    return bloco;
  }

  /**
   * Return the index of the last message of the user in the active chat.
   *
   * @return {number} Index, or -1 when there is none.
   * @llmdoc Base of the edit and regenerate actions.
   */
  function ultimoIndiceUsuario() {
    const mensagens = obterConversaAtiva().mensagens;
    for (let i = mensagens.length - 1; i >= 0; i--) {
      if (mensagens[i].papel === 'user') {
        return i;
      }
    }
    return -1;
  }

  /**
   * Build the empty state of a chat: greeting, suggestions and hint.
   *
   * @return {HTMLElement} `.vazio` element.
   * @llmdoc A click on a suggestion only fills the composer (`data-sugestao`, handled by delegation); nothing is sent.
   */
  function montarEstadoVazio() {
    const vazio = document.createElement('div');
    vazio.className = 'vazio';
    const avatar = document.createElement('span');
    avatar.className = 'avatar';
    avatar.setAttribute('aria-hidden', 'true');
    avatar.textContent = MARCA.letra;
    const titulo = document.createElement('h2');
    titulo.textContent = 'How can I help?';
    const texto = document.createElement('p');
    texto.textContent = 'Chat with ' + MARCA.nome + '. History stays only in this browser.';
    const grade = document.createElement('div');
    grade.className = 'sugestoes';
    SUGESTOES.forEach(function ([rotulo, descricao, prompt]) {
      const botao = document.createElement('button');
      botao.type = 'button';
      botao.className = 'sugestao';
      botao.dataset.sugestao = prompt;
      const forte = document.createElement('strong');
      forte.textContent = rotulo;
      const detalhe = document.createElement('span');
      detalhe.textContent = descricao;
      botao.append(forte, detalhe);
      grade.appendChild(botao);
    });
    const dica = document.createElement('p');
    dica.className = 'dica-vazio';
    dica.textContent = 'Click a suggestion to fill in the message box. In Settings you can adjust thinking and the response limit.';
    vazio.append(avatar, titulo, texto, grade, dica);
    return vazio;
  }

  /**
   * Scroll to the end of the chat and mark the user as following it.
   *
   * @return {void}
   * @llmdoc Instant scroll, so it does not fight the text that keeps arriving.
   */
  function rolarParaFim() {
    elementos.rolagem.scrollTop = elementos.rolagem.scrollHeight;
    estado.colado = true;
    elementos.irFim.hidden = true;
  }

  /**
   * Redraw every message of the active chat.
   *
   * @param {boolean} [forcarFim=false] Scroll to the end even if the user had scrolled up (another chat, new message).
   * @return {void}
   * @llmdoc Without `forcarFim` it only scrolls when the user was at the end. An empty chat shows the empty state.
   */
  function renderizarMensagens(forcarFim = false) {
    const conversa = obterConversaAtiva();
    const posicao = elementos.rolagem.scrollTop;
    elementos.mensagens.replaceChildren();
    if (!conversa.mensagens.length) {
      elementos.mensagens.appendChild(montarEstadoVazio());
      rolarParaFim();
      return;
    }
    conversa.mensagens.forEach(function (mensagem, indice) {
      const bloco = montarMensagem(mensagem, indice, conversa.mensagens.length);
      if (estado.gerando && indice === conversa.mensagens.length - 1) {
        bloco.hidden = true;
        elementos.mensagens.appendChild(elementos.progresso);
      }
      elementos.mensagens.appendChild(bloco);
    });
    if (forcarFim || estado.colado) {
      rolarParaFim();
    } else {
      elementos.rolagem.scrollTop = posicao;
    }
  }

  /**
   * Redraw list, settings and messages.
   *
   * @return {void}
   * @llmdoc Called when another chat opens, or after creating and deleting; the chat always opens at its end.
   */
  function renderizarTudo() {
    renderizarLista();
    renderizarParametros();
    renderizarMensagens(true);
  }

  /**
   * Copy a text to the clipboard and show the result on the button.
   *
   * @param {string} texto Text to copy.
   * @param {HTMLElement} botao Button that shows "Copied" (in its `span.rotulo`, when there is one).
   * @return {void}
   * @llmdoc Outside a secure context, where `navigator.clipboard` does not exist, it uses `execCommand('copy')`. A second
   *         click while the result is on screen restarts its time and still gives the original label back.
   */
  function copiarTexto(texto, botao) {
    const alvo = botao.querySelector('.rotulo') || botao;
    const avisar = function (resultado) {
      const emTela = avisosCopia.get(botao);
      const rotulo = emTela ? emTela.rotulo : alvo.textContent;
      if (emTela) clearTimeout(emTela.temporizador);
      alvo.textContent = resultado;
      avisosCopia.set(botao, { rotulo: rotulo, temporizador: setTimeout(function () {
        alvo.textContent = rotulo;
        avisosCopia.delete(botao);
      }, 1200) });
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(texto).then(
        function () { avisar('Copied'); },
        function () { avisar('Failed'); }
      );
      return;
    }
    const auxiliar = document.createElement('textarea');
    auxiliar.value = texto;
    auxiliar.style.position = 'fixed';
    auxiliar.style.opacity = '0';
    document.body.appendChild(auxiliar);
    auxiliar.select();
    const copiou = document.execCommand('copy');
    auxiliar.remove();
    avisar(copiou ? 'Copied' : 'Failed');
  }

  /**
   * Update the visible phase, before and while the answer arrives.
   * @param {string} texto Observed phase.
   * @param {number|null} [fracao=null] Fraction reported by the engine; null leaves the bar indeterminate.
   * @return {void}
   * @llmdoc The clock is the time since this tab sent the message; it says nothing about the prefill fraction.
   */
  function atualizarAndamento(texto, fracao = null) {
    if (!estado.envio) return;
    if (elementos.progressoRotulo.textContent !== texto) elementos.progressoRotulo.textContent = texto;
    elementos.progressoTempo.textContent = formatarDuracao(performance.now() - estado.envio.inicio);
    elementos.progressoTrilho.dataset.indeterminado = String(fracao === null);
    elementos.progressoBarra.style.width = fracao === null ? '' : `${Math.max(0, Math.min(1, fracao)) * 100}%`;
  }

  /**
   * Format a size in bytes (`B`, `KB` or `MB`).
   *
   * @param {number} bytes Number of bytes.
   * @return {string} Formatted text.
   * @llmdoc Used by the pending attachments and by the sent messages.
   */
  function formatarTamanhoBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return '';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return formatarNumero(bytes / 1024, 1) + ' KB';
    return formatarNumero(bytes / (1024 * 1024), 1) + ' MB';
  }

  /**
   * Show or hide the attachment notice above the composer.
   *
   * @param {string} mensagem Text; an empty string hides the notice.
   * @return {void}
   * @llmdoc The user can close it with the × button.
   */
  function mostrarErroAnexo(mensagem) {
    elementos.erroAnexo.replaceChildren();
    if (!mensagem) {
      elementos.erroAnexo.hidden = true;
      return;
    }
    const texto = document.createElement('span');
    texto.textContent = mensagem;
    const fechar = document.createElement('button');
    fechar.type = 'button';
    fechar.setAttribute('aria-label', 'Close attachment notice');
    fechar.textContent = '×';
    fechar.addEventListener('click', function () { mostrarErroAnexo(''); });
    elementos.erroAnexo.append(texto, fechar);
    elementos.erroAnexo.hidden = false;
  }

  /**
   * Classify a `File` as visual media (`imagem` or `video`), or `null` for documents.
   *
   * @param {File} arquivo File that was chosen, dropped or pasted.
   * @return {{categoria: string, mime: string, extensao: string, nome: string}|null} Data of the media, or `null`.
   * @llmdoc Only recognizes the type; `suportaMidia` tells whether the engine reads it. Normalizes `image/jpg` to
   *         `image/jpeg` and names a pasted image that has no name.
   */
  function classificarArquivoMidia(arquivo) {
    const tipoRaw = String(arquivo.type || '').trim().toLowerCase();
    const nomeOriginal = String(arquivo.name || '').trim();
    const ext = nomeOriginal.includes('.') ? '.' + nomeOriginal.split('.').pop().toLowerCase() : '';
    if (Object.prototype.hasOwnProperty.call(MIMES_IMAGEM, tipoRaw)) {
      const mime = tipoRaw === 'image/jpg' ? 'image/jpeg' : tipoRaw;
      const extFinal = ext || MIMES_IMAGEM[tipoRaw];
      return {
        categoria: 'imagem',
        mime: mime,
        extensao: extFinal,
        nome: nomeOriginal || ('pasted-image' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(EXTS_IMAGEM, ext)) {
      return {
        categoria: 'imagem',
        mime: EXTS_IMAGEM[ext],
        extensao: ext,
        nome: nomeOriginal || ('image' + ext)
      };
    }
    if (Object.prototype.hasOwnProperty.call(MIMES_VIDEO, tipoRaw)) {
      const extFinal = ext || MIMES_VIDEO[tipoRaw];
      return {
        categoria: 'video',
        mime: tipoRaw,
        extensao: extFinal,
        nome: nomeOriginal || ('video' + extFinal)
      };
    }
    if (Object.prototype.hasOwnProperty.call(EXTS_VIDEO, ext)) {
      return {
        categoria: 'video',
        mime: EXTS_VIDEO[ext],
        extensao: ext,
        nome: nomeOriginal || ('video' + ext)
      };
    }
    return null;
  }

  /**
   * Return the short type label of an attachment.
   *
   * @param {Object} anexo Attachment.
   * @return {string} `IMG`, `VIDEO`, `PDF`, the language or the extension.
   * @llmdoc Shared by the pending attachments and by the messages.
   */
  function rotularTipoAnexo(anexo) {
    if (anexo.categoria === 'imagem') return 'IMG';
    if (anexo.categoria === 'video') return 'VIDEO';
    if (anexo.categoria === 'pdf' || anexo.categoria === 'pdf_visual') return 'PDF';
    return anexo.linguagem || anexo.extensao?.replace(/^\./, '') || 'FILE';
  }

  /**
   * Sum up the data of an attachment for its chip.
   *
   * @param {Object} anexo Attachment, returned by the server or read in the browser.
   * @return {string} For example `4 pages · 6,240 chars`, `scanned PDF · 1.2 MB` or `12.4 KB`.
   * @llmdoc Keeps the chips compact and still shows the approximate size sent to the context.
   */
  function resumirMetaAnexo(anexo) {
    const partes = [];
    if (anexo.categoria === 'pdf_visual') {
      partes.push('scanned PDF');
    } else if (anexo.categoria === 'pdf' && Number.isFinite(anexo.paginas)) {
      partes.push(anexo.paginas + (anexo.paginas === 1 ? ' page' : ' pages'));
    }
    if (Number.isFinite(anexo.caracteres)) {
      partes.push(formatarNumero(anexo.caracteres, 0) + ' chars');
    } else if (Number.isFinite(anexo.tamanho_bytes)) {
      partes.push(formatarTamanhoBytes(anexo.tamanho_bytes));
    }
    return partes.join(' · ');
  }

  /**
   * Build the attachment cards inside the bubble of the user.
   *
   * @param {Array<Object>} anexos Attachments saved in the message.
   * @return {HTMLElement} `.anexos-mensagem` container.
   * @llmdoc Images and videos show a preview; text attachments stay collapsed in a `<details>`. Media compacted by
   *         `salvarConversas` shows a note in place of the preview.
   */
  function montarAnexosMensagem(anexos) {
    const lista = document.createElement('div');
    lista.className = 'anexos-mensagem';
    anexos.forEach(function (anexo) {
      if (anexo.categoria === 'imagem' || anexo.categoria === 'video' || anexo.categoria === 'pdf_visual') {
        const cartao = document.createElement('div');
        cartao.className = 'anexo-midia-msg';
        if (anexo.categoria === 'imagem') {
          if (anexo.data_url) {
            const img = document.createElement('img');
            img.className = 'anexo-miniatura-msg';
            img.src = anexo.data_url;
            img.alt = anexo.nome || 'Attached image';
            cartao.appendChild(img);
          } else {
            const aviso = document.createElement('span');
            aviso.className = 'anexo-midia-compactado';
            aviso.textContent = 'Image preview cleared from local storage';
            cartao.appendChild(aviso);
          }
        } else if (anexo.categoria === 'video') {
          if (anexo.data_url) {
            const vid = document.createElement('video');
            vid.className = 'anexo-miniatura-msg';
            vid.src = anexo.data_url;
            vid.controls = true;
            vid.muted = true;
            vid.playsInline = true;
            vid.preload = 'metadata';
            cartao.appendChild(vid);
          } else {
            const aviso = document.createElement('span');
            aviso.className = 'anexo-midia-compactado';
            aviso.textContent = 'Video preview cleared from local storage';
            cartao.appendChild(aviso);
          }
        }
        const legenda = document.createElement('div');
        legenda.className = 'anexo-midia-legenda';
        const selo = document.createElement('span');
        selo.className = 'chip-anexo-tipo';
        selo.textContent = rotularTipoAnexo(anexo);
        const nome = document.createElement('span');
        nome.className = 'chip-anexo-nome';
        nome.textContent = anexo.nome;
        const meta = document.createElement('span');
        meta.className = 'chip-anexo-meta';
        meta.textContent = resumirMetaAnexo(anexo);
        legenda.append(selo, nome, meta);
        cartao.appendChild(legenda);
        lista.appendChild(cartao);
        return;
      }
      const detalhe = document.createElement('details');
      detalhe.className = 'anexo-item-msg';
      const resumo = document.createElement('summary');
      const selo = document.createElement('span');
      selo.className = 'chip-anexo-tipo';
      selo.textContent = rotularTipoAnexo(anexo);
      const nome = document.createElement('span');
      nome.className = 'chip-anexo-nome';
      nome.textContent = anexo.nome;
      const meta = document.createElement('span');
      meta.className = 'chip-anexo-meta';
      meta.textContent = resumirMetaAnexo(anexo);
      resumo.append(selo, nome, meta);
      if (anexo.truncado) {
        const aviso = document.createElement('span');
        aviso.className = 'chip-anexo-aviso';
        aviso.textContent = 'truncated';
        resumo.appendChild(aviso);
      }
      const previa = document.createElement('pre');
      previa.className = 'anexo-previa';
      previa.textContent = anexo.texto || '';
      detalhe.append(resumo, previa);
      lista.appendChild(detalhe);
    });
    return lista;
  }

  /**
   * Redraw the chips of the pending attachments above the composer.
   *
   * @return {void}
   * @llmdoc Also updates the send button.
   */
  function renderizarAnexosPendentes() {
    elementos.listaAnexos.replaceChildren();
    if (!estado.anexosPendentes.length) {
      elementos.listaAnexos.hidden = true;
      atualizarCompositor();
      return;
    }
    estado.anexosPendentes.forEach(function (anexo) {
      const chip = document.createElement('div');
      chip.className = 'chip-anexo' + (anexo.carregando ? ' carregando' : '');
      chip.dataset.categoria = anexo.categoria || 'texto';
      if (anexo.categoria === 'imagem' && anexo.data_url) {
        const thumb = document.createElement('img');
        thumb.className = 'chip-anexo-miniatura';
        thumb.src = anexo.data_url;
        thumb.alt = anexo.nome;
        chip.appendChild(thumb);
      } else if (anexo.categoria === 'video' && anexo.data_url) {
        const thumbVid = document.createElement('video');
        thumbVid.className = 'chip-anexo-miniatura';
        thumbVid.src = anexo.data_url;
        thumbVid.muted = true;
        thumbVid.playsInline = true;
        thumbVid.preload = 'metadata';
        chip.appendChild(thumbVid);
      }
      const tipo = document.createElement('span');
      tipo.className = 'chip-anexo-tipo';
      tipo.textContent = rotularTipoAnexo(anexo);
      const nome = document.createElement('span');
      nome.className = 'chip-anexo-nome';
      nome.textContent = anexo.nome;
      nome.title = anexo.nome;
      const meta = document.createElement('span');
      meta.className = 'chip-anexo-meta';
      const rotuloCarregando = (anexo.categoria === 'imagem' || anexo.categoria === 'video') ? 'Reading…' : 'Extracting…';
      meta.textContent = anexo.carregando ? rotuloCarregando : resumirMetaAnexo(anexo);
      chip.append(tipo, nome, meta);
      if (anexo.truncado) {
        const aviso = document.createElement('span');
        aviso.className = 'chip-anexo-aviso';
        aviso.title = 'Text truncated at the server limit (' + formatarNumero(anexo.caracteres_originais, 0) + ' original characters)';
        aviso.textContent = 'truncated';
        chip.appendChild(aviso);
      }
      const remover = document.createElement('button');
      remover.type = 'button';
      remover.className = 'chip-anexo-remover';
      remover.title = 'Remove attachment';
      remover.setAttribute('aria-label', 'Remove ' + anexo.nome);
      remover.textContent = '×';
      remover.addEventListener('click', function () {
        estado.anexosPendentes = estado.anexosPendentes.filter(function (item) { return item.id !== anexo.id; });
        renderizarAnexosPendentes();
      });
      chip.appendChild(remover);
      elementos.listaAnexos.appendChild(chip);
    });
    elementos.listaAnexos.hidden = false;
    atualizarCompositor();
  }

  /**
   * Read a `File` as a data URI (`data:<mime>;base64,...`).
   *
   * @param {File} arquivo File that was chosen, dropped or pasted.
   * @param {string} [mimeForcado] MIME type that replaces the one of the browser, which is sometimes generic.
   * @return {Promise<string>} Data URI, good for the preview and for the API.
   * @throws {Error} When the browser cannot read the file.
   * @llmdoc `FileReader` handles large binary files without overflowing the stack.
   */
  function lerArquivoDataURL(arquivo, mimeForcado) {
    return new Promise(function (resolver, rejeitar) {
      const leitor = new FileReader();
      leitor.onload = function () {
        let bruto = String(leitor.result || '');
        if (mimeForcado) {
          const virgula = bruto.indexOf(',');
          if (virgula >= 0) {
            bruto = 'data:' + mimeForcado + ';base64,' + bruto.slice(virgula + 1);
          }
        }
        resolver(bruto);
      };
      leitor.onerror = function () { rejeitar(new Error('Failed to read ' + (arquivo.name || 'file'))); };
      leitor.readAsDataURL(arquivo);
    });
  }

  /**
   * Read a `File` as plain base64, without the `data:` prefix.
   *
   * @param {File} arquivo File that was chosen or dropped.
   * @return {Promise<string>} Base64 content.
   * @throws {Error} When the browser cannot read the file.
   * @llmdoc Format of the body of `POST /api/anexos/extrair`.
   */
  async function lerArquivoBase64(arquivo) {
    const bruto = await lerArquivoDataURL(arquivo);
    const virgula = bruto.indexOf(',');
    return virgula >= 0 ? bruto.slice(virgula + 1) : bruto;
  }

  /**
   * Convert the answer of `POST /api/anexos/extrair` to the internal format of an attachment.
   *
   * @param {Object} dados JSON body (`name`, `category`, `extension`, `language`, `size_bytes`, `pages`, `characters`,
   *        `original_characters`, `truncated`, `estimated_tokens`, `extractor`, `text`).
   * @return {Object} The fields that came in the answer, under the internal keys (`nome`, `categoria`, ...).
   * @llmdoc The saved messages use the internal keys and categories (`codigo`, `texto`, `pdf`), so renaming them would make
   *         the history unreadable. A field missing in the answer does not overwrite the local one.
   */
  function converterAnexoExtraido(dados) {
    const categoriasInternas = { code: 'codigo', text: 'texto' };
    const equivalencias = {
      name: 'nome',
      category: 'categoria',
      extension: 'extensao',
      language: 'linguagem',
      size_bytes: 'tamanho_bytes',
      pages: 'paginas',
      characters: 'caracteres',
      original_characters: 'caracteres_originais',
      truncated: 'truncado',
      estimated_tokens: 'tokens_estimados',
      extractor: 'extrator',
      text: 'texto'
    };
    const convertido = {};
    Object.keys(equivalencias).forEach(function (chave) {
      if (dados && dados[chave] !== undefined) convertido[equivalencias[chave]] = dados[chave];
    });
    if (Object.prototype.hasOwnProperty.call(categoriasInternas, convertido.categoria)) {
      convertido.categoria = categoriasInternas[convertido.categoria];
    }
    return convertido;
  }

  /**
   * Process the files that were chosen, dropped or pasted.
   *
   * @param {FileList|Array<File>} listaArquivos Files.
   * @return {Promise<void>} Resolves when every file has been processed.
   * @llmdoc Images and videos are read in the browser; the others go to `POST /api/anexos/extrair`. A PDF without extractable
   *         text (422) becomes `pdf_visual`, sent inline. Each of these three needs its type in `capabilities.media`;
   *         otherwise the file is refused with the reason.
   */
  async function anexarArquivos(listaArquivos) {
    const arquivos = Array.from(listaArquivos || []).filter(Boolean);
    if (!arquivos.length || estado.gerando) return;
    mostrarErroAnexo('');
    const erros = [];
    for (const arquivo of arquivos) {
      const midia = classificarArquivoMidia(arquivo);
      if (midia) {
        if (!suportaMidia(midia.categoria)) {
          erros.push(midia.nome + ': the loaded model does not read ' + NOMES_MIDIA[MIDIA_DA_CATEGORIA[midia.categoria]] + '.');
          continue;
        }
        if (arquivo.size > LIMITE_MIDIA_BYTES) {
          erros.push(midia.nome + ': exceeds the 24 MiB media limit.');
          continue;
        }
        if (totalBytesMidiaPendente() + arquivo.size > LIMITE_MIDIA_TOTAL_BYTES) {
          erros.push(midia.nome + ': exceeds the 42 MiB total media limit.');
          continue;
        }
        const idMidia = gerarId();
        const itemMidia = {
          id: idMidia,
          nome: midia.nome,
          categoria: midia.categoria,
          mime: midia.mime,
          extensao: midia.extensao,
          tamanho_bytes: arquivo.size,
          data_url: '',
          carregando: true
        };
        estado.anexosPendentes.push(itemMidia);
        renderizarAnexosPendentes();
        try {
          const dataUrl = await lerArquivoDataURL(arquivo, midia.mime);
          const alvoMidia = estado.anexosPendentes.find(function (a) { return a.id === idMidia; });
          if (alvoMidia) {
            alvoMidia.data_url = dataUrl;
            alvoMidia.carregando = false;
          }
        } catch (erro) {
          estado.anexosPendentes = estado.anexosPendentes.filter(function (a) { return a.id !== idMidia; });
          erros.push(midia.nome + ': ' + (erro.message || 'failed to read media'));
        }
        renderizarAnexosPendentes();
        continue;
      }

      if (arquivo.size > LIMITE_ANEXO_BYTES) {
        erros.push(arquivo.name + ': exceeds the 25 MiB limit.');
        continue;
      }
      const id = gerarId();
      const ehPdf = arquivo.name.toLowerCase().endsWith('.pdf') || arquivo.type === 'application/pdf';
      const item = {
        id: id,
        nome: arquivo.name,
        categoria: ehPdf ? 'pdf' : 'texto',
        extensao: arquivo.name.includes('.') ? '.' + arquivo.name.split('.').pop().toLowerCase() : '',
        tamanho_bytes: arquivo.size,
        carregando: true
      };
      estado.anexosPendentes.push(item);
      renderizarAnexosPendentes();
      try {
        const conteudoBase64 = await lerArquivoBase64(arquivo);
        const resposta = await window.SessaoApp.buscar('/api/anexos/extrair', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            nome: arquivo.name,
            tipo_mime: arquivo.type || '',
            conteudo_base64: conteudoBase64
          })
        });
        const dados = await resposta.json().catch(function () { return {}; });
        if (!resposta.ok) {
          const mensagemErro = String(dados.error || '');
          const pdfEscaneado = ehPdf && resposta.status === 422 &&
            mensagemErro.toLowerCase().includes('without extractable text');
          if (pdfEscaneado && !suportaMidia('pdf_visual')) {
            throw new Error('scanned PDF without extractable text; the loaded model does not read scanned PDF files');
          }
          if (pdfEscaneado) {
            if (arquivo.size > LIMITE_MIDIA_BYTES) {
              throw new Error('scanned PDF exceeds the 24 MiB visual limit');
            }
            if (totalBytesMidiaPendente() + arquivo.size > LIMITE_MIDIA_TOTAL_BYTES) {
              throw new Error('total media exceeds the 42 MiB request limit');
            }
            const alvoPdf = estado.anexosPendentes.find(function (a) { return a.id === id; });
            if (alvoPdf) {
              Object.assign(alvoPdf, {
                categoria: 'pdf_visual',
                mime: 'application/pdf',
                data_url: 'data:application/pdf;base64,' + conteudoBase64,
                carregando: false
              });
            }
          } else {
            throw new Error(mensagemErro || ('HTTP ' + resposta.status));
          }
        } else {
          const alvo = estado.anexosPendentes.find(function (a) { return a.id === id; });
          if (alvo) {
            Object.assign(alvo, converterAnexoExtraido(dados), { carregando: false });
          }
        }
      } catch (erro) {
        estado.anexosPendentes = estado.anexosPendentes.filter(function (a) { return a.id !== id; });
        erros.push(arquivo.name + ': ' + (erro.message || 'extraction failed'));
      }
      renderizarAnexosPendentes();
    }
    if (erros.length) {
      mostrarErroAnexo(erros.join(' · '));
    }
  }

  /**
   * Format an extracted attachment as a block of the prompt.
   *
   * @param {Object} anexo Attachment with its extracted text.
   * @return {string} Block with a header and a safe fence.
   * @llmdoc The fence is longer than any run of backticks in the content.
   */
  function formatarAnexoParaPrompt(anexo) {
    const texto = String(anexo.texto || '');
    const crases = texto.match(/`{3,}/g) || [];
    const tamanhoCerca = crases.reduce(function (m, s) { return Math.max(m, s.length + 1); }, 3);
    const cerca = '`'.repeat(tamanhoCerca);
    const detalhes = [];
    if (anexo.categoria === 'pdf') {
      detalhes.push('PDF');
      if (Number.isFinite(anexo.paginas)) detalhes.push(anexo.paginas + (anexo.paginas === 1 ? ' page' : ' pages'));
    } else if (anexo.linguagem) {
      detalhes.push(anexo.linguagem);
    } else {
      detalhes.push('text');
    }
    if (Number.isFinite(anexo.caracteres)) detalhes.push(anexo.caracteres + ' characters');
    if (anexo.truncado) detalhes.push('truncated');
    const lang = anexo.linguagem && anexo.linguagem !== 'text' ? anexo.linguagem : '';
    return `[Attachment: ${anexo.nome} (${detalhes.join(', ')})]\n${cerca}${lang}\n${texto}\n${cerca}`;
  }

  /**
   * Tell whether an attachment is visual media, sent inline as base64.
   *
   * @param {Object} anexo Attachment.
   * @return {boolean} True for `imagem`, `video` and `pdf_visual`.
   * @llmdoc Single classification for the size budget of `anexarArquivos` and `montarMensagensAPI`.
   */
  function ehAnexoVisual(anexo) {
    return Boolean(anexo && (anexo.categoria === 'imagem' || anexo.categoria === 'video' || anexo.categoria === 'pdf_visual'));
  }

  /**
   * Tell whether an attachment still has content the loaded engine can receive.
   *
   * @param {Object} anexo Attachment of a saved message.
   * @return {boolean} False for media whose data left the storage, or of a type the engine does not read.
   * @llmdoc Media that fails here goes to the engine only as a text note. A text attachment always goes.
   */
  function temConteudoParaMotor(anexo) {
    return !ehAnexoVisual(anexo) || (Boolean(anexo.data_url) && suportaMidia(anexo.categoria));
  }

  /**
   * Estimate the decoded size of a visual attachment.
   *
   * @param {Object} anexo Visual attachment.
   * @return {number} Bytes.
   * @llmdoc Measured on the base64 when it is there, which is the real cost in the request body; otherwise `tamanho_bytes`.
   */
  function estimarBytesMidia(anexo) {
    if (!anexo) return 0;
    if (typeof anexo.data_url === 'string' && anexo.data_url) {
      const idx = anexo.data_url.indexOf(',');
      const b64 = idx >= 0 ? anexo.data_url.slice(idx + 1) : anexo.data_url;
      const padding = b64.endsWith('==') ? 2 : (b64.endsWith('=') ? 1 : 0);
      return Math.max(0, Math.floor((b64.length * 3) / 4) - padding);
    }
    return Number.isFinite(anexo.tamanho_bytes) && anexo.tamanho_bytes > 0 ? anexo.tamanho_bytes : 0;
  }

  /**
   * Add the bytes of the visual media pending in the composer.
   *
   * @return {number} Decoded bytes.
   * @llmdoc Lets the page refuse a file before sending a message above `LIMITE_MIDIA_TOTAL_BYTES`.
   */
  function totalBytesMidiaPendente() {
    return estado.anexosPendentes.reduce(function (acc, anexo) {
      return ehAnexoVisual(anexo) ? acc + estimarBytesMidia(anexo) : acc;
    }, 0);
  }

  /**
   * Return the text that stands for a media item left out of the request.
   *
   * @param {Object} anexo Visual attachment whose content is not sent this time.
   * @return {string} `[Previously attached image: <name>]`, or the same for a video or a PDF.
   * @llmdoc Keeps old turns from blocking the chat with a 400 or 413, and still tells the model there was something there.
   */
  function resumoMidiaOmitida(anexo) {
    const rotulo = anexo.categoria === 'imagem'
      ? 'image'
      : anexo.categoria === 'video'
        ? 'video'
        : anexo.categoria === 'pdf_visual'
          ? 'PDF'
          : 'media';
    return '[Previously attached ' + rotulo + ': ' + (anexo.nome || rotulo) + ']';
  }

  /**
   * Join attachments and typed text in the content sent to the API.
   *
   * @param {Object} mensagem Saved message.
   * @param {Set<Object>|null} [midiasPermitidas] Visual attachments that fit the budget and that the engine reads.
   * @return {string|Array<Object>} Text, or the list of OpenAI parts (`image_url`, `video_url`, `file`, `text`) when there
   *         is visual media to send.
   * @llmdoc Without media the content stays a plain string, the form every engine accepts.
   */
  function montarConteudoUsuarioAPI(mensagem, midiasPermitidas) {
    if (!Array.isArray(mensagem.anexos) || !mensagem.anexos.length) {
      return mensagem.conteudo;
    }
    const partesMidia = [];
    const blocosTexto = [];
    mensagem.anexos.forEach(function (anexo) {
      const permitido = !midiasPermitidas || midiasPermitidas.has(anexo);
      if (anexo.categoria === 'imagem' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'image_url', image_url: { url: anexo.data_url } });
      } else if (anexo.categoria === 'video' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'video_url', video_url: { url: anexo.data_url } });
      } else if (anexo.categoria === 'pdf_visual' && anexo.data_url && permitido) {
        partesMidia.push({ type: 'file', file: { filename: anexo.nome, file_data: anexo.data_url } });
      } else if (ehAnexoVisual(anexo)) {
        blocosTexto.push(resumoMidiaOmitida(anexo));
      } else {
        blocosTexto.push(formatarAnexoParaPrompt(anexo));
      }
    });
    const textoUsuario = (mensagem.conteudo || '').trim();
    if (textoUsuario) {
      blocosTexto.push(textoUsuario);
    }
    if (!partesMidia.length) {
      return blocosTexto.join('\n\n');
    }
    const textoFinal = blocosTexto.join('\n\n');
    if (textoFinal) {
      partesMidia.push({ type: 'text', text: textoFinal });
    }
    return partesMidia;
  }

  /**
   * Fit the height of the composer to the text and enable the send button when there is text or a ready attachment.
   *
   * @return {void}
   * @llmdoc The maximum height comes from the CSS. Sending is blocked while an attachment is being read.
   */
  function atualizarCompositor() {
    const entrada = elementos.entrada;
    entrada.style.height = 'auto';
    entrada.style.height = entrada.scrollHeight + 'px';
    const carregandoAnexo = estado.anexosPendentes.some(function (a) { return a.carregando; });
    const temAnexoPronto = estado.anexosPendentes.some(function (a) { return !a.carregando; });
    const bloqueado = estado.gerando || Boolean(estado.trocandoModelo);
    elementos.enviar.disabled = bloqueado || carregandoAnexo || (!entrada.value.trim() && !temAnexoPronto);
    elementos.botaoAnexar.disabled = bloqueado;
    atualizarSeletorModeloEstado();
  }

  /**
   * Turn the generation mode of the page on or off.
   *
   * @param {boolean} ativo True during the generation.
   * @return {void}
   * @llmdoc Swaps Send and Stop, changes the hint, locks the chat list and reads `/api/estado` more often.
   */
  function definirGerando(ativo) {
    estado.gerando = ativo;
    renderizarLista();
    elementos.enviar.hidden = ativo;
    elementos.parar.hidden = !ativo;
    elementos.nova.disabled = ativo;
    elementos.progresso.hidden = !ativo;
    document.body.classList.toggle('gerando', ativo);
    elementos.atalhoTeclado.innerHTML = ativo ? 'Generating… <kbd>Esc</kbd> to stop' : textoAtalhos();
    if (!ativo) estado.envio = null;
    atualizarCompositor();
    agendarConsultaEstado(0);
  }

  /**
   * Build the message list in the OpenAI format.
   *
   * @param {Object} conversa Active chat.
   * @return {Array<Object>} Messages `{role, content}`, with the system instruction first when there is one.
   * @llmdoc Error messages and the thinking of previous answers are left out. Media is chosen from the newest to the oldest:
   *         the last message of the user may use the whole request limit, and the history only what is left of
   *         `ORCAMENTO_MIDIA_HISTORICO_BYTES`. Media the loaded engine does not read goes as a text note.
   */
  function montarMensagensAPI(conversa) {
    const lista = [];
    if (conversa.sistema.trim()) {
      lista.push({ role: 'system', content: conversa.sistema });
    }
    const validas = conversa.mensagens.filter(function (mensagem) { return !mensagem.erro; });
    const midiasPermitidas = new Set();
    let ultimoUsuarioIdx = -1;
    for (let i = validas.length - 1; i >= 0; i -= 1) {
      if (validas[i].papel === 'user') {
        ultimoUsuarioIdx = i;
        break;
      }
    }
    let bytesAcumulados = 0;
    for (let i = validas.length - 1; i >= 0; i -= 1) {
      const mensagem = validas[i];
      if (mensagem.papel !== 'user' || !Array.isArray(mensagem.anexos) || !mensagem.anexos.length) {
        continue;
      }
      const teto = i === ultimoUsuarioIdx ? LIMITE_MIDIA_TOTAL_BYTES : ORCAMENTO_MIDIA_HISTORICO_BYTES;
      for (let j = mensagem.anexos.length - 1; j >= 0; j -= 1) {
        const anexo = mensagem.anexos[j];
        if (!ehAnexoVisual(anexo) || !temConteudoParaMotor(anexo)) continue;
        const tamanho = estimarBytesMidia(anexo);
        if (bytesAcumulados + tamanho <= teto) {
          midiasPermitidas.add(anexo);
          bytesAcumulados += tamanho;
        }
      }
    }
    validas.forEach(function (mensagem) {
      const conteudo = mensagem.papel === 'user'
        ? montarConteudoUsuarioAPI(mensagem, midiasPermitidas)
        : mensagem.conteudo;
      lista.push({ role: mensagem.papel, content: conteudo });
    });
    return lista;
  }

  /**
   * Interpret an SSE block and update the accumulator of the answer.
   *
   * @param {string} bloco Whole SSE block, without the final empty line.
   * @param {Object} acumulador State of the answer in progress.
   * @return {boolean} True when `[DONE]` arrived.
   * @throws {Error} When the server sends an `error` object in the stream.
   * @llmdoc Reads `delta.content`, `delta.reasoning_content`, `finish_reason`, `usage` and, when the server sends them, the
   *         engine metrics in the extension of the brand (`<extension key>.metrics`).
   */
  function interpretarBlocoSSE(bloco, acumulador) {
    const dados = bloco.split('\n')
      .filter(function (linha) { return linha.indexOf('data:') === 0; })
      .map(function (linha) { return linha.slice(5).replace(/^ /, ''); })
      .join('\n');
    if (!dados) {
      return false;
    }
    if (dados.trim() === '[DONE]') {
      return true;
    }
    const pedaco = JSON.parse(dados);
    if (typeof pedaco.id === 'string') acumulador.id = pedaco.id;
    if (pedaco.error) {
      throw new Error(pedaco.error.message || JSON.stringify(pedaco.error));
    }
    const escolha = pedaco.choices && pedaco.choices[0];
    if (escolha) {
      const delta = escolha.delta || {};
      if ((delta.content || delta.reasoning_content) && acumulador.primeiroTrecho === null) {
        acumulador.primeiroTrecho = performance.now();
      }
      if (delta.reasoning_content) {
        acumulador.raciocinio += delta.reasoning_content;
      }
      if (delta.content) {
        acumulador.texto += delta.content;
      }
      if (escolha.finish_reason) {
        acumulador.motivo = escolha.finish_reason;
      }
    }
    if (pedaco.usage) {
      acumulador.uso = pedaco.usage;
    }
    const metricasMotor = pedaco[MARCA.chaveExtensao] && pedaco[MARCA.chaveExtensao].metrics;
    if (metricasMotor) {
      acumulador.metricasMotor = metricasMotor;
    }
    return false;
  }

  /**
   * Join the metrics of an answer from `usage`, the engine metrics and the local clock.
   *
   * @param {Object} acumulador Final state of the answer.
   * @return {Object} `{tokens_prompt, tokens_reaproveitados, tokens_saida, decode_tok_s, ttft_ms, duracao_ms, ...}`.
   * @llmdoc The rates come from the engine; the browser clock only measures what was shown and the total duration. The result
   *         keeps the internal keys because it is saved in the history.
   */
  function consolidarMetricas(acumulador) {
    const uso = acumulador.uso || {};
    const motor = acumulador.metricasMotor || {};
    const fim = acumulador.fim;
    const detalhes = uso.prompt_tokens_details || {};
    const tokensSaida = uso.completion_tokens;
    const metricas = {
      tokens_prompt: uso.prompt_tokens,
      tokens_reaproveitados: detalhes.cached_tokens !== undefined ? detalhes.cached_tokens : motor.reused_tokens,
      tokens_saida: tokensSaida,
      medicao_separada: true,
      cache_prefixo_disponivel: estado.cachePrefixo,
      prefill_tok_s: motor.prefill_tok_s ?? null,
      decode_tok_s: motor.decode_tok_s ?? null,
      preparo_ms: motor.setup_ms ?? null,
      ttft_ms: motor.ttft_ms ?? null,
      ttft_com_preparo_ms: motor.ttft_with_setup_ms ?? null,
      primeiro_trecho_ms: acumulador.primeiroTrecho === null ? null : acumulador.primeiroTrecho - acumulador.inicio,
      primeira_resposta_ms: acumulador.primeiraResposta === null ? null : acumulador.primeiraResposta - acumulador.inicio,
      duracao_ms: fim - acumulador.inicio,
      motivo: acumulador.interrompida ? 'interrompida' : acumulador.motivo
    };
    if (motor.mtp_acceptance !== undefined) {
      metricas.mtp_aceitacao = motor.mtp_acceptance;
    }
    return metricas;
  }

  /**
   * Build the request of a chat.
   *
   * @param {Object} conversa Chat to send.
   * @return {Object} OpenAI body, without the fields the user left at the server default.
   * @llmdoc `max_tokens` is left out when the limit is blank and `temperature` when the user did not change it. "Off" sends
   *         only `enable_thinking=false`; an effort also turns thinking on explicitly.
   */
  function montarPedidoAPI(conversa) {
    const corpoPedido = {
      messages: montarMensagensAPI(conversa),
      stream: true,
      stream_options: { include_usage: true }
    };
    if (estado.modeloNome) {
      corpoPedido.model = estado.modeloNome;
    }
    if (conversa.temperatura_personalizada) {
      corpoPedido.temperature = conversa.temperatura;
    }
    const limite = limiteSaidaEfetivo(conversa);
    if (limite !== null) {
      corpoPedido.max_tokens = limite;
    }
    if (conversa.parar.length) {
      corpoPedido.stop = conversa.parar;
    }
    const modo = modoRaciocinioEfetivo(conversa);
    if (modo === 'desligado') {
      corpoPedido.enable_thinking = false;
    } else if (modo) {
      corpoPedido.enable_thinking = true;
      corpoPedido.reasoning_effort = modo;
    }
    return corpoPedido;
  }

  /**
   * Open the stream of the answer: the real request, or the simulated reader in demo mode.
   *
   * @param {Object} corpoPedido Body built by `montarPedidoAPI`.
   * @param {AbortSignal} sinal Signal of the generation.
   * @return {Promise<{read: Function}>} Reader with the contract of `ReadableStreamDefaultReader`.
   * @throws {Error} When the server answers with an error status ("HTTP <status>: <detail>").
   * @llmdoc The only place that calls the generation route; the demo mode never reaches it.
   */
  async function abrirFluxoResposta(corpoPedido, sinal) {
    if (estado.demo) {
      return criarLeitorDemo(sinal, corpoPedido);
    }
    const resposta = await window.SessaoApp.buscar('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
      body: JSON.stringify(corpoPedido),
      signal: sinal
    });
    if (!resposta.ok) {
      const textoErro = await resposta.text();
      let detalhe = textoErro;
      try {
        const json = JSON.parse(textoErro);
        detalhe = (json.error && json.error.message) || textoErro;
      } catch (ignorado) {
        detalhe = textoErro;
      }
      throw new Error('HTTP ' + resposta.status + ': ' + detalhe);
    }
    return resposta.body.getReader();
  }

  /**
   * Ask the model for an answer to the active chat and show it as it arrives.
   *
   * @return {Promise<void>} Resolves when the answer ends, is stopped or fails.
   * @llmdoc The message of the assistant is only saved at the end; stopping keeps the partial text, marked as stopped. A
   *         stream that ends without `[DONE]` or `finish_reason` was cut: the partial text stays, followed by an error. The
   *         page follows the text only while `estado.colado` (user at the end of the chat).
   */
  async function pedirResposta() {
    const conversa = obterConversaAtiva();
    lerParametros();
    const corpoPedido = montarPedidoAPI(conversa);
    const mensagem = { papel: 'assistant', conteudo: '', raciocinio: '' };
    const acumulador = {
      texto: '', raciocinio: '', motivo: null, uso: null, metricasMotor: null, id: null,
      inicio: performance.now(), primeiroTrecho: null, primeiraResposta: null, fim: null, interrompida: false
    };
    estado.envio = acumulador;
    estado.editandoIndice = -1;
    conversa.mensagens.push(mensagem);
    definirGerando(true);
    atualizarAndamento('Sending to the server…');
    renderizarMensagens(true);
    const blocoMensagem = elementos.mensagens.lastElementChild;
    blocoMensagem.classList.add('em-curso');
    const corpoVisual = blocoMensagem.querySelector('.corpo');

    let quadroPendente = false;
    const atualizarVisual = function () {
      quadroPendente = false;
      if (estado.envio !== acumulador) return;
      const partes = { resposta: acumulador.texto, raciocinio: acumulador.raciocinio };
      const temResposta = Boolean(partes.resposta.trim());
      blocoMensagem.hidden = !temResposta && !partes.raciocinio.trim();
      elementos.progresso.hidden = temResposta;
      renderizarPartesResposta(corpoVisual, partes, true);
      if (temResposta && acumulador.primeiraResposta === null) {
        acumulador.primeiraResposta = performance.now();
        atualizarAndamento('Receiving the response…');
      } else if (acumulador.primeiraResposta === null && acumulador.primeiroTrecho !== null) {
        atualizarAndamento('Generating · waiting for the final answer…');
      }
      if (estado.colado) {
        rolarParaFim();
      }
    };

    estado.controlador = new AbortController();
    try {
      const leitor = await abrirFluxoResposta(corpoPedido, estado.controlador.signal);
      const decodificador = new TextDecoder();
      let buffer = '';
      let terminou = false;
      while (!terminou) {
        const lido = await leitor.read();
        if (lido.done) {
          break;
        }
        buffer += decodificador.decode(lido.value, { stream: true }).replace(/\r\n?/g, '\n');
        let separador = buffer.indexOf('\n\n');
        while (separador !== -1) {
          const bloco = buffer.slice(0, separador);
          buffer = buffer.slice(separador + 2);
          if (interpretarBlocoSSE(bloco, acumulador)) {
            terminou = true;
            break;
          }
          separador = buffer.indexOf('\n\n');
        }
        if (acumulador.primeiraResposta === null && acumulador.texto.trim()) {
          atualizarVisual();
        } else if (!quadroPendente) {
          quadroPendente = true;
          requestAnimationFrame(atualizarVisual);
        }
      }
      buffer += decodificador.decode();
      if (!terminou && buffer.trim()) {
        try {
          terminou = interpretarBlocoSSE(buffer, acumulador);
        } catch (erro) {
          // Half an event: the connection was cut in the middle of it, which the check below reports.
          if (!(erro instanceof SyntaxError)) throw erro;
        }
      }
      if (!terminou && !acumulador.motivo) {
        throw new Error('Connection closed before completion');
      }
    } catch (erro) {
      if (erro.name === 'AbortError') {
        acumulador.interrompida = true;
      } else {
        acumulador.fim = performance.now();
        acumulador.interrompida = true;
        mensagem.conteudo = acumulador.texto;
        mensagem.raciocinio = acumulador.raciocinio;
        if (!mensagem.conteudo && !mensagem.raciocinio) {
          conversa.mensagens.pop();
        } else {
          mensagem.metricas = consolidarMetricas(acumulador);
        }
        conversa.mensagens.push({ papel: 'assistant', conteudo: erro.message, erro: true });
        finalizarResposta(conversa);
        return;
      }
    }
    acumulador.fim = performance.now();
    mensagem.conteudo = acumulador.texto;
    mensagem.raciocinio = acumulador.raciocinio;
    if (acumulador.primeiraResposta === null && mensagem.conteudo.trim()) {
      acumulador.primeiraResposta = performance.now();
    }
    mensagem.metricas = consolidarMetricas(acumulador);
    finalizarResposta(conversa);
  }

  /**
   * Set the title as soon as the first message enters the history.
   * @param {Object} conversa Chat that got the message.
   * @return {void}
   * @llmdoc A chat that already has a title keeps it when the message is edited or the answer regenerated.
   */
  function atualizarTitulo(conversa) {
    if (conversa.titulo !== TITULO_PADRAO) return;
    const primeira = conversa.mensagens.find(function (mensagem) { return mensagem.papel === 'user'; });
    if (!primeira) return;
    const texto = (primeira.conteudo || '').replace(/\s+/g, ' ').trim();
    if (texto) {
      conversa.titulo = texto.slice(0, 48);
    } else if (Array.isArray(primeira.anexos) && primeira.anexos.length) {
      conversa.titulo = ('Attachment: ' + primeira.anexos[0].nome).slice(0, 48);
    }
  }

  /**
   * Close the cycle of an answer: save and redraw.
   * @param {Object} conversa Chat that got the answer.
   * @return {void}
   * @llmdoc Also names an old chat that still had the default title. Keeps the reading position when the user scrolled up.
   */
  function finalizarResposta(conversa) {
    estado.controlador = null;
    atualizarTitulo(conversa);
    salvarConversas();
    definirGerando(false);
    renderizarLista();
    renderizarMensagens();
  }

  /**
   * Send the text of the composer as a new message of the user.
   *
   * @return {void}
   * @llmdoc Ignores an empty message and a generation in progress. A pending attachment the engine no longer reads (the model
   *         was switched after it was attached) stops the sending with a notice, instead of being dropped in silence.
   */
  function enviar() {
    const texto = elementos.entrada.value;
    const carregandoAnexo = estado.anexosPendentes.some(function (a) { return a.carregando; });
    const anexosProntos = estado.anexosPendentes.filter(function (a) { return !a.carregando; });
    if (estado.gerando || carregandoAnexo || (!texto.trim() && !anexosProntos.length)) {
      return;
    }
    const recusado = anexosProntos.find(function (a) { return ehAnexoVisual(a) && !suportaMidia(a.categoria); });
    if (recusado) {
      mostrarErroAnexo(recusado.nome + ': the loaded model does not read ' +
        NOMES_MIDIA[MIDIA_DA_CATEGORIA[recusado.categoria]] + '. Remove it to send the message.');
      return;
    }
    const conversa = obterConversaAtiva();
    estado.editandoIndice = -1;
    const mensagemUsuario = { papel: 'user', conteudo: texto };
    if (anexosProntos.length) {
      mensagemUsuario.anexos = anexosProntos.map(function (a) {
        const salvo = {
          nome: a.nome,
          categoria: a.categoria,
          extensao: a.extensao,
          linguagem: a.linguagem,
          tamanho_bytes: a.tamanho_bytes,
          paginas: a.paginas ?? null,
          caracteres: a.caracteres,
          caracteres_originais: a.caracteres_originais,
          truncado: Boolean(a.truncado),
          texto: a.texto
        };
        if (a.mime) salvo.mime = a.mime;
        if (a.data_url) salvo.data_url = a.data_url;
        return salvo;
      });
    }
    conversa.mensagens.push(mensagemUsuario);
    estado.anexosPendentes = [];
    mostrarErroAnexo('');
    renderizarAnexosPendentes();
    atualizarTitulo(conversa);
    elementos.tituloConversa.textContent = conversa.titulo;
    elementos.entrada.value = '';
    atualizarCompositor();
    salvarConversas();
    renderizarLista();
    pedirResposta();
  }

  /**
   * Discard the last answer (or error) and ask again.
   *
   * @return {void}
   * @llmdoc Removes everything after the last message of the user.
   */
  function regenerar() {
    if (estado.gerando) {
      return;
    }
    const conversa = obterConversaAtiva();
    const indice = ultimoIndiceUsuario();
    if (indice < 0) {
      return;
    }
    conversa.mensagens.length = indice + 1;
    salvarConversas();
    pedirResposta();
  }

  /**
   * Save the edit of the last message of the user and send the chat again.
   *
   * @param {number} indice Index of the edited message.
   * @param {string} texto New content.
   * @return {void}
   * @llmdoc Cuts the answers that came after the edited message. Does nothing during a generation. An empty text is only
   *         accepted with an attachment that will really be sent.
   */
  function salvarEdicao(indice, texto) {
    const conversa = obterConversaAtiva();
    const msgAlvo = conversa && conversa.mensagens[indice];
    if (estado.gerando || !msgAlvo) {
      return;
    }
    const anexos = Array.isArray(msgAlvo.anexos) ? msgAlvo.anexos : [];
    if (!texto.trim() && !anexos.some(temConteudoParaMotor)) {
      if (anexos.length) mostrarErroAnexo('Write a message: the media attached to this one can no longer be sent.');
      return;
    }
    msgAlvo.conteudo = texto;
    conversa.mensagens.length = indice + 1;
    estado.editandoIndice = -1;
    salvarConversas();
    pedirResposta();
  }

  /**
   * Abort the request in progress.
   *
   * @return {void}
   * @llmdoc The `AbortError` is handled in `pedirResposta`, which keeps the partial text.
   */
  function parar() {
    if (estado.controlador) {
      estado.controlador.abort();
    }
  }

  /**
   * Schedule the next read of `/api/estado`.
   *
   * @param {number} atrasoMs Delay.
   * @return {void}
   * @llmdoc Cancels the previous schedule; the interval is short during a generation and long at rest.
   */
  function agendarConsultaEstado(atrasoMs) {
    clearTimeout(estado.temporizadorEstado);
    estado.temporizadorEstado = setTimeout(consultarEstado, atrasoMs);
  }

  /**
   * Translate the mode of the engine (`active_model.mode`) for the tooltip.
   *
   * @param {string} modo `continuous_session`, `session_per_request`, `open_session` or `batch`.
   * @return {string} Label of `ROTULOS_MODO_MOTOR`, or a generic one for an unknown mode.
   * @llmdoc An internal identifier never reaches the page.
   */
  function rotularModoMotor(modo) {
    return Object.prototype.hasOwnProperty.call(ROTULOS_MODO_MOTOR, modo) ? ROTULOS_MODO_MOTOR[modo]
      : ROTULO_MODO_MOTOR_DESCONHECIDO;
  }

  /**
   * Translate the weights mode (`gdn_mxfp4_mode`) for the state indicator and for the tooltip.
   *
   * @param {number|undefined} modo Code from 0 to 6, or missing.
   * @return {{curto: string, longo: string}} Short label (indicator) and description (tooltip).
   * @llmdoc A code outside the table shows as an unknown mode.
   */
  function rotularModoPesos(modo) {
    const rotulos = {
      0: { curto: 'standard mode', longo: 'standard (GDN projections in INT8)' },
      1: { curto: 'fast mode', longo: 'fast (GDN projections in MXFP4)' },
      2: { curto: 'fast mode (sem_ab)', longo: 'fast sem_ab (GDN projections in MXFP4, b and a gates in INT8)' },
      3: { curto: 'fast mode (out)', longo: 'fast out (only the GDN out_proj in MXFP4)' },
      4: { curto: 'fast mode (out_miolo)', longo: 'fast out_miolo (GDN out_proj in MXFP4 except the edge layers)' },
      5: { curto: 'fast mode (qsa_sem_ab)', longo: 'fast qsa_sem_ab (GDN sem_ab, QSA and MTP in MXFP4)' },
      6: { curto: 'fast mode (qsa_sem_ab_moe_int8)', longo: 'fast qsa_sem_ab_moe_int8 (GDN sem_ab, QSA and MTP dense in MXFP4, MTP MoE in INT8)' }
    };
    return rotulos[modo] || { curto: 'unknown weights mode', longo: 'unknown (mode ' + modo + ')' };
  }

  /**
   * Update the selection and the lock of the model dropdown.
   *
   * @return {void}
   * @llmdoc Locked during a generation, during a switch (this page's or another one's) and without support in the server.
   */
  function atualizarSeletorModeloEstado() {
    if (!seletorModeloUI) return;
    const trocando = Boolean(estado.trocandoModelo);
    seletorModeloUI.definirEstadoVisual({ trocando: trocando });
    seletorModeloUI.definirDesabilitado(
      estado.demo || estado.gerando || trocando || estado.trocaRemotaAtiva || !estado.trocaHabilitada ||
      estado.modelosCatalogo.length < 2
    );
    const valorDesejado = trocando ? estado.trocandoModelo.destino : estado.modeloNome;
    seletorModeloUI.definirValor(valorDesejado || '', estado.modeloNome || 'Model…');
    atualizarSeletorPerfil();
  }

  /**
   * Fill and lock the profile dropdown with the profiles of the loaded model, marking the live one.
   *
   * @return {void}
   * @llmdoc The live profile is `active_profile` of `/api/estado`, and "(not in catalog)" follows its `cataloged`, not the
   *         catalog of the browser, which may be late right after a switch; that profile gets its own option, so it is never
   *         hidden. A profile that cannot be switched to is disabled ("(in validation)" with `on_trial`). The dropdown only
   *         unlocks with at least one target other than the live profile.
   */
  function atualizarSeletorPerfil() {
    if (!seletorPerfilUI) return;
    const modeloAtivo = (estado.modeloNome && estado.modelosCatalogo.find(function (m) { return m.id === estado.modeloNome; })) ||
      estado.modelosCatalogo.find(function (m) { return m.active; }) || null;
    const vivo = estado.perfilAtivo;
    const trocando = Boolean(estado.trocandoModelo);
    const catalogado = !vivo || !vivo.id || vivo.cataloged !== false;
    const rotuloVivo = (vivo && (vivo.label || vivo.id)) || '';
    const valorVivo = modeloAtivo && vivo && vivo.id ? modeloAtivo.id + SEPARADOR_MODELO_PERFIL + vivo.id : '';
    let destinos = 0;
    const grupos = estado.modelosCatalogo.filter(function (modelo) {
      return modeloAtivo ? modelo.id === modeloAtivo.id : Boolean(modelo.active);
    }).map(function (modelo) {
      const perfis = Array.isArray(modelo.profiles) ? modelo.profiles : [];
      const opcoes = perfis.map(function (perfil) {
        const valor = modelo.id + SEPARADOR_MODELO_PERFIL + perfil.id;
        const desligada = !perfil.switchable && valor !== valorVivo;
        if (!desligada && valor !== valorVivo) destinos += 1;
        const partesDica = [];
        const vagasNum = Number(perfil.slots);
        const ctxNum = Number(perfil.context);
        if (perfil.slots !== undefined && perfil.slots !== null && Number.isFinite(vagasNum) &&
            perfil.context !== undefined && perfil.context !== null && Number.isFinite(ctxNum)) {
          partesDica.push(formatarNumero(vagasNum, 0) +
            (vagasNum === 1 ? ' concurrent request, ' : ' concurrent requests, ') +
            formatarNumero(ctxNum, 0) + ' tokens each (prompt + output)');
        }
        return {
          valor: valor,
          texto: (perfil.label || perfil.id) + (perfil.switchable ? '' : perfil.on_trial ? ' (in validation)' : ' (not switchable)'),
          detalhe: '',
          dica: partesDica.join(' · '),
          desligada: desligada
        };
      });
      if (valorVivo && !opcoes.some(function (o) { return o.valor === valorVivo; })) {
        opcoes.push({ valor: valorVivo, texto: rotuloVivo + (catalogado ? '' : ' (not in catalog)'), detalhe: '', dica: '', desligada: false });
      }
      return { rotulo: '', opcoes: opcoes };
    }).filter(function (grupo) { return grupo.opcoes.length; });
    if (!grupos.length) {
      grupos.push({ rotulo: '', opcoes: [{ valor: '', texto: rotuloVivo || 'Profile unknown', detalhe: '', dica: '', desligada: false }] });
    }
    seletorPerfilUI.definirOpcoes(grupos);
    const desejado = trocando && estado.trocandoModelo.perfil
      ? estado.trocandoModelo.destino + SEPARADOR_MODELO_PERFIL + estado.trocandoModelo.perfil : valorVivo;
    seletorPerfilUI.definirValor(desejado, rotuloVivo || 'Profile unknown');
    const tituloPerfil = rotuloVivo
      ? 'Active profile: ' + rotuloVivo + ' per slot' + (catalogado ? '' : ' (not declared by any production of this model)') +
        (destinos ? '\nSelect another profile of this model to switch; the model selector switches models.'
          : '\nNo other switchable profile is registered.')
      : 'Active profile not reported by the engine';
    seletorPerfilUI.definirEstadoVisual({
      catalogado: catalogado,
      trocando: trocando,
      titulo: tituloPerfil
    });
    seletorPerfilUI.definirDesabilitado(
      estado.demo || estado.gerando || trocando || estado.trocaRemotaAtiva || !estado.trocaHabilitada || destinos < 1
    );
  }

  /**
   * Record the switch in progress and lock dropdowns and composer while its dialog is open.
   *
   * @param {string} destino ID of the target model.
   * @param {string|null} perfil ID of the target profile, or null for the default one of the model.
   * @param {Promise} promessa Promise of the dialog (`ModalApp.trocarModelo` or `acompanharTroca`).
   * @param {HTMLElement|null} [focoOrigem=null] Trigger that opened the dialog; gets the focus back when it is enabled.
   * @return {Promise<void>} Resolves after the dialog closes and the catalog and the state are read again.
   * @llmdoc Progress, ending and error stay in the dialog; here there is only `estado.trocandoModelo`, which the dropdowns
   *         show.
   */
  async function seguirTrocaNoModal(destino, perfil, promessa, focoOrigem) {
    estado.trocandoModelo = { destino: destino, perfil: perfil };
    atualizarSeletorModeloEstado();
    atualizarCompositor();
    try {
      await promessa;
    } finally {
      estado.trocandoModelo = null;
      atualizarSeletorModeloEstado();
      atualizarCompositor();
      if (focoOrigem && focoOrigem.isConnected && !focoOrigem.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focoOrigem.focus({ preventScroll: true });
      }
      await consultarCatalogoModelos();
      if (focoOrigem && focoOrigem.isConnected && !focoOrigem.disabled &&
          (!document.activeElement || document.activeElement === document.body)) {
        focoOrigem.focus({ preventScroll: true });
      }
      agendarConsultaEstado(0);
    }
  }

  /**
   * Open the progress of a switch in progress that this chat did not ask for.
   *
   * @param {Object|undefined} troca `model_switch` of `/api/estado` or `switch` of `/api/modelos`.
   * @return {void}
   * @llmdoc `ModalApp.acompanharTroca` opens neither over another dialog nor twice for one switch.
   */
  function acompanharTrocaEmCurso(troca) {
    if (estado.demo || estado.trocandoModelo || !troca || !troca.in_progress) return;
    const promessa = window.ModalApp.acompanharTroca(troca);
    if (promessa) seguirTrocaNoModal(troca.model || troca.production, troca.profile || null, promessa);
  }

  /**
   * Fill the model dropdown from the answer of `GET /api/modelos`.
   *
   * @param {Object} catalogo Body of `/api/modelos`.
   * @return {void}
   * @llmdoc Also gives the dialog the time limit of a switch, and opens the progress of one that is running.
   */
  function aplicarCatalogoModelos(catalogo) {
    if (!catalogo || !Array.isArray(catalogo.models)) return;
    window.ModalApp.definirPrazo(catalogo.switch_timeout_s);
    estado.modelosCatalogo = catalogo.models;
    estado.ultimoCatalogoMs = Date.now();
    estado.trocaHabilitada = Boolean(catalogo.switch_enabled);
    if (catalogo.active_profile) estado.perfilAtivo = catalogo.active_profile;
    if (seletorModeloUI) {
      seletorModeloUI.definirOpcoes(catalogo.models.map(function (item) {
        const dims = [];
        if (item.layers) dims.push(item.layers + 'L');
        if (item.experts) dims.push(item.experts + 'E' + (item.top_k ? ' top-' + item.top_k : ''));
        if (item.precision) dims.push(item.precision);
        return {
          valor: item.id,
          texto: item.name + (item.available === false ? ' (unavailable)' : ''),
          detalhe: dims.join(' · '),
          dica: item.description || '',
          desligada: item.available === false && !item.active
        };
      }));
    }
    if (catalogo.active_model) {
      estado.modelo = catalogo.active_model;
      estado.modeloNome = catalogo.active_model;
    }
    atualizarSeletorModeloEstado();
    acompanharTrocaEmCurso(catalogo.switch);
  }

  /**
   * Read `GET /api/modelos` to update the catalog and the state of the switch.
   *
   * @return {Promise<void>} Resolves after the update, or after a transient failure is ignored.
   * @llmdoc In demo mode it uses a local catalog.
   */
  async function consultarCatalogoModelos() {
    if (estado.demo) {
      aplicarCatalogoModelos({
        active_model: 'sample-model',
        active_profile: { id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'sample-4x64k', cataloged: true },
        switch_enabled: false,
        models: [
          { id: 'sample-model', name: 'Sample model', active: true, available: true,
            profiles: [{ id: '4x65536', slots: 4, context: 65536, label: '4 slots × 65,536 tokens', production: 'sample-4x64k', switchable: true }] },
          { id: 'sample-model-large', name: 'Sample model large', active: false, available: true }
        ],
        switch: { in_progress: false, phase: 'idle' }
      });
      return;
    }
    try {
      const resposta = await window.SessaoApp.buscar('/api/modelos', { cache: 'no-store' });
      if (resposta.ok) {
        aplicarCatalogoModelos(await resposta.json());
      }
    } catch (ignorado) {
      /* Network failure while the HTTP server restarts: the periodic read tries again. */
    }
  }

  /**
   * Open the switch dialog for another model or another profile.
   *
   * @param {string} modeloDestino ID of the chosen model; in a profile switch, the active one.
   * @param {string|null} [perfilDestino=null] ID of the chosen profile (for example `1x262144`), or null for the default one
   *        of the other model.
   * @return {Promise<void>} Resolves after the dialog closes (canceled, refused, done or with an error).
   * @llmdoc The dialog shows origin, target and the production that will load, and warns that the engine drops the context it
   *         keeps for this chat.
   */
  async function solicitarTrocaModelo(modeloDestino, perfilDestino) {
    const perfil = perfilDestino || null;
    const mesmoModelo = modeloDestino === estado.modeloNome;
    const mesmoPerfil = !perfil || (estado.perfilAtivo && estado.perfilAtivo.id === perfil);
    if (!modeloDestino || (mesmoModelo && mesmoPerfil) || estado.gerando || estado.trocandoModelo ||
        estado.trocaRemotaAtiva || estado.demo || window.ModalApp.aberto()) {
      atualizarSeletorModeloEstado();
      return;
    }
    const modeloCatalogo = estado.modelosCatalogo.find(function (m) { return m.id === modeloDestino; }) || null;
    const perfisDestino = (modeloCatalogo && Array.isArray(modeloCatalogo.profiles)) ? modeloCatalogo.profiles : [];
    const perfilEscolhido = perfil ? perfisDestino.find(function (p) { return p.id === perfil; }) || null
      : perfisDestino.find(function (p) { return p.default; }) || null;
    const vivo = estado.perfilAtivo || {};
    const focoOrigem = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    await seguirTrocaNoModal(modeloDestino, perfil, window.ModalApp.trocarModelo({
      titulo: mesmoModelo ? 'Switch profile' : 'Switch model',
      origem: { modelo: estado.modeloNome, perfilRotulo: vivo.label || vivo.id || null, producao: vivo.production || null },
      destino: { modelo: modeloDestino, perfil: perfil, perfilRotulo: perfilEscolhido ? perfilEscolhido.label : null,
        producao: perfilEscolhido ? perfilEscolhido.production : null },
      observacao: 'The context kept in the engine for this chat is dropped; the chat history in this browser stays.'
    }), focoOrigem);
  }

  /**
   * Read `/api/estado` and update the indicator of the header and the prefill progress.
   *
   * @return {Promise<void>} Resolves after the update and the next schedule.
   * @llmdoc Also decides when to read the catalog again: first load, end of a switch, another live model or 15 s since the
   *         last read. A route that does not answer shows "Engine unavailable" without interrupting the chat, or "Restarting
   *         HTTP" while a switch is in progress. In demo mode it applies a fixed state and does not repeat.
   */
  async function consultarEstado() {
    if (estado.demo) {
      aplicarEstadoMotor({
        state: 'idle', max_context: 65536, model: 'sample-model', model_name: 'Sample model',
        active_model: { id: 'sample-model', name: 'Sample model' },
        capabilities: {
          media: ['images', 'video', 'pdf'], default_thinking: false, thinking_efforts: ['xhigh', 'medium', 'low'],
          default_max_tokens: 16384, max_output_tokens: 32000,
          default_sampling: { thinking: { temperature: 1.0 }, non_thinking: { temperature: 0.7 } }
        }
      });
      return;
    }
    try {
      const resposta = await window.SessaoApp.buscar('/api/estado', { cache: 'no-store' });
      if (!resposta.ok) {
        throw new Error('HTTP ' + resposta.status);
      }
      const dadosEstado = await resposta.json();
      const trocaAtivaAgora = Boolean(dadosEstado && dadosEstado.model_switch && dadosEstado.model_switch.in_progress);
      const trocaAcabou = estado.trocaRemotaAtiva && !trocaAtivaAgora;
      estado.trocaRemotaAtiva = trocaAtivaAgora;
      aplicarEstadoMotor(dadosEstado);
      const catAtivo = estado.modelosCatalogo.find(function (m) { return m.active; }) || null;
      const modeloMudou = Boolean(catAtivo && estado.idModeloEstadoReal && catAtivo.id !== estado.idModeloEstadoReal);
      const catalogoExpirado = !estado.gerando && (Date.now() - estado.ultimoCatalogoMs >= 15000);
      if (!estado.modelosCatalogo.length || trocaAcabou || (!estado.gerando && modeloMudou) || catalogoExpirado) {
        await consultarCatalogoModelos();
      }
    } catch (erro) {
      const trocaDesde = window.ModalApp.trocaEmProgressoDesde();
      if (trocaDesde !== null) {
        const segundos = Math.max(1, Math.round((Date.now() - trocaDesde) / 1000));
        elementos.estadoMotor.dataset.estado = 'queued';
        elementos.estadoTexto.textContent = 'Restarting HTTP (' + segundos + ' s)…';
      } else {
        elementos.estadoMotor.dataset.estado = 'unavailable';
        elementos.estadoTexto.textContent = 'Engine unavailable';
        elementos.estadoMotor.title = 'Engine unavailable';
        atualizarAndamento('No engine update; waiting for the stream…');
      }
    }
    const proximoMs = estado.gerando ? INTERVALO_ESTADO_ATIVO_MS
      : (estado.trocandoModelo ? 1500 : INTERVALO_ESTADO_OCIOSO_MS);
    agendarConsultaEstado(proximoMs);
  }

  /**
   * Apply the engine state to the page.
   *
   * @param {Object} dados Body of `/api/estado`.
   * @return {void}
   * @llmdoc Updates capabilities, live profile, model names, indicator, tooltip and tab title, and opens the progress of a
   *         switch in progress. The phase of the request only changes during a generation of this tab, and until the server
   *         accepts the message (first event with its `id`) it stays at "Sending", whatever the engine is doing for others.
   */
  function aplicarEstadoMotor(dados) {
    const nomeEstado = dados.state || 'unknown';
    const partida = (dados.engine_start && typeof dados.engine_start === 'object') ? dados.engine_start : null;
    const iniciando = Boolean(partida && partida.phase === 'starting');
    elementos.estadoMotor.dataset.estado = iniciando ? 'queued' : nomeEstado;
    // Label of each public `state` of the engine.
    const rotulos = { idle: 'Engine ready', queued: 'Engine busy', reading: 'Reading prompt', generating: 'Generating', error: 'Engine error' };
    let texto = iniciando ? 'Engine starting' : (rotulos[nomeEstado] || 'State not reported');
    if (dados.active_profile && typeof dados.active_profile === 'object') {
      estado.perfilAtivo = dados.active_profile;
    }
    aplicarCapacidades(dados.capabilities);
    const modoPesos = rotularModoPesos(dados.gdn_mxfp4_mode);
    if (dados.gdn_mxfp4 === true) {
      texto += ' · ' + modoPesos.curto;
    }
    if (dados.queue) {
      texto += ' · queue ' + dados.queue;
    }
    if (Number.isFinite(dados.context_used) && dados.context_used > 0 && Number.isFinite(dados.max_context)) {
      texto += ' · context ' + formatarNumero(dados.context_used, 0) + '/' + formatarNumero(dados.max_context, 0);
    }
    const ativo = (dados.active_model && typeof dados.active_model === 'object') ? dados.active_model : null;
    const idEstadoReal = String((ativo && ativo.id) || dados.model || dados.model_name || (ativo && ativo.name) || '');
    estado.idModeloEstadoReal = idEstadoReal;
    const catAtivoEstado = estado.modelosCatalogo.find(function (m) { return m.active; }) || null;
    const idModelo = idEstadoReal || (catAtivoEstado && catAtivoEstado.id) || estado.modeloNome;
    const nomeModelo = dados.model_name || (ativo && ativo.name) || (catAtivoEstado && catAtivoEstado.name) || idModelo ||
      'the model';
    estado.modeloNome = idModelo;
    estado.modelo = idModelo;
    estado.modeloAtivo = ativo;
    if (seletorModeloUI && !estado.modelosCatalogo.length) {
      seletorModeloUI.definirOpcoes([{ valor: idModelo, texto: nomeModelo, desligada: false }]);
    }
    const familiaCss = (ativo && (ativo.ui_family || ativo.id)) || String(idModelo).toLowerCase();
    elementos.seloModelo.dataset.familia = String(familiaCss).toLowerCase();
    const linhasTooltip = [!idModelo ? 'Active model not reported by the engine'
      : 'Active model: ' + (nomeModelo !== idModelo ? nomeModelo + ' (' + idModelo + ')' : idModelo)];
    if (ativo) {
      const dims = [];
      if (ativo.layers) dims.push(ativo.layers + ' layers');
      if (ativo.hidden) dims.push('hidden=' + ativo.hidden);
      if (ativo.experts) dims.push(ativo.experts + ' experts' + (ativo.top_k ? ' top-' + ativo.top_k : ''));
      if (dims.length) linhasTooltip.push('Architecture: ' + dims.join(' · '));
      if (ativo.weights_dir) linhasTooltip.push('Weights: ' + ativo.weights_dir);
      if (ativo.dll_dir || ativo.dll) linhasTooltip.push('Build: ' + [ativo.dll_dir, ativo.dll].filter(Boolean).join('\\'));
      if (ativo.mode) linhasTooltip.push('Mode: ' + rotularModoMotor(ativo.mode) + (ativo.slots ? ' (' + ativo.slots + ' slots)' : '') + (ativo.batch_route ? ' · ' + ativo.batch_route : ''));
    }
    if (estado.midias.size) {
      linhasTooltip.push('Reads: ' + Array.from(estado.midias, function (midia) { return NOMES_MIDIA[midia] || midia; }).join(', '));
    }
    if (Number.isInteger(dados.gdn_mxfp4_mode)) {
      linhasTooltip.push('Weights mode: ' + modoPesos.longo);
    }
    if (Number.isFinite(dados.max_context)) {
      linhasTooltip.push('Max context: ' + formatarNumero(dados.max_context, 0) + ' tokens per slot');
    }
    if (estado.perfilAtivo && estado.perfilAtivo.label) {
      linhasTooltip.push('Profile: ' + estado.perfilAtivo.label + (estado.perfilAtivo.cataloged !== false ? '' : ' (not in catalog)'));
    }
    if (partida && partida.phase === 'failed') {
      linhasTooltip.push('Engine start failed: ' + (partida.error || 'no message'));
    } else if (partida && partida.phase === 'deferred') {
      linhasTooltip.push('Engine start deferred' + (partida.reason ? ': ' + partida.reason : ''));
    }
    if (seletorModeloUI) {
      seletorModeloUI.definirEstadoVisual({ titulo: linhasTooltip.join('\n') });
    }
    atualizarSeletorModeloEstado();
    acompanharTrocaEmCurso(dados.model_switch);
    elementos.entrada.placeholder = 'Message ' + nomeModelo + '…';
    const conversaAtual = obterConversaAtiva();
    const tituloBase = (conversaAtual && conversaAtual.titulo) ? conversaAtual.titulo : 'Chat';
    const tituloAba = tituloBase + ' · ' + nomeModelo;
    if (document.title !== tituloAba) {
      document.title = tituloAba;
    }
    elementos.estadoTexto.textContent = texto;
    elementos.estadoMotor.title = texto + ' · model ' + nomeModelo;
    if (dados.prefix_cache?.available === true) {
      estado.cachePrefixo = true;
      elementos.resumoCache.textContent = 'History saved in this browser. Prefix cache active in the engine.';
    } else if (dados.prefix_cache?.available === false) {
      estado.cachePrefixo = false;
      elementos.resumoCache.textContent = 'History saved only in this browser. No prefix cache between messages.';
    }
    const envio = estado.envio;
    if (!envio || estado.demo) return;
    const atual = dados.current_request;
    if (envio.primeiraResposta !== null) {
      atualizarAndamento('Receiving the response…');
    } else if (envio.primeiroTrecho !== null) {
      atualizarAndamento('Generating · waiting for the final answer…');
    } else if (!envio.id) {
      atualizarAndamento('Sending to the server…');
    } else if (iniciando) {
      atualizarAndamento('Starting the engine with ' + idModelo +
        (estado.perfilAtivo && estado.perfilAtivo.label ? ' · ' + estado.perfilAtivo.label : '') +
        ' after the server restart (weights already loaded)…');
    } else if (dados.real_engine?.session === 'preparing') {
      atualizarAndamento('Opening the engine session for ' + idModelo +
        (estado.perfilAtivo && estado.perfilAtivo.label ? ' · ' + estado.perfilAtivo.label : '') +
        '… (weights already loaded)');
    } else if (atual?.id !== envio.id) {
      atualizarAndamento(dados.queue > 0 ? 'In the engine queue…' : 'Waiting for inference to start…');
    } else if (nomeEstado === 'queued' && dados.real_engine) {
      atualizarAndamento('Opening the engine session for ' + idModelo +
        (estado.perfilAtivo && estado.perfilAtivo.label ? ' · ' + estado.perfilAtivo.label : '') +
        '… (weights already loaded)');
    } else if (nomeEstado === 'reading') {
      const fracao = Number.isFinite(atual.progress) ? atual.progress : null;
      atualizarAndamento(fracao === null ? 'Reading the prompt…' : `Reading the prompt · ${formatarNumero(fracao * 100, 0)}%`, fracao);
    } else if (nomeEstado === 'generating') {
      atualizarAndamento('Generating · waiting for the first chunk…');
    } else {
      atualizarAndamento('Waiting for the request stream…');
    }
  }

  /**
   * Apply the saved theme (dark by default) and prepare the toggle.
   *
   * @return {void}
   * @llmdoc The dashboard and the login page use the same key.
   */
  function iniciarTema() {
    const guardado = localStorage.getItem(CHAVE_TEMA);
    document.documentElement.dataset.tema = guardado === 'claro' ? 'claro' : 'escuro';
    elementos.tema.addEventListener('click', function () {
      const novo = document.documentElement.dataset.tema === 'claro' ? 'escuro' : 'claro';
      document.documentElement.dataset.tema = novo;
      localStorage.setItem(CHAVE_TEMA, novo);
    });
  }

  /**
   * Open the chat drawer (narrow screen) or the settings dialog, or close both.
   * @param {string} painel `conversas`, `parametros` or empty to close.
   * @return {void}
   * @llmdoc On a wide screen the list is always visible (see `alternarLateral`). The native dialog keeps the focus inside and
   *         closes with Escape.
   */
  function mostrarPainel(painel) {
    const gavetaAberta = painel === 'conversas' && LARGURA_GAVETA.matches;
    document.body.classList.toggle('lateral-aberta', gavetaAberta);
    if (LARGURA_GAVETA.matches) elementos.abrirConversas.setAttribute('aria-expanded', String(gavetaAberta));
    const dialogo = elementos.painelParametros;
    if (painel === 'parametros' && !dialogo.open) dialogo.showModal();
    if (painel !== 'parametros' && dialogo.open) dialogo.close();
    elementos.abrirParametros.setAttribute('aria-expanded', String(dialogo.open));
  }

  /**
   * Show or hide the chat list: a drawer on a narrow screen, a collapsible column on a wide one.
   *
   * @return {void}
   * @llmdoc The `aria-expanded` of the button follows the real visibility.
   */
  function alternarLateral() {
    if (LARGURA_GAVETA.matches) {
      const abrir = !document.body.classList.contains('lateral-aberta');
      if (abrir) renderizarLista();
      mostrarPainel(abrir ? 'conversas' : '');
      return;
    }
    const recolhida = document.body.classList.toggle('lateral-recolhida');
    elementos.abrirConversas.setAttribute('aria-expanded', String(!recolhida));
  }

  /**
   * Tell whether an element accepts typed text by itself.
   *
   * @param {EventTarget|null} alvo Target of the event, or `document.activeElement`.
   * @return {boolean} `true` for `input`, `textarea` and `contenteditable`.
   * @llmdoc Leaves `<select>` out on purpose: typing right after choosing a model or a thinking mode goes to the composer
   *         instead of being swallowed by the dropdown.
   */
  function ehCampoEditavel(alvo) {
    if (!alvo || alvo.nodeType !== 1) return false;
    if (alvo.isContentEditable) return true;
    const tag = alvo.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA';
  }

  /**
   * Move the focus to the composer when the user starts typing outside an editable field.
   *
   * @param {KeyboardEvent} evento `keydown` of the document.
   * @return {void}
   * @llmdoc Acts during the `keydown`, so the pressed key itself already enters the composer, including dead keys, IME,
   *         `AltGr` on Windows, `Backspace` with a draft and `Ctrl/Cmd+V`. Leaves alone editable fields, open dialogs and
   *         dropdowns, the space bar, navigation keys and system shortcuts.
   */
  function redirecionarDigitacaoParaEntrada(evento) {
    if (evento.defaultPrevented) return;
    if (!elementos.entrada || elementos.entrada.disabled || elementos.entrada.readOnly) return;
    if (elementos.painelParametros && elementos.painelParametros.open) return;
    if (window.ModalApp && window.ModalApp.aberto()) return;
    if (window.SeletorApp && window.SeletorApp.algumAberto()) return;
    if (document.querySelector('dialog[open]')) return;
    if (ehCampoEditavel(evento.target) || ehCampoEditavel(document.activeElement)) return;

    const tecla = evento.key;
    if (!tecla) return;

    const ehColar = (evento.ctrlKey || evento.metaKey) && !evento.altKey && tecla.toLowerCase() === 'v';
    const semAtalho = !evento.metaKey && ((!evento.ctrlKey && !evento.altKey) || (evento.ctrlKey && evento.altKey));
    const ehCaractere = semAtalho && (
      (tecla.length === 1 && tecla !== ' ') ||
      tecla === 'Dead' ||
      tecla === 'Process'
    );
    const ehApagarRascunho = !evento.ctrlKey && !evento.metaKey && !evento.altKey &&
      tecla === 'Backspace' && elementos.entrada.value.length > 0;

    if (!ehCaractere && !ehApagarRascunho && !ehColar) return;

    if (document.body.classList.contains('lateral-aberta')) {
      mostrarPainel('');
    }
    elementos.entrada.focus();
  }

  /**
   * Bind every event of the page.
   *
   * @return {void}
   * @llmdoc Enter sends and Shift+Enter breaks the line (an IME composition does not send). Esc stops the generation or closes
   *         the drawer, except with the shared dialog open, which owns the key. A pasted image is attached when the engine
   *         reads images; otherwise the text of the clipboard, if any, is pasted as usual.
   */
  function ligarEventos() {
    elementos.compositor.addEventListener('submit', function (evento) {
      evento.preventDefault();
      enviar();
    });
    elementos.entrada.addEventListener('keydown', function (evento) {
      if (evento.key === 'Enter' && !evento.shiftKey && !evento.isComposing) {
        evento.preventDefault();
        enviar();
      }
    });
    elementos.entrada.addEventListener('input', atualizarCompositor);
    elementos.botaoAnexar.addEventListener('click', function () {
      if (!estado.gerando) elementos.entradaArquivos.click();
    });
    elementos.entradaArquivos.addEventListener('change', function () {
      const arquivos = elementos.entradaArquivos.files;
      if (arquivos && arquivos.length) {
        anexarArquivos(arquivos);
      }
      elementos.entradaArquivos.value = '';
    });
    elementos.entrada.addEventListener('paste', function (evento) {
      const dt = evento.clipboardData;
      if (!dt) return;
      const imagensColadas = [];
      if (dt.items && dt.items.length) {
        Array.from(dt.items).forEach(function (item) {
          if (item.kind === 'file' && item.type && item.type.startsWith('image/')) {
            const arq = item.getAsFile();
            if (arq) imagensColadas.push(arq);
          }
        });
      }
      if (imagensColadas.length && suportaMidia('imagem')) {
        evento.preventDefault();
        anexarArquivos(imagensColadas);
        return;
      }
      const itens = dt.files;
      const textoPlano = dt.getData('text/plain');
      if (itens && itens.length && !textoPlano) {
        evento.preventDefault();
        anexarArquivos(itens);
      }
    });
    const contemArquivos = function (evento) {
      const tipos = evento.dataTransfer && evento.dataTransfer.types;
      return Boolean(tipos && Array.from(tipos).includes('Files'));
    };
    document.addEventListener('dragover', function (evento) {
      if (contemArquivos(evento)) {
        evento.preventDefault();
        evento.dataTransfer.dropEffect = (estado.gerando || estado.trocandoModelo) ? 'none' : 'copy';
      }
    });
    document.addEventListener('drop', function (evento) {
      if (contemArquivos(evento)) {
        evento.preventDefault();
      }
    });
    elementos.principal.addEventListener('dragenter', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      if (estado.gerando || estado.trocandoModelo) return;
      estado.arrastandoProfundidade += 1;
      elementos.zonaSoltar.hidden = false;
    });
    elementos.principal.addEventListener('dragover', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      evento.dataTransfer.dropEffect = (estado.gerando || estado.trocandoModelo) ? 'none' : 'copy';
    });
    elementos.principal.addEventListener('dragleave', function (evento) {
      if (!contemArquivos(evento)) return;
      estado.arrastandoProfundidade = Math.max(0, estado.arrastandoProfundidade - 1);
      if (estado.arrastandoProfundidade === 0) {
        elementos.zonaSoltar.hidden = true;
      }
    });
    elementos.principal.addEventListener('drop', function (evento) {
      if (!contemArquivos(evento)) return;
      evento.preventDefault();
      estado.arrastandoProfundidade = 0;
      elementos.zonaSoltar.hidden = true;
      if (!estado.gerando && !estado.trocandoModelo && evento.dataTransfer && evento.dataTransfer.files && evento.dataTransfer.files.length) {
        anexarArquivos(evento.dataTransfer.files);
      }
    });
    elementos.parar.addEventListener('click', parar);
    document.addEventListener('keydown', function (evento) {
      if (evento.key === 'Escape') {
        if (evento.defaultPrevented || elementos.painelParametros.open ||
            window.ModalApp.aberto()) return;
        if (document.body.classList.contains('lateral-aberta')) {
          mostrarPainel('');
        } else if (estado.gerando) {
          evento.preventDefault();
          parar();
        }
        return;
      }
      redirecionarDigitacaoParaEntrada(evento);
    });
    elementos.abrirConversas.addEventListener('click', alternarLateral);
    elementos.veuLateral.addEventListener('click', function () { mostrarPainel(''); });
    LARGURA_GAVETA.addEventListener('change', function () {
      document.body.classList.remove('lateral-aberta');
      elementos.abrirConversas.setAttribute('aria-expanded',
        String(!LARGURA_GAVETA.matches && !document.body.classList.contains('lateral-recolhida')));
    });
    elementos.abrirParametros.addEventListener('click', function () { mostrarPainel('parametros'); });
    elementos.resumoParametros.addEventListener('click', function () { mostrarPainel('parametros'); });
    elementos.rapidoRaciocinio.addEventListener('change', function () {
      elementos.raciocinio.value = elementos.rapidoRaciocinio.value;
      lerParametros();
    });
    elementos.rapidoMaxTokens.addEventListener('change', function () {
      elementos.maxTokens.value = elementos.rapidoMaxTokens.value;
      lerParametros();
    });
    elementos.painelParametros.addEventListener('close', function () { elementos.abrirParametros.setAttribute('aria-expanded', 'false'); });
    elementos.painelParametros.addEventListener('click', function (evento) {
      if (evento.target === elementos.painelParametros) mostrarPainel('');
    });
    elementos.nova.addEventListener('click', function () {
      if (estado.gerando) {
        return;
      }
      criarConversa();
      mostrarPainel('');
      renderizarTudo();
      elementos.entrada.focus();
    });
    [elementos.sistema, elementos.maxTokens, elementos.temperatura, elementos.parada, elementos.raciocinio].forEach(function (campo) {
      campo.addEventListener('input', lerParametros);
    });
    elementos.mensagens.addEventListener('click', function (evento) {
      const botao = evento.target.closest('.copiar-codigo');
      if (botao) {
        const codigo = botao.closest('.bloco-codigo').querySelector('code');
        copiarTexto(codigo.textContent, botao);
        return;
      }
      const sugestao = evento.target.closest('[data-sugestao]');
      if (sugestao) {
        elementos.entrada.value = sugestao.dataset.sugestao;
        atualizarCompositor();
        elementos.entrada.focus();
        elementos.entrada.setSelectionRange(elementos.entrada.value.length, elementos.entrada.value.length);
      }
    });
    elementos.rolagem.addEventListener('scroll', function () {
      const rolagem = elementos.rolagem;
      estado.colado = rolagem.scrollHeight - rolagem.scrollTop - rolagem.clientHeight < DISTANCIA_FIM_PX;
      elementos.irFim.hidden = estado.colado;
    }, { passive: true });
    elementos.irFim.addEventListener('click', rolarParaFim);
    new ResizeObserver(function () {
      if (estado.colado) rolarParaFim();
    }).observe(elementos.rolagem);
  }

  /**
   * Build the sample chats of the demo mode.
   *
   * @return {Array<Object>} Chats in the saved format, the first one with thinking, code, a table and metrics.
   * @llmdoc Only to check the interface; nothing here is saved.
   */
  function montarConversasDemo() {
    const agora = Date.now();
    const dia = 86400000;
    const base = {
      sistema: '',
      max_tokens: PARAMETROS_PADRAO.max_tokens,
      temperatura: PARAMETROS_PADRAO.temperatura,
      temperatura_personalizada: false,
      parar: []
    };
    const raciocinio = 'The user wants to understand prefix caching. I should explain the idea, show a short ' +
      'Python example and compare the costs in a table.';
    const resposta = 'The **prefix cache** keeps the attention state (the *K* and *V* matrices) of tokens that were already read. ' +
      'When a new message starts with the same text, the engine skips reading that part and only processes what is new.\n\n' +
      '### How it works\n\n' +
      '1. The prompt is split into fixed-size blocks.\n' +
      '2. Each block gets a key from the content of the previous tokens.\n' +
      '3. On the next request, blocks with a known key are reused.\n\n' +
      '```python\ndef reuse(prefix, cache):\n    """Return how many prefix tokens are already cached."""\n' +
      '    read = 0\n    for block in split(prefix, size=256):\n        if hash(block) not in cache:\n            break\n' +
      '        read += len(block)\n    return read\n```\n\n' +
      '| Scenario | Tokens read | Time to 1st token |\n|:--|--:|--:|\n' +
      '| No cache | 4,096 | 2.10 s |\n| Partial cache | 1,024 | 0.58 s |\n| Full cache | 12 | 0.04 s |\n\n' +
      '> The gain depends on the start of the prompt being **identical**: changing one comma at the beginning invalidates everything after it.\n\n' +
      'In long chats, this avoids rereading the history on every message; `cached_tokens` in `usage` measures the reuse.';
    const metricas = {
      tokens_prompt: 412, tokens_saida: 286, medicao_separada: true, cache_prefixo_disponivel: false,
      prefill_tok_s: 1873.4, decode_tok_s: 31.6, preparo_ms: 42, ttft_ms: 231, ttft_com_preparo_ms: 273,
      primeiro_trecho_ms: 301, primeira_resposta_ms: 2150, duracao_ms: 9310, motivo: 'stop', mtp_aceitacao: 0.71
    };
    return [
      Object.assign({ id: 'demo-1', titulo: 'How prefix caching works', criada: agora, mensagens: [
        { papel: 'user', conteudo: 'Explain, with a simple example, how prefix caching works in language models.' },
        { papel: 'assistant', conteudo: resposta, raciocinio: raciocinio, metricas: metricas },
        { papel: 'user', conteudo: 'And what is the most common block size?' },
        { papel: 'assistant', raciocinio: 'Short answer.', conteudo: 'It is usually between **16 and 256 tokens**. Smaller blocks reuse more, but cost more metadata.',
          metricas: Object.assign({}, metricas, { tokens_prompt: 734, tokens_saida: 41, prefill_tok_s: 1921.0, decode_tok_s: 33.2, duracao_ms: 1840, mtp_aceitacao: 0.74 }) }
      ] }, base),
      Object.assign({ id: 'demo-2', titulo: 'Table comparing databases', criada: agora - dia, mensagens: [] }, base),
      Object.assign({ id: 'demo-3', titulo: 'Proposal text review', criada: agora - 3 * dia, mensagens: [] }, base),
      Object.assign({ id: 'demo-4', titulo: 'PowerShell backup script', criada: agora - 40 * dia, mensagens: [] }, base)
    ];
  }

  /**
   * Wait, rejecting with `AbortError` if the generation is stopped before the end.
   *
   * @param {number} ms Interval in milliseconds.
   * @param {AbortSignal} sinal Signal of the generation.
   * @return {Promise<void>} Resolves at the end of the interval.
   * @throws {DOMException} `AbortError` when the signal is aborted.
   * @llmdoc Used only by the simulated reader.
   */
  function esperar(ms, sinal) {
    return new Promise(function (resolver, rejeitar) {
      let temporizador = null;
      const abortar = function () {
        clearTimeout(temporizador);
        rejeitar(new DOMException('Generation stopped', 'AbortError'));
      };
      if (sinal.aborted) {
        abortar();
        return;
      }
      temporizador = setTimeout(function () {
        sinal.removeEventListener('abort', abortar);
        resolver();
      }, ms);
      sinal.addEventListener('abort', abortar, { once: true });
    });
  }

  /**
   * Create a reader that simulates the stream of the server in demo mode.
   *
   * @param {AbortSignal} sinal Signal of the generation (stopping interrupts the simulation).
   * @param {Object} corpoPedido Body built by `montarPedidoAPI`; the last question is quoted in the answer.
   * @return {{read: Function}} Reader with the contract of `ReadableStreamDefaultReader`.
   * @llmdoc Simulates the reading of the prompt with a progress bar, thinking, an answer in Markdown, `usage` and the metrics
   *         extension. The numbers are made up and nothing leaves the browser.
   */
  function criarLeitorDemo(sinal, corpoPedido) {
    const codificador = new TextEncoder();
    const id = 'demo-' + gerarId();
    const ultima = corpoPedido.messages.filter(function (m) { return m.role === 'user'; }).pop() || { content: '' };
    const partes = Array.isArray(ultima.content) ? ultima.content : [{ type: 'text', text: ultima.content }];
    const pergunta = partes.map(function (parte) { return parte.type === 'text' ? parte.text : '[attachment]'; })
      .join(' ').replace(/\s+/g, ' ').trim().slice(0, 90);
    const raciocinio = 'This is a simulated answer. I will organize the main points, give an example and close with a short table.';
    const resposta = '**Demo** answer for: _' + pergunta + '_\n\n' +
      'Nothing was sent to the engine. This text shows how the interface behaves during the stream:\n\n' +
      '- the text arrives in chunks and scrolling follows while you are at the bottom;\n' +
      '- if you scroll up, scrolling stops and the **Latest** button appears;\n' +
      '- the stop button (or `Esc`) stops and keeps the partial text.\n\n' +
      '```js\nconst rate = tokens / seconds;\nconsole.log(`${rate.toFixed(1)} tok/s`);\n```\n\n' +
      '| Phase | Simulated |\n|:--|:-:|\n| Prompt reading | yes |\n| Generation | yes |\n';
    const sse = function (objeto) { return 'data: ' + JSON.stringify(objeto) + '\n\n'; };
    const delta = function (campo, texto) {
      return sse({ id: id, choices: [{ index: 0, delta: { [campo]: texto }, finish_reason: null }] });
    };
    const pedacos = function (texto) { return texto.match(/\S+\s*|\s+/g) || []; };
    const fila = [{ atraso: 0, texto: sse({ id: id, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] }) }];
    pedacos(raciocinio).forEach(function (p, i) { fila.push({ atraso: i ? 45 : 120, texto: delta('reasoning_content', p) }); });
    pedacos(resposta).forEach(function (p, i) { fila.push({ atraso: i ? 35 : 200, texto: delta('content', p) }); });
    const saida = fila.length;
    fila.push({ atraso: 60, texto: sse({ id: id, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }) });
    fila.push({ atraso: 10, texto: sse({ id: id, choices: [], usage: { prompt_tokens: 128, completion_tokens: saida, prompt_tokens_details: { cached_tokens: 0 } },
      [MARCA.chaveExtensao]: { metrics: { prefill_tok_s: 1650.0, decode_tok_s: 28.4, setup_ms: 40, ttft_ms: 210, ttft_with_setup_ms: 250, mtp_acceptance: 0.68 } } }) });
    fila.push({ atraso: 0, texto: 'data: [DONE]\n\n' });
    let indice = 0;
    let leuPrompt = false;
    return {
      read: async function () {
        if (!leuPrompt) {
          leuPrompt = true;
          for (let passo = 0; passo <= 10; passo++) {
            atualizarAndamento('Reading the prompt · ' + passo * 10 + '% (demo)', passo / 10);
            await esperar(110, sinal);
          }
        }
        if (indice >= fila.length) return { done: true, value: undefined };
        const item = fila[indice++];
        await esperar(item.atraso, sinal);
        return { done: false, value: codificador.encode(item.texto) };
      }
    };
  }

  iniciarTema();
  carregarConversas();
  elementos.seloDemo.hidden = !estado.demo;
  elementos.abrirConversas.setAttribute('aria-expanded', String(!LARGURA_GAVETA.matches));
  ligarEventos();
  renderizarTudo();
  atualizarCompositor();
  consultarCatalogoModelos();
  agendarConsultaEstado(0);
})();
