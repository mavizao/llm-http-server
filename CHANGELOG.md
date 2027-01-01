# Changelog

## 1.5.0 (2027-01-01)

- Decouple reasoning history from optional HTTP features. An engine declaring only `thinking_history` must
  explicitly opt into unrelated extensions with `http_features`. Chat and Responses log probabilities now
  require chat support, not just a raw tokenizer. Expose history support per model and let chat users opt in.
- Honor current-turn reasoning before template adaptation unless the engine handles scope. Report ignored
  fields in Messages token counts too. Match complete, consecutive tool-result batches to call order by default.

- **Several models without an option.** `--auto-load-lru` was removed, with `ServerOptions.auto_load_lru` and the
  parameters of the same name in `create_server` and `MultiEngineRouter`. A request never loads or unloads a model: a
  cataloged model that is not loaded gets 404, and 503 while it is being loaded or replaced.
- The model dropdowns of the dashboard and of the chat load a model next to the others or in place of one of them, with a
  confirmation and the elapsed time. The dashboard also unloads a model and changes its slots and context.
- `POST /api/model/load` accepts `replace` (the loaded model to unload first) and `profile` (slots and context, also for a
  model that is already loaded) in place of `evict_lru`, and answers `replaced` in place of `evicted`. Nothing is
  unloaded before the checks pass. When the load fails, or the session of the new model does not open, the replaced model
  comes back with the slots and context it had, or with what fits, and the answer says which.
- A loader can call `MultiEngineRouter.wait_for_change()` before it opens a session, and `stop_loads()` refuses new loads
  before a stop. `memory_fits` gets the requested profile as a third argument when it takes one.
- An engine can implement `pending_work()` to report a session that is still opening or a cancelled request that is still
  finishing. A model is not unloaded, replaced or resized while its session opens: the answer is 409.
- `MultiEngineRouter` accepts `conflicts(target, loaded)` for models that cannot be loaded together, such as two modes of
  the same weights. `/api/state` reports `loading_models`, and no longer `auto_load_lru`, `lru_order` and `last_used_at`.
- With an explicit catalog and one model loaded, a request with a name outside the catalog goes to that model.
- The model dropdowns no longer show the number of layers and experts under each model.

## 1.4.0 (2026-12-30)

- **Default behavior change:** tool requests now use `recover` with at most one private regeneration for eligible
  structural errors. All attempts share one admission and output budget. No tool is executed by the server.
  `LLM_HTTP_TOOL_RETRIES=2` allows a second retry. Set `LLM_HTTP_TOOL_POLICY=strict` for validation without
  regeneration or `LLM_HTTP_TOOL_POLICY=compat` to retain the former default. Explicit individual switches are honored.
- With `recover` or `strict`, validate required arguments and nested schemas, suppress raw tool log probabilities,
  and report unresolved invalid calls via HTTP 422 or a terminal stream error instead of synthetic assistant text.
  The request registry includes structural diagnostics and physical attempt costs when recovery is considered.
- Preserve decoded strings in supported discriminated unions, exact Qwen parameter names and isolated literal Qwen
  opening tags in automatic mode.
- In the `qwen` format, a `</tool_call>` alone in a line of an argument no longer cuts the call when the call is properly closed
  later. A file that shows calls in both the Hermes and the Qwen formats is now written whole, instead of having its example sent
  to the client as a real call. Ambiguous boundaries reject the held batch. Preserve inline parameter examples in
  multiline values and diagnose a missing outer opening without promoting prose to a call.
- Resolve local references in array items and Qwen parameters, including `allOf` field wrappers. In `compat`,
  nested required fields discriminate union branches without making ordinary missing fields fatal.
- Check for disconnects in streaming queues and during long tool arguments. Replace isolated Unicode surrogates
  in prompt text and reject them in structured data.
- Serialize chat history writes across tabs, preserve conflicting versions and reject incomplete attachment responses.
  The dashboard distinguishes slots with the same index and shows the selected model's rates and state.
- Validate sampling defaults before exposing a loaded model, preserve canonical routing IDs, and defer engine
  cleanup while requests are still active. Do not expose engine exceptions to anonymous health checks with auth enabled.
- Preserve exact numeric constraints in Anthropic tool additions and reject non-finite values in Responses output fields.
- Improve blank and scanned PDF page detection, including scans with stamps. The `pdf` extra now includes AES
  support for files that open without a password. Media limit errors explain how conversation history counts.
- Several models on one port: `llm_http_server.core.router_engine.MultiEngineRouter` holds one queue per loaded model and sends each
  request to the engine named in its `model` field. `/v1/models` lists every loaded model. `ServerOptions.auto_load_lru` and
  `--auto-load-lru` load a model of the catalog on demand and unload idle ones, the least recently used first.
- A client that leaves a stream of `/v1/chat/completions` or `/v1/responses` while the prompt is being read frees its slot at the
  next progress event of the engine, and no longer only at the first token.
- Chat with several models: choosing a model only changes the `model` of the next messages of that tab, and the header, the media and
  the thinking efforts follow the chosen model. A server with one model still switches it through `POST /api/model/switch`.
- Dashboard with several models: the model dropdown chooses which loaded model the top bar and the summary show, and no longer asks
  for a switch that the server refuses.
- A catalog entry with `largest_context_on_switch` true tells the chat and the dashboard that a switch without a profile loads the
  largest context that fits in memory. Without the field, they show the default profile, as before.

## 1.3.1 (2026-12-29)

- Stream each server-sent event immediately and disable Nagle buffering on supported connections.
- Context overflow messages use the `prompt is too long:` prefix when the prompt limit can be reported, so
  clients can recognize the error and compact the conversation.

- Mistral: one schema error no longer turns an entire batch of tool calls into assistant text. Complete calls survive;
  malformed JSON stops recovery at the ambiguous tail. If the model emits only invalid calls, the client gets a retry
  message instead of raw tool syntax. Rejections are recorded in `tool_diagnostics`.
- Responses enforces `allowed_tools` on output as well as input, rejects invalid tool names before filtering and
  does not attribute generated log probabilities to server-written retry messages.
- Tool arguments reject duplicate JSON keys, unpaired surrogates, lossy decimal conversions and values outside
  schema union constraints. Qwen accepts CRLF delimiters and rejects ambiguous adjacent parameters.
- Unless restricted by the request, an unknown function reaches the client as a call so it can report the mistake
  to the model. Qwen parameters stay text; Mistral retains the JSON types. `tool_diagnostics` records the reason.
- In the `qwen` format, `</tool_call>` and `</parameter>` in the middle of a line, or in a call written inside the value of an
  argument, no longer cut the call. Alone in a line they still close it.
- When a value has a `<tool_call><function=...><parameter=...>` in the middle of a sentence that may be a mention or another
  call, the call and the rest of the answer return as text.
- A generation that stops at the output limit right after a `</tool_call>` returns that call as text, since the value of an
  argument could go on after it.
- `<tool_call>` mentioned in the text of an answer no longer prevents the call that follows, and a repeated `<tool_call>` is
  dropped.
- `True` and `False` are accepted in a boolean parameter, besides `true` and `false`. A parameter that accepts text keeps them
  as text.
- A parameter without its `</parameter>` no longer takes in the next one: the call returns as text.

## 1.3.0 (2026-12-24)

An engine that declares none of the capabilities below behaves as in 1.2.0, except for the new header and for a PDF that mixes
text and scanned pages.

- `POST /v1/responses`: the OpenAI Responses API, without stored responses.
- `response_format` with `json_object` or `json_schema` in the OpenAI routes, and `output_config.format` or `output_format` in
  the Anthropic API, for an engine that declares `Capabilities.structured_output`.
- The thinking of the previous answers goes back to an engine that declares `Capabilities.thinking_history`:
  `reasoning_content` or `reasoning` in the OpenAI API, `thinking` blocks in the Anthropic API. `chat_template_kwargs` accepts
  `preserve_thinking` and `add_vision_id`.
- `frequency_penalty`, `repetition_penalty` and `logit_bias`, for an engine that declares them in `Capabilities.parameters`.
- `n` in both OpenAI routes and `best_of` in `/v1/completions`, up to 16, with and without a stream.
- `logprobs` and `top_logprobs` in `/v1/chat/completions`. `Capabilities.max_logprobs` no longer needs `raw_prompt`.
- `suffix` in `/v1/completions`, for an engine that declares `Capabilities.fill_in_middle`.
- `thinking.budget_tokens` of the Anthropic API reaches the engine as `thinking_budget`, which may now be 0, and
  `output_config.effort` becomes the nearest effort the engine has. `reasoning_effort` accepts `off`, the same as `none`.
- `fps`, `max_frames`, `do_sample_frames`, `min_pixels` and `max_pixels`, in an image or video part or in
  `mm_processor_kwargs`, reach the engine in `Media.options`.
- A PDF that mixes pages with text and scanned pages no longer loses the scanned ones in silence. They reach an engine that reads
  `pdf` as images, between the texts of the other pages (`Media.page_texts` and `Media.scanned_pages`), and any other engine
  as a note. This also applies when most of the pages are scanned: such a file used to be read only as images, or refused.
  `POST /api/attachments/extract` answers `scanned_pages`, and the chat page sends such a file inline.
- The dashboard shows the versions of the HTTP server and of the engine, when the engine reports it in `engine_version`.
  `/api/state` has both.
- The `x-ignored-parameters` header names the parameters of the request the engine does not support.
- An engine with `max_output_tokens` above 32,000 never refuses a request for lack of context that it would accept with
  32,000: the part above that is cut to the free context.

## 1.2.0 (2026-12-23)

- `/v1/completions` can hand the prompt to the engine as it came, without the chat template, as text or as a list of token
  ids. It needs an engine that declares `Capabilities.raw_prompt`; the others keep getting the text as a `user` message.
- `/v1/completions` answers `logprobs`, asked with `logprobs: N` or with `logprobs: true` and `top_logprobs: N`, in an engine
  that declares `Capabilities.max_logprobs`.
- `ignore_eos` and `cache_prompt` are accepted by both OpenAI routes and by the Anthropic API, and reach an engine that
  declares them in `Capabilities.parameters`.

## 1.1.0 (2026-12-22)

- `min_p`, from 0 to 1, is accepted by both APIs and reaches an engine that declares it in `Capabilities.parameters`. The
  engine may also give its default in `sampling_defaults`.
- An engine whose thinking efforts are `low`, `high` and `max` gets the level the client asked for: `high` stays `high`,
  `medium` becomes `high` and `xhigh` becomes `max`. Nothing changes for engines with `low`, `medium` and `xhigh`.

## 1.0.1 (2026-12-22)

- A request without a stream stops generating when its client disconnects. Until now only a request still waiting in the
  queue was stopped, and an abandoned generation held its slot until the end.

## 1.0.0 (2026-12-22)

First version, merged from the HTTP servers of NAPKIN and REDLINE.

### What changes for NAPKIN users

- **Network access needs a token.** Listening outside loopback (for example on `0.0.0.0`) is refused until you pass
  `--allow-external`, `--allowed-hosts` with the names or addresses clients use, and a token (`--token-file`). Servers on
  `127.0.0.1`, the default, are not affected.
- Requests whose `Host` header is not accepted are refused. Behind a reverse proxy, list its host name in
  `--allowed-hosts`.
- The chat accepts images, and both APIs accept PDF files with a text layer.
- `search_result`, `tool_reference` and `compaction` blocks are accepted in the Anthropic API.
- System messages sent in the middle of a conversation keep their position.
- Attached text is no longer cut at 400,000 characters.
- `top_p: 0` is accepted.

### What changes for REDLINE users

- `max_tokens` above the largest output is reduced to it instead of being refused.
- OpenAI answers have `timings`.
- `seed`, `thinking_budget` and `anti_loop` are validated.
- The dashboard and the chat work with a token: they ask for it on a login page.
- Generations are blocked as soon as a model switch starts.
- The GPU temperature comes from the edge sensor when the board has more than one; it used to be the junction sensor.

### What changes for both

- Stopping the server waits up to 30 seconds for the responses in progress, instead of cutting them.
- A request must arrive within 60 seconds, and at most 256 connections are open at a time.
- A streamed request refused by a model switch gets status 503 (OpenAI) or 529 (Anthropic), not an error inside a 200.
- A client that disconnects while waiting leaves the queue, with or without a stream.
- The reported cache use is the real one at the end of the generation. In Anthropic streams, `message_delta` carries it.
- A `tool_choice` with a named function only returns calls of that function.
- Fields of the wrong type are refused with 400: `model` (OpenAI), `stream`, `stop_sequences` and `is_error` (Anthropic),
  and `arguments` that are not the JSON of an object.
- PDF files with text count in the 42 MiB limit of a request, and their text is limited to 25 MiB in total.
- The chat no longer slows down as a long answer streams: only the last block of the text is rendered again.
- The chat keeps the starting number of a numbered list and accepts code in the label of a link, and the typing cursor
  follows the text inside lists.
- A tooltip of the live charts follows the chart when the mouse is still.
- Tool arguments with more than 200 levels of nesting return as text.
- When the connection is cut in the middle of an answer, the chat keeps the partial text and shows an error.
- The chat says when the storage of the browser is full and a conversation could not be saved.
- Two tabs of the chat no longer overwrite the conversations of each other.
- The chat opens when the browser blocks its storage, and says that the conversations will not be kept.
- The sample chat (`?demo=1`) reads attached files in the browser and sends nothing to the server.
- Requests per minute are counted by the server, over the requests that finished in the last minute.
- The dashboard says when the history stopped updating, instead of only keeping the last chart.
- `1.0` is accepted where a tool asks for an integer, and is sent as `1`.
- A request cancelled before it starts shows in the history.
- Moving the mouse over the dashboard charts redraws only the charts, at most once per frame.
- `reasoning_effort` accepts `max`, the same as `xhigh`.
- An engine can name its thinking efforts, and can send tool calls it has already separated from the text.
- The command line options of the server are in English only: `--port`, `--host`, `--slots`, `--metrics-db`, `--quiet`,
  `--allow-external`, `--allowed-hosts`, `--allowed-origins`, `--token-file`, `--allow-no-token`.
- The routes used by the dashboard and the chat have English names and fields; the old names no longer exist:

  | Before | Now |
  |---|---|
  | `GET /api/estado` | `GET /api/state` |
  | `GET /api/metricas` (events `metricas` and `fim`) | `GET /api/metrics` (events `metrics` and `end`) |
  | `GET /api/historico?janela=` | `GET /api/history?window=` |
  | `GET /api/requisicoes?limite=` | `GET /api/requests?limit=` |
  | `GET /api/modelos` | `GET /api/models` |
  | `GET /api/modelo/troca` | `GET /api/model/switch` |
  | `POST /api/modelo/trocar` (`modelo`, `perfil`) | `POST /api/model/switch` (`model`, `profile`) |
  | `POST /api/motor/iniciar` | `POST /api/engine/start` |
  | `POST /api/anexos/extrair` (`nome`, `conteudo_base64`, `tipo_mime`) | `POST /api/attachments/extract` (`name`, `content_base64`, `mime_type`) |
  | header `X-Solicitacao-Local` | header `X-Local-Request` |

- The metrics file is converted to English names the first time this version opens it, and the chats and settings saved in
  the browser are converted when a page opens. Nothing is lost, but older versions cannot read them afterwards.
