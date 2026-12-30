# Engine interface

Everything an engine needs is in `llm_http_server.contract`; the docstrings there are the reference, and this page is the tour.
Dependencies go one way: the engine imports the package, never the opposite.

The keys and the enumerated values of the state, the events and the metrics reach the clients as the engine wrote them, so
treat them as part of the public API.

## Composition

| Field of `Composition` | What it is | Default |
|---|---|---|
| `brand` | Name, letter, browser storage prefix, metrics extension key, token variables | required |
| `engine` | The engine | required |
| `switch` | Model catalog and model switch | `NoSwitch`: one model, no switch |
| `readers` | System metric readers | none |

`llm_http_server.app.run(composition, options)` runs the server and returns the process exit code.

## Capabilities

`Engine.capabilities` is fixed while the process lives.

| Field | Meaning |
|---|---|
| `slots` | Simultaneous generations |
| `max_context` | Context tokens per slot |
| `media` | Media the engine reads: `image`, `video`, `pdf` (scanned pages) |
| `parameters` | Optional request parameters it uses: `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `thinking_budget`, `anti_loop`, `ignore_eos`, `cache_prompt`, `frequency_penalty`, `repetition_penalty`, `logit_bias` |
| `default_thinking` | Thinking on when the client does not choose |
| `thinking_efforts` | Thinking efforts it accepts: `low`, `medium` and `xhigh`, or `low`, `high` and `max` |
| `thinking_effort_labels` | Names the chat shows for those efforts, such as `{"medium": "High"}`; without a name, the usual one |
| `default_max_tokens`, `max_output_tokens` | Default and largest output |
| `max_media_tokens` | Media tokens per request, or None |
| `raw_prompt` | The engine takes the `prompt` of `/v1/completions` without the chat template |
| `max_logprobs` | Largest `logprobs` of a request, in a chat or in `/v1/completions`; 0 when the engine does not report them |
| `thinking_history` | The engine puts the `thinking` of the previous answers in the prompt, and takes `preserve_thinking` |
| `structured_output` | Types of `response_format` it obeys: `json_object`, `json_schema` |
| `fill_in_middle` | It takes `suffix` in a raw completion; needs `raw_prompt` |

A parameter outside `parameters` is ignored, and the answer names it in the `x-ignored-parameters` header. The chat page
enables attachments from `media`.

An engine that declares `thinking_history`, `structured_output`, `fill_in_middle`, `frequency_penalty`, `repetition_penalty` or
`logit_bias` is `extended`: it was written for version 1.3.0. Only such an engine gets `thinking_budget` from the Anthropic API,
`logprobs` in a chat, `template_variables` other than `enable_thinking` and `reasoning_effort`, media options, and requests with
`n` above 1. For the others everything works as in 1.2.0.

`max_output_tokens` may be as large as the model allows. `output_budget` only refuses a request when the prompt and the output
it asks for, counted up to 32,000 tokens, do not fit the context; above that the limit is cut to the free context.

## What a request may carry

Every field is optional, and an engine only sees the ones it declares. `llm_http_server.contract` has the exact forms.

- `seed`, `frequency_penalty`, `repetition_penalty`, `logit_bias` and `thinking_budget`. A value that changes nothing, such as
  `frequency_penalty` 0, stays out of the request, so a plain request can keep the fast path of the engine.
- `response_format`. With thinking on, the format is about the answer, after the thinking. With tools, a tool call is a valid
  answer too.
- `thinking` in an `assistant` message: the text the engine sent in the `thinking` events of that answer.
- `template_variables`: `enable_thinking`, `reasoning_effort`, `preserve_thinking` and `add_vision_id`, only the ones given.

A request with `n` above 1 becomes several generations at the same time, each with its own `id`. They share the messages and the
objects returned by `prepare_media`, so an engine must not change them.

## Raw completions

With `raw_prompt`, `/v1/completions` hands over a request with `prompt` (text or a list of token ids) in place of `system` and
`messages`. The engine tokenizes the text without the chat template and without adding a token, and sends the output as
plain `text`, without going through `parse_events`. Without `raw_prompt` the text goes as one `user` message and token ids are
refused.

With `fill_in_middle`, the request may also have `suffix`, and the answer is the text that goes between `prompt` and `suffix`.

When a request, raw or not, has `logprobs`, the engine sends a `logprobs` event before the text of the same tokens, with one item per
generated token: its text, its log probability and the `logprobs` most likely tokens. The values come from the
distribution of the model, before temperature, `top_p` and `top_k`.

`ignore_eos` and `cache_prompt: false` make measurements repeatable: an answer of exactly `max_tokens` tokens and a prompt
computed from the start.

## Methods

| Method | When it runs |
|---|---|
| `check_request(request)` | Before the response is opened. Raise `InvalidRequest` or `ValueError` to answer 400 |
| `count_tokens(request)` | Token counting route |
| `generate(request)` | Generation, inside a slot. Closing the iterator cancels it |
| `state()` | Dashboard, health and metrics; must be cheap and thread safe. An optional `engine_version`, such as `"My engine 1.2"`, appears in the dashboard |
| `model_metadata()` | Every request; override it when `state()` is expensive |
| `sampling_defaults(thinking)` | Values for the sampling fields the client omits |
| `prepare_media(media_item, budget)` | Each media item, while the body is read |
| `start_engine()` | Once, before the server accepts requests. A `phase` other than `ready`, `not_applicable` or `deferred` stops the server |
| `shut_down()` | Once, when the server stops |

`output_budget` and `thinking_active` are the shared rules for the output limit and for thinking. `llm_http_server.tools` and
`llm_http_server.reasoning` turn model text into tool call and thinking events, in the `qwen` and `mistral` formats.

For raw Mistral output with tools enabled, `parse_events` handles each complete JSON value or legacy list item
independently. A schema mismatch rejects that call, not its neighbors. A broken JSON boundary stops parsing: a marker
inside an argument is not a new call. The client gets the accepted calls and any preceding prose. If the turn contains
only malformed calls in `compat`, the client receives a retry message instead of rejected arguments.
The individual validation-only setting can also produce this message. See `tool_diagnostics` for the reason.
`parse_mistral_calls` remains strict for callers that require the entire block to validate.

### Tool recovery

With no tool settings the server uses `recover` with **one additional generation at most**. Set
`LLM_HTTP_TOOL_POLICY` before startup (demo: `--tool-policy`): `recover` enables recovery, `strict` validates
and reports errors without regenerating, and `compat` restores the permissive behavior of earlier releases.
`LLM_HTTP_TOOL_RETRIES` (demo: `--tool-retries`) accepts `1` (default) or `2` only with implicit or explicit
`recover`. Setting it alone is sufficient. To disable retries, select `strict` or `compat` and unset the retry
setting. These are process settings, not client options. Invalid or conflicting settings fail at startup.

Recovery uses strict validation and explicit errors. For one choice with tools, the HTTP queue may regenerate after
an objectively invalid call or a missing mandatory call. It never dispatches tools. A normal text answer in automatic
mode, visible thinking or prose, an accepted call, partial success, stop sequence, output cutoff, cancellation or engine
failure cannot trigger another generation. For a forced call, text is held until the call or the terminal decision.
Multiple choices keep strict validation without regeneration. Raw completions and requests without tools do not retry.

Each attempt uses the original request plus only the current validation feedback. A single representable rejection may
be encoded as a temporary assistant call and a tool validation error with `executed:false`; otherwise a fixed instruction
is appended to the system field. The temporary history is not a public response or a registry field. The server does not
rewrite client history, change sampling, switch models or guarantee cache reuse. Do not treat a retry as authorization.
The client remains responsible for permission checks, side effects and deduplication across separate HTTP requests.

One queue place covers all attempts. The previous iterator closes before the next opens. The retry gate requires at least
32 remaining output tokens, at most 512 additional prompt tokens and less than 120 seconds since admission to execution.
This is a retry deadline, not a hard interruption of a blocking engine call. Identical validation signatures stop retries.
No continuation is attempted without reliable accounting. The normal output limit covers all attempts combined.

A single public start and terminal result cover the request. `usage` counts the original prompt once and all reported
output tokens, including discarded generations. The request registry adds `tool_recovery` for recovery decisions:
`attempts`, `recovered`, `outcome`, `initial_error`, `output_tokens` and `physical` (prompt, actual reuse when reported,
output, duration and reason per completed attempt). In-flight cancellation can leave the last attempt unmeasured.
Exhaustion uses the same error transport as `strict`; no synthetic assistant retry message is added.

### Tool argument and text boundaries

A decoded string stays a string when its declared schema accepts it. To distinguish `oneOf` alternatives the parser
recognizes a bounded subset of `pattern`: anchored ASCII literals (letters, digits, underscores, spaces and hyphens)
or a single anchored ASCII class of letters, digits, underscores and ranges, optionally followed by `?`, `*` or `+`.
Patterns are limited to 256 characters for this check. The server never runs client-supplied regular expressions.
An unresolved discriminator must not cause the parser to guess a different argument type. A definite `anyOf` match
does not depend on the remaining alternatives. This is not general-purpose `pattern` validation.

In Qwen markup an exact declared parameter name takes precedence over a whitespace-trimmed alias. A lone terminal
`<tool_call>` in an ordinary, untruncated automatic response is text, not a request to regenerate. Forced prefixes,
partial function blocks and output-limit cuts still follow their respective protocol rules. Once a Qwen call starts,
the parser holds the suffix until the turn ends or a native call arrives. A later unmatched closing can reveal that
apparent calls were examples inside a raw value. Ambiguous batches are rejected rather than dispatched. In multiline
block values, put structural parameter tags on their own lines. A leading `<function=...>` without the outer opening
is diagnosed as text, never promoted to a call. Mistral markers inside backtick code spans are treated as text.
While withholding output, the parser can emit `generating` phase events to let the queue check cancellation.

### Individual HTTP tool policies

Explicitly setting either legacy variable selects individual mode, with **no regeneration**. In that mode only,
the unspecified switch defaults to `compat`. Do not combine these variables with `LLM_HTTP_TOOL_POLICY` or
`LLM_HTTP_TOOL_RETRIES`. Unset both to use the new default. Unknown values fail startup.

- `LLM_HTTP_TOOL_VALIDATION=strict` validates the complete argument object before dispatch, including `required`,
  nested objects, arrays, local object references, `allOf`, `anyOf` and `oneOf` in the supported subset. Missing fields are not
  filled. Strict HTTP decoding preserves integers in `tools` even when decimal notation would round them;
  a lossy fraction or unsupported numeric range in a tool definition is rejected with HTTP 400.
  This is not a full JSON Schema implementation. An undeclared tool has no argument schema to check;
  `allowed_tools` and specific choices still restrict names. Clients must authorize actions independently.
- `LLM_HTTP_TOOL_ERROR_POLICY=error` suppresses rejected tool payloads and synthetic retry text. If no call or usable
  prose survives, a generation error replaces the normal end event. Non-streaming requests return HTTP 422
  (`invalid_tool_call` in the OpenAI error envelope, `api_error` in Messages). Once streaming has started, the terminal
  event is a Chat Completions error, `response.failed` or a Messages `error`, not a successful completion. Output-limit
  truncation keeps its normal length reason. The server never retries or executes tools. Do not replay an entire turn
  after acting on a partial response. The policy does not rewrite user-supplied history or suppress ordinary model text.

With tools enabled, `recover`, `strict` or either active individual protection suppresses raw `logprobs` events: these tokens
can precede a rejection and cannot be retracted from a stream. Requests without tools keep normal log probabilities.
Strict validation shares a 100,000-visit schema budget across conversion and validation in each parser. An ambiguous
malformed block can quarantine the remaining suffix rather than treating an embedded example as a new operation.

For rejected calls, `tool_validation` in the request registry reports `detected`, `accepted`, `rejected` and `errors`
with a zero-based `call_index` and `code`. Only declared names are included, up to 64 characters and 16 missing names.
An unknown function can be a warning rather than a rejection. Counts refer to recognized candidates, not to unparsed
suffixes after an ambiguous boundary. With either option active, `tool_diagnostics` reports codes instead of legacy
messages. Low-level parsing helpers alone do not apply the server's final emission policy.

An engine that already separates the tool calls sends them in `tool_call` events through `parse_events`, which checks
them against the tools of the request. Under `recover` and `strict`, rejected payloads are not returned as text.
`compat` can expose a malformed direct call as text. Unless explicitly restricted, an unknown name can still reach
the client as a call with a warning. Give each call an `id` that does not
repeat in the conversation, or leave it out and the server creates one.

The `end` event may correct the cache reuse announced in `start`, in `real_engine.reused_tokens` or in `usage`; the
answers and the metrics use the corrected value.

When the server stops, it waits up to 30 seconds for the running generations, closes the ones that are left at their next
event, and then calls `shut_down()`. A generation blocked inside the engine cannot be closed from outside, so `shut_down()`
must be safe while one is still running.

## Media

The server only accepts inline data. It validates base64, MIME type and size (24 MiB per item, 42 MiB per request),
converts a PDF with text in its pages to text (25 MiB of text per request), and calls `prepare_media` for the rest. The engine reserves the tokens of the
item with `budget.reserve(tokens)` as soon as it knows them, before decoding pixels, and returns any object it wants.
That object comes back in the message as `{"type": "media", "media": object}`, in its original position between the texts.

`Media.options` has what the client asked about the item: `fps`, `max_frames` and `do_sample_frames` in a video, `min_pixels` and
`max_pixels` in any item. It is empty when the client asked nothing. Raise `MediaError` for a value the model cannot follow.

A PDF that mixes pages with text and scanned pages comes with `Media.page_texts` and `Media.scanned_pages`. For each page, in
order, the engine writes its entry of `page_texts` exactly as it is and then, when the number of the page (starting at 1) is
in `scanned_pages`, the image of that page. An engine that ignores both fields and reads every page as an image still works.
In a PDF that is scanned from end to end the two fields are empty.

Markers such as `<|image_pad|>` are never added to the text, and never removed from it. An engine whose tokenizer would
read them inside user text as special tokens must neutralize them itself.

## Late system messages

A `system` message after the first turn keeps its position, so the tokens before it do not change between turns and the
prefix cache keeps working. When the chat template refuses it there, the engine converts it in place, for example to a
`user` message wrapped in `<system-reminder>`.

## Multi-model routing

`llm_http_server.core.router_engine.MultiEngineRouter` routes by the request's `model` field and uses a
separate queue per loaded model. Configure `default_model` to select the target for requests without an explicit
model. Use `GET /v1/models` to discover loaded IDs; a catalog entry is not evidence that a model is loaded.
Each route must own a distinct engine instance. Use aliases for multiple names of one resident, not multiple
queues sharing it. Public sampling defaults are captured when the engine is registered. The dashboard and chat
use route IDs even when two adapters report the same internal model name.

A router with a loader supports on-demand loading. Enable it with `ServerOptions.auto_load_lru=True` or
`--auto-load-lru` in a router-enabled integration. When necessary, the router can evict idle models in
least-recently-used order. This option is not supported by a single engine. The local management routes are
`POST /api/model/load` and `POST /api/model/unload`; these are distinct from a single-engine model switch.

## Model switch

The controller receives a `ServerControl` in `bind`. A switch usually goes like this:

1. `request_switch(body)` validates the target and raises `ModelSwitchError(status, message)` when it cannot be done.
2. `control.reserve_switch()` blocks new generations; when it returns False, answer 409.
3. The controller stores the switch state and starts the work.
4. Either `control.request_stop(code)` stops this process, and whoever started it brings up the new model, or an external
   service restarts it. When the start fails, `control.release_switch()` accepts generations again.

`switch_state(state)` must reconcile the stored state with the live engine: it only says `done` when the target is up
and healthy. `timeout_s` tells the web page how long to wait.

## Metric readers

A `MetricsReader` returns metrics by internal name, listed in `llm_http_server.metrics.collector.SYSTEM_METRICS`. The package
has `LinuxHostReader` (CPU and memory) and `AmdSysfsReader` (AMD GPU through sysfs). When two readers give the same metric,
the first in the list wins, so a vendor tool goes before the sysfs reader.

## Metrics file

The engine chooses the default of `--metrics-db` with `add_options(parser, default_database=...)`. An engine that already
has a metrics file must pass its current path there: a file with the older Portuguese names is converted when it is
opened, so the history is kept. Older versions of the engine cannot read it afterwards.
