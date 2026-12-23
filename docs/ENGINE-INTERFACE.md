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
| `media` | Media the engine reads: `image`, `video`, `pdf` (scanned) |
| `parameters` | Optional request parameters it uses: `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `thinking_budget`, `anti_loop`, `ignore_eos`, `cache_prompt` |
| `default_thinking` | Thinking on when the client does not choose |
| `thinking_efforts` | Thinking efforts it accepts: `low`, `medium` and `xhigh`, or `low`, `high` and `max` |
| `thinking_effort_labels` | Names the chat shows for those efforts, such as `{"medium": "High"}`; without a name, the usual one |
| `default_max_tokens`, `max_output_tokens` | Default and largest output |
| `max_media_tokens` | Media tokens per request, or None |
| `raw_prompt` | The engine takes the `prompt` of `/v1/completions` without the chat template |
| `max_logprobs` | Largest `logprobs` of `/v1/completions`; 0 when the engine does not report them |

A parameter outside `parameters` is validated, then ignored. The chat page enables attachments from `media`.

## Raw completions

With `raw_prompt`, `/v1/completions` hands over a request with `prompt` (text or a list of token ids) in place of `system` and
`messages`. The engine tokenizes the text without the chat template and without adding a token, and sends the output as
plain `text`, without going through `parse_events`. Without `raw_prompt` the text goes as one `user` message and token ids are
refused.

When the request has `logprobs`, the engine sends a `logprobs` event before the text of the same tokens, with one item per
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
| `state()` | Dashboard, health and metrics; must be cheap and thread safe |
| `model_metadata()` | Every request; override it when `state()` is expensive |
| `sampling_defaults(thinking)` | Values for the sampling fields the client omits |
| `prepare_media(media_item, budget)` | Each media item, while the body is read |
| `start_engine()` | Once, before the server accepts requests. A `phase` other than `ready`, `not_applicable` or `deferred` stops the server |
| `shut_down()` | Once, when the server stops |

`output_budget` and `thinking_active` are the shared rules for the output limit and for thinking. `llm_http_server.tools` and
`llm_http_server.reasoning` turn model text into tool call and thinking events, in the `qwen` and `mistral` formats.

An engine that already separates the tool calls sends them in `tool_call` events through `parse_events`, which checks
them against the tools of the request. An invalid call reaches the client as text. Give each call an `id` that does not
repeat in the conversation, or leave it out and the server creates one.

The `end` event may correct the cache reuse announced in `start`, in `real_engine.reused_tokens` or in `usage`; the
answers and the metrics use the corrected value.

When the server stops, it waits up to 30 seconds for the running generations, closes the ones that are left at their next
event, and then calls `shut_down()`. A generation blocked inside the engine cannot be closed from outside, so `shut_down()`
must be safe while one is still running.

## Media

The server only accepts inline data. It validates base64, MIME type and size (24 MiB per item, 42 MiB per request),
converts a PDF with a text layer to text (25 MiB of text per request), and calls `prepare_media` for the rest. The engine reserves the tokens of the
item with `budget.reserve(tokens)` as soon as it knows them, before decoding pixels, and returns any object it wants.
That object comes back in the message as `{"type": "media", "media": object}`, in its original position between the texts.

Markers such as `<|image_pad|>` are never added to the text, and never removed from it. An engine whose tokenizer would
read them inside user text as special tokens must neutralize them itself.

## Late system messages

A `system` message after the first turn keeps its position, so the tokens before it do not change between turns and the
prefix cache keeps working. When the chat template refuses it there, the engine converts it in place, for example to a
`user` message wrapped in `<system-reminder>`.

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
