# llm-http-server

HTTP server for local inference engines. One package gives an engine:

- the OpenAI API (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`);
- the Anthropic API (`/v1/messages`, `/v1/messages/count_tokens`);
- a dashboard with live metrics (`/`) and a chat (`/chat`);
- a FIFO queue with one generation per slot, a metrics history in SQLite and live model switching;
- safe defaults for the network: loopback only, unless you ask for more.

The package knows nothing about any engine. An engine imports it, implements a small interface and hands it over.
It runs on Windows and Linux with Python 3.11 or later, and has no required dependency.

## Install

```bash
pip install llm-http-server
```

NAPKIN and REDLINE install it with their own installers.

## Try it

The simulated engine needs no GPU:

```bash
python -m llm_http_server --slots 2 --media
```

Open `http://127.0.0.1:8080/` for the dashboard or `http://127.0.0.1:8080/chat` for the chat.

The chat saves conversations in this browser's local storage. It uses IndexedDB to serialize writes from different
tabs. If two tabs change the same conversation, the chat can keep a separate local copy rather than overwrite
either version. If the browser blocks synchronization, the chat warns you and changes stay in the tab only.

## Tool calls

The default is **`recover` with at most one additional generation**. For Chat Completions, Responses and
Messages, the server checks tool arguments against the supported schema subset. If a call is malformed or a
mandatory call is missing, the server can send private structural feedback to the same model before returning
a result. It never runs tools or judges whether the model completed the task. Ordinary text is allowed in
`auto` mode. An extra generation can increase latency and prefill work; all attempts share the output budget.

Set these process environment variables before starting the server:

| Setting | Behavior |
|---|---|
| No tool settings, or `LLM_HTTP_TOOL_POLICY=recover` | Strict validation and up to one retry |
| `LLM_HTTP_TOOL_RETRIES=2` | Allow up to two retries with implicit or explicit `recover` |
| `LLM_HTTP_TOOL_POLICY=strict` | Same validation and explicit errors, no retry |
| `LLM_HTTP_TOOL_POLICY=compat` | Previous permissive behavior, no retry |

**Upgrading:** clients must handle HTTP 422 or a terminal streaming error when no usable result survives.
With tools, `recover` and `strict` suppress raw log probabilities. To keep the previous default, set `compat`
and unset retry and individual switches. Explicit legacy switches retain their independent behavior; do not
combine them with named profiles or retry settings. The simulated server also accepts `--tool-policy` and
`--tool-retries`. See [policy details and retry limits](docs/ENGINE-INTERFACE.md#tool-recovery).

## Use it in an engine

```python
from llm_http_server.app import add_options, options_from, run
from llm_http_server.contract import Brand, Capabilities, Composition, Engine


class MyEngine(Engine):
    capabilities = Capabilities(slots=4, max_context=65536, parameters=frozenset({"top_p", "top_k", "seed"}))
    ...


parser = argparse.ArgumentParser(prog="myengine serve")
add_options(parser)
arguments = parser.parse_args()
brand = Brand(name="MYENGINE", letter="M", storage_prefix="myengine", extension_key="x_myengine",
              token_variables=("MYENGINE_API_TOKEN",))
sys.exit(run(Composition(brand=brand, engine=MyEngine()), options_from(arguments)))
```

[docs/ENGINE-INTERFACE.md](https://github.com/mavizao/llm-http-server/blob/main/docs/ENGINE-INTERFACE.md) describes every method, the request, the events and the state.

## What a request can ask

What works depends on what the engine declares. A parameter it does not support is accepted, and the answer names it in the
`x-ignored-parameters` header.

| Request | OpenAI API | Anthropic API |
|---|---|---|
| JSON answers | `response_format` | `output_config.format` |
| Thinking on or off, and its effort | `reasoning_effort`, `enable_thinking` | `thinking`, `output_config.effort` |
| Most tokens of thinking | `thinking_budget` | `thinking.budget_tokens` |
| Thinking of the previous answers | `reasoning_content` or `reasoning` in the message | `thinking` blocks |
| Sampling | `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias` | the same names |
| Log probabilities | `logprobs`, `top_logprobs` | not available |
| Several answers | `n`, and `best_of` in `/v1/completions`; up to 16 | not available |
| Text before and after a gap | `prompt` and `suffix` in `/v1/completions` | not available |
| Video and image sampling | `fps`, `max_frames`, `do_sample_frames`, `min_pixels`, `max_pixels`, in the part or in `mm_processor_kwargs` | not available |
| Template variables | `preserve_thinking` and `add_vision_id` in `chat_template_kwargs` | not available |

Each of the `n` answers is a generation of its own in the queue. With a `seed`, they use `seed`, `seed` + 1 and so on.
`usage` counts the prompt once and the output of all of them.

## Reasoning history

Generating new reasoning and replaying old reasoning are independent. The server only uses readable history
supplied by the client when the selected engine advertises `thinking_history`. It never reconstructs redacted
or encrypted text. Check `x-ignored-parameters` for unsupported fields. The built-in chat does not resend
reasoning unless you opt in for that conversation and destination model. Only answers attributed to that
model are eligible. Showing an answer's thinking does not enable replay. In ordinary chat, a new user
question starts a turn, so current-turn mode normally sends no previous thinking. The browser sends
`X-Exact-Model: 1` with a named chat request. If routing would substitute another model (including an alias
or a fallback to the only resident), the server returns `409 model_changed` before translating the history.
Clients that omit this header retain the usual routing behavior.

By default the API keeps supplied reasoning for all turns on supported engines. Send
`chat_template_kwargs.preserve_thinking: false` in Chat Completions or `reasoning.context: "current_turn"`
in Responses to keep only reasoning after the last user message, including tool steps. Replaying more history
uses context; removing older reasoning can invalidate a previously cached prefix. See the
[engine contract](docs/ENGINE-INTERFACE.md) for independent feature flags.

## Responses API

`POST /v1/responses` follows the OpenAI Responses API, so the official clients work with it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
response = client.responses.create(model="local", input="Hello!", reasoning={"effort": "low"})
print(response.output_text)
```

- `input` takes a text or a list of items: messages with `input_text`, `input_image` and `input_file`, and the `reasoning`,
  `function_call` and `function_call_output` items of the previous turns. Images and files are always inline.
- `instructions`, `tools` (functions), `tool_choice`, `parallel_tool_calls`, `reasoning.effort`, `text.format`,
  `max_output_tokens`, `temperature`, `top_p`, `top_logprobs`, `include` (`message.output_text.logprobs`), `metadata` and
  `stream` work as in the official API. A forced `tool_choice` turns thinking off, so it cannot come with an effort other
  than `none`.
- The server stores nothing. `store` is accepted and answered as `false`; send the whole history in `input`.
  `previous_response_id`, `conversation`, `background: true`, stored prompts, uploaded files and the tools hosted by OpenAI
  are refused with a 400. Only flat `function` tools are supported. For Codex, select the Responses wire API,
  set `web_search = "disabled"` and disable agent or MCP integrations that emit `namespace` groups. Check the
  actual request: if the client still sends `namespace` or `web_search`, it is not compatible with this endpoint.
- The thinking leaves as `reasoning_text` in the `content` of a `reasoning` item, without summary or encryption. Send the
  item back as it came to keep it in the history.
- `usage.output_tokens_details.reasoning_tokens` is an estimate when there is thinking, marked with `estimated: true`.
- `strict` of a tool has no effect and is answered as `false`.

## Serving multiple models

An engine integration can supply a `MultiEngineRouter` to serve several models on one port. `GET /v1/models`
lists loaded models. Pass the desired identifier in `model` on each request. The chat selects the model for
subsequent messages in that tab; the dashboard can display metrics for a selected model. Single-engine
integrations keep their existing switch behavior. See [routing and loading](docs/ENGINE-INTERFACE.md#multi-model-routing).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--port N` | `8080` | TCP port |
| `--host ADDRESS` | `127.0.0.1` | Listen address |
| `--allow-external` | off | Allow an address outside loopback |
| `--allowed-hosts LIST` | loopback names | Names or addresses accepted in the `Host` header |
| `--allowed-origins LIST` | loopback origins | Origins accepted from browsers |
| `--token-file FILE` | none | File with the API token |
| `--allow-no-token` | off | Allow external access without a token |
| `--metrics-db FILE` | set by the engine | SQLite file for the metrics |
| `--quiet` | off | Turn the access log off |

When listening externally, `--allowed-origins` replaces the implicit list derived from allowed hosts.
Include the server's own browser origin (scheme, host and port) if you use the built-in chat or dashboard.

## Network access

By default the server listens on `127.0.0.1` and needs no token. To reach it from other machines, name the hosts clients
use and set a token:

```bash
python -m llm_http_server --host 0.0.0.0 --allow-external --allowed-hosts localhost,192.168.0.10 --token-file token.txt
```

Without `--allow-external`, without a token or, on a wildcard address, without `--allowed-hosts`, the server refuses to
start and says what is missing. `--allow-no-token` skips the token on a host isolated by a firewall.

API clients send the token as `Authorization: Bearer <token>` or `X-API-Key: <token>`. The web pages ask for it once and
keep a session cookie for 12 hours; a restart asks again. `/health` stays public. Traffic is plain HTTP: on a network you
do not trust, put a TLS proxy in front.

## Limits and shutdown

- A request has 60 seconds to arrive whole, and a client has 60 seconds to take each piece of a response. Generation time is
  not limited.
- The server accepts 256 connections at a time and answers 503 above that.
- A request body can have 64 MiB.
- Keep both sides of the connection open until the response ends, including for streams. Closing just the sending
  side counts as a disconnect. The server checks for disconnects while queued and during generation. An engine
  that is reading a prompt or generating an argument can stop only when it yields control.
- Media limits count the entire request, including history. Start a new conversation or remove older media from
  the history you send if the next attachment would exceed a limit. The server never silently removes attachments.

On SIGTERM or Ctrl+C the server refuses new generations and waits up to 30 seconds for the responses in progress. A second
Ctrl+C, or a second SIGTERM at least 2 seconds later, stops it at once. Give a service manager more than 30 seconds before
it kills the process.

## PDF files

A PDF with a text layer becomes text for any engine. Install the `pdf` extra for the best extraction
(`pip install "llm-http-server[pdf]"`); without it the server uses the `pdftotext` program when it is installed, and a small
built-in parser for simple files otherwise. Install the same extra for AES-encrypted files that open without a
password. Password-protected documents requiring a nonempty password are not supported. A scanned PDF needs an
engine that reads it. With the extra, a nearly full-page image can also identify a scan behind a text stamp;
this heuristic may miss cropped images or images embedded in PDF forms.

In a PDF that mixes pages with text and scanned pages, an engine that reads scanned files gets the text of the first and the
image of the others, in the order of the document. A page with little text that draws something, such as a title over a chart,
counts as scanned. Any other engine gets the text, with a note in each scanned page saying what was not read. Blank pages are
left out; telling them from scanned ones needs the `pdf` extra. The built-in parser does not find scanned pages.

## Development

```bash
pip install -e ".[dev]"
python -m pytest
```

## License

Apache License 2.0. See [LICENSE](https://github.com/mavizao/llm-http-server/blob/main/LICENSE).
