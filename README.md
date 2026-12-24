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
  are refused with a 400.
- The thinking leaves as `reasoning_text` in the `content` of a `reasoning` item, without summary or encryption. Send the
  item back as it came to keep it in the history.
- `usage.output_tokens_details.reasoning_tokens` is an estimate when there is thinking, marked with `estimated: true`.
- `strict` of a tool has no effect and is answered as `false`.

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
- When its client disconnects, a request leaves the queue or stops generating, within about a second. Without a stream, a
  client that closes only its sending side counts as disconnected. A prompt being read is only interrupted when the engine
  hands over the next event.

On SIGTERM or Ctrl+C the server refuses new generations and waits up to 30 seconds for the responses in progress. A second
Ctrl+C, or a second SIGTERM at least 2 seconds later, stops it at once. Give a service manager more than 30 seconds before
it kills the process.

## PDF files

A PDF with a text layer becomes text for any engine. Install the `pdf` extra for the best extraction
(`pip install "llm-http-server[pdf]"`); without it the server uses the `pdftotext` program when it is installed, and a small
built-in parser for simple files otherwise. A scanned PDF needs an engine that reads it.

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
