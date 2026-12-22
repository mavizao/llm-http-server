# Changelog

## 1.0.0 (unreleased)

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
- Moving the mouse over the dashboard charts redraws only the charts, at most once per frame.
- `reasoning_effort` accepts `max`, the same as `xhigh`.
- An engine can name its thinking efforts, and can send tool calls it has already separated from the text.
- The command line options of the server are in English only: `--port`, `--host`, `--slots`, `--metrics-db`, `--quiet`,
  `--allow-external`, `--allowed-hosts`, `--allowed-origins`, `--token-file`, `--allow-no-token`.
