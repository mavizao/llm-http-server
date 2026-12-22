# Engine interface

Everything an engine needs is in `llm_http_server.contract`; the docstrings there are the reference, and this page is the tour.
Dependencies go one way: the engine imports the package, never the opposite.

Identifiers and internal dictionary keys are in Portuguese. Everything that leaves the process is in English:
`llm_http_server.core.public_api` translates keys and enumerated values once, on the way out.

## Composition

| Field of `Composicao` | What it is | Default |
|---|---|---|
| `marca` | Name, letter, browser storage prefix, metrics extension key, token variables | required |
| `motor` | The engine | required |
| `troca` | Model catalog and model switch | `SemTroca`: one model, no switch |
| `leitores` | System metric readers | none |

`llm_http_server.app.executar(composition, options)` runs the server and returns the process exit code.

## Capabilities

`Motor.capacidades` is fixed while the process lives.

| Field | Meaning |
|---|---|
| `vagas` | Simultaneous generations |
| `contexto_max` | Context tokens per slot |
| `midias` | Media the engine reads: `imagem`, `video`, `pdf` (scanned) |
| `parametros` | Optional request parameters it uses: `top_p`, `top_k`, `seed`, `presence_penalty`, `thinking_budget`, `anti_loop` |
| `raciocinio_padrao` | Thinking on when the client does not choose |
| `esforcos_raciocinio` | Thinking efforts it accepts |
| `rotulos_esforco` | Names the chat shows for those efforts, such as `{"medium": "High"}`; without a name, the usual one |
| `max_tokens_padrao`, `saida_maxima` | Default and largest output |
| `tokens_midia_max` | Media tokens per request, or None |

A parameter outside `parametros` is validated, then ignored. The chat page enables attachments from `midias`.

## Methods

| Method | When it runs |
|---|---|
| `conferir_pedido(pedido)` | Before the response is opened. Raise `PedidoInvalido` or `ValueError` to answer 400 |
| `contar_tokens(pedido)` | Token counting route |
| `gerar(pedido)` | Generation, inside a slot. Closing the iterator cancels it |
| `estado()` | Dashboard, health and metrics; must be cheap and thread safe |
| `metadados_modelo()` | Every request; override it when `estado()` is expensive |
| `padroes_amostragem(raciocinio)` | Values for the sampling fields the client omits |
| `preparar_midia(midia, orcamento)` | Each media item, while the body is read |
| `iniciar_motor()` | Once, before the server accepts requests. A `fase` other than `ready`, `not_applicable` or `deferred` stops the server |
| `desligar()` | Once, when the server stops |

`orcamento_saida` and `raciocinio_ativo` are the shared rules for the output limit and for thinking. `llm_http_server.tools` and
`llm_http_server.reasoning` turn model text into tool call and thinking events, in the `qwen` and `mistral` formats.

An engine that already separates the tool calls sends them in `chamada` events through `interpretar_eventos`, which checks
them against the tools of the request. An invalid call reaches the client as text. Give each call an `id` that does not
repeat in the conversation, or leave it out and the server creates one.

The `fim` event may correct the cache reuse announced in `inicio`, in `motor_real.tokens_reaproveitados` or in `uso`; the
answers and the metrics use the corrected value.

When the server stops, it waits up to 30 seconds for the running generations, closes the ones that are left at their next
event, and then calls `desligar()`. A generation blocked inside the engine cannot be closed from outside, so `desligar()`
must be safe while one is still running.

## Media

The server only accepts inline data. It validates base64, MIME type and size (24 MiB per item, 42 MiB per request),
converts a PDF with a text layer to text (25 MiB of text per request), and calls `preparar_midia` for the rest. The engine reserves the tokens of the
item with `orcamento.reservar(tokens)` as soon as it knows them, before decoding pixels, and returns any object it wants.
That object comes back in the message as `{"tipo": "midia", "midia": object}`, in its original position between the texts.

Markers such as `<|image_pad|>` are never added to the text, and never removed from it. An engine whose tokenizer would
read them inside user text as special tokens must neutralize them itself.

## Late system messages

A `system` message after the first turn keeps its position, so the tokens before it do not change between turns and the
prefix cache keeps working. When the chat template refuses it there, the engine converts it in place, for example to a
`user` message wrapped in `<system-reminder>`.

## Model switch

The controller receives a `ControleServidor` in `vincular`. A switch usually goes like this:

1. `solicitar(corpo)` validates the target and raises `ErroTrocaModelo(status, message)` when it cannot be done.
2. `controle.reservar_troca()` blocks new generations; when it returns False, answer 409.
3. The controller stores the switch state and starts the work.
4. Either `controle.encerrar(code)` stops this process, and whoever started it brings up the new model, or an external
   service restarts it. When the start fails, `controle.liberar_troca()` accepts generations again.

`estado_troca(estado)` must reconcile the stored state with the live engine: it only says `concluido` when the target is up
and healthy. `prazo_s` tells the web page how long to wait.

## Metric readers

A `LeitorMetricas` returns metrics by internal name, listed in `llm_http_server.metrics.collector.METRICAS_SISTEMA`. The package
has `LeitorHostLinux` (CPU and memory) and `LeitorSysfsAmd` (AMD GPU through sysfs). When two readers give the same metric,
the first in the list wins, so a vendor tool goes before the sysfs reader.

## Metrics file

The engine chooses the default of `--metrics-db` with `adicionar_opcoes(parser, banco_padrao=...)`. An engine that already
has a metrics file must pass its current path there: the schema has not changed, so the history is kept.
