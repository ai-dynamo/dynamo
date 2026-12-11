---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Custom Chat Processors
subtitle: Serve chat requests with your own Python chat engine inside the Dynamo Frontend.
---

A custom chat processor replaces Dynamo's chat preprocessing and response building with your own
Python code, as the built-in `vllm` and `sglang` processors do. Dynamo still serves HTTP, routes each
request to a worker, and streams the result back. Use one when your workers need a request shape or
a rendering step that no built-in processor provides.

The Frontend loads the processor named by `--dyn-chat-processor` (env var `DYN_CHAT_PROCESSOR`).
Any value other than `dynamo`, `vllm` or `sglang` names a custom processor:

- A name registered under the `dynamo.frontend.chat_processors` entry-point group, recommended for
  packaged processors.
- A direct `module:function` path for development.

## Write a processor

A processor is a provider function. The Frontend calls it once at startup, inside its event loop,
with the parsed Frontend configuration and the `--dyn-chat-processor-config` JSON object (empty when
unset). It returns a chat engine factory.

The Frontend calls the factory for each token-input model when its first worker registers, and
again if the model's card changes. The factory returns a `PythonAsyncEngine` that serves
`/v1/chat/completions`, `/v1/responses` and `/v1/messages` for that model. `/v1/completions` keeps
Dynamo's own preprocessing. If the factory raises, the Frontend retries with backoff and serves the
model once it succeeds. A model whose workers register with text input preprocesses requests
itself, so its chat requests go straight to a worker and skip the processor.

```python
# my_processor.py
import asyncio

from dynamo.llm import PythonAsyncEngine


class MyChatEngine:
    def __init__(self, routed_engine, options):
        self._routed_engine = routed_engine
        self._options = options

    async def generate(self, request, context=None):
        preprocessed = ...  # render and tokenize `request`
        stream = await self._routed_engine.generate(preprocessed, context=context)
        async for item in stream:
            ...  # build and yield OpenAI chat completion chunks


def provider(config, options):
    async def chat_engine_factory(instance_id, mdc, routed_engine):
        engine = MyChatEngine(routed_engine, options)
        return PythonAsyncEngine(engine.generate, asyncio.get_running_loop())

    return chat_engine_factory
```

The factory receives:

- `mdc`, the model's deployment card. `mdc.runtime_config()` returns what the worker published when
  it registered, its `runtime_data` included, and `mdc.local_dir()` the model's downloaded files.
- `routed_engine`, which sends a preprocessed request to a worker through Dynamo's router:
  `await routed_engine.generate(request, context=context)`.

### What Dynamo fills in

A processor sets what depends on its own rendering: `model`, `token_ids`, and any stop tokens,
guided decoding, logprobs or multimodal fields it uses. When it passes the request's `context`,
`routed_engine.generate` completes the preprocessed request from the client's original request
before routing it. A field the processor sets is kept. A field it leaves out, or sets to `None`,
is filled.

| Filled when unset | From |
|---|---|
| `agent_context`, `image_cache_scope` | The request's session headers |
| `routing` (worker targets, priority, expected output tokens, routing constraints, LoRA name, cache salt), `router`, `request_timestamp_ms`, `mdc_sum` | `nvext` and the model card |
| `stop_conditions`: `max_tokens`, `min_tokens`, `ignore_eos`, `max_thinking_tokens` | The request |
| `sampling_options`: `n`, `temperature`, `top_p`, `seed`, `logit_bias`, and the presence, frequency and repetition penalties | The request |
| `extra_args.nvext`: `extra_fields`, `metadata_upload`, `cache_salt` | `nvext` |
| `extra_args.sampling_options`: `allowed_token_ids`, `bad_words_token_ids`, `logprob_token_ids`, `vllm_xargs`, `detokenize` | The request |

Dynamo never fills the fields that only the processor can decide: `token_ids`, stop strings and
stop token IDs, `sampling_options.guided_decoding`, `top_k` and `min_p` (an engine turns these
two off itself, for example for greedy sampling), `output_options`, `eos_token_ids`,
`annotations`, `require_reasoning` and the multimodal fields.

The router and the worker use one cache salt. A salt the processor sets in `routing.cache_salt`
or in `extra_args.nvext.cache_salt` is written to both. Otherwise both get the client's.

With or without `context`, `routed_engine.generate` checks the engine's token budget against the
length of `token_ids` and the request's `max_tokens` after completion. A request that does not
fit raises `RoutedEngineError`, which the Frontend returns as a context-length error.

### What a processor yields

A processor can yield finished OpenAI chat completion chunks, which the Frontend sends on as they
are. It can instead yield parsed steps and let Dynamo build the chunks: the id, the role, usage,
the finish reason, `nvext` and the Frontend's metrics. The built-in `vllm` and `sglang` processors
do this. A stream is one or the other from its first item on; an item of the other kind after
that is an error. Yield parsed steps only after `routed_engine.generate` returns: Dynamo reads
the prompt length when the first one arrives.

A parsed step is a dict tagged `_dynamo_parsed`:

```python
yield {
    "_dynamo_parsed": True,
    "index": 0,                      # the choice
    "delta": {"content": "Hello"},   # content, reasoning_content, refusal, tool_calls
    "token_ids": [9906],             # the generated tokens this step accounts for
    "prompt_token_ids": [1, 2, 3],   # the expanded prompt; first step only
    "finish_reason": "stop",         # only on the step that ends the choice
}
```

| Field | Meaning |
|---|---|
| `index` | The choice this step belongs to. A step without one belongs to choice `0`. |
| `delta` | The `content`, `reasoning_content`, `refusal` and `tool_calls` parsed in this step. Omit it for a step that only accounts for tokens. |
| `token_ids` | The generated tokens the step accounts for. Dynamo counts them as completion tokens, so report each token once, and leave out tokens that follow a stop the processor matched. |
| `finish_reason` | The engine's `finish_reason` for the choice, or `"stop"` when the processor matched a stop itself. Dynamo reports `tool_calls` for a choice that called a tool and then stopped. |
| `stop_reason` | The stop string or token ID that ended the choice. |
| `logprobs` | The OpenAI `logprobs` object for the tokens behind `delta`. |
| `prompt_token_ids` | The prompt the processor tokenized, as the engine will run it: placeholders expanded, lining up with the `token_ids` beside it. Dynamo uses it only where its own record of the routed prompt is not already the engine's — in practice a prompt carrying media, where the routed sequence holds one placeholder per medium. For a text prompt Dynamo reports the routed prompt whether or not a step carries this field. Send it on the first step; Dynamo keeps the first value it has. Omit it rather than send a sequence the engine will change — a prompt the worker still has to expand, or one a backend will truncate for itself. |
| `completion_usage`, `engine_data` | The engine's own values from the item the step was parsed from. Dynamo reads the prompt token count, cached tokens and prompt logprobs from them. |
| `reasoning_tokens` | The choice's running count of reasoning tokens, when the processor's parser counts them. Sending it with the step that ends the choice is enough. |
| `completion_token_ids` | The IDs to return as `nvext.completion_token_ids` with this step, when they differ from `token_ids`. |

## Register and run it

For an installable package, register the provider under the `dynamo.frontend.chat_processors`
entry-point group. The entry-point name is the value passed to the Frontend.

```toml
# pyproject.toml
[project.entry-points."dynamo.frontend.chat_processors"]
my-processor = "my_processor:provider"
```

Start the Frontend with the processor and its settings:

```bash
python -m dynamo.frontend --dyn-chat-processor my-processor \
  --dyn-chat-processor-config '{"render_workers": 8}'
```

During development, pass the module path instead of a registered name:

```bash
python -m dynamo.frontend --dyn-chat-processor my_processor:provider
```

The Frontend rejects a name that resolves to nothing when it parses its arguments, and lists the
registered processors. A custom processor runs only with the HTTP Frontend, not with
`--interactive` or `--kserve-grpc-server`.

## Errors

An exception your engine raises becomes the HTTP error response:

- Raise `dynamo.llm.exceptions.InvalidArgument(message)` to reject a request with HTTP 400 and
  show `message` to the client.
- Raise `dynamo.llm.HttpError(code, message)` for another status. The client receives a 4xx, 503, 504, or the configured overload status (529 by default) unchanged. Other 5xx errors return 500. Only a fixed set of safe messages, such as the [image-download advice](../../../../reference/components/frontend-configuration.mdx#streaming-errors), is returned verbatim. Other messages are logged and replaced with generic text for the status.
- A worker's error reaches your engine from `routed_engine` as `InvalidArgument` for a rejected
  request, and as `dynamo.llm.exceptions.RoutedEngineError`, a `ValueError`, for any other
  classified error. Re-raise it unchanged, or let it escape, to retain the worker's classification
  and any message the worker explicitly marks for clients. Without such a message, the client
  receives generic text. Classified errors include unavailable-worker errors (503), deadlines (504),
  and overload (529 by default). Before streaming headers are committed, the classification sets
  the HTTP status; afterward, it is reported as a stream error under the committed HTTP status.

## Response headers

To set an HTTP response header, call `context.set_response_header(name, value)` before your
engine's first yield, or before it raises:

```python
from dynamo.llm.exceptions import InvalidArgument


async def generate(request, context):
    context.set_response_header("x-my-header", "value")
    raise InvalidArgument("refused")
    yield  # unreachable; makes `generate` an async generator
```

The header is on the response, error responses included, when the Frontend reads your engine's
stream before it commits the response. That is every non-streaming `/v1/chat/completions` request,
and a streaming one only while a configured pre-commit wait is active. The wait is disabled by
default; set `DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS` to a positive number of milliseconds to enable it.

Otherwise the call returns `False` and sets nothing. That covers a streaming request with the
wait disabled or already expired, a call made after a streaming response has started, and every
`/v1/responses` and `/v1/messages` request.

When the response can carry the header, the call raises `ValueError` for a name or value that is
not a valid header, and for a header that the HTTP layer owns (`content-type`, `content-length`,
`content-encoding`, `x-request-id` and hop-by-hop headers).
