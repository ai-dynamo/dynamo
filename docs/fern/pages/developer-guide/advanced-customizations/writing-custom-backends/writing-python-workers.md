---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Writing Python Workers in Dynamo
sidebar-title: Writing Python Workers
subtitle: Create custom Python workers and engines for Dynamo
---

> [!NOTE]
> This guide documents the lower-level `@dynamo_worker()`, `register_model()`,
> and `endpoint.serve_endpoint()` path. For new token-in-token-out engines,
> start with [Writing Unified Backends](writing-unified-backends.md). Use this
> path when your integration must own model registration, endpoint serving,
> request handling, or lifecycle behavior directly.

This guide explains how to create your own Python worker in Dynamo.

The [dynamo](https://pypi.org/project/ai-dynamo/) Python library allows you to build your own engine and attach it to Dynamo.

The Python file must do three things:
1. Decorate a function to get the runtime
2. Register on the network
3. Attach a request handler

```
from dynamo.llm import ModelInput, ModelType, register_model
from dynamo.runtime import DistributedRuntime, dynamo_worker

   # 1. Decorate a function to get the runtime
   #
   @dynamo_worker()
   async def worker(runtime: DistributedRuntime):

    # 2. Register ourselves on the network
    #
    endpoint = runtime.endpoint("namespace.component.endpoint")
    model_path = "Qwen/Qwen3-0.6B" # or "/data/models/Qwen3-0.6B"
    model_input = ModelInput.Tokens # or ModelInput.Text if engine handles pre-processing
    model_type = ModelType.Chat # or ModelType.Chat | ModelType.Completions if model can be deployed on chat and completions endpoints
    # Optional last param to register_model is model_name. If not present derives it from model_path
    await register_model(model_input, model_type, endpoint, model_path)

    # Initialize your engine here
    # engine = ...

    # 3. Attach request handler
    #
    await endpoint.serve_endpoint(RequestHandler(engine).generate)

class RequestHandler:

    def __init__(self, engine):
        ...

    async def generate(self, request):
        # Call the engine
        # yield result dict
        ...

if __name__ == "__main__":
    uvloop.install()
    asyncio.run(worker())
```


The `model_path` can be:
- A HuggingFace repo ID, optionally prefixed with `hf://`. It is downloaded and cached locally.
- The path to a checkout of a HuggingFace repo - any folder containing safetensor files as well as `config.json`, `tokenizer.json` and `tokenizer_config.json`.

The `model_input` can be:
- ModelInput.Tokens. Your engine expects pre-processed input (token IDs). Dynamo handles tokenization and pre-processing.
- ModelInput.Text. Your engine expects raw text input and handles its own tokenization and pre-processing.

The `model_type` can be:
- ModelType.Chat. Your `generate` method receives a `request` and must return a response dict of type [OpenAI Chat Completion](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).
- ModelType.Completions. Your `generate` method receives a `request` and must return a response dict of the older [Completions](https://developers.openai.com/api/reference/resources/completions/methods/create).

`register_model` can also take the following kwargs:
- `model_name`: The name to call the model. Your incoming HTTP requests model name must match this. Defaults to the hugging face repo name or the folder name.
- `context_length`: Max model length in tokens. Defaults to the model's set max. Only set this if you need to reduce KV cache allocation to fit into VRAM.
- `kv_cache_block_size`: Size of a KV block for the engine, in tokens. Defaults to 16.
- `runtime_config`: Optional engine capabilities and runtime limits published to the frontend.
- `user_data`: Optional dictionary containing custom metadata for worker behavior (e.g., LoRA configuration). Defaults to None.

See `examples/backends` for full code examples.

### Token Overflow Admission

Generation backends can publish a `token_budget` capability through
`ModelRuntimeConfig`. This lets the frontend reject known-invalid requests with
HTTP 400 before it starts a streaming response:

```python
import json

from dynamo.llm import ModelRuntimeConfig

runtime_config = ModelRuntimeConfig()
runtime_config.set_engine_specific(
    "token_budget",
    json.dumps(
        {
            "combined_limit": max_model_len,
            "reject_prompt_overflow": True,
            "reject_total_overflow": True,
        }
    ),
)
```

Set `combined_limit` to the maximum accepted input and output token count after
subtracting any tokens reserved by the engine. Set `reject_prompt_overflow` when
the engine rejects a prompt that fills or exceeds that limit. Set
`reject_total_overflow` when the engine rejects
`input_tokens + max_output_tokens > combined_limit`.

A `false` flag delegates that overflow case to the backend. The frontend does
not clamp output or truncate prompts. If a backend omits `token_budget`, the
frontend delegates both cases to the backend. It also ignores malformed
`token_budget` metadata with a warning. This default keeps custom backends
compatible, but an over-limit streaming request might begin with HTTP 200
before the backend reports its error.

## Component Names

A worker needs three names to register itself: namespace.component.endpoint

* *Namespace*: A pipeline. Usually a model. e.g "llama_8b". Just a name.
* *Component*: A load balanced service needed to run that pipeline. "backend", "prefill", "decode", "preprocessor", "draft", etc. This typically has some configuration (which model to use, for example).
* *Endpoint*: Like a URL. "generate", "load_metrics".
* *Instance*: A process. Unique. Dynamo assigns each one a unique instance_id. The thing that is running is always an instance. Namespace/component/endpoint can refer to multiple instances.

If you run two models, that is two pipelines. An exception would be if doing speculative decoding. The draft model is part of the pipeline of a bigger model.

If you run two instances of the same model ("data parallel") they are the same namespace+component+endpoint but different instances. The router will spread traffic over all the instances of a namespace+component+endpoint. If you have four prefill workers in a pipeline, they all have the same namespace+component+endpoint and are automatically assigned unique instance_ids.

Example 1: Data parallel load balanced, one model one pipeline two instances.
```
Node 1: namespace: qwen3-32b, component: backend, endpoint: generate, model: /data/Qwen3-32B --tensor-parallel-size 2 --base-gpu-id 0
Node 2: namespace: qwen3-32b, component: backend, endpoint: generate model: /data/Qwen3-32B --tensor-parallel-size 2 --base-gpu-id 2
```

Example 2: Two models, two pipelines.
```
Node 1: namespace: qwen3-32b, component: backend, endpoint: generate, model: /data/Qwen3-32B
Node 2: namespace: llama3-1-8b, component: backend, endpoint: generat, model: /data/Llama-3.1-8B-Instruct/
```

Example 3: Different endpoints.

The KV metrics publisher in VLLM adds a `load_metrics` endpoint to the current component. If the `llama3-1-8b.backend` component above is using patched vllm it will also expose `llama3-1-8b.backend.load_metrics`.

Example 4: Multiple component in a pipeline.

In the P/D disaggregated setup you would have `deepseek-distill-llama8b.prefill.generate` (possibly multiple instances of this) and `deepseek-distill-llama8b.decode.generate`.

## Send Binary Data Between Python Components

A Python client can send a `bytes` field directly to a worker that advertises
the default MessagePack codec. In both snippets below, `runtime` is the
`DistributedRuntime` that `@dynamo_worker()` passes to your function, as in the
example at the top of this page. For example, serve an echo endpoint in the
worker process:

```python
async def echo(request, context):
    yield {"data": request["data"]}


async def serve(runtime):
    endpoint = runtime.endpoint("example.binary.echo")
    await endpoint.serve_endpoint(echo)
```

In another process using the same discovery backend and namespace, call the
endpoint with the original bytes:

```python
async def round_trip(runtime, payload: bytes):
    client = await runtime.endpoint("example.binary.echo").client()
    await client.wait_for_instances()
    stream = await client.generate({"data": payload})
    async for response in stream:
        yield response.data()["data"]
```

With MessagePack the worker receives `bytes` and the client receives `bytes`
back. A worker started with `DYN_REQUEST_PLANE_CODEC=json`, or an older worker
that advertises no codec, receives a list of integers for the same field.

`DYN_TCP_MAX_MESSAGE_SIZE` limits the encoded frame, which includes the rest of
the message as well as your payload, and the default is 32 MiB. For larger
payloads, raise it in both processes before starting them. For example, to send
a 50 MiB `bytes` field with MessagePack, set `DYN_TCP_MAX_MESSAGE_SIZE=67108864`
(64 MiB). JSON encodes bytes as an array of integers, so the same 50 MiB of zero
bytes takes over 100 MiB. See [Runtime Configuration](../../../reference/components/runtime-configuration.mdx)
for frame limits and codec negotiation.

## Migrate Ongoing Requests

A Python worker may need to be shut down promptly, for example when the node running the worker is to be reclaimed and there isn't enough time to complete all ongoing requests before the shutdown deadline.

In such cases, you can signal incomplete responses by raising an `EngineShutdown` exception in your generate loop. This will immediately close the response stream, signaling to the frontend that the stream is incomplete. With request migration enabled (see the [`migration_limit`](../../../kubernetes/fault-tolerance/request-migration.md) parameter), the frontend will automatically migrate the partially completed request to another worker instance, if available, to be completed.

Here's an example of how to implement this in your `RequestHandler`:

```python
from dynamo.llm.exceptions import EngineShutdown

class RequestHandler:

    async def generate(self, request):
        """Generate response, with support for request migration"""
        for result in self.engine.generate_streaming(request):
            # Check if we need to migrate before yielding each token
            if is_shutting_down():
                # Raising EngineShutdown closes the stream and triggers migration
                raise EngineShutdown("Worker shutting down, migrating request")

            yield result
```

When `EngineShutdown` is raised, the frontend receives the incomplete response and can seamlessly continue generation on another available worker instance, preserving the user experience even during worker shutdowns.

For more information about how request migration works, see the [Request Migration Architecture](../../../kubernetes/fault-tolerance/request-migration.md) documentation.

## Request Cancellation

Your Python worker's request handler can optionally support request cancellation by accepting a `context` argument after the `request` argument. This context object allows you to check for cancellation signals and respond appropriately:

```python
class RequestHandler:

    async def generate(self, request, context):
        """Generate response with cancellation support"""
        for result in self.engine.generate_streaming(request):
            # Check if the request has been cancelled
            if context.is_stopped():
                # Stop processing and clean up
                break

            yield result
```

The context parameter is optional - if your generate method doesn't include it in its signature, Dynamo will call your method without the context argument.

For detailed information about request cancellation, including async cancellation monitoring and context propagation patterns, see the [Request Cancellation Architecture](../../knowledge-base/concepts/fault-tolerance/request-cancellation-architecture.md) documentation.
