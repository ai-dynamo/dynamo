---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Life of a Request
subtitle: Follow one request from the HTTP API through the frontend, router, and workers, and back
---

A chat request passes through two Dynamo processes in an aggregated deployment, the frontend and one worker, and through three in a disaggregated deployment, where a prefill worker and a decode worker share it. Knowing which component handles each step tells you where to look when a request is slow or fails, and which setting changes that step. For the transports underneath (discovery, request plane, event plane), see [Runtime and Communication Planes](architecture.md).

![A client sends an HTTP request to the Dynamo frontend (step 1). Inside the frontend the preprocessor applies the chat template and tokenizes, the migration stage records the request so it can be retried on another worker, the prefill router handles disaggregated handoff, and the router picks a worker from KV overlap and load (step 2). In disaggregated mode the prefill router sends the request to a prefill worker (step 3), which computes the prompt's KV cache and returns transfer metadata (step 4). The router then sends the request with that metadata to a decode worker (step 5), which receives the KV blocks from the prefill worker over NIXL (step 6; with vLLM the decode worker pulls them, with SGLang and TensorRT-LLM the prefill worker pushes them) and streams tokens back through the frontend, which detokenizes and parses them, to the client (step 7). Workers publish KV events (blocks stored or removed) on the event plane, and the router updates its index of cached blocks for the next request (step 8). In aggregated mode steps 3, 4 and 6 do not happen: one worker runs prefill and decode.](../../../../../assets/img/concepts-life-of-a-request.svg)

## Inside the Frontend

The frontend is one process that serves the OpenAI- and Anthropic-compatible HTTP API (port 8000 by default) and runs each request through a fixed pipeline of stages. On the way in:

1. **Request** (diagram step 1). The client sends a request such as `POST /v1/chat/completions`.
2. **Preprocess** (step 2, through to the router). The preprocessor applies the model's chat template, tokenizes the prompt, and validates the request against the model's limits.
3. **Migration.** The migration stage records the request and the tokens generated so far, so that it can resend the request to another worker if the current one fails mid-stream. It is off until you set `--migration-limit` above 0; see [Request Migration](../fault-tolerance/request-migration-architecture.md).
4. **Prefill router.** In a disaggregated deployment, the prefill router runs the prefill leg (next section). With no prefill workers registered, it passes the request straight through.
5. **Router.** The router picks the worker that runs the request. `--router-mode` sets the policy: `round-robin` is the default, and `kv` scores each worker by how much of the prompt it already holds in KV cache and how busy it is. See [KV-Aware Routing](kv-aware-routing.md).

On the way out, the same stages run in reverse on the token stream: the frontend detokenizes, applies stop conditions, runs the tool-call and reasoning parsers, and streams the response to the client.

## Aggregated Mode

In aggregated mode, one worker runs both prefill and decode:

1. The router sends the tokenized request to the chosen worker's `generate` endpoint over the request plane.
2. The worker's engine (vLLM, SGLang, or TensorRT-LLM) computes the prompt's KV cache and generates tokens, streaming each one back over the request plane.
3. The frontend turns the token stream into the HTTP response.

## Disaggregated Mode

In disaggregated mode, prefill and decode run on separate worker pools, so each pool can use its own parallelism and scale on its own. The prefill router adds a prefill leg before the decode request. For why this helps, see [Disaggregated Serving](disaggregated-serving.md).

1. **Route to prefill** (step 3). The prefill router picks a prefill worker and sends it the request. It uses the routing policy that the prefill workers advertise, or the frontend's policy if they advertise none.
2. **Prefill.** The prefill worker computes the prompt's KV cache and keeps the blocks staged for one decode worker.
3. **Hand off** (step 4). The prefill router passes the transfer details to the decode request in one of two ways, depending on the backend:
   - **After prefill.** The prefill worker returns `disaggregated_params` that describe where its KV blocks are, and the prefill router attaches them to the decode request.
   - **Bootstrap.** If the prefill worker advertises a bootstrap address (SGLang does), the prefill router attaches that address to the decode request and sends it while prefill is still running. The decode worker connects to the prefill worker directly.
4. **Route to decode** (step 5). The router picks a decode worker and sends it the request with the transfer details.
5. **KV transfer** (step 6). The KV blocks move from the prefill worker's GPU memory to the decode worker's, usually over NIXL, and the prefill side then frees its staged blocks. Which side starts the transfer depends on the engine: vLLM's decode worker reads the blocks, while SGLang and TensorRT-LLM prefill workers write them. See [Disaggregation](../../modular-components/backends/disaggregation.mdx).
6. **Decode** (step 7). The decode worker generates tokens and streams them back through the frontend.

A client disconnect does not cancel a prefill whose KV blocks are still staged: the decode request is still delivered, so the prefill worker can release them.

## After the Response

In step 8, workers publish **KV events** on the event plane whenever their engine stores, removes, or clears KV blocks. The KV router subscribes to these events and updates its index of which worker holds which prompt prefix, so the next request that shares a prefix goes to a worker that can reuse it. Without KV events (`--no-router-kv-events`), the router predicts each worker's cache contents from its own routing decisions instead. To confirm the router receives KV events, check `dynamo_component_kv_cache_events_applied` on the frontend's `/metrics`.

## Related Topics

- [Control Loops](control-loops.md): how scaling and failure handling run alongside requests
- [Router](../../modular-components/router/overview.md): routing policies and configuration
- [Request Migration Architecture](../fault-tolerance/request-migration-architecture.md)
- [Disaggregated Serving](disaggregated-serving.md)
