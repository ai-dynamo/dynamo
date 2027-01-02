<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GCPU Chat Serving

**Experimental.** Connect Dynamo to a separately launched
[GCPU](https://github.com/Generated-Computers/GCPU) server. Dynamo discovers and
routes chat requests; GCPU handles chat templates, tokenization, inference, and
tool-call parsing. This adapter targets the HTTP API at GCPU revision
[`f551250d4876`](https://github.com/Generated-Computers/GCPU/tree/f551250d4876407c2a19f9f9a8b5c4f5834f65eb).
Real-GPU serving and performance through Dynamo still require validation.

## Prerequisites

- Linux x86-64, a GPU and CUDA toolkit supported by the pinned GCPU revision.
  Follow the upstream [running guide](https://github.com/Generated-Computers/GCPU/blob/f551250d4876407c2a19f9f9a8b5c4f5834f65eb/docs/RUNNING.md)
  to build GCPU and prepare a compatible checkpoint.
- Dynamo built from this branch, including its native Python bindings. Follow
  [Building from Source](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md).
  The bridge uses Dynamo's existing `aiohttp` dependency and does not import
  GCPU or an inference engine into the Dynamo process.
- Run the GCPU server and its Dynamo worker on the same host or in the same pod:
  the pinned GCPU frontend binds to `127.0.0.1`.

## Start GCPU

In the GCPU checkout, start a compatible model using the upstream instructions.
For a prepared Qwen3 checkpoint, for example:

```bash
export GCPU_MODEL_PATH=/path/to/Qwen3-8B
python3 sandbox/py/frontend/gcpu_serve.py \
  --model "$GCPU_MODEL_PATH" --gpu 0 --port 8811 --agents 0 \
  --api-keys 'dynamo:local-development-key'
```

This example key is for local development; configure your own key for deployment.
Confirm readiness and obtain the exact model ID that the worker must use:

```bash
curl --fail http://127.0.0.1:8811/health
curl --fail http://127.0.0.1:8811/v1/models \
  -H 'Authorization: Bearer local-development-key'
```

## Start Dynamo

From the Dynamo checkout, start the frontend and worker in separate terminals.
File discovery keeps this single-host example independent of etcd and NATS.

```bash
python3 -m dynamo.frontend --http-port 8000 \
  --discovery-backend file --router-mode round-robin
```

Set `GCPU_MODEL_ID` to the `data[0].id` value returned by `/v1/models`:

```bash
export GCPU_MODEL_ID=your-gcpu-model-id
export GCPU_API_KEY=local-development-key
python3 -m dynamo.gcpu \
  --model "$GCPU_MODEL_ID" --served-model-name gcpu-chat \
  --gcpu-url http://127.0.0.1:8811 --discovery-backend file
```

The worker checks GCPU's health, authenticates, and verifies the model ID before
registering with Dynamo. `GCPU_API_KEY` authenticates the worker to GCPU; configure
frontend authentication separately when exposing Dynamo outside your machine.

## Send a Chat Request

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gcpu-chat","messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"stream":true}'
```

Set `stream` to `false` for a single aggregated response. The worker always asks
GCPU for streaming chunks, which Dynamo aggregates when needed. Tool definitions,
chat history, tool-call deltas, reasoning fields, and usage are forwarded through
the bridge; support for each depends on the GCPU model and its chat template.

## Options

Run `python3 -m dynamo.gcpu --help` for the complete CLI.

| Option | Default | Purpose |
|---|---|---|
| `--model` | Required | Exact model ID served by GCPU |
| `--served-model-name` | Model ID | Model name advertised by Dynamo |
| `--gcpu-url` | `http://127.0.0.1:8811` | Upstream HTTP(S) origin, without a path or credentials |
| `--request-timeout` | `300` | Total upstream request timeout in seconds; finite and positive |
| `--namespace` | `dynamo` | Dynamo discovery namespace shared with the frontend |
| `--component` | `gcpu` | Worker component name |
| `--endpoint` | `generate` | Worker endpoint name |
| `--discovery-backend` | `etcd` | Discovery backend; use `file` for this example |
| `--request-plane` | `tcp` | Dynamo request transport |
| `--response-plane` | Runtime default or `DYN_RESPONSE_PLANE` | Dynamo response transport |
| `--event-plane` | Runtime default | Dynamo event transport |

## Limits

- Only aggregated, text chat serving is advertised. The adapter does not expose
  `/v1/completions`, embeddings, multimodal inference, GCPU agent tasks, or sandbox
  operations. GCPU currently supports only `n=1`.
- Use basic routing such as `round-robin`. The adapter publishes no KV-cache
  events or cache-capacity metrics and provides no KV-aware routing, planner
  integration, prefill/decode disaggregation, or NIXL cache transfer.
- Individual upstream SSE events are limited to 4 MiB.
- Cancellation closes the upstream HTTP request. Releasing GPU-side generation
  depends on GCPU's handling of the disconnected request.
- Dynamo does not launch or restart GCPU. Supervise both processes separately.
- This HTTP bridge processes plaintext in host memory and uses host CPU. It does
  not preserve GCPU's GPU-only plaintext or zero-host-CPU execution properties.
  No upstream performance or security claims have been validated through Dynamo.
