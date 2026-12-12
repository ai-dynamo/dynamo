---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Disaggregated Serving
subtitle: Prefill and decode routing with the Dynamo router
---

Dynamo supports disaggregated serving where prefill (prompt processing) and decode (token generation) are handled by separate worker pools. The frontend activates an internal prefill router when it discovers compatible typed prefill and decode services.

For the high-level deployment matrix, see [Router Guide](router-guide.md). For the router flags used in this setup, see [Configuration and Tuning](configuration-and-tuning.md).

If prefill and decode workers span topology domains such as zones or racks, use [Topology-Aware KV Transfer](topology-aware-kv-transfer.md) to constrain or bias decode routing toward workers in the selected prefill worker's transfer domain.

## Automatic Prefill Router Activation

The prefill router is automatically created when:
1. A decode worker is registered with `WorkerType.Decode`, for example via `register_model()` with `ModelType.Chat | ModelType.Completions`.
2. A prefill service in the same Runtime namespace is registered with the same model name and `WorkerType.Prefill`.

Key characteristics of the prefill router:
- **Always disables active and output block tracking** (`router_track_active_blocks=false`, `router_track_output_blocks=false`) since prefill workers do not perform decode. This holds whether the prefill workers advertise a router configuration or inherit the decode set's.
- **Takes its router mode and KV settings from the prefill workers' advertised router configuration.** When the prefill workers advertise none, the prefill hop inherits the decode set's settings, whether the decode workers advertised them or they come from the Frontend. So advertising `--router-mode kv` on the decode workers alone also makes prefill placement KV-routed. To keep another prefill mode, have the prefill workers advertise it. An advertisement replaces the decode set's settings rather than merging with them, so include any KV tuning and session-affinity TTL the prefill hop needs; an advertisement without a TTL means no session affinity on the prefill hop. The `Activating prefill router` log line shows the resolved `prefill_router_mode`, the `decode_router_mode`, and `advertised=false` when the hop inherited.
- **Runs between preprocessing and decode routing** and returns handoff metadata for the selected decode worker.
- **Uses decode-only routing when no prefill service is registered.** Once a request has been dispatched to prefill, a prefill or handoff failure is returned to the request; it does not retry through an aggregated decode-only path.
- **Rejects requests while the prefill router is activating.** At startup or during a rollout, decode workers can become routable shortly before the frontend finishes setting up the prefill router. Requests in that window get HTTP 503 (`prefill routing for model <model> in namespace <namespace> is still activating`) instead of being sent to decode without prefill, which a disaggregated-only decode worker would reject. The window is usually brief; clients should retry. Frontend [request migration](../../concepts/fault-tolerance/request-migration-architecture.md) does not cover it, because a migrated request is re-dispatched to the same, still-activating route.

Key characteristics of the decode routing stage in disaggregated mode:
- **Disables overlap scoring** (`overlap_score_credit=0`) because decode routing should not chase prefix reuse.
- **Disables KV reuse assumption** (`assume_kv_reuse=false`) unless the backend can truly deduplicate transferred blocks.
- **Disables prefill-token tracking** (`track_prefill_tokens=false`) so decode-side load reflects decode work rather than already-completed prompt work.

## Setup Example

When both workers are registered, requests are automatically routed.

```python
# Decode worker registration (in your decode worker)
decode_endpoint = runtime.endpoint("dynamo.decode.generate")

await register_model(
    model_input=ModelInput.Tokens,
    model_type=ModelType.Chat | ModelType.Completions,
    endpoint=decode_endpoint,
    model_name="meta-llama/Llama-2-7b-hf",
    worker_type=WorkerType.Decode,
    needs=[[WorkerType.Prefill]],
    # ... other parameters
)

await decode_endpoint.serve_endpoint(decode_handler.generate)

# Prefill worker registration (in your prefill worker)
prefill_endpoint = runtime.endpoint("dynamo.prefill.generate")

await register_model(
    model_input=ModelInput.Tokens,
    model_type=ModelType.Empty,  # prefill workers expose no OpenAI surface
    endpoint=prefill_endpoint,
    model_name="meta-llama/Llama-2-7b-hf",
    worker_type=WorkerType.Prefill,
    needs=[[WorkerType.Decode]],
    # ... other parameters
)

await prefill_endpoint.serve_endpoint(prefill_handler.generate)
```

> [!NOTE]
> The automatic disaggregated routing setup described here is currently supported by the integrated `dynamo.frontend` path. It is not provided as a single turnkey mode by the standalone Python router (`python -m dynamo.router`). If you build this topology with standalone routers, you must launch and connect the prefill and decode routing stages yourself and handle request handoff, including the `disaggregated_params` returned by prefill. For an advanced reference, see the [Global Router](https://github.com/ai-dynamo/dynamo/tree/main/components/src/dynamo/global_router), which composes local prefill and decode router pools explicitly.

## Request Flow

The following diagram shows an overview of the major components in disaggregated serving:

```mermaid
graph TD
    HTTP[HTTP]
    ROUTER[Router]
    PREFILL[Prefill Worker]
    DECODE[Decode Worker]

    classDef worker_style fill:#f3e5f5,stroke:#333,stroke-width:2px,color:#333;
    classDef router_style fill:#2e8b57,stroke:#333,stroke-width:2px,color:#fff;

    class PREFILL,DECODE worker_style
    class ROUTER router_style

    HTTP <--> |"request/response"| ROUTER
    ROUTER --> |"1. send to prefill"| PREFILL
    PREFILL --> |"2. return NIXL metadata"| ROUTER
    ROUTER --> |"3. send with metadata"| DECODE
    DECODE --> |"4. stream response"| ROUTER

    PREFILL -.-> |"publish kv events"| ROUTER

    linkStyle 0,1,2,3,4 stroke:#8b4513,stroke-width:2px
    linkStyle 5 stroke:#2196f3,stroke-width:2px
```

When topology-aware KV transfer is enabled, the prefill router also derives decode `RoutingConstraints` from the selected prefill worker's runtime topology metadata before the request enters the decode router.
