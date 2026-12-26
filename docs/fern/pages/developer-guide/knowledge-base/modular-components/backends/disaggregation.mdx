---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Disaggregation
subtitle: Run prefill and decode as separate workers with any engine, and let Dynamo route the request and move the KV cache between them
---

## Overview

Disaggregated serving separates the prefill and decode phases of LLM inference into different workers. This architecture allows for:
- Independent scaling of prefill and decode resources
- Better resource utilization (prefill is compute-bound, decode is memory-bound)
- Efficient KV cache transfer between workers using RDMA

Every engine moves the KV cache with [NIXL](../nixl/overview.mdx).

Dynamo does the same job for every engine: the frontend's prefill router picks a prefill worker and a decode worker, and the engine's own transfer layer moves the KV cache from one to the other over NIXL. What changes between engines is the flags you set and which side starts the transfer. For why disaggregation helps and when to use it, see [Disaggregated Serving](../../concepts/system-architecture/disaggregated-serving.md). To deploy it on Kubernetes, see [Disaggregated Serving](../../../../kubernetes/disaggregated-serving/overview.md) in the Deployment tab.

## How Dynamo Runs It

Because Dynamo has a discovery mechanism, it does not need a separate load balancer in front of the engine. The frontend's prefill router:

1. Chooses a prefill worker, round-robin or with [KV-aware selection](../router/overview.md).
2. Sends the prefill request, then the decode request, with the information the two workers need to find each other.
3. Leaves the KV transfer to the engine, which uses NIXL.

| Engine | Worker flag | KV transfer | Who starts the transfer |
| --- | --- | --- | --- |
| vLLM | `--disaggregation-mode prefill` or `decode`, plus `--kv-transfer-config` with `NixlConnector` | NIXL, through vLLM's NIXL connector | Decode reads the KV cache from prefill |
| SGLang | `--disaggregation-mode prefill` or `decode`, `--disaggregation-transfer-backend nixl` | NIXL (or Mooncake), through SGLang's bootstrap server | Prefill writes the KV cache into decode |
| TensorRT-LLM | `--disaggregation-mode prefill` or `decode`, and `cache_transceiver_config` in the engine YAML | NIXL with UCX by default, through the cache transceiver | Prefill sends the KV cache to decode |

The direction matters when you read transfer metrics: only the agent that starts a transfer counts its bytes. See [Monitor NIXL Transfers](../nixl/monitor-nixl-transfers.mdx).

## Enable It

<Tabs>
<Tab title="vLLM">

Set the mode on each worker and give it a NIXL connector. A prefill worker without `--kv-transfer-config` fails at startup; the old `--connector` flag is no longer supported.

```bash
# Decode worker
python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B \
  --disaggregation-mode decode \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'

# Prefill worker
VLLM_NIXL_SIDE_CHANNEL_PORT=20097 \
python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B \
  --disaggregation-mode prefill \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
```

vLLM workers exchange NIXL metadata over a side channel; give each worker on a host its own `VLLM_NIXL_SIDE_CHANNEL_PORT`. The full two-GPU script is [`examples/backends/vllm/launch/disagg.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/disagg.sh). For every vLLM flag Dynamo adds, see the [vLLM Reference Guide](vllm/reference-guide.md). vLLM-Omni pipelines split stages differently: see [vLLM-Omni Disaggregated Serving](vllm/vllm-omni-disaggregated-serving.md).

</Tab>
<Tab title="SGLang">

```bash
# Prefill worker
python3 -m dynamo.sglang --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 12345 \
  --disaggregation-transfer-backend nixl

# Decode worker
python3 -m dynamo.sglang --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port 12345 \
  --disaggregation-transfer-backend nixl
```

If you leave out `--disaggregation-bootstrap-port`, Dynamo reserves a free port for it. The full two-GPU script is [`examples/backends/sglang/launch/disagg.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/sglang/launch/disagg.sh).

### How Dynamo Integrates with SGLang Disaggregation

This section explains how SGLang's disaggregated prefill-decode architecture works, both standalone and within Dynamo.

**SGLang's standalone approach:**
1. The load balancer receives a request from the client
2. A random `(prefill, decode)` pair is selected from the pool of available workers
3. Request is sent to both `prefill` and `decode` workers via asyncio tasks
4. Internally disaggregation is done from prefill → decode

**Dynamo's approach:**

Because Dynamo has a discovery mechanism, we do not use a load balancer. Instead, the frontend's prefill router:
1. Chooses a prefill worker with round-robin or KV-aware selection
2. Builds bootstrap info from the bootstrap host and port that the prefill worker published in discovery, plus a new bootstrap room
3. Sends the prefill request, then sends the decode request with the same bootstrap info without waiting for prefill to finish
4. Leaves the KV transfer to SGLang's bootstrap server (part of the `tokenizer_manager`), which uses NIXL or Mooncake

If the prefill worker has not published bootstrap info in discovery, the router falls back: it sends the prefill request and waits for its first response. The prefill worker generates the bootstrap room itself and returns the bootstrap host, port and room in that response, and the router then sends the decode request with them.

#### Disaggregation Flow

The following diagram shows the complete request flow for disaggregated serving:

![Setup: each prefill worker registers its bootstrap host and port in discovery (step 1), and decode workers register their KV memory with the prefill worker's bootstrap server (step 2). Per request: the client sends a request to the frontend (step 3). The frontend's prefill router picks a prefill worker and a bootstrap room (step 4), sends the prefill request with that bootstrap info to the prefill worker (step 5), and sends the decode request with the same bootstrap info to a decode worker (step 6). The decode worker allocates KV pages and sends their indices to the prefill worker (step 7). After its forward pass, the prefill worker writes the KV cache into the decode worker's GPU memory over NIXL (step 8). The decode worker streams tokens to the frontend (step 9), which streams them to the client (step 10).](../../../../../assets/img/sglang-disagg-flow.svg)

#### Key Steps Explained

**Setup (once per worker)**

1. **Register bootstrap endpoint**: each prefill worker publishes its bootstrap host and port in discovery.
2. **Register KV memory**: decode workers register their KV memory (base GPU pointers for direct access) with the prefill worker's bootstrap server.

**Per request**

3. **Request**: the client sends a request to the frontend.
4. **Pick prefill worker**: the frontend's prefill router chooses a prefill worker and a bootstrap room.
5. **Prefill request**: the frontend sends the prefill request, with the bootstrap info, to the prefill worker.
6. **Decode request**: the frontend sends the decode request with the same bootstrap info to a decode worker, without waiting for prefill.
7. **Allocate KV pages**: the decode worker allocates GPU memory pages and sends their indices to the prefill worker.
8. **KV transfer**: after its forward pass, the prefill worker writes the KV cache into the decode worker's GPU memory over NIXL, while decode polls for completion. Once the transfer completes, the prefill worker frees the transfer metadata.
9. **Decode**: the decode worker generates tokens and streams them to the frontend.
10. **Response**: the frontend streams the tokens to the client.

#### Performance Characteristics

- **RDMA transfer**: Zero-copy GPU-to-GPU transfer with minimal CPU involvement
- **Parallel operations**: Decode can poll while prefill transfers data
- **One-time setup**: RDMA connections established once, reused for all requests

</Tab>
<Tab title="TensorRT-LLM">

Set the mode on the command line and turn on the cache transceiver in each worker's engine YAML. Without `cache_transceiver_config.backend`, KV cache transfer is disabled.

```yaml
# prefill.yaml and decode.yaml
cache_transceiver_config:
  backend: DEFAULT   # NIXL with UCX unless a TRTLLM_USE_*_KVCACHE variable selects another backend
```

```bash
python3 -m dynamo.trtllm --model-path Qwen/Qwen3-0.6B \
  --extra-engine-args prefill.yaml --disaggregation-mode prefill

python3 -m dynamo.trtllm --model-path Qwen/Qwen3-0.6B \
  --extra-engine-args decode.yaml --disaggregation-mode decode
```

The full two-GPU script is [`examples/backends/trtllm/launch/disagg.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/trtllm/launch/disagg.sh). Backend choice (NIXL with UCX or Libfabric, or UCX directly), the transceiver runtime and its KV cache manager pairing, AWS EFA and GB200 settings are in [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md).

</Tab>
<Tab title="Your own engine">

A custom worker joins disaggregated serving by registering as a prefill or decode worker and moving the KV cache itself, usually with NIXL. See [Bring Your Own Engine](../../../advanced-customizations/writing-custom-backends/custom-backend-overview.md) and, for the NIXL API Dynamo exposes to Python workers, [`dynamo.nixl_connect`](../../../../reference/nixl-connect/overview.mdx).

</Tab>
</Tabs>

## Verify It

Send a request through the frontend, then check that KV moved:

- The decode worker returns tokens and the prefill worker logs a prefill for the same request.
- NIXL's byte counters grow on the side that starts the transfer: the decode worker for vLLM, the prefill worker for SGLang and TensorRT-LLM. See [Check Which Transport NIXL Uses](../nixl/check-the-transport.mdx).

## Related

- [Disaggregated Serving](../router/disaggregated-serving.md) in the Router section: how the prefill router picks workers.
- [Conditional Disaggregation](../../../advanced-customizations/conditional-disaggregation.md): send short prompts to an aggregated path.
- [Feature Support](../../../../reference/general/compatibility.mdx#feature-support): which engines support disaggregation with which other features.
