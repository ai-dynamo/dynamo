---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KV-Aware Routing
sidebar-title: KV-Aware Routing
description: Route requests across workers based on KV cache overlap
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

KV-aware routing places multiple workers behind the frontend and routes each request to the worker most likely to already hold its KV cache, eliminating redundant prefill computation. It is the local equivalent of the routing you configure in the [Kubernetes KV Routing guide](../../kubernetes/kv-aware-routing/dynamo-frontend.md) — same router, driven by CLI flags instead of a DynamoGraphDeployment.

For how routing decisions are made, see [Routing Concepts](../../developer-guide/knowledge-base/modular-components/router/routing-concepts.md) and the [Router Guide](../../developer-guide/knowledge-base/modular-components/router/router-guide.md).

## How it works locally

A KV-routed deployment is still just a frontend plus workers (see the [Overview](overview.mdx)), with two differences:

- The **frontend** runs in KV routing mode so it tracks cache state across workers.
- Each **worker** publishes KV cache events (over ZMQ by default) so the frontend knows what each worker holds.

Use **two or more workers** when you want to evaluate worker selection. The vLLM and SGLang `launch/agg_router.sh` presets wire up two workers; the TensorRT-LLM preset is a one-worker router-path smoke setup.

## Aggregated serving with KV routing

The vLLM and SGLang presets start two workers and require 2 GPUs. The TensorRT-LLM preset starts one worker and requires 1 GPU; use it to verify the router path, then add workers when you need worker selection.

<Tabs>
  <Tab title="vLLM" language="vllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/vllm
    bash launch/agg_router.sh
    ```

    This launches the frontend in KV routing mode with two workers publishing KV events over ZMQ.
  </Tab>
  <Tab title="SGLang" language="sglang">
    ```bash
    cd $DYNAMO_HOME/examples/backends/sglang
    ./launch/agg_router.sh
    ```

    This launches the frontend with `--router-mode kv` and two workers with ZMQ-based KV event publishing.
  </Tab>
  <Tab title="TensorRT-LLM" language="trtllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/trtllm
    ./launch/agg_router.sh
    ```
  </Tab>
</Tabs>

## Disaggregated serving with KV routing

The vLLM and SGLang presets start 2 prefill and 2 decode workers and require 4 GPUs. The TensorRT-LLM preset starts 1 prefill and 1 decode worker and requires 2 GPUs. The frontend runs in KV routing mode and activates its internal prefill router after discovering compatible typed prefill and decode services for the same model and namespace.

<Tabs>
  <Tab title="vLLM" language="vllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/vllm
    bash launch/disagg_router.sh
    ```
  </Tab>
  <Tab title="SGLang" language="sglang">
    ```bash
    cd $DYNAMO_HOME/examples/backends/sglang
    ./launch/disagg_router.sh
    ```

    Each worker publishes KV events over ZMQ on unique ports.
  </Tab>
  <Tab title="TensorRT-LLM" language="trtllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/trtllm
    ./launch/disagg_router.sh
    ```

    In the disaggregated workflow, requests are routed to the prefill worker to maximize KV cache reuse.
  </Tab>
</Tabs>

<Tip>
Once a routed deployment is running, try adding another worker — the frontend discovers it automatically and starts routing to it.
</Tip>

## Change the Worker-Selection Policy

By default the frontend ranks workers with Dynamo's built-in cost model. Dynamo also ships
built-in worker-selection policies with the frontend, so you can swap that ranking step without
rebuilding.

Write the policy into a YAML file:

```yaml
# worker-selection.yaml
worker_selection:
  aggregated: dynamo-two-tier-cost-fn
```

Then point the frontend at it:

```bash
python3 -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config worker-selection.yaml
```

To compare against the built-in selector, restart with
`DYN_ROUTER_WORKER_SELECTION_POLICY=default` — no config change needed.

For the available policy types and per-stage prefill/decode selection, see
[Worker-Selection Policies](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#worker-selection-policies).

## Troubleshooting

**Router not routing correctly (vLLM).** Ensure `PYTHONHASHSEED=0` is set for all vLLM processes when using KV-aware routing, so cache-block hashes are consistent across workers. See [Hashing Consistency](../../developer-guide/knowledge-base/modular-components/backends/vllm/reference-guide.md#hashing-consistency-for-kv-events).

## See also

- **[Router Guide](../../developer-guide/knowledge-base/modular-components/router/router-guide.md)** — deployment topologies and routing modes
- **[Disaggregated Serving](../disaggregated-serving/overview.mdx)** — split prefill and decode across workers
- **[vLLM local deployment examples](../../recipes/cli-templates/vllm.mdx)** — copyable commands for KV-routing launch scripts
