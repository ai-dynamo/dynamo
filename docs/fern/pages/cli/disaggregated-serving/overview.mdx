---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Disaggregated Serving
sidebar-title: Disaggregated Serving
description: Split prefill and decode across independent workers
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

Disaggregated serving separates the prefill and decode phases of inference into independent workers, each scalable on its own and connected by a KV cache transport such as [NIXL](../../developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md) or Mooncake (TokenSpeed only). This is the local equivalent of the disaggregated pattern in the [Kubernetes Disaggregated Serving guide](../../kubernetes/disaggregated-serving/overview.md) — the same architecture, driven by CLI flags instead of a DynamoGraphDeployment.

For the architecture and when to use it, see [Disaggregated Serving](../../kubernetes/disaggregated-serving/overview.md).

## How it works locally

A disaggregated deployment is still a frontend plus workers (see the [Overview](overview.mdx)), except instead of one worker doing both phases, you run:

- A **prefill worker** — computes the prompt's KV cache.
- A **decode worker** — receives the KV cache over the backend's transfer protocol and generates tokens.

The vLLM, SGLang, and TensorRT-LLM `launch/disagg.sh` presets start the frontend and both workers, pinned to separate GPUs with the KV-transfer config wired up. Requires 2 GPUs.

## Disaggregated serving

<Tabs>
  <Tab title="vLLM" language="vllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/vllm
    bash launch/disagg.sh
    ```

    Each worker needs a unique `VLLM_NIXL_SIDE_CHANNEL_PORT`; the preset sets these for you.
  </Tab>
  <Tab title="SGLang" language="sglang">
    ```bash
    cd $DYNAMO_HOME/examples/backends/sglang
    ./launch/disagg.sh
    ```

    For how SGLang disaggregation works with Dynamo, including the bootstrap mechanism and RDMA transfer flow, see [SGLang Disaggregation](../../developer-guide/knowledge-base/modular-components/backends/disaggregation.mdx).
  </Tab>
  <Tab title="TensorRT-LLM" language="trtllm">
    ```bash
    cd $DYNAMO_HOME/examples/backends/trtllm
    ./launch/disagg.sh
    ```
  </Tab>
</Tabs>

## TokenSpeed

For LongCat-Flash with two prefill replicas and KV-aware routing, use the
[TokenSpeed disaggregation example](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/tokenspeed).
This experimental backend uses Mooncake for KV transfer and has its own hardware
and launch requirements.

## Adding KV-aware routing

To scale each pool and route requests by cache overlap, use the `disagg_router.sh` presets (2 prefill + 2 decode workers, 4 GPUs). See [KV-Aware Routing](../kv-aware-routing/overview.mdx#disaggregated-serving-with-kv-routing).

<Tip>
With a disaggregated deployment running, try adding another prefill worker — the frontend discovers and uses it automatically.
</Tip>

## Troubleshooting

**Workers fail to start with NIXL errors.** Ensure NIXL is installed and side-channel ports don't conflict. Each worker in a multi-worker setup needs a unique side-channel port.

## See also

- **[Disaggregated Serving (architecture)](../../kubernetes/disaggregated-serving/overview.md)** — design and rationale
- **[KV-Aware Routing](../kv-aware-routing/overview.mdx)** — route across prefill/decode pools
- **[Tuning Disaggregated Performance](../../kubernetes/operations/performance-tuning.md)** — P/D tuning guide
- **[vLLM local deployment examples](../../recipes/cli-templates/vllm.mdx)** — copyable commands for each launch script
