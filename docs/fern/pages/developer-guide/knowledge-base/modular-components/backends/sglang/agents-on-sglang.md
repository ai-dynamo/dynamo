---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: SGLang for Agentic Workloads
subtitle: Priority scheduling and session identity for multi-turn agentic serving
---

This guide covers SGLang-specific configuration for agentic serving with Dynamo. It explains which SGLang engine flags to enable, how Dynamo's [agent hints](../../../../additional-resources/nvidia-request-extensions-nvext.md#agent-hints) map to SGLang behavior, and how SGLang receives agent session IDs.

## Overview

Agentic workloads (tool-calling loops, multi-turn reasoning, code generation pipelines) have different performance characteristics than batch inference:

- **Prefix-heavy**: Successive turns share a growing conversation prefix. KV cache reuse is critical for low TTFT.
- **Priority-sensitive**: Some requests (user-facing agent turns) matter more than background tasks.
- **Long-lived**: Conversations span minutes to hours. Cache eviction under memory pressure can destroy accumulated KV state.

Dynamo's agent hints give the router per-request metadata. SGLang's engine flags control how that metadata affects scheduling and eviction on the worker. For the cross-layer Dynamo priority semantics, see [Priority Scheduling](../../../../../use-cases/agents/priority-scheduling.mdx).

## SGLang Engine Flags

### Priority Scheduling

Enable priority-based scheduling so the engine respects the `priority` value from `nvext.agent_hints.priority`. Add the flag to the SGLang worker's `args:` in your DGD:

```yaml
  - name: SGLangWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.sglang]
          args:
          - --model-path
          - <model>
          - --enable-priority-scheduling
```

| Flag                           | Description                                                |
| ------------------------------ | ---------------------------------------------------------- |
| `--enable-priority-scheduling` | Enables priority-based request scheduling instead of FCFS. |

When priority scheduling is enabled, the engine uses the `priority` field from `nvext.agent_hints` to order requests in its internal queue. Requests with higher effective priority are scheduled before lower-priority ones. Ties are broken by arrival time.

Router queue priority is configured separately on the frontend with
`--router-queue-threshold`; see
[Router Configuration and Tuning](../../router/configuration-and-tuning.md#routing-behavior).

### Priority-Based KV Cache Eviction

By default, SGLang evicts radix tree nodes using LRU. You can switch to priority-based eviction so that low-priority cache entries are evicted before high-priority ones. Add the flag to the worker `args:`:

```yaml
  - name: SGLangWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.sglang]
          args:
          - --model-path
          - <model>
          - --radix-eviction-policy
          - priority
```

| Flag                      | Values            | Default | Description                                                                                                |
| ------------------------- | ----------------- | ------- | ---------------------------------------------------------------------------------------------------------- |
| `--radix-eviction-policy` | `lru`, `priority` | `lru`   | Eviction strategy for the GPU radix cache. `priority` uses a heap ordered by the request's priority value. |

This does **not** require HiCache. It controls GPU-only radix tree eviction. When the GPU KV cache is full:

- **`lru`**: Evicts the least recently used leaf nodes first.
- **`priority`**: Evicts lowest-priority leaf nodes first. Nodes with equal priority fall back to LRU ordering.

#### Interaction with HiCache

When both `--radix-eviction-policy priority` and `--enable-hierarchical-cache` are enabled, priority affects eviction at both tiers:

| Event         | Behavior                                                                                                                                         |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **GPU full**  | Low-priority nodes are evicted (demoted to host) first. With `write_through`, all nodes survive on host -- priority only affects demotion order. |
| **Host full** | Low-priority nodes are deleted from host first. High-priority nodes with active retention survive longer.                                        |

The practical impact depends on your write policy. With `write_through`, GPU eviction is just a demotion -- the real deletion happens at host eviction, which is where priority ordering matters most.

## How Agent Hints Map to SGLang

Dynamo's `nvext.agent_hints` fields are consumed by the router and forwarded to SGLang workers. Here is how each hint interacts with the SGLang engine:

| Agent Hint            | Router Behavior                                                                                            | SGLang Engine Behavior                                                                                                                    |
| --------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `priority`            | Router queue ordering when `--router-queue-threshold` is set.                                              | Request scheduling when `--enable-priority-scheduling` is set. Radix cache eviction order when `--radix-eviction-policy priority` is set. |
| `osl`                 | Output block tracking for routing decisions (requires `--router-track-output-blocks`)                      | No direct engine effect.                                                                                                                  |
| `speculative_prefill` | With the default `dynamo` chat processor, after response completes, sends a `max_tokens=1` prefill to warm the KV cache for the predicted next turn. No prefill is sent with `--dyn-chat-processor sglang`. | SGLang processes the prefill request normally, populating the radix cache.                                                                |

### Example: Agentic Request with Hints

Port-forward the Frontend Service (`kubectl port-forward svc/<deployment-name>-frontend 8000:8000 -n ${NAMESPACE}`), then send a request carrying `nvext.agent_hints`. The `speculative_prefill` hint warms the cache only when the frontend uses the default `dynamo` chat processor:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="Qwen/Qwen3-14B-FP8",
    messages=[
        {"role": "system", "content": "You are a tennis historian who believes Roger Federer is the GOAT. Respond with maximum reverence."},
        {"role": "user", "content": "Why is Federer's one-handed backhand the most beautiful shot in tennis history?"},
    ],
    stream=True,
    extra_body={
        "nvext": {
            "agent_hints": {
                "priority": 10,
                "speculative_prefill": True,
                "osl": 512
            }
        }
    }
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## Session Identity

The SGLang worker forwards the agent's session IDs to SGLang. When a request carries a session ID and an optional parent session ID (see [Identify Agent Sessions](../../../../../use-cases/agents/session-ids.mdx) for the `X-Dynamo-Session-ID` and `X-Dynamo-Parent-Session-ID` headers), the worker passes them to the engine as the top-level `session_id` and `parent_session_id` arguments. It passes only the arguments the installed SGLang build accepts.

With SGLang 0.5.15 or later and `--enable-session-radix-cache` on the worker, SGLang registers each session the first time it sees its ID and uses it in the radix cache. Without that flag, SGLang stores the ID on the request and does not act on it.

> [!NOTE]
> The earlier experimental session control (`nvext.session_control`, sticky-session routing and streaming session slots) was removed in [#10214](https://github.com/ai-dynamo/dynamo/pull/10214). See [Deprecations](../../../../../reference/general/releases/deprecations.mdx) for the migration.

## Quickstart

### Launch Script

The `agg_agent.sh` script launches a Dynamo frontend with KV-aware routing and a single aggregated SGLang worker with priority-based radix eviction and KV events:

```bash
# Default model (GLM-4.7-Flash, 2 GPUs)
bash examples/backends/sglang/launch/agg_agent.sh
```

The frontend listens on port 8000 (override with `DYN_HTTP_PORT`). Worker metrics are on port 8081.

> [!NOTE]
> To use the same setup on Kubernetes, configure a DGD with `--router-mode kv` on the frontend and `--radix-eviction-policy priority` and `--kv-events-config` on the SGLang worker. Then use `kubectl port-forward` to access the frontend Service.

### Testing with a Coding Agent

After launching Dynamo, follow the OpenCode tab in [Connect an Agent Harness](../../../../../use-cases/agents/agent-harnesses.mdx#configure-your-harness) to configure the provider and connect to your frontend.

Dynamo reads OpenCode's `x-session-id` and `x-parent-session-id` headers to identify the current agent session and its parent. See [Identify agent sessions](../../../../../use-cases/agents/session-ids.mdx#native-agent-headers) for how Dynamo uses these IDs.

## See Also

- **[NVIDIA Request Extensions (nvext)](../../../../additional-resources/nvidia-request-extensions-nvext.md)**: Full `nvext` field reference including agent hints
- **[Configuration and Tuning](../../router/configuration-and-tuning.md)**: Router configuration and CLI arguments
- **[SGLang HiCache](../kv-cache-offloading.mdx)**: Enabling hierarchical KV cache
