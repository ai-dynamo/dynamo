---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Prioritize Requests
subtitle: Let interactive agent requests go ahead of background work with priority hints
---

By the end of this guide, requests that you mark as higher priority are served ahead of lower-priority requests when workers are busy. Use it when interactive agent turns (the one a user is waiting on) compete with background subagents for the same workers.

Priority only changes anything under contention. If a request can be routed and scheduled immediately, there is no queue to reorder. Each layer below has its own switch, so turn on the layers you need.

![A high-priority interactive request is released ahead of earlier background requests from the router queue. Priority can act in three places, each with its own switch: the router queue, the backend engine scheduler, and KV cache eviction.](../../../assets/img/priority-scheduling.svg)

## Send a Priority

Add `nvext.agent_hints` to the request body:

```json title="Request with priority hints"
{
    "model": "my-model",
    "messages": [
        { "role": "user", "content": "Summarize this incident." }
    ],
    "nvext": {
        "agent_hints": {
            "priority": 10,
            "strict_priority": 1
        }
    }
}
```

| Hint | Effect |
|---|---|
| `priority` | Soft priority. Higher values mean higher priority. The router uses it to order its queue, and supported backends use it for engine scheduling and cache eviction. |
| `strict_priority` | Router-only pending-queue tier, an unsigned integer. A higher tier always goes ahead of a lower tier. It is not forwarded to the backend engine. |

For HTTP requests you can send the same values as `x-dynamo-request-priority` and `x-dynamo-request-strict-priority`. Header values override the matching `nvext.agent_hints` fields. Both methods need the frontend to accept NvExt inputs: they have no effect if you start it with `DYN_DISABLE_FRONTEND_NVEXT=true`.

Sending a priority changes nothing until you turn on a layer below. The `agg_agent.sh` launcher enables priority-aware cache eviction only; it does not enable the router queue or engine priority scheduling.

## Turn On Priority in Each Layer

Priority can act in three places. They are configured separately and are additive.

### 1. Router queue

The router holds a request in a queue while every eligible worker is busy, then releases requests in priority order. Queueing is off until you enable it in a router policy file. Save this as `policy.yaml`:

```yaml
policy_classes:
  - name: standard
    quantum: 1
    queue_policy: fcfs
    prefill_busy_threshold_frac: 1.0
```

Start the frontend with KV routing and the policy file:

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config policy.yaml
```

A request waits while every eligible worker's active prefill tokens exceed `prefill_busy_threshold_frac` times its `max_num_batched_tokens`. Lower the fraction to queue sooner. Keep `queue_policy` set to `fcfs` or `wspt`: the default, `edf`, ignores `priority` and `strict_priority` when it orders the queue. See [Policy-Class Queues](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#policy-class-queues) for the full schema, including `wspt` ordering and per-worker queue limits.

<Note>
The older `--router-queue-threshold` and `--router-queue-policy` flags are deprecated and are planned for removal in v1.7. Use the policy file instead.
</Note>

### 2. Backend engine

Each engine has its own switch. Dynamo converts the priority to the polarity the engine expects.

<Tabs>
  <Tab title="vLLM">
    Start vLLM with `--scheduling-policy priority`. Do not negate `priority` in client code; Dynamo forwards it with the polarity vLLM expects.
  </Tab>
  <Tab title="SGLang">
    Start SGLang with `--enable-priority-scheduling`. Higher Dynamo values become higher SGLang scheduling priority. Dynamo rejects the inverted SGLang flag. See [Agents on SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/agents-on-sglang.md#priority-scheduling).
  </Tab>
  <Tab title="TensorRT-LLM">
    Start each TensorRT-LLM worker with `--trtllm.scheduler_config.waiting_queue_policy priority`. Dynamo maps `priority` linearly into 0.25 to 0.75 on TensorRT-LLM's 0.0 to 1.0 scale, with `0` at TensorRT-LLM's default of 0.5. Values from -4194304 to 4194304 keep a strict order; values outside that range saturate and are served first come, first served among themselves. Health checks keep 1.0. TensorRT-LLM uses the priority to choose which waiting request it admits next; it does not preempt running requests. With the default `fcfs` waiting queue, Dynamo submits every request at the default priority.

    In disaggregated serving, Dynamo also sends each decode request's age since the frontend received it, as `DisaggregatedParams.orig_elapsed_s`. Behind the Gateway API endpoint picker, the age starts when the picker received the request. TensorRT-LLM 1.4.0rc3 and later read it only when generation admission by original arrival is on, which you enable by setting `TLLM_GEN_ADMISSION_TTFT_PERCENTILE` above `0` on the decode worker. That admission replaces the waiting queue policy: with it on, TensorRT-LLM ignores request priorities, and logs a warning if `waiting_queue_policy` is `priority`. On one decode worker, use either `waiting_queue_policy priority` or `TLLM_GEN_ADMISSION_TTFT_PERCENTILE`, not both.
  </Tab>
</Tabs>

### 3. KV cache eviction

When GPU cache fills, an engine can evict low-priority entries first. On SGLang, start the worker with `--radix-eviction-policy priority`. This only matters under memory pressure. See [Priority-based KV cache eviction](../../developer-guide/knowledge-base/modular-components/backends/sglang/agents-on-sglang.md#priority-based-kv-cache-eviction).

Support by backend:

| Feature | vLLM | SGLang | TensorRT-LLM |
|---|:---:|:---:|:---:|
| Priority-aware routing | Yes | Yes | Yes |
| Engine priority scheduling | Yes | Yes | Yes |
| Priority-based cache eviction | Planned | Yes | Planned |

On a TensorRT-LLM decode worker, engine priority scheduling and generation admission by original arrival are alternatives; see the TensorRT-LLM tab above.

## Prioritize Short Replies Automatically

When requests wait for a free slot in the engine, serving the shortest replies first lowers the typical wait. The built-in `output_length_prediction` request classifier does this without client hints. It learns reply lengths while the frontend runs, predicts each request's reply length from its session's earlier replies and its prompt length, and forwards the prediction as the request's priority: a shorter predicted reply gets a higher priority.

Enable it in the router policy file:

```yaml title="policy.yaml"
request_classifier:
  type: output_length_prediction
```

- Turn on engine priority scheduling as described in [Backend engine](#2-backend-engine). An engine that does not order by priority ignores the prediction.
- The prediction replaces any `priority` the client sent. `strict_priority` and the router queue order are unchanged. One exception applies to disaggregated serving: a retry that runs while the decode worker set has no prefill worker set to pair with, or while the prefill hop is not KV-routed, keeps the client's `priority`. No retry is classified again; a retry on a KV-routed prefill hop reuses the prediction.
- Predictions use the [session ID](session-ids.mdx). A request without one is predicted from its prompt length and the replies of all sessions.
- Each frontend learns on its own and starts from scratch when it restarts. The first requests use a fixed prior of 400 tokens.
- Long replies wait longer. Bound that wait with the engine's own starvation control, if it has one.

The classifier takes no parameters. It runs with the embedded KV router, on aggregated routing and on the prefill hop of disaggregated serving.

## Check That It Works

Use a benchmark that sends different `priority` values on individual requests. For AIPerf, use a version with per-request `extra` payload support. Older versions only support global `--extra-inputs`, which cannot produce mixed-priority tiers in one run.

For router priority:

- Send a fixed number of requests per priority tier, with the same model, input length, output length, and streaming mode.
- Run at enough load for requests to wait. Watch [`dynamo_frontend_router_queue_pending_requests`](../../reference/observability/metrics-catalog.mdx#router-queue-metrics) and confirm it is above zero during the measured window.
- Configure the backend flag separately if you want to measure engine scheduling and not only the router queue.

Expected result: higher priority values get better TTFT under contention. If lower values win, check whether the client, benchmark harness, or gateway negated the priority before it reached Dynamo.

## Troubleshooting

| Symptom | Check |
|---|---|
| Priority has no visible effect. | Confirm requests actually enter the router queue. Confirm the backend priority flag is on if you expect engine-level scheduling. |
| Lower numeric values appear to win. | Do not negate `priority` for vLLM. Dynamo normalizes backend polarity. |
| The router queue never becomes non-empty. | Lower `prefill_busy_threshold_frac`, increase offered load, or check the SGLang `max_num_batched_tokens` caveat in [Router Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#tuning-guidelines). |
| Priority works through the frontend but not through a Kubernetes gateway. | Confirm the gateway path preserves `nvext`, and use Dynamo v1.2.0 or later. |
| AIPerf cannot assign a priority per request. | Use an AIPerf build with per-request `extra` payload support. |

## How Priority Works

### Router queue ordering

A policy class defaults to the `edf` queue policy, which dispatches the earliest due time first, then keeps arrival order, and ignores `priority` and `strict_priority`. To let these hints reorder the router queue, set the class's `queue_policy` to `fcfs` or `wspt`. Without a policy file, the synthetic class uses `--router-queue-policy`, `fcfs` by default. These policies order queued requests by this key:

```text
(strict_priority, due_at, configured_policy_key)
```

The strict tier is compared first. Within a tier, every request with a request classifier's `due_at` goes ahead of every request without one, and then the configured policy applies. Sustained deadline-bearing traffic can therefore starve non-deadline requests in the same class.

The `fcfs` policy treats `priority` as a positive arrival-time bump: higher values move the request earlier. Negative values are clamped to zero for router queueing, so a request cannot be pushed behind normal first-come ordering. The `wspt` policy orders by `(1 + priority_jump) / scheduling_cost_tokens` and optimizes average TTFT.

### What priority does not do

Priority is not Kubernetes `PriorityClass`, GPU preemption, or hard admission control, and it does not reserve capacity. Strict priority applies only to requests already waiting in one scheduler queue. It does not preempt admitted work, order requests across router replicas, or guarantee engine execution order. A new arrival that is eligible can still be admitted directly while others wait.

## Other Hints

Two more hints change serving behavior without being about priority:

| Hint | Description |
|---|---|
| `osl` | Expected output length in tokens. The router uses it for output block tracking and load-balancing accuracy when `--router-track-output-blocks` is enabled. |
| `speculative_prefill` | When `true`, Dynamo prefills the predicted prefix of the next turn after the current turn completes, to warm the KV cache. On SGLang this is a `max_tokens=1` prefill. |

Hints and session IDs are separate. A session ID is passive identity for traces and optional policies. Hints are active serving intent. Neither enables session affinity; see [Maintain session affinity](session-affinity.md).

## Version Notes

| Capability | Availability |
|---|---|
| Router priority queue and backend priority plumbing | Dynamo v1.0.0 and later |
| Higher `priority` means higher priority across the API | Dynamo v1.1.0 and later |
| EPP and Inference Gateway forwarding fixes for priority hints | Dynamo v1.2.0 and later |
| TensorRT-LLM engine priority scheduling | Dynamo v1.8.0 and later |

## Related

- [NVIDIA Request Extensions](../../developer-guide/additional-resources/nvidia-request-extensions-nvext.md#agent-hints)
- [Router Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md)
- [vLLM Reference Guide](../../developer-guide/knowledge-base/modular-components/backends/vllm/reference-guide.md#priority-scheduling)
- [Agents on SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/agents-on-sglang.md)
