---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor the Router
subtitle: Check that the router sees your workers and routes by cache, then watch it in production
---

This page checks a KV-routed deployment (`--router-mode kv`) in four steps: the router sees the workers, it receives their KV events, it routes by cache overlap, and it stays fast. The frontend serves its router metrics on its HTTP port at `/metrics` (default `8000`). For every metric and label, see the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx#router-metrics).

## Check That the Router Sees Your Workers

```bash
curl -s localhost:8000/metrics | grep '^dynamo_frontend_router_workers'
```

With two aggregated workers:

```text
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="available",...,worker_type="decode"} 2
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="discovered",...,worker_type="decode"} 2
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="excluded",...,worker_type="decode"} 0
dynamo_frontend_router_workers{model="Qwen/Qwen3-0.6B",state="pending",...,worker_type="decode"} 0
```

`available` should equal the number of workers you started. Aggregated workers report `worker_type="decode"`. If workers are `pending` or `excluded`, `dynamo_frontend_router_worker_state` gives the reason for each one; see [Router Worker Inventory](../../../../reference/observability/metrics-catalog.mdx#router-worker-inventory).

## Check That KV Events Arrive

The router knows what each worker has cached only from the workers' KV events. Workers publish them when they run with `--kv-events-config` (vLLM, SGLang) or `--publish-kv-events` (TensorRT-LLM).

```bash
curl -s localhost:8000/metrics | grep -E '^dynamo_component_kv_cache_events_applied\{.*event_type="stored".*status="ok"'
```

After a few requests, the `stored`/`ok` counter is above zero and grows with traffic. Other `status` values count events the index could not apply. Also check `dynamo_component_router_kv_event_source_mismatch_workers`: it should be `0`. A nonzero value counts worker ranks whose KV event source is missing, ambiguous or disabled.

## Check That Requests Route by Cache

Send the same long prompt twice. The second request should go to the worker that served the first, at a lower cost:

```bash
PROMPT=$(python3 -c 'print("You are a helpful assistant. " * 120 + "Summarize a long novel.")')
for i in 1 2; do
  curl -s localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d "{\"model\": \"Qwen/Qwen3-0.6B\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}" > /dev/null
done
```

Each KV routing decision logs one `Selected worker` line at the default `info` level. With two aggregated workers:

```text
Selected worker router_mode="kv" ... worker_id=16081681843837032891 worker_type=decode dp_rank=0 logit=22.5625 host_pinned_blocks=0 disk_blocks=0 ...
Selected worker router_mode="kv" ... worker_id=16081681843837032891 worker_type=decode dp_rank=0 logit=11.5625 host_pinned_blocks=0 disk_blocks=0 ...
```

The same `worker_id` and a lower `logit` (cost) on the repeat show the router credited the cached prefix. For prefill workers, the line also includes `effective_cached_blocks`, which should go from `0` to a positive number on the repeat. `selection` says why the worker was chosen: `kv` for scoring, `session_affinity` for a session binding, `pinned` for an explicit target.

Short prompts can show no difference, because only complete KV blocks are cached and matched.

## Watch It in Production

| Question | Metric |
|---|---|
| How much of the traffic hits cache? | `dynamo_component_router_kv_hit_rate` (predicted hit rate at routing time), and the [KV-cache reuse funnel](../../../../reference/observability/metrics-catalog.mdx#kv-cache-reuse-telemetry): received tokens, best available match, selected worker's match, and reuse the worker reports |
| Does the router pick the best-cached worker? | `dynamo_component_router_overlap_blocks_lost` (prefill routers): cache overlap given up for load balance |
| Is routing adding latency? | `dynamo_router_overhead_total_ms`, broken down by `dynamo_router_overhead_*` phase |
| Are requests waiting in the router? | `dynamo_frontend_router_queue_pending_requests`, and `dynamo_frontend_router_admission_rejected_total` by `reason` |
| Are workers available? | `dynamo_frontend_router_workers` by `state` |

## Related Topics

- [Troubleshoot Routing](troubleshoot-routing.mdx)
- [Metrics Catalog: Router Metrics](../../../../reference/observability/metrics-catalog.mdx#router-metrics)
- [Configuration and Tuning](configuration-and-tuning.md)
