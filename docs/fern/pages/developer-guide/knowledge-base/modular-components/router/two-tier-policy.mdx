---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Two-Tier Policy
subtitle: A worker-selection policy that ranks on load first, then on cache overlap
---

The two-tier policy, `dynamo-two-tier-cost-fn`, is a built-in worker-selection policy. The [default cost model](routing-concepts.md#cost-calculation) adds cache overlap and load into one cost per worker. The two-tier policy reads the same two signals but checks them one at a time and takes the first tier that applies. Its thresholds and selection order are ported from the `cache_aware_zmq` policy of the experimental SGLang router, using Dynamo's KV overlap instead of that router's approximate cache history.

## How It Picks a Worker

For each request, the policy reads each eligible worker's KV overlap, in blocks, and its count of active requests. Then:

1. **Load tier.** If the active-request spread between the busiest and the least busy worker is greater than `balance_abs_threshold`, and the busiest count is greater than `balance_rel_threshold` times the least busy count, it picks the least-loaded worker.
2. **Cache tier.** Otherwise, if the largest overlap is strictly greater than `cache_threshold` of the request's blocks, it picks the least-loaded worker among those holding that largest overlap.
3. **Fallback.** Otherwise, it picks the least-loaded worker.

Load overrides cache only when the imbalance is both large in absolute terms and large in proportion. Overlap counts blocks on the GPU plus blocks in host-pinned (CPU offload) memory, weighted by the router-wide `--router-host-cache-hit-weight` (default `0.75`; set `0.0` for GPU-only ranking). Disk blocks do not count.

Ties between equally ranked workers resolve by candidate order, which is unspecified. The default selector samples uniformly among ties instead.

| Parameter | Default | Meaning |
|---|---|---|
| `cache_threshold` | `0.5` | Fraction of the request's blocks the best worker must hold, as weighted overlap, before the cache tier applies. Compared strictly. Must be from `0.0` to `1.0`. |
| `balance_abs_threshold` | `32` | Active-request spread that must be exceeded before the load tier applies. |
| `balance_rel_threshold` | `1.1` | Ratio of the busiest to the least busy count that must be exceeded before the load tier applies. Must be at least `1.0`. |

Unknown parameter names and out-of-range values stop the frontend at startup.

## Enable It

The policy ships in the frontend's built-in policy catalog, so selecting it needs no rebuild. Name it under each worker role in the file passed to `--router-policy-config`:

```yaml
worker_selection:
  aggregated: dynamo-two-tier-cost-fn
```

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config worker-selection.yaml
```

Roles you leave out keep the built-in selector. To set the thresholds, or to choose policies for prefill and decode roles, see [Worker-Selection Policies](configuration-and-tuning.md#worker-selection-policies).

## When to Use It

Use it when you want cache-first placement with a simple load guard, or to match an SGLang router deployment's behavior. Keep the default cost model when you need its prefill and decode load modeling, credit for the disk cache tier, or temperature sampling.

## Related Topics

- [Routing Concepts](routing-concepts.md)
- [Configuration and Tuning](configuration-and-tuning.md#worker-selection-policies)
- [Router Filtering](worker-filtering.md)
