<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# adaptive-imbalance

This policy keeps the cost shape of Dynamo's linear policy (`dynamo-linear-cost-fn`) but moves the three cost weights from a background loop driven by pool-level load imbalance. The picker temperature stays at its baseline (or the per-request override); this version of the loop never changes it. It reproduces the linear policy's device-cache and load terms; under even load it reproduces the linear policy's picks whenever the omitted terms (see Known gaps) are inactive. Under a hot prefix it lowers the cache credit and raises the load weights so new requests move off the overloaded worker. Dynamo's default policy for `--router-mode kv` is the two-tier policy, which this example does not reproduce.

```
cost[w] = prefill_load_scale(t) × max(0, prefill_backlog_blocks[w] + request_blocks − overlap_score_credit(t) × cached[w])
        + decode_blocks[w]
        + decode_active_request_weight(t) × active_requests[w]
        + split(t) × spread_active_request_weight × active_requests[w] × (largest_slots / slots[w] − 1)
          the last line only while workers advertise different max_num_seqs (see below)

imbalance(t) = sqrt(max(0, variance − mean)) / mean of active_requests across workers, clamped to 0..1, smoothed
split(t)     = sigmoid(imbalance(t); sigmoid_midpoint, sigmoid_slope)   when engaged, else 0
               the loop engages above enter_threshold, or on a full worker (see slot_capacity)
               at least sigmoid(enter_threshold; ...) while a worker is full (see slot_capacity)
overlap_score_credit(t)         = baseline × (1 − split(t))
prefill_load_scale(t)           = baseline × (1 + gain × split(t))
decode_active_request_weight(t) = baseline × (1 + gain × split(t)) + split(t) × spread_active_request_weight
```

Requests placed at random give each worker a count whose variance is about its mean, so `imbalance` subtracts the mean from the variance: a sparse pool (under one request per worker) that is uneven only by chance scores 0, while a spike piled on a few workers still scores high. Under heavy load the measure converges to the plain coefficient of variation.

`request_blocks` and `prefill_backlog_blocks[w]` are token counts divided by the block size, as the linear policy computes them, and the whole prefill term is zero for requests that do not track prefill tokens. The loop scales each load weight from its baseline. Scaling alone would keep a baseline `decode_active_request_weight` of 0 (the router default) at 0, and that is the only term that counts in-flight requests (sequence slots) rather than KV blocks, so the loop also adds `split(t) × spread_active_request_weight` to it. At split 0 the term is 0 and the weights equal the baseline.

That added term counts requests, which among workers of different sizes prefers a full small worker to a half-empty large one: 32 requests on a 32-slot worker cost less than 40 on a 64-slot worker. When the observed workers advertise different `max_num_seqs`, an engaged loop therefore counts each request `largest_slots / slots[w]` times in the spread, where `largest_slots` is the largest advertised value in the last load sample, so the two compare as 64 against 40. Workers of one size, a worker that advertises nothing, and every worker under a YAML `slot_capacity` count requests as they are.

## Parameters

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `overlap_score_credit` | router configuration | finite, >= 0 | Baseline cache credit |
| `prefill_load_scale` | router configuration | finite, >= 0 | Baseline prefill load scale |
| `decode_active_request_weight` | router configuration | finite, >= 0 | Baseline active-request weight |
| `router_temperature` | router configuration | finite, >= 0 | Baseline picker temperature |
| `interval_ms` | 250 | > 0 | Control loop period |
| `smoothing` | 0.3 | 0..1 | Weight of the previous imbalance value |
| `sigmoid_midpoint` | 0.5 | 0..1 | Imbalance at which the split is 0.5 |
| `sigmoid_slope` | 10 | > 0 | Steepness of the sigmoid |
| `gain` | 4.0 | >= 0 | How far the load weights rise at full split |
| `spread_active_request_weight` | 4000 | finite, >= 0 | Active-request weight added at full split, in KV blocks per in-flight request; 0 restores pure scaling |
| `dwell_cycles` | 4 | integer >= 0 | Minimum cycles before the engaged state can change; 0 disables the dwell |
| `stale_after_ms` | 5000 | >= `interval_ms` | Age after which the loop stops reading the last load sample and holds its state; the scorer refreshes the sample only when it scores a request, and a gap between requests says nothing about the pool's load, so the weights drain only when a new sample shows an even or idle pool |
| `enter_threshold` | 0.6 | 0..1 | Smoothed imbalance that engages the loop |
| `exit_threshold` | 0.4 | 0..1, below `enter_threshold` | Smoothed imbalance that disengages the loop |
| `slot_capacity` | worker's `max_num_seqs` (hold off if unreported) | integer > 0 | Override for the sequence slots per worker; when absent, each worker's advertised `WorkerInfo::max_num_seqs()` is used. Required on the standalone EPP, which supplies no advertised value |
| `saturation_hold` | 0.85 | above 0, up to 1 | Fraction of a worker's sequence slots (`slot_capacity`, or its advertised `max_num_seqs`) at which that worker counts as full |

With the defaults, the weights stay at baseline while the pool is even and no worker is full, so picks match the linear policy's whenever the omitted terms are inactive; the loop only changes weights after the smoothed imbalance passes `enter_threshold` or a worker reaches `saturation_hold` of its sequence slots. The second condition needs no imbalance: workers that advertise `max_num_seqs` 32 engage the loop at 28 requests in flight on any one of them, even when the pool is evenly loaded.

The imbalance measures how even the load is, not whether workers have free slots. When the loop spreads a burst evenly over workers that are all full, the imbalance falls below `exit_threshold`, and returning to the affinity weights sends the next wave to a worker without a free slot. A wave that lands while the loop is off goes with the affinity weights to the cached workers, which fill up before the imbalance reaches `enter_threshold`. A worker is full when it has at least `saturation_hold` × its sequence slots in flight; the slots are `slot_capacity` when the YAML sets it and the worker's advertised `max_num_seqs` otherwise. A full worker engages the loop, an engaged loop does not disengage while any worker is that full, and the split stays at or above the split at `enter_threshold` meanwhile. Engaging on a full worker still waits for `dwell_cycles`. The engaged and disengaged log lines carry `saturated`, which says whether a worker was full in that tick's sample.

`slot_capacity` is an override: when set, it replaces the advertised value for every worker. When it is omitted, each worker's slots are the `max_num_seqs` in its runtime config (`WorkerInfo::max_num_seqs()`), which the Dynamo frontend reads from worker discovery. The standalone EPP that this README runs registers workers without `max_num_seqs`, so `slot_capacity` is the only source there. A worker with neither value never counts as full: the loop then engages only on imbalance above `enter_threshold`, and it logs one warning the first time a load sample holds such a worker. The example `worker-selection.yaml` therefore sets 32, which matches workers started with `--max-num-seqs 32`; change it to the limit your workers run with.

The advertised `max_num_seqs` is an estimate of when a worker is full, not the number of requests its engine admits. vLLM started with `--max-num-seqs 128 --max-num-active-seqs 32` runs 32 requests at a time, but with the default `saturation_hold` the advertised value counts that worker as full only at 109 requests in flight. A request with `n > 1` also takes more than one sequence slot. In either case keep `slot_capacity` set to the number of requests a worker serves at once.

## Known gaps

The cost omits these linear-policy terms, so picks can differ from the linear policy's when they are active:

- Host and disk cache hits (`host_cache_hit_weight`, `disk_cache_hit_weight`) and shared-cache hits.
- `overlap_score_credit_decay`, which softens the cache credit for workers with a prefill backlog.
- Per-request `overlap_score_credit` and `prefill_load_scale` overrides, which the plugin context does not expose; only the temperature override is honored.

Other gaps:

- The imbalance and the load sample count requests, not the share of a worker's slots in use, so a pool whose workers advertise different `max_num_seqs` reads as uneven when each is equally full. Only the saturation rule and the spread use the capacity.
- The load sample covers the workers a request may use. A request restricted to fewer workers than the largest set seen within `stale_after_ms` (allowed worker ids, affinity, taint constraints) neither publishes nor uses up the interval, so it cannot hide a hotspot; after `stale_after_ms` without a request that large, the smaller set counts as the pool. Workers that the router's busy or reject thresholds remove from every request are missing from the sample too, so with those thresholds a hotspot on full workers reads as smaller than it is.
- Decode pools: decode requests routed after a disaggregated prefill do not track prefill tokens, so this policy drops their prefill term, as the linear policy does. With normal disaggregation the linear policy also forces `overlap_score_credit` to 0 for them, and its cost is then the same as this policy's. With conditional disaggregation the linear policy keeps a positive credit and uses a decode-specific branch that subtracts cached blocks from the decode blocks; this policy does not reproduce that branch, so it ignores the cache for decode.

## Run the Standalone EPP

```bash
DYN_EPP_MODE=standalone \
DYN_ROUTER_POLICY_CONFIG=examples/router/custom-policy-example/adaptive-imbalance/worker-selection.yaml \
RUST_LOG=info \
  cargo run --release -p dynamo-custom-policy-example-epp
```

`worker-selection.yaml` selects the policy for the aggregated role with its parameters. Do not also set `DYN_ROUTER_WORKER_SELECTION_POLICY=adaptive-imbalance`: that override replaces the YAML selection and runs the policy with default parameters, so edits to the file would have no effect.

## Request-path cost

This policy is an exception to the rule of keeping shared state out of `score` and `pick`: the scorer takes one lock-free `arc-swap` guard read of the current weights per request. For requests with at least two observed workers, no pinned worker and no preview, the scorer also reads the clock once and compares the candidate count with the largest set seen (two relaxed atomic loads; a store only when that set changes or every quarter of `stale_after_ms`); at most once per `interval_ms` one of them wins a compare-and-swap and stores a new load sample (one `Vec` and one `Arc` allocation; with `slot_capacity` omitted, also a second `Vec` and one worker-config lookup per observed worker for its advertised `max_num_seqs`). While the loop is engaged over workers that advertise different `max_num_seqs`, scoring also makes that lookup, on every request, for each candidate that has requests in flight; a disengaged loop, workers of one size, a YAML `slot_capacity`, and a `spread_active_request_weight` of 0 skip it. Picking delegates to Dynamo's `SoftmaxPicker`, which uses a thread-local RNG and scratch buffers: no lock, and no allocation once each thread's buffer has grown to the pool size. The request path does not allocate otherwise.

## Observability

Engaging and disengaging each log one line at info level (`adaptive-imbalance: engaged` / `adaptive-imbalance: disengaged`); every other weight change logs one `adaptive-imbalance: weights updated` line at debug level. All three carry the same fields: the imbalance, split, the three weights, `reference_slots` (the largest advertised `max_num_seqs` while the spread scales by capacity, otherwise `None`) and the age of the load sample. If no tokio runtime is present when the policy is created, a warning is logged and the weights stay at baseline. The loop also logs one warning (`slot_capacity is not set and some workers advertise no max_num_seqs`) the first time a load sample holds a worker whose sequence slots are unknown.

## Tests

```bash
cargo test -p dynamo-custom-policy-example-adaptive-imbalance
```
