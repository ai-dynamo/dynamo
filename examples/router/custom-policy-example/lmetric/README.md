<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LMetric

Routes each request to the worker with the smallest product of its new prefill work and its request count. It implements the scheduler from "Simple is Better: Multiplication May Be All You Need for LLM Request Scheduling" (OSDI '26).

## Score

For each eligible worker, with `isl` prompt tokens:

```text
new_prefill = max(isl - device_overlap_blocks * block_size, 0)
score       = (active_prefill_tokens + new_prefill) * (active_requests + 1)
```

The policy picks the lowest score. A cache hit shrinks the first factor and a busy worker raises both, so one number balances cache reuse against load. Scaling either factor by a constant scales every worker's score alike, so the ranking has no weight to tune.

- Only raw device-resident blocks count as cached. Host and disk tiers do not.
- Neither factor is floored at one. A fully cached prompt on an idle prefill queue scores zero, however many requests the worker runs. Equal scores break on fewer active requests, then on the lower worker identity.
- Dynamo cannot stack this as two scorers, because it adds scorer costs. One scorer (`scorer.rs`) computes the product and one picker (`picker.rs`) takes the minimum.
- A worker with no load observation reads as idle, as in the default policy. When the request does not track prefill tokens, queued prefill tokens count as zero.

## Hotspot detector (opt-in)

The product fails when a few requests repeatedly hit one prefix cached on only a few workers. Those workers' request count rises, but never enough to offset their low prefill cost, so they overload. Set `hotspot_detector: true` to enable the paper's two-phase guard (`detector.rs`):

1. **Alarm.** A request's class is the set `M` of workers that own its prefix. With `k` of the last `T` selections in the class and `N` eligible workers, the prefix is more popular than its coverage when `k * N > T * |M|`.
2. **Divert.** After an alarm, the policy diverts only when `2 * |M|` consecutive class selections would still score at least as well on an owner as on any non-owner. It then picks the best non-owner. Each owner set keeps its own streak, and selections of other owner sets in between do not reset it. The streak resets when that set's alarm clears, when a non-owner is already cheaper, or after a diversion. A set with no selection left in the window is forgotten.

The paper leaves the window, warm-up, and reset rules open, so these are engineering choices, not parity with unpublished author code. The plugin API gives a policy no prompt tokens or prefix hashes, so the class is the owner set rather than a hash of the prefix. Requests whose owner sets differ because cache events lag fall in different classes, which can only delay an alarm. The detector keeps its state in the picker, one detector per routing partition, and ignores previews and selections that track no request.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `hotspot_detector` | `false` | Turn the detector on |
| `hotspot_min_prefix_blocks` | `16` | Fewest device blocks that make a worker an owner |
| `hotspot_min_hit_ratio` | `0.8` | Fraction of the request's blocks a worker must hold to be an owner |
| `hotspot_window_requests` | `1024` | Selections the popularity window remembers |
| `hotspot_min_samples` | `32` | Selections the window needs before it can alarm |

See [`worker-selection.yaml`](worker-selection.yaml). The provider rejects unknown keys and out-of-range values at startup.

## Limits

- The paper evaluates homogeneous, single-model, aggregated serving. The policy accepts every worker role, but only that case is validated by the paper.
- Dynamo books outstanding prefill tokens when it routes a request and releases them at the first token. The paper's scheduler reads engine-side counters, so scores can differ.
- Each retried selection of a queued request counts again in the detector window.

## Benchmark

`benches/lmetric_selection.rs` runs one selection through the plugin API at 8 to 1024 workers, with a 2048-token prompt:

```bash
cargo bench -p dynamo-custom-policy-example-lmetric --bench lmetric_selection
```

Median time per selection, from one run on a shared CPU node. Each time includes the test harness's own per-selection work, so read the columns against `product_only`.

| Workers | `product_only` | `detector_no_owner` | `detector_alarm` | `detector_churn` |
|---:|---:|---:|---:|---:|
| 8 | 243 ns | 212 ns | 372 ns | 307 ns |
| 64 | 1.41 µs | 1.33 µs | 1.86 µs | 1.74 µs |
| 256 | 5.92 µs | 5.58 µs | 7.43 µs | 9.37 µs |
| 1024 | 22.5 µs | 22.3 µs | 29.0 µs | 36.1 µs |

- The product costs about 22 ns per worker.
- With the detector on, a hot prefix held by 4 owners and a sustained alarm adds 25% to 53% over the same request with the detector off (`detector_alarm` against `product_only`, which run the same input).
- With 64 owner sets in rotation, the detector adds up to 60% at 1024 workers, about 14 µs.
- `detector_no_owner` uses a request no worker holds, so its input differs from the other columns. It shows that the owner scan alone costs little.

## Test

Run from the Dynamo repository root:

```bash
cargo test -p dynamo-custom-policy-example-lmetric
```
