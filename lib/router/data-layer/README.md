<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-router-data-layer

`dynamo-router-data-layer` keeps one worker pool's state as columns and publishes it as immutable snapshots: the registered ranks and their capacities, each rank's sampled load, the KV blocks its engine reports in use, and custom metrics that workers report by name. A worker-selection policy reads a snapshot on the request path and watches snapshots from a background task, through `dynamo_kv_router::plugins::experimental::pool_state`.

The crate is experimental. Nothing in a Dynamo host feeds it yet; the scheduler creates one pool per routing partition, and tests and the live demo in `lib/router/kv-router/examples/` write to it.

## How it fits together

```text
worker stream ─┐                                   ┌─ PoolStateHandle::load()     one selection
replica peers ─┼─> DataLayerWriter ─> PoolSnapshot ┼─ PoolStateHandle::latest()   background read
host (loads,  ─┘   (columns + lock)   (ArcSwap +   └─ PoolStateHandle::changed()  wait for the next
 worker set)                           watch)
```

- `channel()` creates a pool: a `DataLayerWriter` for the host and a `PoolStateHandle` for readers.
- The writer holds the mutable columns under one lock. `flush()` builds a `PoolSnapshot` from the columns that changed and publishes it; a column that did not change is shared with the snapshot before it, and a metric column is shared chunk by chunk.
- A write marked `urgent` publishes before it returns when it changed a value. Other writes wait for the host's periodic `flush()`.
- `ingest_batch()` takes one normalized `WorkerMetricBatch` from a `WorkerMetricSource`. `GrpcMetricSource` (feature `grpc`) is the one transport: a client of the `dynamo.metrics.v1.WorkerMetrics` server stream.
- `attach_replica_bus()` sends each applied sample to peer routers over a `dynamo_state_sync_core::ReplicaBus` and applies theirs.

## What a reader can rely on

- A snapshot never changes, and a pool's `sequence()` never goes backwards.
- A rank's row index is its position in `PoolSnapshot::workers()`, which is sorted by worker id and rank.
- A sample is stamped with the time a router received it, never later than this router's clock, and the newest stamp wins. A sample has no expiry; `MetricSample::is_fresh` ages it.
- A rank that leaves the pool loses its samples, and it returns with none.
- A pool registers at most `MAX_CUSTOM_METRICS` metric names.

## Test

```bash
cargo test -p dynamo-router-data-layer --lib
```

The crate's tests build the `grpc` feature themselves. The scheduler's selection tests cover the request path: `cargo test -p dynamo-scheduler --lib data_layer`.
