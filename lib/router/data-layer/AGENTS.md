# lib/router/data-layer

`dynamo-router-data-layer` keeps one worker pool's state as columns and publishes immutable `PoolSnapshot` values. The scheduler owns one pool per routing partition; plugins read it through `dynamo_worker_selection::experimental::pool_state`. Read [`README.md`](README.md) for the data flow.

## Rules

- **Changing a type a plugin sees** (`PoolSnapshot`, `WorkerStateView`, `MetricColumn`, `MetricSample`, `MetricId`, `WorkerLoadTotals`, `PoolStateHandle`, `PoolStateClosed`, `MetricRegistryFull`). `experimental::pool_state` re-exports them, so the public plugin API rules in [`../worker-selection/AGENTS.md`](../worker-selection/AGENTS.md) apply: keep fields private, return `Option` for absent data, and document each value's source, unit, staleness and missing-data behavior. `DataLayerWriter`, the ingest types and the replica types are host-only; do not re-export them to plugins.
- **Publishing.** Build the snapshot and store it to the `ArcSwap` and the `watch` channel inside the state lock (`DataLayerWriter::flush`). Storing after the lock is released lets an older snapshot replace a newer one; `concurrent_urgent_writers_never_publish_an_older_snapshot` pins this.
- **Taking locks.** The state lock is the only lock a write path holds while it works. Take `replica` before `state`, never the reverse, and call nothing that can block while holding either.
- **Adding a column.** Give it a dirty flag, rebuild it in `MutableState::set_workers` through the `rows_in` map, and publish it only when dirty, so an unchanged column keeps its `Arc`. A rank that is registered again must read empty.
- **Changing a write path** (`ingest_batch`, `set_custom_metric`, `apply_remote_delta`). Look the rank up before anything else and drop the write for an unknown rank. Drop a value that is not finite. Stamp with `stamp()`, so that no stored timestamp is later than this router's clock. Publish at once only for an urgent write that changed a value; a delta from a peer never publishes by itself.
- **Accepting a name from outside the process.** Metric names come from workers and peers. Register them through `metric_id_for_sample`, which enforces `MAX_CUSTOM_METRICS`; never `expect` on one.
- **Changing `DataLayerDelta`.** Router replicas send it to each other across rolling upgrades. Keep `DataLayerDeltaRef` byte-identical to it, give a new field `#[serde(default)]`, and do not rename or remove a field. `MetricId` is an index into one pool and must not be sent.
- **Holding the pool from a callback.** The pool stores its replica handle, so a bus callback holds the pool weakly.
- **Changing `GrpcMetricSource`.** Move the resume cursor only past a frame `ingest_batch` kept, and ask for a full snapshot when a frame was dropped or the rank's `worker_epoch` changed. Stamp frames with the router's receive time, not the worker's clock. End an outage only when a stream delivers a frame or stays open for `STABLE_STREAM`: a worker that accepts a subscription and fails the stream at once is still down, and must keep backing off and reach its warning.

## Performance

- The request path reads a snapshot through `PoolStateHandle::load()` and finds each candidate's row once per selection (`dynamo-worker-selection`, `resolve_metric_rows`). Do not add a lock, an allocation or a search to `PoolSnapshot::worker_index`, `MetricColumn::get` or `WorkerStateView`.
- A publish copies only what changed. Whatever a write dirties, the next `flush` copies under the state lock, so keep that to the cells the write touched: a metric write dirties one chunk of `CHUNK_RANKS` ranks.
- `set_workers` runs on every published worker change of a partition whose policy reads the pool. Keep it to one pass over the ranks per column.

## Test

```bash
cargo test -p dynamo-router-data-layer --lib
cargo test -p dynamo-scheduler --lib data_layer
cargo clippy --locked --no-deps -p dynamo-router-data-layer --all-targets --features grpc -- -D warnings
```
