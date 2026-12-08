# lib/router/state-sync-core

`dynamo-state-sync-core` is the runtime-free leaf crate for router replica state synchronization. Both runtime-free router crates (`dynamo-session-affinity`, `dynamo-admission`, `dynamo-kv-router`) and transport backends (`dynamo-state-sync`, BYO stores) depend on it.

## Guardrails

- Never depend on `dynamo-runtime` or any other `dynamo-*` workspace crate.
- Keep `ReplicaBus::open_channel` synchronous so plugin construction (`RequestClassifierContext`) stays synchronous.
- Every `ReplicaBus` backend must return a fresh incarnation `replica_id()` across process/container restarts (never a static pod-name hash).
- `StateSyncHandle<T>` owns no replicated data table; consumers keep one local copy of their state.
- `InMemoryReplicaCluster` stays gated behind `#[cfg(any(test, feature = "testing"))]`; enable `testing` only in `[dev-dependencies]` or test-only features.
- Preserve keyed `ReplicaOp::{Upsert, Delete}` metadata when `capabilities().supports_keys` is true so key-value backends (such as Redis) can persist entries natively while pub/sub backends avoid key allocations.
- Keep `specs/StateSync.tla` (positive + negative `.cfg` files) aligned with `HlcClock` (max-drift clamp, fresh incarnation IDs, and skew-safe tombstone window `TombstoneTtl > EntryTtl + 2 * MaxSkew` for HLC/tombstone consumers).

## Test

```bash
cargo test -p dynamo-state-sync-core --lib
cargo clippy --locked --no-deps -p dynamo-state-sync-core --all-targets -- -D warnings
```
