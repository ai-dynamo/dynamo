# lib/router/state-sync-core

`dynamo-state-sync-core` is the runtime-free leaf crate for router replica state synchronization. Transport backends (`dynamo-state-sync`) implement `ReplicaBus`, and runtime-free router crates (starting with `dynamo-session-affinity`) attach `StateSyncHandle<T>` without pulling in `dynamo-runtime`.

## Guardrails

- Never depend on `dynamo-runtime` or any other `dynamo-*` workspace crate.
- Keep `ReplicaBus::open_channel` synchronous.
- Every `ReplicaBus` backend must return a fresh incarnation `replica_id()` across process/container restarts (never a static pod-name hash).
- `StateSyncHandle<T>` owns no replicated data table; consumers keep one local copy of their state.
- `InMemoryReplicaCluster` stays gated behind `#[cfg(any(test, feature = "testing"))]`; enable `testing` only in `[dev-dependencies]` or test-only features.

## Test

```bash
cargo test -p dynamo-state-sync-core --lib
cargo clippy --locked --no-deps -p dynamo-state-sync-core --all-targets -- -D warnings
```
