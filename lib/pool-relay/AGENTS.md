# lib/pool-relay

`dynamo-pool-relay` owns the per-cluster Pool Relay: supervising endpoint-local CKF pool actors (`actor`, `host`), projecting discovery into membership, pool identity, topology, and serving/worker load (`discovery`, `resolution`, `identity`, `pool_registry`, `topology`, `load`, `serving_load`, `routing_pool`), and streaming snapshots/deltas over the transport-neutral publication source (`publication`) and `dynamo.kvrelay.v1` gRPC adapter (`wan::grpc`). Read [`src/docs/architecture.md`](src/docs/architecture.md) for ownership and recovery invariants, and [`src/docs/grpc-contract.md`](src/docs/grpc-contract.md) before changing anything observable by subscribers.

## Rules

- **Layering.** Must not depend on `dynamo-llm`, `dynamo-discovery`, `dynamo-router-host`, `dynamo-preprocessor`, or any crate above them. The Relay evaluates discovery independently and shares the serving-readiness evaluator with `dynamo-discovery` through `dynamo-model-card`.
- **No re-exports.** Hosts (`dynamo-global-frontend`, Python bindings) import `dynamo_pool_relay` directly; `dynamo-llm` neither depends on nor re-exports it.
- **Wire and operational contracts.** Discovery card decoding, event-plane subjects, frontend/scheduler load frames, CBI1 encoding, frame sizes, pool identity, and `relay.proto` are cross-process contracts governed by [`src/docs/grpc-contract.md`](src/docs/grpc-contract.md) and the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility). Preserve wire formats, log message text, metric names, and environment variables across refactors.
- **Log targets.** Module-path log statements report `dynamo_pool_relay::...`.
- **Features and build.** `ckf-diagnostics` gates pull-only stats and snapshots (forwarded by Python bindings and activating `dynamo-state-sync/ckf-diagnostics`). `build.rs` compiles `src/wan/grpc/protocol/relay.proto` and emits the reflection descriptor set.
- **Tests.** Several tests start an in-memory distributed runtime and bind local ports; rerun a failing one alone before treating it as a regression.

## Test

```bash
cargo test -p dynamo-pool-relay
cargo clippy --locked --no-deps -p dynamo-pool-relay --all-targets --features ckf-diagnostics -- -D warnings
cargo tree -p dynamo-pool-relay | grep -E 'dynamo-(llm|discovery) '   # must print nothing
```
