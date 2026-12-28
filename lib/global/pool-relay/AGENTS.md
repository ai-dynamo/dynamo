# lib/global/pool-relay

`dynamo-pool-relay` owns the per-cluster Pool Relay: endpoint-local CKF pool actors, discovery/load projection into pool topology snapshots, and the `dynamo.kvrelay.v1` gRPC publication stream. Read [`src/docs/architecture.md`](src/docs/architecture.md) and [`src/docs/grpc-contract.md`](src/docs/grpc-contract.md) before changing observable behavior.

## Rules

- Discovery card decoding, event-plane subjects, load frames, CBI1 encoding, pool identity, and `relay.proto` are cross-process contracts under [`src/docs/grpc-contract.md`](src/docs/grpc-contract.md) and the [N-2 rules](../../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility).
- `ckf-diagnostics` gates pull-only stats and snapshots; `build.rs` compiles `src/wan/grpc/protocol/relay.proto`.
- Several tests bind local ports; rerun a failing one alone before treating it as a regression.

## Test

```bash
cargo test -p dynamo-pool-relay
cargo clippy --locked --no-deps -p dynamo-pool-relay --all-targets --features ckf-diagnostics -- -D warnings
```
