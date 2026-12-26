# lib/router/host

`dynamo-router-host` owns the router request path around `dynamo-kv-router`: `KvRouter`, `RoutingHost`, prefill and encode hops, per-role routing resolution, session affinity, request migration, and LoRA routing policies. Read [`src/README.md`](src/README.md) for the layer map and booking lifecycle, and [`src/AGENTS.md`](src/AGENTS.md) for per-stage invariants.

## Rules

- Preserve selection, booking/release ordering, cancellation budgets, session affinity, migration, and hop activation semantics across refactors. Prometheus metric names/labels, log targets (`dynamo_router_host::...`), and environment variables are operational contracts.
- Several tests start an in-memory distributed runtime and bind local ports; rerun a failing one alone before treating it as a regression.

## Test

```bash
cargo test -p dynamo-router-host
cargo clippy --locked --no-deps -p dynamo-router-host --all-targets --features testing -- -D warnings
```
