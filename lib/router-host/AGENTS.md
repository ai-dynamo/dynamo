# lib/router-host

`dynamo-router-host` owns the router's request path around the `lib/router/kv-router` selection core: `KvRouter` (crate root), `RoutingHost` (`routing_host`), the prefill and encode hops (`prefill_router`, `encoder_router`), per-role routing resolution (`role_routing`), worker-set targets (`worker_set_target`), plugin registry installation (`plugins`), `session_affinity`, `migration`, `lora_routing`, and `routing_policy`. Read [`src/README.md`](src/README.md) for the layer map and booking lifecycle, and [`src/AGENTS.md`](src/AGENTS.md) for the module map and per-stage invariants.

## Rules

- **Layering.** Must not depend on `dynamo-discovery`, `dynamo-llm`, or any crate above them. The model catalog (`dynamo-discovery`, `lib/discovery`) builds the routers and passes caller-owned hooks in as arguments (`PrefillEndpointProvider`, `SchedulerLoadPublisher`, `SharedKvCache`). The HiCache client is `dynamo_discovery::shared_cache`; the worker-side KV event publisher lives in `dynamo-backend-common` (`dynamo_backend_common::kv_publisher`).
- **No re-exports.** Hosts (`dynamo-llm`, Python bindings, Runtime EPP) import `dynamo_router_host` directly; `dynamo-llm` does not re-export it.
- **Contracts.** Preserve selection, booking/release ordering, cancellation budgets, session affinity, migration, and hop activation semantics across refactors. Prometheus metric names/labels, log message text, and environment variables defined here are operational contracts.
- **Log targets.** Module-path log statements report `dynamo_router_host::...` (the crate root logs as `dynamo_router_host`). Use `DYN_LOG=dynamo_router_host=debug` for `[ROUTING]` diagnostics.
- **Features.** `testing` exports `metrics::test_fixtures` and the test-only `target_endpoint_id` hooks for `dynamo-llm`'s tests; enable it only from `[dev-dependencies]`.
- **Tests.** Several tests start an in-memory distributed runtime and bind local ports; rerun a failing one alone before treating it as a regression.

## Test

```bash
cargo test -p dynamo-router-host
cargo clippy --locked --no-deps -p dynamo-router-host --all-targets --features testing -- -D warnings
cargo tree -p dynamo-router-host | grep dynamo-llm   # must print nothing
```
