# lib/state-sync

`dynamo-state-sync` keeps a router's view of its workers up to date: KV index ingest, recovery, and the remote indexer (`indexer`), active-sequence replica sync (`sequence`), worker load and serving-load stream vocabulary (`load`), KV event-source membership and state-agent vocabulary (`membership`), per-worker runtime-config watches (`runtime_configs`), their Prometheus metrics (`metrics`), and shared direct-ZMQ subscriptions (`direct_zmq_fan_in`, `direct_zmq_sub_pool`). It selects no worker, books nothing, and dispatches nothing.

## Rules

- **Layering.** Must not depend on `dynamo-llm`, `dynamo-discovery`, or any crate above them. Callers (router host, `dynamo-discovery`, worker-side publisher in `dynamo-backend-common`, KV state agent in `dynamo-kv-state-agent`, Pool Relay, session affinity, LoRA) pass what this crate needs as arguments, such as the router-mode selectors for the remote indexer.
- **No re-exports.** Hosts and sidecars import `dynamo_state_sync` directly; `dynamo-llm` does not re-export it.
- **Worker query boundary.** The router-side recovery client (`indexer/recovery/worker_query.rs`) and shared stream item (`indexer::WorkerKvQueryReply`) stay here; the worker-side query endpoint lives in `dynamo_backend_common::kv_publisher` (`worker_query_endpoint.rs`).
- **Worker-facing wire vocabulary and compatibility.** This crate also owns the worker-to-router event-plane and runtime-coupled wire contracts shared with state-sync subscribers (`ActiveLoad`, `KV_METRICS_SUBJECT`, `WorkerKvQueryReply`, `MultimodalEmbeddingCacheEvent`, `KvEventSource`, and the `kv_state_agent` discovery vocabulary), so worker publishers and sidecars intentionally link `dynamo-state-sync` rather than adding a separate wire crate. Treat these types and event-plane subjects as cross-process wire contracts under the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility). Metric names, labels, and event-plane subjects are operational contracts; do not change them in refactors.
- **Features.** `ckf-diagnostics` gates pull-only worker query health snapshots (forwarded by `dynamo-pool-relay`). `testing` exports test fixtures and test-only handles for the tests of `dynamo-router-host`, `dynamo-discovery`, and `dynamo-pool-relay`; enable it only from `[dev-dependencies]`.
- **ZMQ and event-plane tests.** Several tests bind local ports and can fail inside a sandbox or under heavy parallelism; rerun a failing one alone before treating it as a regression.

## Performance

PR numbers point to worked examples; open one only when you need to see how a rule was applied.

- **Adding a stage to KV event ingest.** Keep per-publisher work off the shared reader. On the brokered path, give each publisher a bounded lane and drop the newest batch from a full one, as `src/indexer/recovery/broker_zmq.rs` does. On the direct path a full lane makes its socket's reader wait instead of dropping, so a slow stage stalls every publisher on that socket, and once the stall fills the ZMQ high-water marks the publishers drop. On neither path raise a channel capacity or a ZMQ high-water mark to hide a slow stage (#14167, #16568).
- **Adding state that every request or load event touches.** If they write it, shard it by worker as `ACTIVE_LOAD_SHARDS` does in `src/load/metrics_subscriber.rs`. If they only read it, publish a copy-on-write snapshot. One mutex there is contended by every task on the path (#16118).
- **Reacting to a discovery change.** Do work for the workers that changed, not for all of them. Work over the whole fleet on each change is quadratic at startup (#16568).
- **Publishing per-request events to peer routers.** Enqueue synchronously into the bounded queue in `src/sequence.rs`; don't spawn a task per event. Exclude your own publisher where the events are received (`excluded_publisher_id`): the `router_id` check at apply still pays to receive and decode each one (#11920, #11992, #17114).

## Test

```bash
cargo test -p dynamo-state-sync
cargo clippy --locked --no-deps -p dynamo-state-sync --all-targets --features ckf-diagnostics -- -D warnings
cargo tree -p dynamo-state-sync | grep dynamo-llm   # must print nothing
```
