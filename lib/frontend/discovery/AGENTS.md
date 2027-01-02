# lib/frontend/discovery

`dynamo-discovery` owns the frontend's model catalog (`ModelWatcher`, `ModelDiscoveryController`, `ModelManager`, `Model`, `WorkerSet`, `pipeline`) and its catalog-started neighbors (`shared_cache`, `lora`, `chat_input`, `engines`). `types` holds the engine type of each API, which needs the runtime and so stays out of `dynamo-frontend-protocols`. `experimental` holds the engine types of experimental APIs (today `frames`), which have no compatibility guarantee, one file per API; `types::experimental` re-exports them. See [`lib/frontend/protocols/AGENTS.md`](../protocols/AGENTS.md). Read [`src/AGENTS.md`](src/AGENTS.md) before changing WorkerSet admission, succession, or readiness.

## Rules

- Discovery normalization, WorkerSet checksum compatibility, and mixed-version card handling follow the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility).
- Preserve watch/registration order, admission/succession, readiness evaluation, `dynamo_frontend_lora_*` gauges, log targets (`dynamo_discovery::...`), and environment variables across refactors.
- Several tests bind local ports or spawn child processes; rerun a failing one alone before treating it as a regression.

## Mooncake subscription metrics

`src/shared_cache/metrics.rs` reports live handshakes, reconnects, decoded and filtered events, index entries and last event time on the frontend. Compare event rates with the connection count to distinguish an idle publisher from a disconnected one. Keep filter reasons bounded and update counters once per batch. The entry gauge follows the index capacity check across object keys, linker pages and groups.

Compare `dynamo_router_overhead_shared_cache_match_seconds` with the full query histogram in milliseconds to isolate the cost of local index matching. Start the timer after page hashing and stop it before applying the prefetch threshold.

## Test

```bash
cargo test -p dynamo-discovery
```
