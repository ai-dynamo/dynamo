# lib/discovery

`dynamo-discovery` owns the frontend's model catalog: `ModelWatcher` admits discovered workers into WorkerSets through `ModelDiscoveryController` and builds each WorkerSet's routed pipeline (`pipeline`), while `ModelManager` holds the resulting models, WorkerSets, routers, and LoRA state. It also houses the catalog-started neighbors (`shared_cache`, `scheduler_load`, `lora`, `chat_input`, `engines`, and `readiness`). Read [`src/AGENTS.md`](src/AGENTS.md) before changing WorkerSet admission, succession, or readiness.

## Rules

- **Layering.** Must not depend on `dynamo-llm`, `dynamo-pool-relay`, or any crate above them. The frontend (`dynamo-llm`) calls into this crate; hooks needed by `dynamo-router-host` are passed down as trait objects or callbacks (`PrefillEndpointProvider`, `SchedulerLoadPublisher`, `SharedKvCache`).
- **No re-exports.** Hosts import `dynamo_discovery` directly; `dynamo-llm` does not re-export it.
- **Wire and operational contracts.** Discovery normalization, WorkerSet checksum compatibility, and mixed-version card handling follow the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility). Preserve discovery watch/registration order, admission/succession, readiness evaluation, router construction, pipeline stage order, the `dynamo_frontend_lora_*` Prometheus gauges, log message text, and environment variables across refactors.
- **Log targets.** Module-path log statements report `dynamo_discovery::...` (`dynamo_discovery::shared_cache` for the HiCache client, `dynamo_discovery::scheduler_load` for the scheduler-load publisher, `dynamo_discovery::lora::subscription` for LoRA load events, `dynamo_discovery::chat_input` for input policy).
- **Tests.** Several tests start an in-memory distributed runtime, bind local ports, or spawn isolated child processes; rerun a failing one alone before treating it as a regression. Test fixtures are read from `../llm/tests/data/sample-models`.

## Test

```bash
cargo test -p dynamo-discovery
cargo clippy --locked --no-deps -p dynamo-discovery --all-targets -- -D warnings
cargo tree -p dynamo-discovery | grep dynamo-llm   # must print nothing
```
