# lib/frontend/discovery

`dynamo-discovery` owns the frontend's model catalog (`ModelWatcher`, `ModelDiscoveryController`, `ModelManager`, `Model`, `WorkerSet`, `pipeline`) and its catalog-started neighbors (`shared_cache`, `lora`, `chat_input`, `engines`). `types` holds the engine type of each API, which needs the runtime and so stays out of `dynamo-frontend-protocols`. `experimental` holds the engine types of experimental APIs (today `actions`), which have no compatibility guarantee, one file per API; `types::experimental` re-exports them. See [`lib/frontend/protocols/AGENTS.md`](../protocols/AGENTS.md). Read [`src/AGENTS.md`](src/AGENTS.md) before changing WorkerSet admission, succession, or readiness.

## Rules

- Discovery normalization, WorkerSet checksum compatibility, and mixed-version card handling follow the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility).
- Preserve watch/registration order, admission/succession, readiness evaluation, `dynamo_frontend_lora_*` gauges, log targets (`dynamo_discovery::...`), and environment variables across refactors.
- Several tests bind local ports or spawn child processes; rerun a failing one alone before treating it as a regression.

## Test

```bash
cargo test -p dynamo-discovery
```
