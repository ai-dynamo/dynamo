# lib/fpm

`dynamo-fpm` owns the worker-side Forward Pass Metrics (FPM) publishers:

- `FpmEventRelay`: subscribes to raw ZMQ PUB frames from an engine's `InstrumentedScheduler` and relays them to the Dynamo event plane (`forward-pass-metrics` topic) with optional `dynamo_telemetry::fpm_trace` persistence.
- `FpmDirectPublisher`: publishes `ForwardPassSnapshot` values directly to the event plane for in-process engines such as `dynamo-mocker-engine`.

## Rules

- **Layering.** Must not depend on `dynamo-llm` or `dynamo-backend-common`. Keeping FPM publishing here quarantines `dynamo-mocker` (and `aisim-core` + router simulation deps) and `dynamo-telemetry` out of `dynamo-backend-common`, Rust sidecars, backend crates, and C bindings. Only `dynamo-mocker-engine` and `lib/bindings/python` link this crate.
- **Wire compatibility.** The `forward-pass-metrics` topic, msgpack frame format, and heartbeat cadence are cross-process contracts under the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility).
- **Log targets.** Module-path logs report `dynamo_fpm` (formerly `dynamo_llm::fpm_publisher`).

## Test

```bash
cargo test -p dynamo-fpm
cargo clippy --locked --no-deps -p dynamo-fpm --all-targets -- -D warnings
cargo tree -p dynamo-fpm | grep 'dynamo-llm '   # must print nothing
```
