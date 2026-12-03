# lib/fpm

`dynamo-fpm` owns the worker-side Forward Pass Metrics (FPM) publishers: `FpmEventRelay` (raw ZMQ relay to the event plane) and `FpmDirectPublisher` (direct `ForwardPassSnapshot` publication for in-process engines). Both tap what they publish into the opt-in forward-pass metrics trace (`trace`, enabled with `DYN_FPM_TRACE`).

## Rules

- The `forward-pass-metrics` topic, msgpack frame format, and heartbeat cadence are cross-process contracts under the [N-2 worker/frontend compatibility rules](../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility).

## Test

```bash
cargo test -p dynamo-fpm
```
