# lib/mocker/engine

`dynamo-mocker-engine` adapts a `dynamo-mocker` scheduler into a runtime token engine (`make_mocker_engine`), publishing KV events, worker load, forward-pass and native engine metrics, and running disaggregated handoffs. The runtime-free scheduler and simulation live in `lib/mocker`.

## Rules

- Token timing and output, handoff and KV event behavior, metric names and labels, log targets (`dynamo_mocker_engine`), and `MockerConfig` fields are relied on by tests, benchmarks, and the planner; preserve them across refactors.

## Test

```bash
cargo test -p dynamo-mocker-engine
```
