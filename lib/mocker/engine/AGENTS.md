# lib/mocker/engine

`dynamo-mocker-engine` adapts a `dynamo-mocker` scheduler into a runtime token engine (`make_mocker_engine`), publishing KV events, worker load, forward-pass and native engine metrics, and running disaggregated handoffs. The runtime-free scheduler and simulation live in `lib/mocker`.

## Rules

- Token timing and output, handoff and KV event behavior, metric names and labels, log targets (`dynamo_mocker_engine`), and `MockerConfig` fields are relied on by tests, benchmarks, and the planner; preserve them across refactors.

## SGLang KV Usage Metrics

For `--engine-type sglang`, `src/metrics.rs` exports SGLang's two KV usage gauges, one series per DP rank, labeled `model_name`, `engine_type`, `tp_rank`, `pp_rank`, `moe_ep_rank`, and `dp_rank` when DP > 1. Both read `MockerMetrics::sglang_token_usage`, which counts cached prefix tokens that no request holds as free; `MockerMetrics::gpu_cache_usage_perc` counts them as used, so the two differ after requests finish.

- `sglang:full_token_usage` (gauge, 0 to 1): used fraction of the full KV pool, unrounded.
- `sglang:token_usage` (gauge, 0 to 1): the same value rounded to 2 decimals the way Python's `round` does (`round_like_python`), so it matches what SGLang exports. model-serving-signals maps it to `gen_ai.server.kv_cache.utilization`.

The mocker models only the full pool. SGLang's `sglang:token_usage` is the largest of its full, sliding-window and Mamba pools, so on hybrid models the mocker's value can be lower. Keep the names, help text and labels identical to SGLang's.

## Test

```bash
cargo test -p dynamo-mocker-engine
```
