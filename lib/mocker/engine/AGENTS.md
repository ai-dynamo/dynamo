# lib/mocker/engine

`dynamo-mocker-engine` adapts a `dynamo-mocker` scheduler into a runtime token engine (`make_mocker_engine`), publishing KV events, worker load, forward-pass and native engine metrics, and running disaggregated handoffs. The runtime-free scheduler and simulation live in `lib/mocker`.

## Rules

- Token timing and output, handoff and KV event behavior, metric names and labels, log targets (`dynamo_mocker_engine`), and `MockerConfig` fields are relied on by tests, benchmarks, and the planner; preserve them across refactors.

## Test

```bash
cargo test -p dynamo-mocker-engine
```

## Token Counters

`src/metrics.rs` counts tokens where each engine does, so tools that map engine token counters, such as model-serving-signals, can test their mappings against the mocker. `NativeRequestTiming::record_prompt` takes the prompt and its prefix cache hit from the request's first output.

- vLLM: `vllm:prompt_tokens_total` adds the whole prompt, cache hits included, once, with the first output token; a decode worker adds the prompt it received from prefill again, as vLLM does. `vllm:generation_tokens_total` adds each output token as it is emitted.
- SGLang: `sglang:prompt_tokens_total` and `sglang:generation_tokens_total` add when the request finishes. `sglang:realtime_tokens_total` adds per DP rank: `prefill_compute` and `prefill_cache` with the first output token on the worker that prefilled the request, and `decode` for each output token after the first (SGLang's prefill batch samples the first).
- TensorRT-LLM has no token counters.
