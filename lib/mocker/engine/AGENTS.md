# lib/mocker/engine

`dynamo-mocker-engine` adapts a `dynamo-mocker` scheduler into a runtime token engine (`make_mocker_engine`), publishing KV events, worker load, forward-pass and native engine metrics, and running disaggregated handoffs. The runtime-free scheduler and simulation live in `lib/mocker`.

## Rules

- Token timing and output, handoff and KV event behavior, metric names and labels, log targets (`dynamo_mocker_engine`), and `MockerConfig` fields are relied on by tests, benchmarks, and the planner; preserve them across refactors.

## Test

```bash
cargo test -p dynamo-mocker-engine
```

## Token Counters

`src/metrics.rs` counts tokens where each engine does, so tools that map engine token counters, such as model-serving-signals, can test their mappings against the mocker. The counters keep the engines' names, as the other mocker metrics do: an exception to N1 in `.ai/metrics-guidelines.md`, because the mocker stands in for the engine and its readers query the engine's names. `generate` passes every output to `NativeRequestTiming::record_prompt`, which counts the prompt once, with the first, whether or not that output reports a prefix cache hit. It counts each output token with `record_generated_token` before sending it; latency is recorded only for tokens the client received.

- vLLM: `vllm:prompt_tokens_total` adds the whole prompt, cache hits included, once, with the first output; a decode worker adds the prompt it received from prefill again, as vLLM does. `vllm:generation_tokens_total` adds each output token as it is generated.
- SGLang: `sglang:prompt_tokens_total` and `sglang:generation_tokens_total` add once when the request finishes, normally or aborted after its first output (`record_abort`). `sglang:realtime_tokens_total` adds per DP rank: `prefill_compute` and `prefill_cache` with the first output on the worker that prefilled the request (for `max_tokens=0`, the tokenless final response), and `decode` for each output token after the first (SGLang's prefill batch samples the first).
- TensorRT-LLM has no token counters.
