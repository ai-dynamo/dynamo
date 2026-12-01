# lib/telemetry

`dynamo-telemetry` owns the trace and metric records Dynamo writes to sinks, and the sinks themselves: request tracing (`request_trace`), forward-pass metrics tracing (`fpm_trace`), stream-to-JSONL recording (`recorder`), response recording and logprob analysis (`perf`), and the shared bus and JSONL writers at the crate root. It builds and writes records; it serves no requests and routes nothing.

## Rules

- **Layering.** Must not depend on `dynamo-llm` or any crate above it. Callers (preprocessor, HTTP services, router, entrypoint) pass any state they own as arguments.
- **OpenTelemetry scope.** Span and logging setup lives in `dynamo-runtime`; this crate only exports request-trace records over OTLP.
- **Record compatibility and hot path.** Trace records are read across versions by offline tools (`benchmarks/request_trace`, `lib/data-gen`, planner retune), so field changes are wire changes. Read `src/request_trace/AGENTS.md` before changing request tracing, and keep sink I/O off the request path.
- **Imports and log targets.** Callers import `dynamo_telemetry` directly; `dynamo-llm` does not re-export it. Explicit `target: "dynamo_llm::request_trace"` annotations stay as written so existing log filters keep matching.
- **Features.** `request-trace-s3` gates the S3 sink and its `object_store` dependency; `request-trace-bench` gates the hooks used by `lib/llm/benches/request_trace_finish_metadata.rs`. `dynamo-llm` forwards both.
- **Tests.** `perf::logprobs` reads a replay fixture under `lib/llm/tests/data`. `tests/request_trace_nats_integration.rs` is `#[ignore]`d by default and requires NATS and etcd.

## Test

```bash
cargo test -p dynamo-telemetry
cargo check -p dynamo-telemetry --all-targets --features request-trace-s3
cargo tree -p dynamo-telemetry | grep dynamo-llm   # must print nothing
```
