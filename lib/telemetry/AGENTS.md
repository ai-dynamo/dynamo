# lib/telemetry

`dynamo-telemetry` owns Dynamo's trace and metric record builders and sinks: request tracing (`request_trace`), forward-pass metrics tracing (`fpm_trace`), stream JSONL recording (`recorder`), and logprob analysis (`perf`). Span and logging setup stays in `dynamo-runtime`.

## Rules

- Trace records are read across versions by offline tools (`benchmarks/request_trace`, `lib/data-gen`, planner retune), so field changes are wire changes. Read `src/request_trace/AGENTS.md` before changing request tracing and keep sink I/O off the request path.
- Explicit `target: "dynamo_llm::request_trace"` log targets stay as written so existing log filters keep matching.
- Features: `request-trace-s3` gates the S3 sink; `request-trace-bench` gates hooks used by `lib/frontend/preprocessor/benches/request_trace_finish_metadata.rs`.

## Test

```bash
cargo test -p dynamo-telemetry
cargo check -p dynamo-telemetry --all-targets --features request-trace-s3
```
