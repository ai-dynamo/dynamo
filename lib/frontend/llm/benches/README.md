# LLM Benchmarks

The tokenizer and media decode benchmarks live with the preprocessor: see
[`lib/frontend/preprocessor/benches`](../../preprocessor/benches/README.md).

## request_trace_finish_metadata

Measures request finish metadata overhead with tracing disabled/enabled, plus
tool-call metadata recording across increasing numbers of calls.

```bash
cargo bench --bench request_trace_finish_metadata -p dynamo-llm --features request-trace-bench
```

This command builds with the root workspace's release profile (thin LTO, one codegen unit), which inlines across crates. The Python wheel (`lib/bindings/python`) builds without LTO, so a helper that the preprocessor calls in `dynamo-telemetry` is a real call there unless it is `#[inline]`. To measure what the wheel pays, build the bench with the wheel's profile:

```bash
cargo bench --bench request_trace_finish_metadata -p dynamo-llm --features request-trace-bench \
  --config 'profile.bench.lto=false' --config 'profile.bench.codegen-units=16'
```
