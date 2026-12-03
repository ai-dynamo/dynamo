# lib/frontend/generate-format

`dynamo-generate-format` defines the `GenerateFormat` contract between the Dynamo frontend and engine-native `/generate` formats, along with the process-wide format registry selected by `DYN_GENERATE_FORMAT`. Format implementations live in `lib/backends/{sglang,vllm}` and the default catalog in `lib/frontend/generate-format-catalog`.

## Rules

- Status codes, response bodies, metric categories, and `DYN_GENERATE_FORMAT` semantics are the HTTP contract of `/generate` and `/inference/v1/generate`; preserve them across refactors.
- The `testing` feature exports stand-in formats for frontend HTTP tests.

## Test

```bash
cargo test -p dynamo-generate-format --features testing
```
