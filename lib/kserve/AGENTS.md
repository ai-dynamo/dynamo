# lib/kserve

`dynamo-kserve` holds the KServe v2 gRPC protocol as generated Rust types (`inference`): `proto/kserve.proto` and the Triton `proto/model_config.proto` it imports. Its `convert` feature adds the conversions between those messages and Dynamo's tensor and completion messages (`tensor`, `completions`). `dynamo-llm` serves the protocol, `dynamo-triton` calls it, and `dynamo-triton-mocker` stands in for Triton with it.

## Rules

- **The protos are an external contract.** `kserve.proto` is the KServe v2 protocol and `model_config.proto` is Triton's model configuration; clients and Triton servers outside this repository speak them. Change a message only to follow upstream, and never renumber or reuse a field.
- **Without features, the crate is the protocol alone.** It then depends on `prost`, `serde` and `tonic` only, so a mocker or a client can link it without the frontend. Anything that names a Dynamo type goes behind `convert`.
- **Conversions live here, not with their callers.** A trait implementation between a KServe message and a Dynamo message, or a method on a KServe message, must be in this crate: Rust accepts it nowhere else. Serving logic (streams, metrics, cancellation) stays in `dynamo-llm`.
- **`model_config.proto` has a second reader.** `lib/backends/triton/proto/model_config.proto` is a link to the copy here, and that crate's `build.rs` compiles it into a descriptor set.

## Test

```bash
cargo test -p dynamo-kserve --features convert
```
