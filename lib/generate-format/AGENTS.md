# lib/generate-format

`dynamo-generate-format` is the contract between the frontend and the engine-native `/generate` formats. A format implements `GenerateFormat` (`open` a `ClientRequest` into an `Opened` request, whose `bind` builds the routed `PreprocessedRequest` and a `GenerateExchange` once the `Worker` set is known) and decides its own client and worker errors (`ClientError`, `WorkerError`, `ErrorPhase`, `json_body_error`). A host registers formats in a `Registry` and calls `install` once; the frontend reads the installed set with `named`, and with `selected` for the one `DYN_GENERATE_FORMAT` names (default `sglang`).

The formats live in the backend crates (`dynamo-sglang`, `dynamo-vllm` under `lib/backends/*`), the default set is `dynamo-generate-format-catalog` (`lib/generate-format-catalog`), and the routes that serve them are in `dynamo-llm` (`http/service/format_generate.rs`).

- Depends on (Dynamo crates): `dynamo-frontend-protocols` (`PreprocessedRequest`, `LLMEngineOutput`), `dynamo-metrics` (request-metric error types), `dynamo-error` with `http` (sanitized public messages and request error classifiers), `dynamo-runtime` (`DynamoError`), and `dynamo-model-card` only with the `testing` feature.
- Must not depend on: `dynamo-llm`, `dynamo-discovery`, `dynamo-router-host`, `dynamo-preprocessor`, or a backend crate. The SGLang and vLLM backend crates and sidecars link this crate, so anything it depends on is linked into every sidecar.
- Status codes, response bodies and metric categories decided here are the HTTP contract of `/generate` and `/inference/v1/generate`. A refactor must not change them, nor the `DYN_GENERATE_FORMAT` variable.
- Features: `testing` exports `test_formats`, the stand-in formats that `dynamo-llm`'s tests install because they cannot link the real backend crates.
- No log statements. Check: `cargo check -p dynamo-generate-format --all-targets --features testing`, and `cargo tree -p dynamo-generate-format | grep 'dynamo-llm '` must print nothing.
