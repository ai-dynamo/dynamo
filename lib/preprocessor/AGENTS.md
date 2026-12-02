# lib/preprocessor

`dynamo-preprocessor` owns the preprocessor (`OpenAIPreprocessor` and its prompt, tool-choice, structural-tag, media, multimodal-routing, request-metrics, and speculative-prefill helpers) and the detokenizer (`backend`). It transforms client requests into `PreprocessedRequest` and engine token streams back into API responses; it discovers no workers, routes nothing, and serves no HTTP.

## Rules

- **Layering.** Must not depend on `dynamo-llm` or any crate above it. Discovery, routing, and HTTP/gRPC services pass caller-owned state in as arguments.
- **Protocol and parser contracts.** Request and response fields cross this crate. Read the [protocol field handling contract](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md) before changing preprocessing, validation, or response projection, and update `PREPROCESSOR_CASES.md` when adding or changing a parser.
- **Worker compatibility.** Any change to `PreprocessedRequest` or decoded media payloads must follow the N-2 rules in [`lib/llm/AGENTS.md`](../llm/AGENTS.md#n-2-worker--frontend-compatibility) and [`lib/frontend-protocols/AGENTS.md`](../frontend-protocols/AGENTS.md).
- **Imports.** Hosts import `dynamo_preprocessor` directly; `dynamo-llm` does not re-export it.
- **Features.** `mm-routing` gates multimodal routing token counts and `media-ffmpeg` gates FFmpeg video decoding (`dynamo-llm` forwards both, and `dynamo-vllm` / `dynamo-sglang` forward `mm-routing` themselves); `testing` exports `test_fixtures` for `dynamo-llm`'s HTTP tests; `testing-nixl` compiles the media tests that require NIXL.
- **Tests.** Tests and benches read fixtures under `lib/llm/tests/data`. Env-isolating tests re-invoke themselves by test path, so update the test-path string if you rename a test module.

## Test

```bash
cargo test -p dynamo-preprocessor
cargo check -p dynamo-preprocessor --all-targets --features mm-routing
cargo tree -p dynamo-preprocessor | grep dynamo-llm   # must print nothing
```
