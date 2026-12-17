# lib/frontend/preprocessor

`dynamo-preprocessor` owns request preprocessing (`OpenAIPreprocessor`, prompt/tool-choice/structural-tag/media/mm-routing helpers) and detokenization (`backend`). It converts client requests to `PreprocessedRequest` and engine token streams back to API responses.

## Rules

- Put shared chat-template rules, formatter selection, and rendering workarounds in [`ai-dynamo/frontend-crates/renderer`](https://github.com/ai-dynamo/frontend-crates/tree/main/renderer), not in Dynamo patches. Keep Dynamo-specific policy and wiring in Dynamo.
- Read the [protocol field handling contract](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md) before changing preprocessing, validation, or response projection, and update `PREPROCESSOR_CASES.md` when adding or changing a parser.
- Changes to `PreprocessedRequest` or decoded media payloads follow the N-2 rules in [`lib/frontend/llm/AGENTS.md`](../llm/AGENTS.md#n-2-worker--frontend-compatibility) and [`lib/frontend/protocols/AGENTS.md`](../protocols/AGENTS.md).
- Features: `mm-routing`, `media-video` (`media-ffmpeg` is its deprecated name), `testing`, and `testing-nixl`. Env-isolating tests re-invoke themselves by test path, so update the test-path string if you rename a test module.
- Put model-specific multimodal code (token counts, prompt layouts, processor-config parsing) in `dynamo-multimodal` in [ai-dynamo/frontend-crates](https://github.com/ai-dynamo/frontend-crates). Route the model through `src/mm_routing/dmm.rs`. Do not add a per-model module under `src/mm_routing/`.

## Test

```bash
cargo test -p dynamo-preprocessor
cargo check -p dynamo-preprocessor --all-targets --features mm-routing
```
