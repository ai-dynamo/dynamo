<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# mock-ergo

`tokenizer.model` is a 400-piece synthetic SentencePiece BPE tokenizer generated
by [generate_ergo_fixture.py](https://github.com/ai-dynamo/frontend-crates/blob/c2a92a47b94dce2e91901281ae409e9bf6418fe9/tokenizers/tests/data/sample-models/mock-ergo/generate_ergo_fixture.py)
in `ai-dynamo/frontend-crates` at commit `c2a92a47b94dce2e91901281ae409e9bf6418fe9`,
with Python SentencePiece 0.2.0. It contains no checkpoint vocabulary or model
weights. This file copies that companion fixture byte-for-byte; its SHA256 is
`345a3f9c3fdd3e85914503c87294a41393e188d69424b07cd5caf3a783403a16`.

`prompts.json` records expected prompt IDs using this synthetic tokenizer, plus
native history request/error/encode-segment oracles shared with
[ergo_native_prompts.json](https://github.com/ai-dynamo/frontend-crates/blob/c2a92a47b94dce2e91901281ae409e9bf6418fe9/renderer/tests/data/ergo_native_prompts.json)
in the same repository and revision. Its metadata pins
public SGLang `966094c4fc9c51121210e5ac49417238fe19efdf` and the source and tokenizer
hashes. The native oracle includes compact tool-definition JSON, complete nested
parameter schemas and Chat history validation. All nine original prompt-ID
arrays remain unchanged at that revision. They cover auto, none and named tools,
thinking modes and explicit assistant/user continuation.
The `continue-assistant-thinking` and `continue-assistant-thinking-explicit`
cases intentionally have identical prompt IDs: thinking is enabled by default,
so explicitly setting it to `true` produces the same continuation prompt.

Worker `require_reasoning` expectations follow the
[native assistant-continuation gate](https://github.com/sgl-project/sglang/blob/2bff9ed8637509a02f473cfd6aa2c591823b0819/python/sglang/srt/entrypoints/openai/serving_chat.py#L3867-L3874),
recorded separately in `worker_gate_source_revision`. A final-assistant
continuation starts in the response phase even when thinking is enabled.
The prompt and encoder oracles above have not been regenerated.

The `native_history_cases` array contains 31 cases: 17 typed Chat inputs and 14
`formatter_only` inputs. Accepted cases also include IDs from this synthetic
vocabulary, not production model-token counts. The Rust preprocessor replays the
17 Chat cases and checks invalid-request classification and its HTTP 400 mapping;
this is a CPU check, not a live HTTP request. The Python bridge tests replay all
31 cases inline and portable through the native encoder when its optional API is
installed. Formatter-only rows cover omitted/null IDs and legacy generic inputs
outside the typed Chat wire contract; they are not HTTP compatibility claims.
