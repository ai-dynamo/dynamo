---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tokenizer
subtitle: Selects the HuggingFace, fastokens, or Baseten tokenizer backend for BPE models served through the Dynamo Frontend.
---

The Dynamo Frontend supports multiple tokenizer backends for BPE-based `tokenizer.json` models. `BPE` is the underlying tokenization algorithm, not a backend-specific feature: the default HuggingFace, `fastokens`, and `basetenkenizer` paths can all serve supported BPE models. The backend choice controls which implementation performs tokenization before requests are sent to the inference engine.

## Tokenizer Backends

#### `default` HuggingFace Tokenizers

The default backend uses the [HuggingFace `tokenizers`](https://github.com/huggingface/tokenizers) Rust library at version 1.0.0 for both encoding and decoding.
It supports features in `tokenizer.json` files (normalizers, pre-tokenizers, post-processors, decoders, added tokens with special-token flags, and byte-fallback).

#### `fastokens` High-Performance Encoder

The `fastokens` backend uses the [`fastokens`](https://github.com/Atero-ai/fastokens) crate, a purpose-built encoder optimized for throughput on supported BPE `tokenizer.json` models.
It is a _hybrid_ backend: encoding uses `fastokens` while decoding falls back to HuggingFace so that incremental detokenization, byte-fallback, and special-token handling work correctly.
It supports segmented encoding so renderers can distinguish trusted control tokens from ordinary content.

Use this backend when tokenization is a measurable bottleneck, for example on high-concurrency prefill-heavy workloads.

#### `basetenkenizer` Native Encoder and Decoder

The `basetenkenizer` backend uses the Baseten Tokenizer implementation exposed by `dynamo-tokenizers`, a high-performance Rust BPE implementation for inference. It performs both encoding and decoding natively and supports segmented encoding for renderers that must preserve trusted control-token boundaries.

Use this backend for supported `tokenizer.json` models when you need Baseten Tokenizer behavior, including token-compatible Kimi tokenizer artifacts.

The Rust frontend selects the tokenizer backend as follows. This diagram does not describe the SGLang chat processor. When both `tokenizer.json` and a TikToken artifact are present, `tokenizer.json` takes precedence. A Mistral checkpoint with `params.json` and a v13 or v15 `tekken.json` uses the native Tekken tokenizer ahead of `tokenizer.json`, and the backend flag does not apply to it; other Tekken versions need a Python chat processor.

![The frontend resolves --tokenizer or DYN_TOKENIZER, then checks which tokenizer artifact the model has. A tiktoken.model or *.tiktoken file uses the TikToken backend, and a Mistral tekken.json (v13 or v15, with params.json) uses the Tekken backend; the backend flag has no effect on either. With no artifact, model load fails. With tokenizer.json, the default backend uses HuggingFace for encode and decode. The fastokens backend uses fastokens for encode and HuggingFace for decode. Baseten handles both operations itself. If fastokens or Baseten fails to load and fallback is allowed, the default, HuggingFace is used; with --no-tokenizer-fallback, model load fails. Dynamic discovery retries a failed load.](../../../../../assets/img/frontend-tokenizer-selection.svg)

#### Rust frontend compatibility notes

The following notes describe the Rust frontend tokenizer path, except where another processor is named.

- The HuggingFace backend ignores saved truncation and padding settings.
- If `fastokens` or `basetenkenizer` cannot load a particular tokenizer file, the frontend logs a warning and transparently falls back to HuggingFace by default. Use `--no-tokenizer-fallback` to reject incompatible tokenizers during model initialization.
- HuggingFace and Baseten read only the `added_tokens_decoder` entries marked `special: true`
  in a sibling `tokenizer_config.json`. The fastokens encoder reads all entries.
  If both files define the same token with the same ID, fastokens keeps the flags from
  `tokenizer.json`. HuggingFace and Baseten use the flags from `tokenizer_config.json`
  for entries marked as special there.
- Dynamo disables multimodal KV routing when `fastokens` is active. Requests still complete,
  and per-image token metrics remain available when the model is supported by the image-token
  counter; routing falls back to text-prefix overlap. See
  [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).
- Has no effect on TikToken-format tokenizers (`.model` / `.tiktoken` files), which always use the TikToken backend.
- Dedicated vLLM embedding workers let vLLM tokenize raw text by default. When [`--embedding-frontend-tokenization`](../../../../reference/backends/vllm-configuration.mdx) is enabled, raw-text requests use a request-specific Dynamo tokenizer. The request's `add_special_tokens` value overrides `DYN_EMBEDDING_TOKENIZATION_ADD_SPECIAL_TOKENS`; the default is `true`. For `tokenizer.json` models, `true` selects HuggingFace while `false` follows the configured backend selection shown above. TikToken artifacts always use TikToken, and token-ID inputs bypass frontend tokenization.
- `/v1/completions` text prompts get the special tokens the model's tokenizer declares, such as BOS, as vLLM's `/v1/completions` does. The request's `add_special_tokens` value overrides `DYN_COMPLETIONS_TOKENIZATION_ADD_SPECIAL_TOKENS`; the default is `true`. For `tokenizer.json` models, `true` selects HuggingFace without the L1 prefix cache, while `false` keeps the configured backend and cache; TikToken tokenizers declare no special tokens and are unaffected, and Mistral `tekken.json` tokenizers add `<s>`, as vLLM's Mistral tokenizer mode does. Set `false` when clients send prompts that already start with the BOS token, for example a chat template rendered to text. Token-ID prompts are never modified. The inference gateway tokenizes completions the same way when it routes them, so set the variable on the gateway as well. Chat completions are unaffected: their chat template supplies the special tokens.

## SGLang Chat Processor

With `--dyn-chat-processor sglang`, the SGLang chat processor tokenizes prompts in Python. `--tokenizer fastokens` selects SGLang's fastokens backend in the main process and every preprocess worker. The SGLang runtime image already includes the `fastokens` Python package; install it with `pip install fastokens` if it is missing from another image. `basetenkenizer` has no SGLang equivalent, so the processor logs a warning and uses HuggingFace.

If fastokens is not installed or cannot load the tokenizer, the processor logs a warning and falls back to HuggingFace by default. With `--no-tokenizer-fallback`, model initialization fails instead.

The SGLang processor registers special tokens from `tokenizer_config.json` on its fastokens-backed Transformers tokenizer, preserving their token IDs. The Rust fastokens-specific multimodal routing restriction above does not apply to this processor: it forwards media to the backend and does not construct multimodal routing metadata, regardless of tokenizer backend.

## Configuration

Set the backend with a CLI flag or environment variable. The CLI flag takes precedence.

> [!WARNING]
> Automatic tokenizer fallback is deprecated and will be disabled by default in a future release.
> Set `--no-tokenizer-fallback` or `DYN_TOKENIZER_FALLBACK=false` to adopt the future behavior now.

| CLI Argument | Env Var | Valid values | Default |
|---|---|---|---|
| `--tokenizer` | `DYN_TOKENIZER` | `default`, `fastokens`, `basetenkenizer` | `default` |
| `--tokenizer-fallback` / `--no-tokenizer-fallback` | `DYN_TOKENIZER_FALLBACK` | `true`/`false`, `1`/`0`, `on`/`off`, `yes`/`no` | `true` |

**Examples:**

```bash
# CLI flag
python -m dynamo.frontend --tokenizer fastokens

# Environment variable
export DYN_TOKENIZER=fastokens
python -m dynamo.frontend

# Baseten Tokenizer
python -m dynamo.frontend --tokenizer basetenkenizer

# Require Baseten Tokenizer instead of falling back to HuggingFace
python -m dynamo.frontend --tokenizer basetenkenizer --no-tokenizer-fallback
```

## Dynamo Frontend Behavior

In the Rust frontend tokenizer path, when a non-default backend is selected:

1. The frontend resolves `--tokenizer` / `DYN_TOKENIZER` and passes the selected backend to the Rust runtime.
2. `ModelDeploymentCard::tokenizer()` loads the selected backend from `tokenizer.json`. The fastokens backend also loads its HuggingFace decoder.
3. If construction fails because the tokenizer uses unsupported features, Dynamo logs a warning and falls back to HuggingFace. With `--no-tokenizer-fallback`, model initialization fails and reports the backend loading error instead. In dynamic mode, discovery retries the load while the frontend continues running.
4. The L1 prefix cache uses the special-token boundaries of the backend that loaded successfully.
