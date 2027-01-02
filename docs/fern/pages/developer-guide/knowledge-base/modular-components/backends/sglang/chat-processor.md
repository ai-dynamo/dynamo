---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: SGLang Chat Processor
subtitle: SGLang-native preprocessing and postprocessing for chat completions
---

The SGLang chat processor enables SGLang-native preprocessing and postprocessing in the Dynamo frontend. It uses SGLang's tokenizer, chat templates, tool call parser, and reasoning parser directly -- bypassing the default Rust preprocessor for `v1/chat/completions` requests.

## When to Use

Use `--dyn-chat-processor sglang` when Dynamo's built-in Rust preprocessor does not yet support a tool call parser or reasoning parser you need. The SGLang processor delegates to SGLang's Python implementations, so any parser SGLang supports works immediately.

Common cases:

- A **tool call format** not yet in the Rust `tool_calling` library
- A **reasoning parser** not yet supported natively
- A **chat template** that the Rust preprocessor doesn't handle correctly

If the parser you need is missing from the Rust preprocessor, consider [opening an issue or PR](https://github.com/ai-dynamo/dynamo/issues) to add native support -- native parsers avoid the Python GIL overhead entirely.

## Quick Start

```bash
# Frontend with SGLang processor, tool calling, and reasoning
python -m dynamo.frontend \
  --router-mode kv \
  --dyn-chat-processor sglang \
  --tool-call-parser hermes \
  --reasoning-parser qwen3

# Workers (unchanged)
CUDA_VISIBLE_DEVICES=0 python -m dynamo.sglang \
  --model-path Qwen/Qwen3-14B-FP8 \
  --served-model-name Qwen/Qwen3-14B-FP8 \
  --tp 1 --trust-remote-code \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}'
```

## DeepSeek Prompt Encoding

For DeepSeek V4 and V4.1 checkpoints identified by checkpoint metadata, the processor prefers SGLang's recipe renderer when that module is available, including when the tokenizer has a chat template. An explicit `--chat-template` override takes precedence over checkpoint encoding. If SGLang lacks the recipe renderer and the tokenizer supplies a chat template, Dynamo uses the tokenizer's template.

SGLang's recipe renderer requires the checkpoint's fast tokenizer and the `deepseek-recipe` package supplied by the SGLang installation. SGLang v0.5.22 can use the legacy encoder for V4 checkpoints. The legacy encoder supports V4 only. For a V4.1 checkpoint without a chat template, use the recipe renderer available in SGLang v0.5.23 or newer.

Recipe encoding rejects `continue_final_message=true` combined with thinking because the current output parser does not track the continued prompt's reasoning state. Continuation with thinking disabled remains supported.

Dynamo manages sampling settings and constrained decoding. For eligible DeepSeek V4 and V4.1 requests, Dynamo uses SGLang's native recipe output parser. See [Frontend Configuration](../../../../../reference/components/frontend-configuration.mdx) for the parser flags and fallback behavior.

The DeepSeek V4 recipe rejects image inputs. For DeepSeek V4.1 recipe requests, image URLs reach the worker in the rendered placeholder order, including when parallel tool results arrive out of call order. Repeated URLs retain separate image slots. Requests with missing or additional images, changed image multiplicities, or UUID-only images are rejected before inference.

## Kimi K3 Structured Output

With the native Kimi K3 encoder, set `response_format.json_schema.strict` to `false` to include the schema in the prompt without enforcing it during decoding. This mode does not guarantee valid JSON. If you omit `strict` or set it to `true`, the processor also sends the schema to the grammar backend. A custom Jinja template bypasses the native encoder and retains schema enforcement.

## Frontend Arguments

These arguments are passed to the **frontend** (not the worker) when using `--dyn-chat-processor sglang`:

| Argument | Default | Description |
|----------|---------|-------------|
| `--dyn-chat-processor sglang` | (none) | Enable the SGLang chat processor |
| `--tool-call-parser` | `None` | Tool call parser name (any SGLang-supported parser) |
| `--reasoning-parser` | `None` | Reasoning parser name (any SGLang-supported parser) |
| `--isolate-tool-call-markers` | `false` | Opt-in: tokenize message content that contains the parser's tool-call delimiters as plain sub-words (see [Echoed delimiters](#echoed-delimiters)) |

### Environment Variables

For each parser, an explicit CLI argument takes precedence over its environment variable.
When neither is set, Dynamo reads the parser name from the worker's model card.

| Variable | Default | Description |
|----------|---------|-------------|
| `DYN_TOOL_CALL_PARSER` | `None` | Same as `--tool-call-parser`. |
| `DYN_REASONING_PARSER` | `None` | Same as `--reasoning-parser`. |
| `DYN_ISOLATE_TOOL_CALL_MARKERS` | `false` | Same as `--isolate-tool-call-markers`. |
| `DYN_SGLANG_STREAM_INTERVAL` | `20` | Number of tokens to accumulate before detokenizing. Higher values improve throughput. The first chunk always emits immediately (interval=1) to minimize time-to-first-token. |

## Tool Calling

The processor supports all SGLang tool call formats. Pass `--tool-call-parser` on the frontend:

```bash
python -m dynamo.frontend \
  --dyn-chat-processor sglang \
  --tool-call-parser hermes
```

Any parser supported by SGLang can be used. See the [SGLang documentation](https://docs.sglang.io/) for the full list of available tool call parsers.

### Example: Tool Call Request

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-14B-FP8",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

Response:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "tool_calls": [{
        "id": "call_8cd24396f3671048",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\": \"Paris\"}"
        }
      }],
      "reasoning_content": "The user wants weather info for Paris..."
    },
    "finish_reason": "tool_calls"
  }]
}
```

### Echoed delimiters

Most tool-call formats open and close a call with a delimiter that the tokenizer stores as one added token (for example `<tool_call>` for Qwen3 and Hermes). That token is not reserved: a literal `<tool_call>` inside a tool result or a pasted file encodes to the same id the model emits to open a call, and SGLang's detectors work on text, so on their own they cannot tell a call the model issued from a delimiter it reproduced from its input. An attacker who controls a tool result can therefore make the client execute a call the model never issued.

The processor uses the token ids to keep the two apart.

**Parsing by token id** is enabled when both delimiters of the configured parser are single tokens of the served model's tokenizer (Hunyuan's suffixed delimiters are resolved from that tokenizer). The tool-call parser is opened only by the opening delimiter's token id and closed by the closing id; a delimiter the model spells out of ordinary sub-words is returned as `content`, and a call that contains a spelled-out delimiter is returned as `content` whole. When the delimiters are not single tokens, the parser keeps its previous text-only behavior and the frontend logs a warning once.

**`--isolate-tool-call-markers`** (opt-in) tokenizes message content that contains a delimiter without added-token matching, so the model sees `<`, `tool`, `_call`, `>` and has no single token to copy back. Delimiters the chat template itself emits (the tool instructions, earlier assistant `tool_calls`) keep their ids, and content without a delimiter tokenizes exactly as before. A request is rejected instead of being encoded with the delimiter ids when:

- the chat template rewrites the delimiter-bearing content in a way that cannot be aligned with the original;
- the parser's delimiters are not single tokens for this tokenizer (parsing by token id is not possible for that parser either);
- its `chat_template_kwargs` set `padding`, a non-empty `tokenizer_kwargs`, or `return_tensors` (`truncation` and `max_length` are honored);
- the native DeepSeek-V4/V4.1 or Kimi K3 encoder renders the prompt: every request is rejected while the option is on.

Before enabling it in production, evaluate the option against your model: it changes the tokens the model sees for delimiter-bearing content.

## Reasoning Parsing

For models that produce chain-of-thought reasoning (e.g., Qwen3, DeepSeek-R1), pass `--reasoning-parser`:

```bash
python -m dynamo.frontend \
  --dyn-chat-processor sglang \
  --reasoning-parser qwen3
```

The parser separates think tag content into the `reasoning_content` field and regular content into the `content` field.

## GLM Output Compatibility

With `--tool-call-parser glm47` and either `--reasoning-parser glm45` or no reasoning parser, Dynamo follows the installed SGLang detectors separately for streaming and non-streaming output. When the tokenizer provides dedicated tool delimiters, streaming GLM buffers each candidate call through its closing delimiter or stream completion. Dynamo sends the candidate to the native detector only if it passes the [output token ID check](#echoed-delimiters). Non-streaming Chat Completions requests use the batch parsers. `/v1/responses` and `/v1/messages` stream internally, so they use the streaming detectors. An always-thinking GLM-5.3 template keeps its initial reasoning state even when a request supplies `enable_thinking=false`.

At stream completion, Dynamo emits buffered tool calls and text in order. This preserves trailing text and complete tool calls that native SGLang 0.5.23 can leave buffered at some chunk boundaries. Streaming Chat Completions clients may receive more server-sent events (SSE) because Dynamo can emit these items in separate chunks. All data chunks for a completion share one ID. The chunk that ends the choice carries `finish_reason`. When requested, the stream ends with a usage chunk. With `stream_options.include_usage` and `stream_options.continuous_usage_stats` enabled, earlier chunks can also carry usage.

Dynamo filters empty or unoffered tool names and preserves the arguments that the native detector emits. SGLang 1.0 streams later calls through its ordered detector. With older detectors, malformed arguments can prevent later calls from being emitted.

A Dynamo SGLang LLM worker advertises full-assistant EBNF when the installed SGLang exposes `SamplingParams.ebnf_full_assistant`. With that capability, the frontend preserves the native GLM grammar for automatic, required, and named tool choices, and uses the rendered prompt to determine whether the grammar should include reasoning. The frontend uses its existing guidance selection when the engine returns no full-assistant grammar, the request sets a thinking-token budget, or the worker set lacks the capability. Model generation, prompt tokens, and HTTP framing can still differ.

During a rolling upgrade within the same worker set, each frontend keeps routing to the compatible workers it admitted first. Workers that advertise a different full-assistant EBNF capability stay out of that frontend's routing pool. Once all workers in the active group leave discovery, the frontend can admit the waiting group and route traffic to it once its serving pipeline is ready.

## Migration from `--use-sglang-tokenizer`

`--use-sglang-tokenizer` on the **worker** is deprecated. Replace with `--dyn-chat-processor sglang` on the **frontend**:

```diff
  # Before (deprecated)
- python -m dynamo.sglang --model-path <model> --use-sglang-tokenizer
- python -m dynamo.frontend

  # After
  python -m dynamo.sglang --model-path <model>
+ python -m dynamo.frontend --dyn-chat-processor sglang
```

Key differences:

| | `--use-sglang-tokenizer` | `--dyn-chat-processor sglang` |
|---|---|---|
| Location | Worker flag | Frontend flag |
| KV router | Not supported | Supported |
| Tool calling | Not supported | Supported |
| Reasoning | Not supported | Supported |
| Endpoints | `v1/chat/completions` only | `v1/chat/completions` only |

## Limitations

- **Pre-tokenized chat input:** The SGLang chat processor ignores `nvext.token_data` on `v1/chat/completions`. It always renders and tokenizes the prompt from `messages`, both inline and in the preprocessing worker pool (`--dyn-preprocess-workers`). The request is not rejected. To send your own token IDs, use `v1/completions` or the default chat processor.

## See Also

- **[Tool Calling](../../../../../use-cases/tool-calling-and-reasoning/tool-call-parsing.mdx)**: General tool calling guide
- **[Reference Guide](reference-guide.md)**: Full SGLang backend reference
- **[Agentic Workloads](agents-on-sglang.md)**: Priority scheduling and KV cache tuning
