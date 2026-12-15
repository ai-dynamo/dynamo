---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tool Call Parsing (Dynamo)
subtitle: Connect Dynamo to external tools and services using Dynamo's built-in tool call parsers
---

Tool calling lets Dynamo connect models to external tools and services by returning function arguments for your application to execute. Requests use the `tool_choice` and `tools` parameters. This page covers Dynamo-native parsing; if your model is not listed, use [engine fallback](chat-processors.mdx), which also explains valid combinations of `--dyn-tool-call-parser`, `--dyn-chat-processor`, and `--dyn-reasoning-parser`.

See [Parser Generation Routing](troubleshooting-tool-calls.md#parser-generation-routing) for version selection, compatible names, and the Qwen exception.

## Configure Tool Calling

<Steps>
  <Step title="Launch Dynamo Backend">
    Select a `--dyn-tool-call-parser` that matches your model based on the list below. The backend can be SGLang, TensorRT-LLM, vLLM, or another installed backend.

    To inspect the available worker flags, run:

    ```bash
    python -m dynamo.<backend> --help
    ```

    The following example starts an SGLang worker for Qwen3.5:

    ```bash
    python -m dynamo.sglang \
      --model Qwen/Qwen3.5-4B \
      --dyn-tool-call-parser qwen3_coder \
      --reasoning-parser qwen3 \
      --dyn-reasoning-parser qwen3
    ```

    SGLang's `--reasoning-parser qwen3` controls grammar activation; `--dyn-reasoning-parser qwen3` selects Dynamo extraction into `reasoning_content`.

    <Info>
    If the model supports tool calling but its default chat template does not, add `--custom-jinja-template /path/to/template.jinja` to the worker command. The template must be readable inside the container.
    </Info>

    <Tip>
    If the model emits reasoning content that should be separated from normal output, see [Reasoning Parsing (Dynamo)](reasoning-parsing.mdx) for supported `--dyn-reasoning-parser` values.
    </Tip>
  </Step>

  <Step title="Start the Frontend">
    Start the Dynamo frontend in another terminal:

    ```bash
    python -m dynamo.frontend
    ```
  </Step>

  <Step title="Wait for Readiness">
    Wait for the frontend health endpoint to return a successful response:

    ```bash
    curl --fail http://localhost:8000/health
    ```
  </Step>

  <Step title="Send a Tool-Calling Request">
    Send an OpenAI-compatible chat completion request with the available tools:

    ```bash
    curl -s http://localhost:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "Qwen/Qwen3.5-4B",
        "messages": [
          {"role": "user", "content": "What is the weather in San Francisco and New York?"}
        ],
        "tools": [{
          "type": "function",
          "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location.",
            "parameters": {
              "type": "object",
              "properties": {"location": {"type": "string"}},
              "required": ["location"]
            }
          }
        }],
        "tool_choice": "auto"
      }'
    ```

    Dynamo parses the model output and returns OpenAI-compatible `tool_calls`.

    <Accordion title="View an example response">
      ```json
      {
        "id": "chatcmpl-b415caad-9be0-4d9e-ac6d-9d23bfe57703",
        "choices": [
          {
            "index": 0,
            "message": {
              "role": "assistant",
              "content": null,
              "reasoning_content": "The user is asking about the weather in two cities: San Francisco and New York. I need to call the get_weather function for each city. I'll make two separate function calls to get the weather information for both locations.\n",
              "tool_calls": [
                {
                  "id": "call-56223a95-3d14-4433-a94e-011f106c0e40",
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": "{\"location\":\"San Francisco\"}"
                  }
                },
                {
                  "id": "call-d5b5772b-6b0c-4120-ad01-623278a937fe",
                  "type": "function",
                  "function": {
                    "name": "get_weather",
                    "arguments": "{\"location\":\"New York\"}"
                  }
                }
              ]
            },
            "finish_reason": "tool_calls",
            "logprobs": null
          }
        ],
        "created": 1778653281,
        "model": "Qwen/Qwen3.5-4B",
        "object": "chat.completion"
      }
      ```
    </Accordion>

    <Info>
    If a tool call is parsed incorrectly, add `"logprobs": true` to one reproduction request and share the response. See [Troubleshooting Tool Calls](troubleshooting-tool-calls.md) for what to capture when reporting an issue.
    </Info>
  </Step>
</Steps>

## Custom Freeform Tools

Chat Completions accepts custom tools whose input is freeform text, such as code or
a patch. Use the existing tool parser for your model and declare a custom tool:

```json
{
  "tools": [{
    "type": "custom",
    "custom": {
      "name": "run_python",
      "description": "Execute Python source code.",
      "format": {"type": "text"}
    }
  }],
  "tool_choice": {"type": "custom", "custom": {"name": "run_python"}}
}
```

Returned `message.tool_calls` entries use `type: "custom"` with
`custom.name` and `custom.input`. Your application executes the tool and replays
the assistant call followed by a `role: "tool"` result with its matching
`tool_call_id`. Ordinary function tools can appear in the same request.

The Responses API uses its own
[custom-tool API format](https://developers.openai.com/api/docs/guides/function-calling#custom-tools).
It accepts `text` and regex/Lark `grammar` formats. Grammar descriptors are
**advisory**: decoding does not enforce them. See
[Custom-Tool Grammar Constraints](troubleshooting-tool-calls.md#custom-tool-grammar-constraints)
for validation requirements and older frontend errors.

Chat Completions accepts only the `text` custom-tool format. It rejects grammar
formats before generation.

For **Chat Completions streaming**, Dynamo buffers custom input until the call
completes, then emits it in `custom.input`. This streamed custom delta is a
Dynamo extension to the published
[OpenAI Chat streaming schema](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events).
The optional `tool_call_dispatch` events currently cover function tools only;
custom calls arrive through ordinary data chunks.

Function-oriented engines generate a JSON wrapper with a string `input` field.
If a completed call does not match that wrapper, Dynamo returns the raw argument
text as `custom.input`, preserving other calls, content, and usage. Applications
must validate tool input before executing it. If the token limit interrupts the
wrapper, Dynamo preserves `finish_reason: "length"` without emitting the
truncated input.

## Limit the Tools Available for a Turn

For `/v1/chat/completions`, keep the full function catalog in `tools` and select
a subset by name in `tool_choice.allowed_tools`. Use `auto` to allow a text
response or `required` to require a call from the subset.

```json
{
  "type": "allowed_tools",
  "allowed_tools": {
    "mode": "required",
    "tools": [{"type": "function", "function": {"name": "lookup"}}]
  }
}
```

Use this object as the value of `tool_choice`. Every selected name must occur
in the declared catalog. Dynamo uses the full catalog for prompt rendering and
the selected tools for tool-call constraints. If the model returns a call
outside the subset, Dynamo returns an error before exposing that call to the
client, including during streaming. With `--enable-streaming-tool-dispatch`,
Dynamo can also emit `tool_call_dispatch` for complete, allowlisted function
calls. The standard SSE tool-call deltas still arrive in order.

## Strict Function Schemas

By default, Dynamo validates supplied function parameter schemas with explicit `strict: true` before inference on `/v1/chat/completions` and `/v1/responses`. Strict client tools converted from `/v1/messages` use the same check. Invalid schemas now return HTTP 400 where earlier versions could accept them. This validation runs even when structural tags are disabled or `tool_choice` is `none`. Responses checks all submitted functions, including namespace members and functions excluded by `allowed_tools`.

To retain legacy request admission during an upgrade, set `DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION=1` on the frontend. This skips strict function-schema preflight without requiring client changes, including definitions with optional properties, open objects, or `oneOf`. It applies to every model in the frontend process, including strict tools converted from `/v1/messages`, and preserves the submitted schema and `strict` declaration. Schema reference and complexity preflight checks are also skipped; basic tool validation, HTTP body limits, and downstream processor and backend checks remain active. This mode does not guarantee that a backend can enforce or compile the schema. See [Frontend Configuration](../../reference/components/frontend-configuration.mdx#frontend-feature-switches).

Use an object-only root. Close each object with `additionalProperties: false` and include every named property in `required`. These object checks also apply to nullable nested objects and schemas that declare `properties` or `patternProperties`. For example:

```json
{
  "type": "object",
  "properties": {
    "query": {"type": "string", "minLength": 1}
  },
  "required": ["query"],
  "additionalProperties": false
}
```

Preflight checks schema shapes, object constraints, nesting depth, and size budgets. It rejects root `anyOf`, the composition keywords `allOf`, `oneOf`, `not`, `dependentRequired`, `dependentSchemas`, `if`, `then`, and `else`, and the array keywords `uniqueItems`, `contains`, `minContains`, `maxContains`, and `unevaluatedItems` at any schema location. String patterns and formats, numeric bounds, `minItems`, and `maxItems` can pass preflight.

Each supplied schema can declare at most 5,000 properties and 1,000 enum entries. Property names, definition names, string enum values, and string const values together can contain at most 120,000 Unicode characters. An all-string enum with more than 250 entries has a separate 15,000-character limit. Unused definitions count toward these budgets; repeated references do not add counts.

Object schemas can be nested at most 10 levels below the root object. Only object schemas add a level; array, `anyOf`, and other schema-bearing keywords add none of their own. Dynamo counts literal nesting in the submitted document: a recursive reference does not add levels, and an object under `$defs` starts one level below the root, like a root property. OpenAI documents the same ten-level limit without stating whether the root counts; Dynamo does not count the root.

Dynamo supports `#` and URI-fragment JSON Pointers to schema locations in the same document, including recursive object schemas. A `$ref` that also declares an object type must reach a target that closes the object with `additionalProperties: false`. Remote references, named-anchor references, `$dynamicRef`, `$recursiveRef`, direct reference cycles (a `$ref` chain that returns to itself without passing through a child schema), and references in schemas with nested identifier scopes are outside Dynamo's reference support. Root types that require broader composition analysis are also unsupported. These are Dynamo support limits, not a claim that OpenAI rejects those representations.

Omitted, `null`, or `false` strictness retains existing behavior. Omitted or `null` parameters also retain existing behavior; an explicit `{}` is a supplied schema and fails the object-root check. Dynamo does not normalize or fill in the submitted schema.

Passing preflight does not establish complete OpenAI compatibility or guarantee backend enforcement of every constraint. Structural-tag activation and the deployment [schema mode](structural-tag.md#argument-schemas) remain separate controls.

The keyword and reference exclusions above are the complete list of keywords rejected solely because they are present. Traversing a keyword such as `propertyNames`, `unevaluatedProperties`, or `prefixItems` checks its nested schemas; it does not establish OpenAI support for that keyword. Backend schema compilation can still reject a schema that passes these checks.

## Supported Tool Call Parsers

Choose a model family, then expand the matching model option to see its parser name and configuration details.

The **Upstream name** field shows where the vLLM or SGLang parser name differs from Dynamo’s — relevant when using `--dyn-chat-processor vllm` or `sglang` (see [Parser Engine Fallback](chat-processors.mdx)). Upstream names are engine-version dependent. A `Dynamo-only` label describes this catalog's Dynamo entry; it is not a claim that no engine release can implement the format.

<AccordionGroup>
  <Accordion title="Kimi">
    <AccordionGroup>
      <Accordion title="Kimi K3">
        **Parser:** `kimi_k3` (alias `kimi-k3`)

        **Notes:** XTML tools and reasoning. Pair with `--dyn-reasoning-parser kimi_k3`. A named `tool_choice` forces `thinking=false` and `enable_thinking=false` before rendering, overriding an explicit request to enable thinking; `reasoning_effort` is retained. This override is specific to the K3 tool parser. See the [Kimi K3 recipe](../../recipes/model-recipes/kimi-k3.mdx).

        For the streaming opt-in and its tradeoffs, see [frontend feature switches](../../reference/components/frontend-configuration.mdx#frontend-feature-switches).

        **Responses tool replay:** Replay each returned function-call item with its
        original `call_id` to preserve a model-emitted bare tool name inside a
        namespace. The function-call item's `id` is optional. Match each tool
        result to the call with the same `call_id`.
      </Accordion>

      <Accordion title="Kimi K2 Instruct/Thinking and Kimi K2.5">
        **Parser:** `kimi_k2`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** For the default Unified route, pair with `--dyn-reasoning-parser kimi_k25`. The legacy Unicode-delimiter reasoning parser `kimi` is a separate V1 format; pairing it with `kimi_k2` uses the split route under auto and is rejected by explicit V2. For Kimi K2.5 thinking models, use `kimi_k25` so `<think>` blocks and tool calls are parsed from the same response. See [Reasoning Parsing (Dynamo)](reasoning-parsing.mdx).
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="MiniMax">
    <AccordionGroup>
      <Accordion title="MiniMax M2 and M2.1">
        **Parser:** `minimax_m2`

        **Upstream name:** vLLM: `minimax_m2`

        **Notes:** XML `<minimax:tool_call>`
      </Accordion>

      <Accordion title="MiniMax M3">
        **Parser:** `minimax_m3`

        **Upstream name:** vLLM: `minimax_m3`

        **Notes:** MiniMax namespace-token XML. V2 requires `minimax_m3` or `minimax-m3`. The aliases `minimax_m3_nom` and `minimax-m3-nom` are V1-only.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="DeepSeek">
    <AccordionGroup>
      <Accordion title="DeepSeek V4.1">
        **Parser:** `deepseek_v41`

        **Notes:** Unified V4.1 reasoning and spaced DSML calls with JSON bodies or typed parameter tags. Use the same reasoning selector when setting both. V1 does not provide this selector. See the [DeepSeek V4.1 Flash recipe](../../recipes/model-recipes/deepseek-v4-1-flash.mdx).
      </Accordion>

      <Accordion title="DeepSeek V4 Pro / Flash">
        **Parser:** `deepseek_v4`

        **Upstream name:** vLLM: `deepseek_v4`; SGLang: `deepseekv4`

        **Notes:** DSML tags (`<｜DSML｜tool_calls>...`). Aliases: `deepseek-v4`, `deepseekv4`
      </Accordion>

      <Accordion title="DeepSeek V3 and DeepSeek R1-0528+">
        **Parser:** `deepseek_v3`

        **Upstream name:** SGLang: `deepseekv3`

        **Notes:** Special Unicode markers
      </Accordion>

      <Accordion title="DeepSeek V3.1">
        **Parser:** `deepseek_v3_1`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** JSON separators
      </Accordion>

      <Accordion title="DeepSeek V3.2+">
        **Parser:** `deepseek_v3_2`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** DSML tags (`<｜DSML｜function_calls>...`)
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Qwen, QwQ, and NousHermes">
    <AccordionGroup>
      <Accordion title="Qwen3.5 and Qwen3-Coder">
        **Parser:** `qwen3_coder`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** XML `<tool_call><function=...>`
      </Accordion>

      <Accordion title="Qwen2.5-*, QwQ-32B, Qwen3-Instruct, Qwen3-Think, and NousHermes-2/3">
        **Parser:** `hermes`

        **Upstream name:** vLLM: `qwen2_5`; SGLang: `qwen25` (for Qwen models)

        **Notes:** `<tool_call>` JSON. Dynamo also provides the `qwen25` parser preset for this format.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="GLM">
    <AccordionGroup>
      <Accordion title="GLM-4.5 and GLM-4.7">
        **Parser:** `glm47`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** XML `<arg_key>/<arg_value>`
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Nemotron">
    <AccordionGroup>
      <Accordion title="Nemotron-Super / -Ultra / -Deci and Llama-Nemotron-Ultra / -Super">
        **Parser:** `nemotron_deci`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** `<TOOLCALL>` JSON
      </Accordion>

      <Accordion title="Nemotron-Nano">
        **Parser:** `nemotron_nano`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** Alias for `qwen3_coder`
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Gemma">
    <AccordionGroup>
      <Accordion title="Google Gemma 4 thinking models">
        **Parser:** `gemma4`

        **Upstream name:** vLLM: `gemma4`

        **Notes:** Custom non-JSON grammar with `<\|"\|>` string delimiters and `<\|tool_call>...<tool_call\|>` markers. Aliases: `gemma-4`. Pair with `--dyn-reasoning-parser gemma4` and `--custom-jinja-template examples/chat_templates/gemma4_tool.jinja`.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Beam">
    <AccordionGroup>
      <Accordion title="Beam channel-grammar models">
        **Parser:** `beam`

        **Upstream name:** none (Dynamo-native, served by the `dynamo-parsers-v2` unified family)

        **Notes:** Channel grammar: reasoning in `<\|channel\|>analysis<\|message\|>...<\|end\|>`, the answer in `<\|channel\|>final<\|message\|>...<\|return\|>`, and one `<\|start\|>assistant to=NAME<\|channel\|>analysis <\|constrain\|>xml<\|message\|>...<\|call\|>` message per tool call with `<rfl:parameter name="KEY">VALUE</rfl:parameter>` arguments typed from the tool schema. Pair with `--dyn-reasoning-parser beam`; both flags are required and the pair routes to the unified parser without `DYN_PARSER_VERSION=2`. The route accepts the request field `preserve_thinking` (supplied prior assistant reasoning always stays in the rendered history; `true` and omitted are the same, `false` is accepted and has no effect — omit `reasoning_content` to drop it) and defaults `allow_missing_thinking=true` so history turns without reasoning render an empty analysis block instead of failing and `chat_template_kwargs.builtin_tools` (names resolved against `tools` for rendering only).

        **Per-turn grammar:** on the Beam route the frontend holds every chat turn to this channel grammar with a structural tag (a non-empty analysis channel, then either tool calls whose `rfl:parameter` values are held to their JSON-schema types or the final answer), mirroring the model builder's SGLang serving layer; `required` and named tool choices reuse the same tag, so they are enforced on the Harmony wire. A `response_format` (`json_object` or `json_schema`) is held inside the final channel behind the analysis, so the response keeps its reasoning and the channel structure the parser expects; a forced tool choice ignores `response_format`, and the `nvext` guided-decoding fields (`guided_json`, `guided_regex`, ...) stay bare constraints from the first token. Set `DYN_BEAM_TURN_GRAMMAR=0` on the frontend to disable it for automatic tool choice (forced choices keep theirs; `response_format` then falls back to the bare JSON constraint).

        **Rejected requests** (`Beam cannot enforce the requested tool constraints with this schema and prompt configuration`): the frontend returns HTTP 400 with this message instead of serving the request best-effort when the request asks for tool enforcement that the turn grammar cannot provide. That happens when the request has:

        - a forced tool choice (`required` or a named function), but the last assistant message you send as a prefill has already started the final answer, so a tool call can no longer be forced;
        - an applicable `strict: true` tool (any strict tool under `auto` or `required`, the named one under a named choice; `tool_choice: "none"` makes none applicable) whose schema the grammar cannot hold, for example one using keywords outside its JSON-schema subset such as `pattern`;
        - `parallel_tool_calls: false` with usable tools together with an `nvext` guided-decoding field (`guided_json`, `guided_regex`, ...), which takes the output away from the grammar.

        To resolve it, drop `strict` or fix the schema, remove the assistant prefill before forcing a call, or drop the guided-decoding field. Independently of the grammar, a `strict: true` tool whose schema is outside OpenAI's strict subset is rejected with HTTP 400 on this route as on every other.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="gpt-oss">
    <AccordionGroup>
      <Accordion title="gpt-oss-20b and gpt-oss-120b">
        **Parser:** `harmony`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** Harmony channel format
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Phi">
    <AccordionGroup>
      <Accordion title="Phi-4, Phi-4-mini, and Phi-4-mini-reasoning">
        **Parser:** `phi4`

        **Upstream name:** vLLM: `phi4_mini_json`

        **Notes:** `functools[...]` JSON
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Llama">
    <AccordionGroup>
      <Accordion title="Llama 4 Scout / Maverick">
        **Parser:** `pythonic`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** Python-list tool syntax
      </Accordion>

      <Accordion title="Llama 3 / 3.1 / 3.2 / 3.3 Instruct">
        **Parser:** `llama3_json`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** `<\|python_tag\|>` tool syntax
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Mistral">
    <AccordionGroup>
      <Accordion title="Mistral tokenizers before v11, including Mistral 7B, Mixtral, and Mistral-Nemo">
        **Parser:** `mistral` with `DYN_PARSER_VERSION=1`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** `[TOOL_CALLS] [{"name": ..., "arguments": ...}]` calls. Under `auto` or `2`, `mistral` selects the v11+ parser below, and a tokenizer without `[ARGS]` is rejected at registration: the frontend logs the error and the model never appears in `/v1/models`. `DYN_PARSER_VERSION=1` applies to every model on the frontend.
      </Accordion>
      <Accordion title="Mistral v11+ tokenizers (tekken.json), including Mistral Large 4">
        **Parser:** `mistral`, served by the `dynamo-parsers-v2` unified family `mistral_4`

        **Upstream name:** Same name across Dynamo, vLLM, and SGLang

        **Notes:** `[TOOL_CALLS]NAME[ARGS]{json}` calls with `[THINK]` reasoning; pair with `--dyn-reasoning-parser mistral`. The tokenizer must have `[ARGS]`, which Mistral tokenizers have from v11 on; an older tokenizer is rejected at registration unless `DYN_PARSER_VERSION=1` selects the parser above. On dynamo.vllm with the `auto` or `guidance` structured-output backend, mistral-common's grammar holds forced `tool_choice`, `auto` with tools, and a reply JSON schema. Other workers parse the native format but do not enforce a forced `tool_choice`. See the [Mistral Large 4 recipe](../../recipes/model-recipes/mistral-large-4.mdx).
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Jamba">
    <AccordionGroup>
      <Accordion title="Jamba 1.5 / 1.6 / 1.7">
        **Parser:** `jamba`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** `<tool_calls>` JSON
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Muse">
    <AccordionGroup>
      <Accordion title="Muse Glimmer">
        **Parser:** `muse_glimmer`. `muse` is a deprecated alias of `muse_glimmer` and will be removed in a future release.

        **Upstream name:** Check your engine version's `--help`

        **Notes:** Recipient-routed ATEM channels and calls. Unified owns reasoning, visible text, and tool output; no V1 selector exists.
      </Accordion>

      <Accordion title="Muse Spark">
        **Parser:** `muse_spark` (alias `muse_spark_open`)

        **Upstream name:** Check your engine version's `--help`

        **Notes:** Recipient-routed ATEM calls with visible `commentary` output. Unified owns the whole response; no V1 tool parser exists.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Inkling">
    <AccordionGroup>
      <Accordion title="Inkling">
        **Parser:** `inkling`

        **Upstream name:** Check your engine version's `--help`

        **Notes:** V1 channel-framed JSON tool calls using `name` and `args`. Pair with the `inkling` reasoning parser. Auto uses the legacy route; explicit V2 rejects this name.
      </Accordion>
    </AccordionGroup>
  </Accordion>

  <Accordion title="Additional Unified registry entries">
    The pinned library also registers `beam`, `nemotron_v3` / `nemotron3`, and `gpt_oss` / `harmony`. See the [routing table](troubleshooting-tool-calls.md#parser-generation-routing).
  </Accordion>

  <Accordion title="Fallback">
    <AccordionGroup>
      <Accordion title="Default parser">
        **Parser:** `default`

        **Upstream name:** <Badge intent="note" minimal>Dynamo-only</Badge>

        **Notes:** Empty JSON config (no start/end tokens). Prefer a model-specific parser for production use.
      </Accordion>
    </AccordionGroup>
  </Accordion>
</AccordionGroup>

<Info title="Structural tags are enabled by default">
For parser and backend combinations that support them, Dynamo enables **xgrammar structural tags** by default so guided decoding matches the parser's tool-call format at token granularity. See [Structural Tag (Guided Decoding for Tool Calls)](structural-tag.md) for the activation policy, compatibility fallbacks, and opt-out settings.
</Info>
