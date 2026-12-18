# Frontend Preprocessor — Per-Parser Decisions

Reference taxonomy for the per-request decisions the OpenAI preprocessor
makes based on the configured tool-call / reasoning parser. Each case
below names one decision the preprocessor takes; the **per-parser truth
table** at the bottom records what each parser expects.

This is the preprocessor-layer counterpart to
[`lib/parsers/TOOLCALLING_CASES.md`](../parsers/TOOLCALLING_CASES.md). Parsers are
unit-tested for output correctness on input shapes (CASE.\*); the
preprocessor is unit-tested for *whether the right config knob fires for
the right (parser, request) pair* (PRE.\*). Most preprocessor bugs are
"forgot to add parser X to the truth table" — a parser ships, the
preprocessor doesn't know about it, the new path silently runs with a
wrong default and the parser sees malformed input.

When adding a new parser, walk every PRE.\* row in the truth table below
and decide the value explicitly (including `N/A`). Don't silently inherit
the default — write the row.

## Choosing parser input

Decoded text is the default. A checkpoint whose framing disappears during
decoding needs a token protocol. A SentencePiece file alone tells us nothing
about the chat grammar.

1. Declare the required family from checkpoint metadata on the model card,
   and set its native-thinking and migration policy in
   `ChatCapabilities::for_family`. Frontend parser and decoder state survives
   retries; set `supports_migration: false` when the worker keeps state that
   replay cannot rebuild, as Ergo's strict-thinking filter does.
2. Bind the protocol once in [ChatProtocol](src/chat_protocol.rs). Reuse the
   same vocabulary for tool constraints, worker stops and response parsing.
3. Implement [TokenProtocol](src/token_stream.rs) for the request state.
   Each choice gets a fresh parser. The stream delivers stop-filtered text
   and control IDs in order, then `TokenEvents` bypasses text parsing.

[Ergo](src/chat_protocol/ergo.rs) shows how to keep admission, continuation
and worker settings in the adapter.

---

## PRE.1 — `skip_special_tokens` default

**Function:** `OpenAIPreprocessor::parser_requires_special_tokens`

vLLM defaults to `skip_special_tokens=true` when decoding tokens to text.
For parsers whose grammar markers (`<|channel|>`, `<|message|>`,
`<|tool_calls_section_begin|>`, `<|think|>`, etc.) are *single special
tokens* in the model's vocabulary, this strips the markers from the
decoded text and the parser sees plain prose with no structure to match.

The preprocessor flips the default to `false` for parsers whose markers
are special tokens. Caller can still override explicitly via
`output_options.skip_special_tokens`.

Ergo preserves CONTROL IDs independently of decoded text, so its native parser
also honors an explicit text-decoding override. Its cutoff policy follows the
client's streaming mode, including Responses and Anthropic Messages requests
streamed internally.

**Wrong value silently produces:** empty `reasoning_content` /
`tool_calls` even when the model emitted them correctly. No error path.
This is exactly the failure mode that broke `test_reasoning_effort` for
gpt-oss before the harmony/gpt_oss whitelist landed.

## PRE.2 — Per-request reasoning gate

**Function:** `OpenAIPreprocessor::is_reasoning_disabled_by_request`

Some parsers should be turned **off** based on `chat_template_args` in
the request. The exact arg name and value varies per family:

- `kimi_k25` — `thinking: false`
- `nemotron_nano` / `nemotron3` / `nemotron_v3` —
  `enable_thinking: false`; `force_nonempty_content: true` keeps parsing enabled and defers reasoning until content is known
- `deepseek_r1` / `deepseek_v4` — `thinking: false` OR
  `thinking_mode: "chat"` (matches V4 formatter's `resolve_thinking_mode`
  convention; keeps parser and prompt synchronized)
- `gemma4` — `enable_thinking: false`
- `minimax_m3` — `thinking_mode: "disabled"`, but only when the rendered
  generation prompt ends with `</mm:think>` or a grammar controls the
  output (`response_format`, top-level `guided_*`, forced `tool_choice`).
  For top-level `guided_*`, an actual `<mm:think>` prompt tail keeps parsing
  enabled and sets SGLang's `require_reasoning`; neither JSON-looking output
  nor a conflicting request control overrides that prompt-open state.
  A chat template that does not render `thinking_mode` leaves a disabled
  request's prompt open, so the model may still write
  `<mm:think>...</mm:think>` and the parser keeps running. A request with
  no rendered text (token input) or no generation prompt
  (`add_generation_prompt: false`, `continue_final_message`) keeps the
  request's decision. Other grammar paths retain their existing request gate.

When the gate fires, no reasoning parser runs; the model output is
treated as plain content.

**Wrong value silently produces:** mislabeled `reasoning_content`
(content emitted as reasoning when reasoning is actually off, or vice
versa). Per-parser correctness — depends on each model's chat template
behavior.

## PRE.3 — Force-reasoning + tool-continuation interaction

**Function:** inline gate in
`OpenAIPreprocessor::postprocessor_parsing_stream`

When the chat template injects a reasoning start token (e.g. `<think>`)
into the prompt, the preprocessor sets `prompt_injected_reasoning=true`
so the parser starts in reasoning mode immediately.

Thinking arguments are normalized to a JSON boolean before prompt
rendering so the template, SGLang guided-output gate, and postprocessor
use the same value. The accepted enabled values are `true`, `"true"`, `"1"`,
`"yes"`, `"on"`, and nonzero numbers. Kimi defaults an omitted value to
enabled; `thinking=false` and equivalent falsey values disable PRE.2.

Kimi tool-continuation turns therefore honor prompt-injected reasoning
for both explicit and default-enabled thinking. K2.5 can rarely return a
marker-free answer despite a thinking prompt; without output buffering,
that model deviation is classified as reasoning content.

For other parsers, `prompt_injected_reasoning` continues to start the
configured parser in reasoning mode. This includes DSv4, whose formatter
can seed `<think>` after a merged tool result; see
[#8901](https://github.com/ai-dynamo/dynamo/pull/8901).

**Wrong value silently produces:** `</think>` literal leaking into
`content` (DSv4) or final answer mislabeled as reasoning (Kimi K2.5).

## PRE.4 — `tool_choice` forcing guided JSON

**Function:** inline gate in
`OpenAIPreprocessor::postprocessor_parsing_stream`

`tool_choice = required | named` forces the backend into guided
decoding. Force-reasoning parsers normally bypass parsing so bare JSON reaches
the jail. Parsers in `supports_reasoning_before_guided_json` inspect the initial
output, allowing either bare JSON or reasoning followed by guided JSON. When a
reasoning parser is configured, `chat_template_args` are forwarded as
request-local reasoning metadata.

Rust Ergo uses the shared structural-tag named-tool policy: exactly one call to
the selected function, regardless of `parallel_tool_calls`, as for other model
families. The native SGLang chat processor retains upstream Ergo policy, which
permits repeated calls to that function when `parallel_tool_calls` is omitted or
true. Set it to false when one call is required through either processor.

**Wrong value silently produces:** bare JSON consumed as reasoning, or valid
reasoning omitted from `reasoning_content`.

## PRE.5 — `ignore_eos` / EOS token ids

**Function:** `stop_conditions.apply_ignore_eos`

When `ignore_eos = true` the preprocessor does not propagate the model's
EOS token ids; otherwise it does. Universal — not parser-specific —
included here as a baseline reminder that the preprocessor owns this. Ergo also
keeps its token parser active after EOS and interaction-close CONTROL IDs when
`ignore_eos = true`, preserving subsequent text and token accounting.

## PRE.6 — Disabled Nemotron leading `<think>` strip

**Function:** `OpenAIPreprocessor::strip_leading_reasoning_start_from_stream`

When PRE.2 disables a Nemotron force-reasoning parser, Dynamo must not
run the reasoning parser. However, vLLM-compatible Nemotron templates can still produce a leading `<think>` when thinking is explicitly disabled. The preprocessor strips only that leading
marker, buffers split prefixes like `"<thi"` + `"nk>answer"`, tracks
state per streamed choice, and emits the remaining bytes as normal
`content`.

This path is specific to `nemotron_nano` / `nemotron3` / `nemotron_v3` and
participates in their shape-aware required/named path.

**Wrong value silently produces:** a leaked leading `<think>` in
`content`, or dropped content when the prefix is split across stream
chunks / choices.

---

## Per-parser truth table

Walk this table when adding a new parser. **`?`** means unverified —
if you know the answer, fill it in.

| Parser | PRE.1 needs special tokens | PRE.2 reasoning gate | PRE.6 disabled-Nemotron leading `<think>` strip | PRE.3 force-reasoning override on tool-continuation | Notes |
|---|---|---|---|---|---|
| `ergo` (tool + reasoning) | **YES**, preserve CONTROL IDs | native boolean/null `thinking`; omitted means enabled; `false` or `null` disables and takes precedence over nested aliases | N/A | `require_reasoning` matches the parser's initial phase: both start in response for a final-assistant continuation, otherwise follow thinking | Metadata-selected SentencePiece and token-native parser own one decode/stop pass. Native token-triggered tool grammar applies to active tools even without `strict`; `none` suppresses structured calls. Unsupported strict root unions or `$ref` siblings return HTTP 400 before backend dispatch. No text-marker reparsing. |
| `harmony` (tool) / `gpt_oss` (reasoning) | **YES** | — | — | — | Channels: `<\|channel\|>analysis<\|message\|>...<\|end\|>`. gpt-oss-20B/120B. |
| `gemma4` (tool + reasoning) | **YES** | `enable_thinking=false` | — | — | Prompt trigger: `<\|think\|>` in the system turn. Parser-visible reasoning output: `<\|channel>thought\n...<channel\|>`. |
| `kimi_k25` (reasoning) | **YES** | normalized `thinking=false` | — | ON when thinking is enabled or omitted; OFF when disabled | `thinking` and `enable_thinking` are normalized before rendering; omitted means enabled. Marker-free K2.5 post-tool answers are a known model deviation. |
| `deepseek_v3` / `deepseek_v3_1` (tool + reasoning) | ? — Unicode markers (`<｜tool_calls_section_begin｜>`); likely YES | opt in with `thinking=true` | — | — | Force-reasoning aliases use shape-aware guided JSON parsing. |
| `deepseek_v3_2` / `deepseek_v4` (DSML) | ? — DSML markers (`<｜DSML｜tool_calls>`); likely YES | `thinking=false` / `thinking_mode=chat` | — | **NEEDS ON** even when last_is_tool (V4 formatter seeds `<think>`); see #8901 | DSv3.2 / DSv4 grammar. |
| `deepseek_r1` (reasoning) | NO (uses plain `<think>`) | `thinking=false` | — | — | DeepSeek-R1. |
| `nemotron_deci` (tool) | ? | — | — | — | Nemotron tool parser. |
| `nemotron_nano` / `nemotron3` / `nemotron_v3` (reasoning) | ? | `enable_thinking=false`; `force_nonempty_content=true` keeps parsing enabled | YES when explicit thinking disablement fires PRE.2 | — | Dynamically distinguish bare guided JSON from `reasoning</think>JSON`; `nemotron_v3` is the vLLM-compatible alias. |
| `llama3_json` (tool) | ? — `<\|python_tag\|>` is a special token, likely YES | — | — | — | Llama 3.x. |
| `hermes` (tool) | NO | — | — | — | Plain XML `<tool_call>...</tool_call>`. |
| `qwen3_coder` (tool) | NO | — | — | — | Plain XML `<tool_call><function=...>`. |
| `pythonic` (tool) | NO | — | — | — | Python list literal. |
| `mistral` (tool + reasoning) | **YES** for reasoning | disabled unless `reasoning_effort` is present and not `none` | — | — | `[TOOL_CALLS]` tool text; `[THINK]...[/THINK]` reasoning. |
| `phi4` (tool) | NO | — | — | — | `functools[...]` plain text. |
| `minimax_m2` (tool + reasoning) | NO | `thinking=false` / `enable_thinking=false` | — | — | Force reasoning with `<think>...</think>`; dynamically distinguishes bare guided JSON from reasoning followed by an XML tool payload. |
| `minimax_m3` (tool + reasoning) | YES | `thinking_mode=disabled` when the rendered prompt ends with `</mm:think>` or a grammar controls the output, except prompt-open top-level `guided_*` (see PRE.2) | — | — | Prompt-prefilled `<mm:think>...</mm:think>` reasoning with MiniMax namespace-token XML tool calls. |
| `minimax_append_think` (reasoning) | NO | — | — | OFF on `tool_choice=required/named` (universal, PRE.4) | Deprecated legacy MiniMax pass-through; does not populate `reasoning_content`. Use `minimax_m2` for MiniMax M2 tool-calling deployments. |
| `solar_open2` (tool + reasoning) | NO (`<\|think:*\|>` / `<\|tool_*\|>` are ordinary tokens) | — (prompt-derived: `reasoning_effort=low` renders `<\|think:start\|><\|think:end\|>`, so parsing starts in content) | — | — (follows the rendered prompt tail) | Starts in reasoning only when the rendered prompt ends with `<\|think:start\|>`; native `<\|tool_call:start\|>NAME` calls with `<\|tool_arg:*\|>` arguments. |
| `glm47` (tool) | NO | — | — | — | Plain XML. |
| `jamba` (tool) | NO | — | — | — | `<tool_calls>` plain text wrapper. |
| `qwen` (reasoning, basic `<think>`) | NO | — | — | — | Plain `<think>...</think>`. |

Native Kimi K3 tool-call deltas are held until the parser confirms call completion,
so recovery can discard an abandoned call before it reaches an API client.
Completed calls, text, and reasoning retain their relative order. This delays
the first tool-argument delta until the call completes; guided JSON retains its
existing incremental behavior. An unfinished buffered call at EOF is suppressed
and the response finishes with `length`.

Ergo admits complete tool-result runs with matching call IDs before prompt
rendering. Orphan, missing, excess, or mismatched results return HTTP 400.
Reversed complete result runs and an unanswered final call at EOF are supported.

---

## Adding a new parser — checklist

1. PRE.1: does the parser's grammar use markers that the model's
   tokenizer treats as special tokens? Run a quick sanity check: encode
   the marker string with the model's tokenizer; if it returns a single
   token id from the special-token range, **add the parser to
   `parser_requires_special_tokens`**.
2. PRE.2: does the parser need to be silenced based on
   `chat_template_args`? Look at the model's chat template: does it
   gate emission of the parser's markers on a flag like `enable_thinking`
   / `thinking` / `thinking_mode`? If yes, add the case to
   `is_reasoning_disabled_by_request`.
3. PRE.6: if PRE.2 disables the parser, can the backend still emit a
   leading reasoning marker that should become normal content? If yes,
   add an explicit strip/pass-through case and stream test coverage.
4. PRE.3: when the previous turn is a tool call, does the model
   re-enter reasoning (DSv4 and Kimi K2.6 with `thinking=true`) or skip
   straight to the answer (legacy Kimi K2.5 behavior)? Document the request
   controls and parser-specific behavior explicitly in this table.
5. PRE.4: confirm `tool_choice = required/named` doesn't conflict with
   the parser's behavior. Add shape detection only after proving both bare-JSON
   and reasoning-boundary JSON paths.
6. Add a row to the truth table above with explicit values. `N/A` is
   acceptable but must be stated, not omitted.
7. Add a unit test in `lib/frontend/preprocessor/src/lib.rs`'s `#[cfg(test)] mod`
   that asserts `parser_requires_special_tokens(...)` returns the
   expected value for the new parser. Table-driven, one row per parser
   in this doc.
