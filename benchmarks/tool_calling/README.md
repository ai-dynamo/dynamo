# E2E Tool-Calling Qualification

This package runs bounded tool-calling qualification against an existing
OpenAI-compatible Dynamo endpoint. It selects tests, runs them, validates
coverage, and emits a normalized result. An agent can run the verifier directly
from this checkout using the deployment's URL, served model ID, and request
settings.

```mermaid
flowchart LR
    H[Deployment harness] --> K[Deploy Dynamo model]
    K --> E[OpenAI-compatible endpoint]
    H --> V[Dynamo E2E verifier]
    V --> S{Suite}
    S --> C[Custom]
    S --> B[BFCL]
    C & B -. requests .-> E
    C & B --> R[suite-result.json]
    R --> H
```

The ownership split is deliberate:

- Dynamo owns case selection, validators, evaluator versions, scoring, and the
  `suite-result.json` contract.
- The external harness owns image resolution, Kubernetes deployment, endpoint
  readiness, artifact retention, dashboards, cleanup, and notifications.

## Standalone client setup

Use Python 3.11 or newer and run the commands from the repository root. The
verifier is maintained in [PR #13363](https://github.com/ai-dynamo/dynamo/pull/13363)
on `ibhosale/e2e-verifier`. Create a separate client checkout from that branch.

```bash
git clone --single-branch --branch ibhosale/e2e-verifier \
  https://github.com/ai-dynamo/dynamo.git dynamo-e2e-verifier
cd dynamo-e2e-verifier
python3 -m venv .venv-e2e
source .venv-e2e/bin/activate
python3 -m pip install -r benchmarks/tool_calling/requirements.txt
git rev-parse HEAD
```

Keep the virtual environment active for the commands below. Record this test
commit separately from the deployed Dynamo and parser commits.

## Agent workflow for an existing deployment

Give the testing agent the following inputs from the running deployment.

- The OpenAI-compatible base URL, including `/v1`.
- The exact served model ID, which can be checked with `GET /v1/models`.
- The runtime label, such as `dynamo-vllm`, `dynamo-sglang`, or a sidecar variant.
- The checkpoint/template revision, supported thinking controls, and any declared
  capabilities such as `vision`.
- The deployed Dynamo/parser versions and launch flags identifying the candidate.

The endpoint determines which implementation is tested. `--runtime` labels the
report. Automatic test-profile selection uses `--model`. Inspect that selection
when the server exposes a custom alias or a new model family.

The agent should first resolve a dry-run, check the selected profile and request
settings, execute Custom, then run BFCL when its container prerequisites are
available. Use a fresh output directory for each dry-run, live run, and comparison
endpoint. Report execution status, behavioral verdict, coverage, failure
categories, and paths to the detailed evidence. The commands are in
[Run the verifier](#run-the-verifier).

## Qualification profile

Manual, PR, and nightly runs currently extend the same bounded
`qualification` profile. These are qualification subsets, not official full
benchmark scores.

| Suite | Fixed coverage | Target |
|---|---:|---:|
| Custom | 72 generic cases in streaming and nonstreaming modes, plus matching model-specific cases or a complete model profile | 10–12 min |
| BFCL | 50 BFCL v3 cases across 8 categories | 3–5 min |

The exact selections, budgets, concurrency, and evaluator image digests live in
[`e2e_verifier/profiles.json`](e2e_verifier/profiles.json). Target durations are
planning estimates. The observed duration depends on model reasoning, endpoint
load, and request timeouts.

## Custom flow

Custom tests exercise OpenAI Chat Completions request and response contracts,
including tool choice, schemas, parallel calls, streaming finish reasons,
reasoning separation, parser-marker leakage, truncation, history, and
multi-turn tool execution. Targeted allowed-tools regressions also exercise
the Responses API, including its native unary and SSE completion/error states.

The shared regression definitions in `custom/regression_cases.py` add eleven
generic cases, five distinct family cases, and eight vision cases selected by
capability. Complete profiles append these definitions too; they do not
silently replace them with their original JSON selection.

| Regression group | Cases | Source |
|---|---|---|
| Allowed tool catalog and selection | `auto`/`required` catalog visibility, text-only `auto`, unknown selection; Chat and Responses | dynamo #18429, #18496 |
| Argument schemas and framing | Automatic regex fallback and non-strict control; Qwen empty calls and escaped references; Muse decoded string lengths and delimiter data | dynamo #17513; frontend-crates #570, #644 |
| Tool results out of call order | Three parallel text results arrive rotated; every result must reach the model. Runs for every model, since the frontend's per-request ordering path applies to any chat template | frontend-crates #753 |
| Tool-result image ownership (`vision` capability) | Seeded call history with ordered/reversed results and multiple images in one result; three parallel results arriving rotated with two, one and no images; reversed results with `reasoning_effort` and with `response_format`, which reach the chat template; an in-order round followed by a reversed parallel round; a user image before reversed tool-result images | frontend-crates #283, #753 |

Each image case labels every image's owner with text in the owner's own
message and asks for the colors per owner, so it fails when a template that
reorders tool results leaves the images behind, and when an engine rejects
tool-result images that the template rendered no slot for. No case needs
family-specific template arguments, and each request carries at most four
images.

Qualification selects 72 generic cases, 74 for Kimi K2, 77 for GLM, 77 for
MiniMax M2, 74 for the inline Qwen Coder profile, 75 for complete Muse, and 76
for complete Qwen XML. A deployment that declares `vision` adds the eight image
cases to any of these. Each case runs in both modes.
A model is not required to generate
multiple calls just because parallel calls are permitted; image-order cases
start with fixed historical call IDs.

Tool-choice checks use the actual request after overrides. Returning a call
outside an explicit allowed subset or returning multiple calls with
`parallel_tool_calls:false` fails Dynamo compatibility. A text-only answer is
valid under `allowed_tools.mode:auto`.

Decoded arguments are checked with the declared JSON Schema dialect (2020-12
when omitted), including local references, composition, string constraints,
and extra properties. Schema retrieval over the network is disabled. A schema
the verifier cannot safely evaluate produces an inconclusive result. Explicit
strict constraints, global strict mode, and case-declared effective constraints
are compatibility checks. Other declared-schema violations remain model-quality
checks; `strict:false` and patterns deliberately relaxed by automatic guidance
are not silently promoted to strict requirements. Global schema mode `off`
disables enforcement attribution, while retaining argument-quality checks.

Not every model accepts images, so vision cases are selected by deployment
capability rather than by model family. `capability_cases.vision` in
`e2e_verifier/profiles.json` lists them; the verifier appends that group to any
profile's selection, including complete profiles, only when the request
contract declares `vision`. Text-only deployments neither select nor dispatch
them, and their selection hashes are unchanged. Pass deployment metadata
through the existing request contract, for example:

```json
{
  "enabled": {"enable_thinking": true},
  "disabled": {"enable_thinking": false},
  "capabilities": ["vision"],
  "schema_mode": "auto",
  "provenance": {
    "parser_version": "2",
    "grammar_backend": "xgrammar",
    "dynamo_sha": "<deployed SHA>",
    "parser_crate_version": "<deployed version>"
  }
}
```

These fields record the deployment contract supplied by the caller; the verifier
does not independently inspect the running image. A case run directly (outside
the verifier) without its required capability produces an explicit
inconclusive record without dispatch, never a passing case.
Catalog-token retrieval, exact argument copying and image understanding remain
semantic checks. Keep deterministic Rust renderer/parser regressions alongside
these live diagnostics when attributing a semantic failure to Dynamo.

Some cases target fixes that may not be present in the deployed crate versions,
including frontend-crates #283 and #644. Their records retain source PR links;
known failures remain visible rather than being counted as passes. The Muse
delimiter round-trip case additionally requires
`capabilities:["muse_delimiter_string_roundtrip"]`: only enable it when the
deployed parser promises that representation. Until that policy is settled,
rejecting delimiter-admitting schemas can be a safe implementation choice.

Five additional cases in `custom/guided_output_cases.py` cover
[dynamo #18527](https://github.com/ai-dynamo/dynamo/issues/18527)
and the proposed fix in [#18718](https://github.com/ai-dynamo/dynamo/pull/18718).
They exercise top-level `guided_json`, `guided_choice`, `guided_regex`,
`guided_grammar`, and one equivalent `response_format` control. Together with
the 24 cases above, the regression additions contain 29 distinct cases.
Only GLM and MiniMax M2 qualification profiles add these five cases, each in
streaming and nonstreaming mode.

The guided cases preserve the customer's request defaults: no tools, no tool
choice, no thinking-control kwargs, no explicit temperature, and a 256-token
budget. They require the final answer in `content` and check reported
reasoning-token accounting without estimating token counts from text length.
Reasoning counts must be present and within the completion-token bounds.
An all-reasoning count alongside visible answer content is a warning, since
the frontend estimator can count a mixed reasoning/content chunk as reasoning.

Run them only with capability `guided_reasoning_three_parsers` and a matching
top-level `parser_configuration` in the request contract:

| Model profile | `chat_processor` | `dynamo_reasoning_parser` | `dynamo_tool_call_parser` | `native_reasoning_parser` |
|---|---|---|---|---|
| `glm5`, `glm47` | `dynamo` | `glm45` | `glm47` | `glm45` |
| `minimax_m2` | `dynamo` | `minimax_m2` | `minimax_m2` | `minimax-append-think` |

Missing or mismatched configuration produces an explicit inconclusive record
without dispatch. CPU checks validate the cases and verifier behavior;
confirming the production fix requires targeted runs after redeployment.

Response readers accept both `reasoning` and `reasoning_content` in messages,
streaming deltas, and provider fields. Matching aliases are read once;
conflicting fields remain validation errors. Finish-reason and truncated-tool
argument checks are unchanged.

The generic selection groups into:

| Group | Cases | Source |
|---|---|---|
| Tool choice and multiplicity | `auto_*`, `required_*`, `none_*`, `parallel_tool_calls_false_single_call`, `tool_choice_null_behaves_as_auto`, `required_truncated_call_reports_length`, `auto_stop_string_does_not_cut_tool_call` | OpenAI contract; dynamo #15922, #16212, #13791 |
| Argument fidelity | `named_*` typed, nested, array-of-object, nullable, falsy, strict, Unicode, control-character, numeric literals | frontend-crates typing and escape fixes; dynamo #16311 |
| Request contract | `named_dotted_tool_name`, `required_schema_local_definitions_ref`, `reject_empty_tools_array`, `reject_named_tool_choice_not_in_tools`, `plain_usage_counts_consistent` | dynamo #16482, #16780, #16160, #13947 |
| Tool-result follow-up turns | `followup_after_*`, `history_*`, `agent_weather_then_final_answer` | dynamo #16781, #17050, #17069; Kimi/MiniMax vendor verifiers |
| Prompt shapes | `auto_system_prompt_directs_tool_use`, `auto_long_system_context_tool_call`, `auto_user_pasted_tool_call_json_is_data`, `auto_parallel_three_distinct_tools`, `auto_many_tools_selects_right_one`, `named_tool_without_parameters_key`, `required_max_completion_tokens_alias_truncates` | agent traces; dynamo #17466 |
| Long and repeated tool results | `followup_after_long_tool_result`, `history_three_round_trips_then_answer`, `followup_tool_result_as_content_parts` | agent traces |
| Context isolation and markers | `*_echo_*`, `customer_*marker*`, `customer_truncated_tool_markup_hidden` | customer regressions |
| Vendor-verifier scenarios | `auto_parameter_order_recall` | MiniMax Provider Verifier scenario check |

Every record also runs response-wide checks that need no case opt-in: tool and
reasoning delimiters in `content`, OpenAI-shaped tool-call JSON leaked into
`content`, reasoning-only or empty final messages, typed scalars returned as
strings, and tool call IDs reused from the conversation history.

Every case that disables thinking also asserts that none happened: an empty
`reasoning_content` is required, and when the backend reports
`usage.completion_tokens_details.reasoning_tokens` it must be zero
(`unexpected_reasoning_tokens`). With thinking enabled, reasoning tokens with
an empty `reasoning_content` are reported as `reasoning_dropped`. When a
forced tool call comes back with thinking disabled and `content` reads like a
thinking block, the record fails with `reasoning_text_in_content`: the
template ignored the flag and the frontend folded the reasoning into content
(dynamo #17521, #17578).

### Failure taxonomy

Each failed record carries one ownership `failure_category` (which decides the
verdict) and one fine-grained `failure_subcategory`; `failure_kinds` lists every
error kind the record raised. `summary.failure_subcategories` counts records per
`<category>.<subcategory>`.

| Category | Subcategories |
|---|---|
| `dynamo_api` (fails the verdict) | `request_validation`, `response_shape`, `finish_reason`, `tool_choice_enforcement`, `tool_call_identity`, `argument_encoding`, `marker_leak`, `reasoning_routing` |
| `infrastructure` (inconclusive) | `transport`, `server_error`, `rate_limited` |
| `model_quality` (visible, does not fail) | `tool_selection`, `argument_values`, `context_leak`, `content_quality`, `agent_loop` |
| `unclassified` (inconclusive) | `probe`, `unknown_kind` |

Within a record the category follows the existing precedence (infrastructure,
then dynamo_api, then unclassified, then model_quality); the subcategory is the
first one in the table order raised by an error of that category.

```mermaid
flowchart LR
    M[Served model ID] --> P[Resolve model profile]
    G[72 generic cases] --> S[Exact selection]
    P --> X[Matching model-specific cases]
    X --> S
    P --> F[Optional complete model profile]
    F --> S
    S --> Q[Merge model request controls]
    Q --> N[Nonstream run]
    Q --> R[Stream run]
    N & R --> V[Validate exact records]
```

Applicability and provenance are separate:

- **Generic** cases form the baseline for profiles that use the shared selection.
- **Model-specific** cases run only for the resolved model profile. Kimi K2
  currently adds two multi-turn cases.
- **Complete profiles** replace the generic selection when a model's protocol
  requires a different contract. Muse Glimmer starts with 61 declarative cases
  and adds eleven common and three Muse regressions, for 75 cases and 150 records.
  It uses always-on reasoning and sends no thinking-control kwargs.
- A `customer_` prefix identifies a customer regression. A customer case can
  be generic or model-specific.

The `enabled` and `disabled` objects in `--request-contract-json` are merged into
each applicable case's `chat_template_kwargs` by `custom_runner.py`. Unspecified
keys and the case's reasoning expectations are retained. Use the control names
and values supported by the deployed checkpoint's template.

Unknown model names resolve to `generic`, including Nemotron 4 at this revision.
The generic profile includes thinking-on/off controls and assertions that
thinking-off cases contain no reasoning. An always-on model needs a matching
profile and reasoning expectations before its score can qualify the deployment.
Empty request-contract objects retain the original controls. Register model
names and aliases in [`custom/model_profiles.py`](custom/model_profiles.py),
then update the case definitions and qualification selection as needed.

## BFCL flow

BFCL uses the NeMo Evaluator `26.03` image pinned by OCI digest. The image runs
as short-lived Docker containers on the verifier host. This suite requires a
Linux Docker host with a running daemon, host networking, and pull access to the
image specified in `e2e_verifier/profiles.json`. Preflight checks the image's
installed dataset and fixed case IDs before generation.

```mermaid
flowchart LR
    P[50 fixed IDs] --> F[Container preflight]
    I[Pinned BFCL image] --> F
    F --> G[Generate against endpoint]
    G --> C{Generated IDs exact?}
    C -->|yes| E[Evaluate]
    C -->|no| X[Execution error]
    E --> S[Validate category counts]
```

The container uses host networking to reach the harness port-forward and
mounts the suite output directory at `/results`. Live, executable, and
long-context categories are intentionally outside this bounded selection.

Generation retains `bfcl-http-trace.jsonl` with complete prepared request bodies,
responses, case IDs, and per-case request sequences. HTTP and transport failures
also appear in `bfcl-http-failures.jsonl`; authorization headers are excluded.
The observer preserves the evaluator's requests and exceptions. A generation
error still prevents evaluation and yields no numeric score. Captured responses
are public API output, not pre-parser backend generations.

## Run the verifier

Use the existing deployment's values. The example below describes a Gemma 4
endpoint configured to accept `chat_template_kwargs.thinking`.

```bash
export E2E_BASE_URL=http://127.0.0.1:8000/v1
export E2E_MODEL=google/gemma-4-31B-it
export E2E_RUNTIME=dynamo-vllm
export E2E_REQUEST_CONTRACT='{"enabled":{"thinking":true},"disabled":{"thinking":false}}'
```

Begin with a Custom dry-run to resolve the selection and planned command.

```bash
E2E_PLAN_DIR="$(mktemp -d /tmp/dynamo-e2e-plan.XXXXXX)"
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite custom \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --request-contract-json "$E2E_REQUEST_CONTRACT" \
  --output-dir "$E2E_PLAN_DIR" \
  --dry-run
```

Inspect `custom-case-ids.json` and `suite-result.json` in that directory. Confirm
the resolved case profile, case IDs, record count, modes, and planned request
controls. A dry-run produces `execution_status: planned` and
`verdict: inconclusive`. It resolves commands and selections without sending
requests to the model or starting evaluator containers.

Use a fresh output directory when executing Custom against the same endpoint.

```bash
E2E_CUSTOM_DIR="$(mktemp -d /tmp/dynamo-e2e-custom.XXXXXX)"
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite custom \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --request-contract-json "$E2E_REQUEST_CONTRACT" \
  --output-dir "$E2E_CUSTOM_DIR"
```

The separate BFCL run below uses Docker and its own output directory.

```bash
E2E_BFCL_DIR="$(mktemp -d /tmp/dynamo-e2e-bfcl.XXXXXX)"
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite bfcl \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --output-dir "$E2E_BFCL_DIR"
```

`E2E_REQUEST_CONTRACT` configures Custom only. BFCL uses its evaluator's own
request settings; inspect `bfcl-http-trace.jsonl` to see the requests it sent.

To compare native and Dynamo serving, repeat the run with each endpoint's URL,
served model ID, and runtime label, retaining the same supported test profile and
Custom request controls. Record the exact deployment versions with each result.

### Final report and artifacts

Custom generates a static HTML report at
`$E2E_CUSTOM_DIR/site/models/qualification/index.html`. Open it in a browser.
If the testing agent ran on a remote machine, have it return the report as a
download or publish it through your artifact system. Retain the entire `site/`
directory so the report's relative links to JSON artifacts continue to work.

The report shows the model and runtime, total passed and failed records, and
failure-category counts. Each case has separate streaming and nonstreaming
results, with expandable requests, parsed responses, raw API responses, and
multi-turn traces where applicable. The HTML marks a record failed if any
assertion fails, including model-quality checks; use `suite-result.json` for the
compatibility verdict. BFCL produces its own normalized result and request
traces, rather than this Custom HTML report.

| Artifact | Location relative to the suite output directory |
|---|---|
| Normalized execution status, verdict, coverage, and summary | `suite-result.json` |
| Exact Custom selection | `custom-case-ids.json` |
| Custom HTML report | `site/models/qualification/index.html` |
| Detailed Custom summary and per-record results | `site/models/qualification/artifacts/` |
| Custom raw runs | `raw-runs/` |
| BFCL request/response traces | `bfcl-http-trace.jsonl` |

Exit code `0` means execution completed or a dry-run was planned. A completed
Custom run can still have `verdict: fail`. Exit code `2` reports execution or
setup errors. Early setup errors can occur before a result file is written.
A Custom compatibility gate should require both completed execution and a
passing verdict.

```bash
python3 - "$E2E_CUSTOM_DIR/suite-result.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
print(json.dumps({key: result.get(key) for key in
                  ("execution_status", "verdict", "coverage", "summary")}, indent=2))
passed = result["execution_status"] == "complete" and result["verdict"] == "pass"
sys.exit(0 if passed else 1)
PY
```

Review model-quality misses in `summary.failure_categories.model_quality`
alongside the Custom compatibility verdict and `dynamo_api` failures.
BFCL reports its score with an inconclusive verdict until
a caller defines a threshold.

Review a failed record's request, raw response, finish reason, and validator
errors before attributing it to Dynamo. Failure categories are the verifier's
attribution. At this revision, intentional tool-call truncation checks can
report `invalid_arguments_json` for partial streaming arguments even when the
response correctly ends with `finish_reason: length`. Keep these failures
visible and investigate the expectation before using the verdict for signoff.

The testing agent's final response should include:

- The endpoint, served model ID, runtime, deployed Dynamo/parser versions, and
  verifier commit, so the tested candidate is identifiable.
- Custom execution status, compatibility verdict, completed/passed/failed record
  counts, and failure-category counts, with representative failure case IDs.
- BFCL execution status, score and coverage when run, or the reason it was not
  run. An inconclusive verdict is not a passing qualification.
- A link or downloadable path to the HTML report and paths to both suites'
  `suite-result.json` files and detailed evidence. State any missing coverage or
  unresolved verifier limitations.

For example, `execution_status: complete`, `verdict: fail`, and 129/144 records
passed means the requested matrix ran and produced evidence, but qualification
failed. A successful command exit alone does not establish compatibility.

## Result contract

Suite execution and dry-runs write `suite-result.json` after resolving a valid
profile. Check the process exit status and result-file presence for setup errors.

```mermaid
flowchart LR
    A[Expected matrix] --> C{Complete?}
    C -->|no| I[incomplete or error]
    I --> N[verdict: inconclusive]
    C -->|yes| V[Behavior result]
    V --> P[Custom verdict]
    V --> S[BFCL: score]
```

- `execution_status` reports whether the expected matrix executed and produced
  valid artifacts.
- `verdict` reports behavioral interpretation. Custom reports a compatibility
  verdict. BFCL currently reports scores with `verdict=inconclusive` because the
  qualification profile defines no pass threshold.
- `coverage` records the resolved selection and counts.
- `provenance` records profile hashes, selection hashes, and evaluator images.

## Code map

| Path | Responsibility |
|---|---|
| `custom/tool_calling_probe.py` | Custom cases, requests, streaming assembly, and assertions |
| `custom/model_profiles.py` | Served-model name to Custom profile mapping |
| `custom/case_profile_loader.py` | Declarative profile loading and validation |
| `custom/configs/case_profiles/` | Generated complete model profiles |
| `tools/gen_*_profile.py` | Deterministic declarative-profile generators |
| `custom/tool_calling_static_report.py` | Detailed Custom JSON, JSONL, and static HTML artifacts |
| `custom_runner.py` | Per-model request-contract adapter |
| `e2e_verifier/profiles.json` | Fixed qualification selections and evaluator images |
| `e2e_verifier/cli.py` | Suite orchestration, coverage checks, and normalized result |
| `e2e_verifier/test_cli.py` | Verifier contract regression tests |
| `custom/tests/test_probe_reliability.py` | Custom catalog and selection regression tests |

## Extend coverage

1. Add a reusable Custom case and assertion in `tool_calling_probe.py`.
2. Add universal cases to `generic_cases`, additive profile cases to
   `model_specific_cases`, or register a declarative replacement under
   `complete_case_profiles` in `profiles.json`.
3. Register new model families and served-name aliases in
   `custom/model_profiles.py`. Match their template controls and reasoning
   expectations in the case definitions.
4. Add a `customer_` prefix when preserving a customer regression.
5. Register any new error kind in `ERROR_KIND_SUBCATEGORIES` and in the
   owning `*_ERROR_KINDS` set, so it classifies instead of landing in
   `unclassified.unknown_kind`.
6. Update the focused tests and verify the exact selection and record counts.

For contributors editing the verifier, install pytest in the client environment
and run the focused CPU tests.

```bash
python3 -m pip install pytest
python3 -m pytest -q \
  benchmarks/tool_calling/custom/tests/test_probe_reliability.py \
  benchmarks/tool_calling/e2e_verifier/test_cli.py
```
