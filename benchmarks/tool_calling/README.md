<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# E2E tool-calling verification

Validate an **already-running Dynamo endpoint** when checking an existing model,
an image or parser change, or new-model support. One command runs **Custom and
BFCL**, then generates scores, a PR summary, and a report archive.

See the [Dynamo verification scores](../../docs/fern/pages/reference/general/tool-calling-verification.md)
for Custom and BFCL scores by model and backend, including sidecars. Update the
tables manually for each release.

## Layout

| Part | Location |
|---|---|
| Model evaluations | `model_tests/cases.py` and `model_tests/regression_cases.py` define live model scenarios; `e2e_verifier/profiles.json` selects the Custom and BFCL cases. Every model family has an entry in `model_tests/families.json`. |
| Verifier | `e2e_verifier/` runs the suites and writes their results; `e2e_verifier/run_verification.py` runs both suites and packages reports. |
| Results table | [Dynamo verification scores](../../docs/fern/pages/reference/general/tool-calling-verification.md) |
| Documentation | This guide covers setup, result interpretation, coverage, and adding tests. |

```text
model_tests/                         Model scenarios and family settings
e2e_verifier/
  profiles.json                      Suite selections, budgets, and evaluator images
  custom_suite.py                    Request execution and model-test loops
  validation.py                      Response checks and failure attribution
  report.py                          JSON, JSONL, and HTML reports
  service_tests/test_service_*.py     Tests of the verifier implementation
```

The pytest files under [`e2e_verifier/service_tests/`](e2e_verifier/service_tests/)
use `test_service_*.py` filenames and check the verifier implementation using
fixtures and local HTTP servers. They cover selection, request construction,
validation, scoring, and reports. Run the verifier commands below to evaluate a
real model endpoint.

## Prerequisites

- Python **3.11+**, Git, and a client that can reach the endpoint.
- A Linux Docker host with a running daemon, host networking, and pull access to
  the pinned BFCL evaluator image. Custom runs in Python; BFCL runs in Docker.
- The exact served model ID from `GET /v1/models`.

The client needs no GPU or local Dynamo installation. The verifier sends requests
to your deployment; it does not deploy or change the server.

<a id="standalone-client-setup"></a>

## Setup

Use Python 3.11 or newer for `python3` below. Run subsequent commands from the
checkout root with this environment active.

```bash
git clone --single-branch --branch ibhosale/e2e-verifier \
  https://github.com/ai-dynamo/dynamo.git dynamo-e2e-verifier
cd dynamo-e2e-verifier
python3 -m venv .venv-e2e
source .venv-e2e/bin/activate
python3 -m pip install -r benchmarks/tool_calling/requirements.txt
```

The verifier is maintained in [PR #13363](https://github.com/ai-dynamo/dynamo/pull/13363).

<a id="agent-workflow-for-an-existing-deployment"></a>
<a id="run-the-verifier"></a>

## Run both suites

Replace the placeholders with your running deployment's values:

```bash
python3 -m benchmarks.tool_calling.e2e_verifier.run_verification \
  --base-url 'http://<host>:<port>/v1' \
  --model '<exact-served-model-id>' \
  --runtime dynamo-vllm
```

The command records the verifier commit and deployment inputs, runs both suites,
and prints the results directory, summary, and archive paths. It attempts BFCL
even if Custom fails. Each run uses a fresh temporary directory.
`--runtime` labels the report; it does not select the server implementation.

### Gemma E4B example

For Gemma E4B, the model used in our live H100 check, use the command below.
Replace the endpoint with your running Gemma deployment's URL.

```bash
python3 -m benchmarks.tool_calling.e2e_verifier.run_verification \
  --base-url http://127.0.0.1:18373/v1 \
  --model google/gemma-4-E4B-it \
  --runtime dynamo-vllm
```

### Optional settings

- `--output-dir PATH`: use a chosen empty results directory.
- `--deployment TEXT`: add build/parser/checkpoint details to the PR summary;
  omitted details are marked `not recorded`.
- `--request-contract-json JSON`: describe the deployment for **Custom only**:
  capabilities, parser configuration, schema mode, and provenance. Thinking
  controls come from the model profile, so omitting them sends the same
  requests as the E2E nightly. A contract may repeat the profile's controls,
  but qualification rejects controls the profile does not already set.
- `--dry-run`: plan both suites without requests or Docker.
- `--help`: show all arguments.

<a id="model-profiles"></a>

### New models and profiles

Custom selects its case profile from `--model`. Use `--dry-run` to inspect the
resolved profile, especially for a new family or custom served alias.

Every recognized family has an explicit entry in
[`model_tests/families.json`](model_tests/families.json).
All families use the same 72 qualification scenarios, with additive regressions
where applicable. The family configuration sets reasoning controls and
expectations, forbidden parser markers, and any temperature override. Muse and
Qwen use this same structure. It is the only source of thinking controls: when
a model's template needs another switch, such as MiniMax M3's `thinking_mode`
or GLM 5.3's `clear_thinking`, add it to that model's entry.

- **Recognized family:** use its matching profile and supported request controls.
- **Unknown family or alias:** selection falls back to `generic`. This baseline
  assumes switchable reasoning: some thinking-on cases require reasoning, and
  thinking-off cases require none. Confirm those expectations fit the model.
- **Always-on or non-reasoning model:** use a matching profile and case
  expectations before treating the result as qualification. A generic run can
  still provide diagnostics, but state the mismatch in the PR.
- **Family-specific behavior:** a generic score does not establish coverage for
  a new protocol. Register the served-name mapping and applicable cases as
  described in [Extend coverage](#extend-coverage). Keep the real served model ID
  in requests; do not rename `--model` to force a different profile.

For families that accept template controls, a legacy contract may repeat any
subset of the profile's `enabled` and `disabled` controls with identical values
and types. Always-on families accept empty control objects and retain their
configured request defaults. Update the model profile before changing a
nightly's controls: a contract-only change stops qualification before dispatch
until the profile is updated. Deployment capabilities and provenance still
apply independently.

Declare `capabilities:["vision"]` in the request contract only for a deployment
that supports image inputs; it adds eight cases in both modes. See
[Custom flow](#custom-flow) for the full request contract.

<a id="final-report-and-artifacts"></a>

## Share the results in your PR

The command prints a Markdown summary with separate Custom and BFCL scores,
completion counts, verdicts, the selected profile, and verifier/deployment details.

| Output | Location |
|---|---|
| Copyable PR summary | `<results-dir>/pr-summary.md` |
| Custom HTML report with expandable request/response details | `<results-dir>/custom/site/models/qualification/index.html` |
| Status, score, coverage, and provenance for each suite | `<results-dir>/{custom,bfcl}/suite-result.json` |
| Recorded deployment inputs and verifier commit | `<results-dir>/run-context.json` |
| Complete report archive | `<results-dir>.tar.gz` |

Paste `pr-summary.md` into your PR, replace its artifact and applicability
placeholders, and link the uploaded archive or CI artifacts. A testing agent
should return the summary and archive to the user. Keep the full Custom `site/`
tree so its relative JSON links work. The command creates local files, not a
hosted dashboard URL; retain or upload them before temporary files are cleaned.

Custom measures API/parser assertions; BFCL scores a bounded 50-case task subset.
Report them separately. A final percentage requires `execution_status: complete`.
The Custom verdict can still be `fail`; BFCL defaults to `inconclusive` because no
acceptance threshold is defined. Exit `0` means execution completed (or was
planned), and `2` means setup or execution failed. Available evidence is retained
when a suite fails; do not present missing or partial results as a passing score.

For comparisons, run the command once per endpoint and record differences in
model, verifier commit, coverage, controls, and deployment.

## Qualification profile

Manual, PR, and nightly runs currently extend the same bounded
`qualification` profile. These are qualification subsets, not official full
benchmark scores.

| Suite | Fixed coverage | Target |
|---|---:|---:|
| Custom | 72 shared cases in streaming and nonstreaming modes, plus matching family and capability regressions | 10–12 min |
| BFCL | 50 BFCL v3 cases across 8 categories | 3–5 min |

The exact selections, budgets, concurrency, and evaluator image digests live in
[`e2e_verifier/profiles.json`](e2e_verifier/profiles.json). Target durations are
planning estimates. The observed duration depends on model reasoning, endpoint
load, and request timeouts.

Qualification requires the complete selected matrix. Nonempty `exclude_cases`
overrides are rejected before execution; use a direct diagnostic run for a
smaller selection.

## Custom flow

Custom tests exercise OpenAI Chat Completions request and response contracts,
including tool choice, schemas, parallel calls, streaming finish reasons,
reasoning separation, parser-marker leakage, truncation, history, and
multi-turn tool execution. Targeted allowed-tools regressions also exercise
the Responses API, including its native unary and SSE completion/error states.

The shared regression definitions in `model_tests/regression_cases.py` add eleven
generic cases, five distinct family cases, and eight vision cases selected by
capability. The eleven generic regressions are included in the shared 72-case
qualification baseline for every family.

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

Qualification selects 72 shared cases for every family, with two additional
cases for Kimi K2, Qwen Coder, Qwen XML, and Muse, making 74 for those profiles.
A deployment that declares `vision` adds eight image cases to any profile.
Each case runs in both modes.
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
profile's selection only when the request
contract declares `vision`. Text-only deployments neither select nor dispatch
them, and their selection hashes are unchanged. Pass deployment metadata
through the existing request contract, for example:

```json
{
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
This case remains available for targeted diagnostics and is excluded from
fixed qualification selections. Its reasoning may quote the exact requested
literal only after the expected tool call and arguments arrive. Unrelated
markup and marker text leaked into `content` still fail validation.

Five additional cases in `model_tests/regression_cases.py` cover
[dynamo #18527](https://github.com/ai-dynamo/dynamo/issues/18527)
and the proposed fix in [#18718](https://github.com/ai-dynamo/dynamo/pull/18718).
They exercise top-level `guided_json`, `guided_choice`, `guided_regex`,
`guided_grammar`, and one equivalent `response_format` control. Together with
the 24 cases above, the regression additions contain 29 distinct cases.
The guided cases are available for targeted GLM and MiniMax M2 diagnostics;
fixed qualification selections exclude them because they require a specific
deployment configuration.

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
| `glm5`, `glm53`, `glm47` | `dynamo` | `glm45` | `glm47` | `glm45` |
| `minimax_m2` | `dynamo` | `minimax_m2` | `minimax_m2` | `minimax-append-think` |

Missing or mismatched configuration produces an explicit inconclusive record
without dispatch. CPU checks validate the cases and verifier behavior;
confirming the production fix requires targeted runs after redeployment.

For example, run the guided JSON case against a matching GLM deployment:

```bash
python3 -m benchmarks.tool_calling.e2e_verifier.custom_suite \
  --request-contract-json '{"capabilities":["guided_reasoning_three_parsers"],"parser_configuration":{"chat_processor":"dynamo","dynamo_reasoning_parser":"glm45","dynamo_tool_call_parser":"glm47","native_reasoning_parser":"glm45"}}' \
  --base-url 'http://<host>:<port>/v1' --model '<exact-served-model-id>' \
  --case-profile glm5 --allow-other-base-url --no-auth \
  --cases regression_guided_json_answer_in_content \
  --site-dir /tmp/guided-output-report --output-root /tmp/guided-output-runs
```

Use fresh output directories and omit `--no-auth` when the endpoint requires
credentials; the direct runner reads `NVIDIA_API_KEY` by default. These
diagnostics produce their own report and do not replace a qualification score.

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

For switchable-reasoning families, cases that disable thinking assert that
none happened: an empty
`reasoning_content` is required, and when the backend reports
`usage.completion_tokens_details.reasoning_tokens` it must be zero
(`unexpected_reasoning_tokens`). With thinking enabled, reasoning tokens with
an empty `reasoning_content` are reported as `reasoning_dropped`. When a
forced tool call comes back with thinking disabled and `content` reads like a
thinking block, the record fails with `reasoning_text_in_content`: the
template ignored the flag and the frontend folded the reasoning into content
(dynamo #17521, #17578).

Always-on families run those same scenarios with their supported controls and
without an assertion that reasoning must disappear. Positive reasoning checks
remain enabled. The family configuration records this difference explicitly.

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
    M[Served model ID] --> P[Resolve family configuration]
    G[72 shared cases] --> S[Exact selection]
    P --> X[Matching model-specific cases]
    X --> S
    P --> Q[Apply family controls and expectations]
    S --> Q
    Q --> N[Nonstream run]
    Q --> R[Stream run]
    N & R --> V[Validate exact records]
```

Applicability and provenance are separate:

- **Generic** cases form the shared baseline for every family.
- **Model-specific** cases run only for the resolved model profile. Kimi K2
  currently adds two multi-turn cases.
- **Family configuration** adapts request controls and expectations without
  replacing the baseline. Muse adds two regressions, for 74 cases and 148
  records, and uses always-on reasoning without thinking-control kwargs.
- A `customer_` prefix identifies a customer regression. A customer case can
  be generic or model-specific.

## BFCL flow

BFCL uses the NeMo Evaluator `26.03` image pinned by OCI digest. By default, it runs
as short-lived Docker containers on the verifier host. This mode requires a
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

### Optional Unix-socket evaluator

Controllers without a Docker daemon can use `e2e_verifier/bfcl_executor_server.py`
packaged alongside `cli.py` and `bfcl_capture.py` in the pinned BFCL image. The
controller and evaluator must share their network namespace, a private writable
socket directory, and `/data/artifacts`. Give the evaluator dedicated writable
`/results` scratch space and a writable selection file at
`/opt/venv/lib/python3.12/site-packages/test_case_ids_to_generate.json`.

Start the server inside that evaluator image, then opt in on the controller:

```bash
DYNAMO_BFCL_EXECUTOR_SOCKET=/bfcl-executor/executor.sock \
  python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite bfcl --profile qualification \
  --base-url http://127.0.0.1:8000/v1 --model served-model \
  --runtime dynamo-vllm --api-key dummy \
  --output-dir /data/artifacts/jobs/example/bfcl
```

This mode accepts only unauthenticated loopback endpoints. One connection owns
the preflight, generation, and evaluation phases; disconnect or timeout stops
its evaluator processes. Each phase publishes its logs and results before the
controller applies the existing case-ID, coverage, and score checks. The
evaluator needs the artifact directory, not controller databases or credentials.
Use a fresh suite output directory so results from an earlier attempt cannot
satisfy a later run's coverage checks.
Without the environment variable, Docker execution remains unchanged.

Case additions within the supported categories and the image's installed,
prefix-aligned dataset need only a profile update: case counts and selection
hashes are computed from that profile. Changing the evaluator image or dataset,
the preflight script, the HTTP capture script, or the server's supported
categories requires a new evaluator image. The session checks the image identity
and script hashes before running any phase; profile-only changes do not alter
those compatibility hashes.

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

### Known verifier limitation

At this revision, intentional tool-call truncation checks can report
`invalid_arguments_json` for partial streaming arguments even when the response
correctly ends with `finish_reason: length`. Keep those failures visible and
note the limitation rather than treating that label alone as a parser defect.

The reported verifier commit identifies committed code. If you modify profiles
or cases, commit those changes before running, or include the patch and new
files in the shared artifacts and disclose the uncommitted experiment.

## Extend coverage

1. Add a reusable model-evaluation case in
   `model_tests/cases.py`, or a targeted regression in
   `model_tests/regression_cases.py`. Add shared assertions to
   `e2e_verifier/validation.py` when the existing checks are insufficient.
2. Add universal cases to `generic_cases`, additive profile cases to
   `model_specific_cases`, and capability cases to `capability_cases` in
   `e2e_verifier/profiles.json`. All families share the generic selection.
3. For a new family, add an explicit entry to
   `model_tests/families.json`, even when its settings match another
   family. Set its supported request controls, reasoning expectations, marker
   checks, and temperature. Register served-name aliases in
   `model_tests/families.py`.
4. Add a `customer_` prefix when preserving a customer regression.
5. Register any new error kind in `ERROR_KIND_SUBCATEGORIES` and in the
   owning `*_ERROR_KINDS` set, so it classifies instead of landing in
   `unclassified.unknown_kind`.
6. Update the verifier implementation tests under `e2e_verifier/service_tests/`
   and verify the exact selection and record counts. These pytest tests use
   fixtures; the model scenarios above execute through the verifier against a
   running endpoint.

For contributors editing the verifier, install pytest in the client environment
and run the focused CPU tests.

```bash
python3 -m pip install pytest
python3 -m pytest -q --confcutdir=benchmarks/tool_calling \
  benchmarks/tool_calling/e2e_verifier/service_tests
```

## Harness integration

The standalone client runs against an existing deployment. When integrating it
into CI, the external harness owns deployment readiness, artifact retention,
dashboards, cleanup, and notifications. Dynamo owns case selection, validators,
evaluator versions, scoring, and the `suite-result.json` contract.

Run Custom and BFCL through `benchmarks.tool_calling.e2e_verifier` in both
standalone and nightly workflows. The `manual`, `pr`, and `nightly` profiles
inherit the same `qualification` selection. Use the same verifier Dynamo SHA,
model profile, and request controls when comparing runs; a Dynamo release under
test can differ from the Dynamo checkout that supplies the verifier.

For Custom and BFCL, `summary.score` is `null` when execution is incomplete or
the score is invalid. Custom infrastructure and unclassified failures also
withhold the final score. A complete Custom run with behavioral failures still
reports its numeric score, independently of its compatibility verdict. The
standalone summary checks contract identity, selected coverage, and outcome
counts before displaying a percentage.

Update the [release score tables](../../docs/fern/pages/reference/general/tool-calling-verification.md)
manually from valid recorded results, preserving the tested build and verifier
SHA for each snapshot.
