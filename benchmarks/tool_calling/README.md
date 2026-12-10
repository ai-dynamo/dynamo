# E2E tool-calling validation for model contributors

Use this guide when your model is **already running behind a Dynamo endpoint**.
Run the verifier from a separate client checkout, then share the scores and
evidence in your model-support or parser PR. You do not need to deploy another
model, install Dynamo on the client, or have a GPU on the client.

The two suites measure different things. **Custom** checks API and parser
behavior in streaming and nonstreaming modes. **BFCL** scores a fixed subset of
tool-calling tasks. Report both scores separately, together with their execution
status and verdict.

## Before you start

Have these ready:

- A Bash shell, Git, curl, Python **3.11 or newer**, and a writable client directory.
- The endpoint's OpenAI-compatible base URL, ending in `/v1`, reachable from the
  client, and the exact served model ID returned by `GET /v1/models`.
- The deployed Dynamo image digest or commit, parser version/commit, and
  checkpoint/template revision. The verifier cannot discover these for you.
- The model's supported thinking controls and capabilities. Check
  [new models and profiles](#new-models-and-profiles) before interpreting a score.
- For **BFCL only**: a Linux Docker host with a running daemon, host networking,
  pull access to the pinned evaluator image, and connectivity from that host to
  the endpoint. Custom needs only the Python client dependencies below.

Keep the candidate deployment running throughout the tests. The verifier sends
requests and writes local artifacts; it does not deploy or change the server.

<a id="standalone-client-setup"></a>

## 1. Prepare a separate client checkout

The verifier is maintained in [PR #13363](https://github.com/ai-dynamo/dynamo/pull/13363)
on `ibhosale/e2e-verifier`. Run the remaining commands from this checkout's root,
in the same shell with the virtual environment active.

Check `python3 --version` first. If it is older than 3.11, use an installed
Python 3.11+ interpreter instead of `python3` when creating the environment.

```bash
git clone --single-branch --branch ibhosale/e2e-verifier \
  https://github.com/ai-dynamo/dynamo.git dynamo-e2e-verifier
cd dynamo-e2e-verifier
python3 -m venv .venv-e2e
source .venv-e2e/bin/activate
python3 -m pip install -r benchmarks/tool_calling/requirements.txt
```

<a id="agent-workflow-for-an-existing-deployment"></a>

## 2. Set your deployment inputs

Replace **every `<...>` placeholder** below with your deployment's values.
Use the actual served model ID, including a custom alias if that is what the
endpoint exposes. `--runtime` labels the report; it does not select or launch a
backend. Examples include `dynamo-vllm`, `dynamo-sglang`, and a sidecar runtime.

The request-contract example assumes a model with switchable reasoning that
accepts `chat_template_kwargs.enable_thinking`. Replace those keys and values
with controls supported by your deployment; they are not universal defaults.

```bash
export E2E_BASE_URL='http://<host>:<port>/v1'
export E2E_MODEL='<exact-served-model-id>'
export E2E_RUNTIME='dynamo-vllm'
export E2E_DEPLOYMENT='<Dynamo image/commit; parser version/commit; checkpoint and template revisions>'
export E2E_REQUEST_CONTRACT='{"enabled":{"enable_thinking":true},"disabled":{"enable_thinking":false}}'

curl --fail --silent --show-error "$E2E_BASE_URL/models"
export E2E_RUN_DIR="$(mktemp -d /tmp/dynamo-e2e.XXXXXX)"
printf 'Results directory: %s\n' "$E2E_RUN_DIR"
```

Confirm that `E2E_MODEL` appears in the response before proceeding. Save the
inputs and verifier commit with the run so reviewers can identify what was tested:

If you edit verifier profiles or cases for the new model, commit those changes
before recording the verifier SHA. For uncommitted experiments, retain the patch
and any new files with the artifacts and disclose them in the PR; the SHA alone
does not identify those changes.

```bash
python3 - <<'PY'
import json
import os
import subprocess
from pathlib import Path

context = {
    "base_url": os.environ["E2E_BASE_URL"],
    "model": os.environ["E2E_MODEL"],
    "runtime": os.environ["E2E_RUNTIME"],
    "deployment": os.environ["E2E_DEPLOYMENT"],
    "request_contract": json.loads(os.environ["E2E_REQUEST_CONTRACT"]),
    "verifier_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
}
Path(os.environ["E2E_RUN_DIR"], "run-context.json").write_text(
    json.dumps(context, indent=2) + "\n"
)
PY
```

### New models and profiles

Custom selects its case profile from `--model`. Check the resolved profile in
the next step, especially for a new family or custom served alias.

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

The `enabled` and `disabled` objects merge into the cases' existing
`chat_template_kwargs`. They do not replace the profile, remove existing keys,
set top-level request fields such as `reasoning_effort`, or change reasoning
expectations. Empty objects retain the original controls.

Declare `capabilities:["vision"]` in the request contract only for a deployment
that supports image inputs; it adds eight cases in both modes. See
[Custom flow](#custom-flow) for the full request contract.

## 3. Check the planned coverage

This resolves the profile and request settings without sending model requests.

```bash
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite custom \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --request-contract-json "$E2E_REQUEST_CONTRACT" \
  --output-dir "$E2E_RUN_DIR/plan" \
  --dry-run

python3 - "$E2E_RUN_DIR/plan/suite-result.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
coverage = result["coverage"]
print(json.dumps({
    "case_profile": coverage["resolved_case_profile"],
    "cases": coverage["resolved_case_count"],
    "records": sum(coverage[key] for key in (
        "generic_record_count", "model_specific_record_count",
        "complete_profile_record_count", "capability_record_count"
    )),
    "modes": coverage["modes"],
    "capabilities": coverage["applied_capabilities"],
    "planned_command": result["artifacts"]["command"],
}, indent=2))
PY
```

Check the printed profile, cases, modes, capabilities, and request controls.
The text-only generic selection has **72 cases and 144 records**: each case
runs once in each mode. Other profiles and capabilities can change that count.
The exact IDs are in `plan/custom-case-ids.json`. A dry-run has
`execution_status: planned` and `verdict: inconclusive`; it has no test score.

<a id="run-the-verifier"></a>

## 4. Run Custom, then BFCL

Run Custom against the same endpoint and inputs. Its output goes into a fresh
`custom/` directory, separate from the dry-run.

```bash
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite custom \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --request-contract-json "$E2E_REQUEST_CONTRACT" \
  --output-dir "$E2E_RUN_DIR/custom"
```

If the BFCL prerequisites are available, run its **50 cases across eight
categories** on the same deployment:

```bash
python3 -m benchmarks.tool_calling.e2e_verifier \
  --suite bfcl \
  --profile qualification \
  --base-url "$E2E_BASE_URL" \
  --model "$E2E_MODEL" \
  --runtime "$E2E_RUNTIME" \
  --output-dir "$E2E_RUN_DIR/bfcl"
```

`E2E_REQUEST_CONTRACT` configures **Custom only**. BFCL uses the evaluator's own
request settings; `bfcl/bfcl-http-trace.jsonl` records the requests it sent.
If you cannot run BFCL, share the Custom result and state why BFCL was not run.

Allow for model latency and endpoint load; the configured suite budgets are
12 minutes for Custom and 30 minutes for BFCL. A command returning `0` means
execution completed or was planned, not that qualification passed. Exit `2`
indicates a setup or execution problem. Preserve the error output and continue
to the reporting step; early setup errors may leave no `suite-result.json`.
For a rerun or comparison endpoint, start a new `E2E_RUN_DIR` and record its
inputs again.

<a id="final-report-and-artifacts"></a>

## 5. Open the report and interpret the scores

If Custom produced a report, open
`$E2E_RUN_DIR/custom/site/models/qualification/index.html` in a browser.
If setup failed before that file was created, continue to the PR summary and
include the error. The report shows failure categories, passed/failed records,
and separate streaming and nonstreaming results for each case. Expand a case to
see its request, parsed response, raw API response, and multi-turn trace where
applicable.

| Artifact | Path relative to `E2E_RUN_DIR` |
|---|---|
| Recorded deployment inputs and verifier commit | `run-context.json` |
| Custom status, verdict, score, coverage, and failure counts | `custom/suite-result.json` |
| Custom HTML report | `custom/site/models/qualification/index.html` |
| Custom detailed summary, all records, and failures | `custom/site/models/qualification/artifacts/` |
| Custom raw runs | `custom/raw-runs/` |
| BFCL status, score, coverage, and evaluator provenance | `bfcl/suite-result.json` |
| BFCL requests/responses and HTTP failures | `bfcl/bfcl-http-trace.jsonl`, `bfcl/bfcl-http-failures.jsonl` |

Report **two scores**, not a combined number:

- **Custom pass rate:** passed records / selected records. The HTML marks a
  record failed for any failed assertion, including model-quality checks.
  The separate compatibility `verdict` is determined by the failure categories.
- **BFCL score:** correct cases / selected cases in this bounded BFCL v3 subset.
  It is not an official full-benchmark score. The default verdict is
  `inconclusive` because the profile defines no acceptance threshold.
- **Execution status:** only `complete` results have a final score. Report
  `planned`, `incomplete`, `error`, or an unavailable result explicitly; do not
  present a partial numeric score as a completed run.

A completed run can have a failing verdict. For example, our live client
validation produced Custom **129/144 (89.58%), verdict `fail`**, and BFCL
**38/50 (76%), verdict `inconclusive`**, against `google/gemma-4-E4B-it`.
Those are observed example results, not acceptance thresholds.

Failure categories are verifier attributions. Keep failed records visible and
link their evidence rather than changing expectations to raise a score. At this
revision, intentionally truncated streaming calls can report
`invalid_arguments_json` for partial arguments despite
`finish_reason: length`; note that verifier limitation when relevant.

## 6. Generate and share your PR results

This command reads the saved inputs and actual result files and writes
`$E2E_RUN_DIR/pr-summary.md`. It includes separate scores, completion counts,
verdicts, failure-category counts, and selection hashes. Missing or incomplete
results receive no final percentage.

```bash
python3 - "$E2E_RUN_DIR" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
context = json.loads((root / "run-context.json").read_text())

def cell(value):
    return str(value if value is not None else "—").replace("|", r"\|").replace("\n", " ")

lines = [
    "### Tool-calling validation", "",
    f'- Model: `{cell(context["model"])}`',
    f'- Runtime: `{cell(context["runtime"])}`',
    f'- Deployment: {cell(context["deployment"])}',
    f'- Verifier commit: `{context["verifier_commit"]}`',
    '- Qualification profile: `qualification`',
    f'- Custom request contract: `{json.dumps(context["request_contract"], sort_keys=True)}`',
    "",
    "| Suite | Execution | Completed / selected | Passed / selected | Score | Verdict |",
    "|---|---|---:|---:|---:|---|",
]
details = []
for suite in ("custom", "bfcl"):
    path = root / suite / "suite-result.json"
    try:
        result = json.loads(path.read_text())
        if not isinstance(result, dict) or result.get("suite") != suite:
            raise ValueError(f"expected a {suite} suite result")
    except (OSError, ValueError) as exc:
        result = {"execution_status": "result unavailable", "error": str(exc)}
    if "suite" in result and (
        result.get("model") != context["model"]
        or result.get("runtime") != context["runtime"]
    ):
        raise SystemExit(f"{suite}: results do not match run-context.json; use a fresh run directory.")
    state = result.get("execution_status", "unknown")
    summary = result.get("summary") or {}
    score = summary.get("score")
    valid_score = (
        state == "complete" and isinstance(score, (int, float))
        and not isinstance(score, bool) and math.isfinite(score) and 0 <= score <= 1
    )
    completed = f'{summary.get("completed", "—")}/{summary.get("total", "—")}'
    passed = f'{summary.get("passed", "—")}/{summary.get("total", "—")}' if state == "complete" else "—"
    percentage = f"{score:.2%}" if valid_score else "—"
    lines.append("| " + " | ".join(cell(v) for v in (
        suite, state, completed, passed, percentage, result.get("verdict")
    )) + " |")
    provenance = result.get("provenance") or {}
    coverage = result.get("coverage") or {}
    if suite == "custom" and "suite" in result:
        details.append(f'- Custom case profile: `{coverage.get("resolved_case_profile", "unavailable")}`')
        details.append(f'- Custom capabilities: `{json.dumps(coverage.get("applied_capabilities", []))}`')
    details.append(
        f'- {suite} selection hash: `{provenance.get("selection_hash", "unavailable")}`'
    )
    categories = summary.get("failure_categories")
    if categories:
        details.append(f'- {suite} failure categories: `{json.dumps(categories, sort_keys=True)}`')
    if result.get("error"):
        details.append(f'- {suite} execution issue: {cell(result["error"])}')
lines += [""] + details + [
    "",
    "- Artifacts: **replace with uploaded HTML report and JSON evidence links**.",
    "- Applicability/limitations: **state profile fit, unavailable suites, and any unresolved limits**.",
    "",
]
output = root / "pr-summary.md"
output.write_text("\n".join(lines))
print(output.read_text())
print(f"Saved: {output}")
PY
```

Before pasting the summary into your PR, replace the two bold placeholders with
the actual artifact links and applicability notes. If a result is unavailable,
state whether you skipped the suite or it failed during setup. Include the
checkpoint/template revisions and parser version in the recorded deployment
description; the test commit identifies the verifier, not the deployed candidate.

The verifier creates **local files**, not a hosted dashboard URL. Upload the
results folder through your PR's CI artifacts or your artifact store, or have the
testing agent return it as a download. Preserve the complete Custom `site/` tree
so the HTML's relative JSON links work. To package the run:

```bash
tar -czf "$E2E_RUN_DIR.tar.gz" -C "$E2E_RUN_DIR" .
printf 'PR summary: %s/pr-summary.md\nArchive: %s.tar.gz\n' "$E2E_RUN_DIR" "$E2E_RUN_DIR"
```

Retain or upload the archive before the temporary directory is cleaned. Share
the summary and a link to the archived evidence. A human or agent running these
instructions should return those artifacts even when the verdict is not a pass.

For a candidate-versus-baseline comparison, repeat the workflow using a separate
run directory per endpoint. Keep the checkpoint, verifier commit, selected cases,
capabilities, and request settings comparable; disclose any differences.

## Reference

The sections below describe the fixed coverage, validators, and extension points.
They are not additional steps required to run the workflow above.

### Qualification profile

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

### Custom flow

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

#### Failure taxonomy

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

Unknown model names and unrecognized served aliases resolve to `generic`.
The generic profile includes thinking-on/off controls and assertions that
thinking-off cases contain no reasoning. An always-on model needs a matching
profile and reasoning expectations before its score can qualify the deployment.
Empty request-contract objects retain the original controls. Register model
names and aliases in [`custom/model_profiles.py`](custom/model_profiles.py),
then update the case definitions and qualification selection as needed.

### BFCL flow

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

### Result contract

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

### Code map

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

### Extend coverage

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

### Harness integration

The standalone client runs against an existing deployment. When integrating it
into CI, the external harness owns deployment readiness, artifact retention,
dashboards, cleanup, and notifications. Dynamo owns case selection, validators,
evaluator versions, scoring, and the `suite-result.json` contract.
