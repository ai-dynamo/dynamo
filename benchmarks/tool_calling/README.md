# E2E tool-calling verification

Validate an **already-running Dynamo endpoint** when checking an existing model,
an image or parser change, or new-model support. One command runs **Custom and
BFCL**, then generates scores, a PR summary, and a report archive.

See the [Dynamo verification scores](../../docs/fern/pages/reference/general/tool-calling-verification.md)
for recorded Custom and BFCL results by model and Dynamo backend, including
sidecars. The tables are updated manually for each release and identify the
Dynamo build under test separately from the verifier commit.
The initial scorecard searches all recorded nightlies for each model, backend,
and suite's latest valid result; source IDs preserve its actual date, build,
and verifier revision.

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
python3 benchmarks/tool_calling/utils/run_verification.py \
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
python3 benchmarks/tool_calling/utils/run_verification.py \
  --base-url http://127.0.0.1:18373/v1 \
  --model google/gemma-4-E4B-it \
  --runtime dynamo-vllm
```

### Optional settings

- `--output-dir PATH`: use a chosen empty results directory.
- `--deployment TEXT`: add build/parser/checkpoint details to the PR summary;
  omitted details are marked `not recorded`.
- `--request-contract-json JSON`: override the selected profile's template
  controls for **Custom only**. Normally omit it to use the profile defaults.
- `--dry-run`: plan both suites without requests or Docker.
- `--help`: show all arguments.

### Model profiles

Existing and new models use the same command. Selection follows the served model
name; unknown families or aliases fall back to `generic`. That baseline assumes
switchable reasoning. Always-on or non-reasoning models need matching expectations
before a score can qualify them. See [model profiles and coverage](REFERENCE.md#new-models-and-profiles)
for request controls, vision capabilities, and adding family-specific coverage.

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

For comparisons, run the command once per endpoint and disclose differences in
model, verifier commit, coverage, controls, and deployment. See the
[reference](REFERENCE.md) for detailed coverage, known verifier limitations,
failure categories, and contributor checks.
