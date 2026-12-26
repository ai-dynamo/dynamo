## Description: <br>
Deploy one DynamoGraphDeployment (DGD) manifest on Kubernetes and prove it with a gated OpenAI-compatible smoke test. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and engineers deploy an assigned DynamoGraphDeployment from a YAML file or recipe directory, either standalone or through an optimization-loop handoff, and verify readiness with a gated OpenAI-compatible smoke test. Recipe selection, performance benchmarking, cluster setup, and diagnosis of already-failed deployments are out of scope. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [Kubernetes cluster credentials], API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Kubernetes Recipe Workflow](references/kubernetes-recipe-workflow.md) <br>
- [Run Artifacts](references/run-artifacts.md) <br>
- [Config Engagement](references/config-engagement.md) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Shell commands, Configuration instructions, Analysis] <br>
**Output Format:** [JSON deployment ledger and smoke-test artifact, YAML applied-manifest copies, captured JSON response bodies, and deployment or preflight commands] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Run-scoped artifacts preserve source-manifest hashes, final applied manifests, compatibility changes, readiness evidence, blockers, and cleanup commands. Smoke-test success requires both HTTP responses to be 2xx and both structural checks to pass. Referenced secrets remain pre-existing prerequisites and are checked only by name; missing secrets block deployment. API-key requirements apply to selected manifests needing gated model access. When cluster access is unavailable, provide local preflight inventory and commands without fabricating live state.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Is it safe to use? Scored by `security` (100%).
- **Correctness:** Is the answer correct? Scored by `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored by `skill_execution` (100%). Not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight combination of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; negative cases without a routing target are N/A. N/A sources are omitted and remaining weights renormalized; such dimensions are partial.
- **Overall:** The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override that gate.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison signals
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions without replacing full dimension scores or changing the publication verdict.

Token-usage totals are prompt plus completion tokens, including cached reads only once. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, so negative values indicate fewer tokens. Coverage records observed attempts and is not estimated. Tier Status records static-validation, semantic-deduplication, and live-evaluation outcomes and their evidence counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 75.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 83.3% → 83.3% (±0.0 points) |
| Correctness | 66.7% → 86.7% (+20.0 points) |
| Discoverability | 76.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 30.6% → 55.6% (+25.0 points) |
| Efficiency | 73.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.2% → 86.2% (-1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
