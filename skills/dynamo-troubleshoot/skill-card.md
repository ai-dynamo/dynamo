## Description: <br>
Diagnose failed or unhealthy Dynamo deployments using read-only evidence collection. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and operators use this skill to diagnose failed or unhealthy Dynamo deployments from read-only cluster evidence or an existing debug bundle, identify a likely cause, and propose one reversible fix at a time without executing cluster mutations. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [Other [Kubernetes cluster credentials]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Failure decision tree](references/failure-decision-tree.md) <br>
- [Read-only Dynamo debug bundle collector](scripts/collect_dynamo_debug_bundle.py) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Files] <br>
**Output Format:** [Markdown diagnosis with a mandatory seven-field contract; locally collected text debug-bundle files when live collection is used] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Diagnosis includes Failure Class, Strongest Signal, Likely Cause, Smallest Reversible Fix, Next Command, What Was Ruled Out, and Safe To Continue?. Remediation commands are proposed for user review, never executed. Offline bundles are supported without live cluster probes. Collection uses best-effort redaction; the benchmark warns that sensitive values may still be persisted locally.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (3 positive, 3 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Overall:** Aggregate score shown in Results at a Glance; the benchmark does not specify its aggregation formula. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift does not override the verdict gate.
- **Security:** Whether the skill is safe to use; scored using `security` (100%).
- **Correctness:** Whether the answer is correct; scored using `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored using `skill_execution` (100%). It is not applicable to a no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the skill avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `skill_execution`: Checks expected skill selection, avoidance of decoys, and workflow execution.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether the expected workflow behavior was followed.
- `skill_efficiency`: Measures tool-call productivity; this legacy wire identifier does not score routing.
- `token_efficiency`: Measures actual uncached prompt plus completion usage, calculated as `(prompt - cached) + completion`; contributes 50% of Efficiency.

### Interpretation and usage measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The 50% per-task attempt pass threshold is a separate gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed skill-assisted and baseline scores, in percentage points. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports prompt plus completion tokens, including cached reads within prompt tokens without adding them twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values indicate fewer tokens. Coverage records observed attempts and is never estimated. Tier 1 findings are static-validation observations, Tier 2 findings concern semantic deduplication, and Tier 3 records live agent evaluation. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 77.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 50.0% → 75.0% (+25.0 points) |
| Correctness | 63.3% → 80.0% (+16.7 points) |
| Discoverability | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.9% → 50.0% (+27.1 points) |
| Efficiency | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.3% → 90.0% (+1.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
