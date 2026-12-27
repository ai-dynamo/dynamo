## Description: <br>
Profile Dynamo frontends, routers, or workers on Kubernetes with Nsight Operator, capture timed Nsight Systems windows, and verify reports for every expected pod. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and engineers use this skill to configure and run bounded profiling captures for selected Dynamo components on Kubernetes, collect per-pod reports, verify capture completeness, and clean up profiling resources. It also supports offline command plans that explicitly leave live readiness, capture, and reports unverified. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [Other [Kubernetes client credentials], API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Dynamo Nsight Operator profiling](../../docs/fern/pages/kubernetes/operations/nsight-operator-profiling.mdx) <br>
- [Skill benchmark and scoring methodology](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files, Analysis] <br>
**Output Format:** [Markdown with shell commands and YAML profile configurations, plus downloaded Nsight Systems report files for live captures] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Records observed labels and selectors, expected pods, restart approval, readiness gates, session and timing details, per-pod report locations, kernel checks, and cleanup commands. Capture windows are limited to 300 seconds; missing reports or worker kernel rows make a capture incomplete, and offline plans remain unverified.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
7 evaluation tasks (5 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Overall:** The publication verdict passes only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift does not override the dimension gate.
- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. This dimension is not applicable to a no-skill baseline.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` and `behavior_check`.
- **Efficiency:** Whether the run avoided wasted tool calls and token usage; 50% tool-call productivity (`skill_efficiency`) and 50% `token_efficiency`. Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The 50% attempt pass threshold is a separate per-task gate.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks expected skill selection, decoy avoidance, and workflow execution.
- `skill_efficiency`: Measures tool-call productivity using the legacy wire identifier; it does not score routing.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks adherence to the expected workflow behavior.
- `token_efficiency`: Measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Token-usage measures

Token totals include cached prompt reads and equal prompt plus completion tokens, without adding cached tokens twice. Efficiency instead uses `(prompt - cached) + completion`. Token delta is with-skill usage minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 83.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 92.9% → 78.6% (-14.3 points) |
| Correctness | 62.9% → 91.4% (+28.5 points) |
| Discoverability | 82.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.2% → 71.4% (+45.2 points) |
| Efficiency | 94.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.2% → 89.7% (+0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: repository pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
