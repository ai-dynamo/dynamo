## Description: <br>
Benchmark and profile the local Dynamo frontend against mock workers using local topology management, aiperf load generation, offline artifact analysis, and optional CPU isolation and kernel profiling. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and performance engineers use this skill for local Dynamo frontend throughput/latency A/B tests and bottleneck profiling with mock workers, or to analyze saved aiperf and folded-stack artifacts. It does not target production GPU deployment, Kubernetes Nsight profiling, router-mode configuration, or cluster failure diagnosis. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [No] <br>
**Credential Type(s):** [None] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Skill Benchmark: dynamo-frontend-benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Files] <br>
**Output Format:** [Benchmark and profiling analysis, shell commands, aiperf JSONL artifacts, folded stack captures, and flamegraphs] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Mock-worker results exclude real GPU compute and do not model production backends. Privileged host changes require explicit user confirmation and rollback; traces may contain local paths or command arguments.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (3 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Overall:** The benchmark reports an overall score and gates PASS on every configured dimension passing for at least one supported agent; diagnostic lift does not override this gate.
- **Security:** Whether the skill is safe to use; scored by `security` (100%).
- **Correctness:** Whether the answer is correct; scored by `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored by `skill_execution` (100%).
- **Effectiveness:** Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether tool calls and token usage were productive; `skill_efficiency` (50%) plus `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks expected skill selection, decoy avoidance, and workflow execution.
- `skill_efficiency`: Tool-call productivity; this legacy wire identifier does not score routing, which belongs under Discoverability.
- `accuracy`: Final-answer correctness against the reference answer.
- `goal_accuracy`: Whether the user's goal was achieved.
- `behavior_check`: Whether expected workflow behavior was followed.
- `token_efficiency`: Actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Interpretation
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less, with intermediate values NEUTRAL. The separate per-task attempt pass threshold is 50%. Baseline means the same task attempted without the target skill; uplift is in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token usage totals are prompt plus completion, with cached reads already included in prompt tokens. Efficiency instead uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is observed, not estimated. <br>


## Evaluation Results: <br>
> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 74.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 60.0% → 70.0% (+10.0 points) |
| Correctness | 60.0% → 84.0% (+24.0 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 13.3% → 43.3% (+30.0 points) |
| Efficiency | 80.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.5% → 88.4% (+3.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
