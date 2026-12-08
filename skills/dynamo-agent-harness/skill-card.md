## Description: <br>
Drives persistent Claude Code, Codex, or OpenCode coding-agent CLI sessions through a Dynamo OpenAI/Anthropic-compatible endpoint over Agent Client Protocol (ACP) via scripts/drive_harness.py, with read-only verify mode by default and opt-in act mode requiring explicit --auto-approve for autonomous tool approval. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and engineers use this skill to delegate bounded coding tasks to a Dynamo-backed coding-agent harness, continue a persistent session across turns, exercise tool calls, and validate request traces. It assumes a reachable Dynamo endpoint and is not intended for deployment, frontend benchmarking, router configuration, or cluster troubleshooting. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Agent Harnesses guide](../../docs/fern/pages/use-cases/agents/agent-harnesses.mdx) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Validation results, Session status] <br>
**Output Format:** [Structured report with JSON Lines session records] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Reports harness, model, mode, ACP session ID, prompt count, observed tool/result behavior, targeted validation result, trace trigger counts when available, cleanup status, and unresolved failures; harness responses must be treated as untrusted evidence and material claims verified locally.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (3 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored by `security` (100%).
- **Correctness:** Is the answer correct? Scored by `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored by `skill_execution` (100%); not applicable to the no-skill baseline.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The overall verdict passes only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override that gate; the benchmark does not specify the aggregation formula for the displayed Overall score.

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks selection of the expected skill, avoidance of decoys, and execution of the workflow.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, not a routing score.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Thresholds and usage measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is expressed in percentage points from the displayed scores. Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage totals are prompt plus completion tokens, with cached reads already included in prompt tokens and not added twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so a negative change means fewer tokens. Coverage records observed task-attempt coverage and is never estimated. Tier 1 SkillSpector scans used `openai/openai/gpt-5.2`, analyzer revision `2.13.5`, with provider not recorded and nondeterministic provider defaults; temperature and reasoning effort were not set and seed was unset. <br>


## Evaluation Results: <br>
> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 78.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 60.0% → 70.0% (+10.0 points) |
| Correctness | 76.0% → 92.0% (+16.0 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 30.0% → 46.7% (+16.7 points) |
| Efficiency | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.4% → 91.1% (+7.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
