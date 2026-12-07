# Skill Benchmark: dynamo-router-starter

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-router-starter`
- Validation status: `passed`
- Evaluation date: 2026-12-05
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (3 positive, 3 negative)
- Dataset digest: `sha256:cb06c20266c1618dfe8e1e53d586f60d08f3cb443e37f3e90cde2efaf21cba3e` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261205_002157_1085_8ddd8c47b162`
- Source digest: `sha256:2d317671e5190ea19f1cdda626708037da1f7d21f627aecf9e6d8f90d5a1f3dd` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dynamo-router-starter | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-router-starter | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-router-starter | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-router-starter | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-router-starter | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dynamo-router-starter`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 95.5% — baseline ran, but no comparable score was available; uplift unavailable | 83.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 91.7% (±0.0 points) | 50.0% → 75.0% (+25.0 points) |
| Correctness | 53.3% → 100.0% (+46.7 points) | 60.0% → 86.7% (+26.7 points) |
| Discoverability | 96.7% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 25.6% → 100.0% (+74.4 points) | 30.0% → 69.5% (+39.5 points) |
| Efficiency | 89.3% — baseline ran, but no comparable score was available; uplift unavailable | 95.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 89.5% → 92.2% (+2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.5% → 91.0% (+3.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,185,884 | 1,757,213 | -571,329 | -32.51% | skill 6/6; base 6/6 |
| claude-code | compare-roundrobin-vs-kv | 295,616 | 603,754 | -308,138 | -51.04% | skill 1/1; base 1/1 |
| claude-code | enable-kv-routing | 253,204 | 265,476 | -12,272 | -4.62% | skill 1/1; base 1/1 |
| claude-code | neg-deploy-recipe | 129,281 | 306,203 | -176,922 | -57.78% | skill 1/1; base 1/1 |
| claude-code | neg-router-500s-workers-missing | 130,193 | 196,854 | -66,661 | -33.86% | skill 1/1; base 1/1 |
| claude-code | neg-validate-nixl | 129,051 | 191,450 | -62,399 | -32.59% | skill 1/1; base 1/1 |
| claude-code | router-health-check | 248,539 | 193,476 | +55,063 | +28.46% | skill 1/1; base 1/1 |
| codex | All cases | 449,482 | 709,146 | -259,664 | -36.62% | skill 6/6; base 6/6 |
| codex | compare-roundrobin-vs-kv | 48,671 | 103,464 | -54,793 | -52.96% | skill 1/1; base 1/1 |
| codex | enable-kv-routing | 120,131 | 207,088 | -86,957 | -41.99% | skill 1/1; base 1/1 |
| codex | neg-deploy-recipe | 93,637 | 99,217 | -5,580 | -5.62% | skill 1/1; base 1/1 |
| codex | neg-router-500s-workers-missing | 44,851 | 111,022 | -66,171 | -59.60% | skill 1/1; base 1/1 |
| codex | neg-validate-nixl | 61,788 | 100,874 | -39,086 | -38.75% | skill 1/1; base 1/1 |
| codex | router-health-check | 80,404 | 87,481 | -7,077 | -8.09% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,635,366 | 2,466,359 | -830,993 | -33.69% | skill 12/12; base 12/12 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 6 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network. (LP3): MCP Least Privilege: Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network. (`SKILL.md:1`)
- **LOW** QUALITY/quality_discoverability: Description very long (485 chars, recommend 50-150) (`skills/dynamo-router-starter/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/dynamo-router-starter/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Structured output is used but no dedicated Output Format section is documented (`skills/dynamo-router-starter/SKILL.md`)
- **LOW** SCRIPT_LINT/magic_numbers: check_router_health.py contains magic numbers (`skills/dynamo-router-starter/scripts/check_router_health.py`)
- 1 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
