# Skill Benchmark: dynamo-router-starter

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-router-starter`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (3 positive, 3 negative)
- Dataset digest: `sha256:dbb374812be6c636399ddacb2efcc7f0e8313a288b4eec5c7377243a4c375052` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_210458_2061_0d50fddaedec`
- Source digest: `sha256:b4680d2083395085ce6c690742da5bde1269b16eb8a7776aed1bdc3832c93b9c` (skill-evaluator-source-tree/2)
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
| Overall | 94.4% — baseline ran, but no comparable score was available; uplift unavailable | 76.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 83.3% → 100.0% (+16.7 points) | 58.3% → 58.3% (±0.0 points) |
| Correctness | 53.3% → 96.7% (+43.4 points) | 46.7% → 83.3% (+36.6 points) |
| Discoverability | 96.0% — baseline ran, but no comparable score was available; uplift unavailable | 86.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.8% → 86.1% (+63.3 points) | 31.7% → 58.3% (+26.6 points) |
| Efficiency | 93.0% — baseline ran, but no comparable score was available; uplift unavailable | 95.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.0% → 92.7% (-1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.6% → 90.2% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 883,297 | 757,415 | +125,882 | +16.62% | skill 6/6; base 6/6 |
| claude-code | compare-roundrobin-vs-kv | 192,498 | 172,702 | +19,796 | +11.46% | skill 1/1; base 1/1 |
| claude-code | enable-kv-routing | 174,935 | 158,196 | +16,739 | +10.58% | skill 1/1; base 1/1 |
| claude-code | neg-deploy-recipe | 103,388 | 124,025 | -20,637 | -16.64% | skill 1/1; base 1/1 |
| claude-code | neg-router-500s-workers-missing | 139,487 | 99,603 | +39,884 | +40.04% | skill 1/1; base 1/1 |
| claude-code | neg-validate-nixl | 157,976 | 128,358 | +29,618 | +23.07% | skill 1/1; base 1/1 |
| claude-code | router-health-check | 115,013 | 74,531 | +40,482 | +54.32% | skill 1/1; base 1/1 |
| codex | All cases | 602,256 | 994,497 | -392,241 | -39.44% | skill 6/6; base 6/6 |
| codex | compare-roundrobin-vs-kv | 50,457 | 86,837 | -36,380 | -41.89% | skill 1/1; base 1/1 |
| codex | enable-kv-routing | 200,752 | 430,125 | -229,373 | -53.33% | skill 1/1; base 1/1 |
| codex | neg-deploy-recipe | 100,104 | 127,528 | -27,424 | -21.50% | skill 1/1; base 1/1 |
| codex | neg-router-500s-workers-missing | 106,108 | 152,186 | -46,078 | -30.28% | skill 1/1; base 1/1 |
| codex | neg-validate-nixl | 61,632 | 123,914 | -62,282 | -50.26% | skill 1/1; base 1/1 |
| codex | router-health-check | 83,203 | 73,907 | +9,296 | +12.58% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,485,553 | 1,751,912 | -266,359 | -15.20% | skill 12/12; base 12/12 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (execution_successful=false; analysis status failed; agent-control analysis limitation; required analyzer unavailable; unexplained incomplete analysis; exit code 2): SKILL.md [meta; llm_connection_retries_exhausted; OpenAIAPIError; analyzers=meta_analyzer]: Transient LLM provider failure persisted after bounded retries.; SKILL.md [semantic_runtime; semantic_runtime_incomplete]: Requested semantic analysis did not produce complete per-source runtime telemetry.; references/router-modes.md [semantic; llm_connection_retries_exhausted; OpenAIAPIError; analyzers=semantic_security_discovery]: Transient LLM provider failure persisted after bounded retries.; and 7 more; tool detail: WARNING [skillspector.llm_analyzer_base] LLM_REQUEST_FAILURE {"configured_output_cap": 128000, "error_class": "InternalServerError", "estimated_input_budget": 750000, "estimated_prompt_tokens": 1366,  (`.`)
- **MEDIUM** SECURITY/Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network. (LP3): MCP Least Privilege: Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network. (`SKILL.md:1`)
- **LOW** QUALITY/quality_discoverability: Description very long (617 chars, recommend 50-150) (`skills/dynamo-router-starter/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/dynamo-router-starter/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Structured output is used but no dedicated Output Format section is documented (`skills/dynamo-router-starter/SKILL.md`)
- 2 additional finding(s) are available in the full evaluation artifacts.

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
