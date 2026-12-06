# Skill Benchmark: deploy-dynamo-recipe

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `deploy-dynamo-recipe`
- Validation status: `passed`
- Evaluation date: 2026-12-05
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (4 positive, 2 negative)
- Dataset digest: `sha256:c5fb91e0ceb95fc95f2bac38e94d28ecf15fb57b06e6151b508323f1a92cbfee` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261205_001207_722_c293eccf8a98`
- Source digest: `sha256:0bb3853df74a7db4efdf8c0cd73bb8108cdfdbb7af1227a844983284692a476a` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| deploy-dynamo-recipe | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| deploy-dynamo-recipe | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| deploy-dynamo-recipe | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| deploy-dynamo-recipe | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| deploy-dynamo-recipe | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `deploy-dynamo-recipe`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.7% — baseline ran, but no comparable score was available; uplift unavailable | 81.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 91.7% (±0.0 points) | 83.3% → 75.0% (-8.3 points) |
| Correctness | 66.7% → 96.7% (+30.0 points) | 60.0% → 83.3% (+23.3 points) |
| Discoverability | 98.8% — baseline ran, but no comparable score was available; uplift unavailable | 91.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 33.3% → 88.9% (+55.6 points) | 38.9% → 75.0% (+36.1 points) |
| Efficiency | 92.6% — baseline ran, but no comparable score was available; uplift unavailable | 81.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 90.6% → 91.1% (+0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.9% → 87.1% (+0.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,024,494 | 4,468,674 | -3,444,180 | -77.07% | skill 6/6; base 6/6 |
| claude-code | config-engagement-evidence | 160,995 | 152,488 | +8,507 | +5.58% | skill 1/1; base 1/1 |
| claude-code | gaie-direct-routing-400 | 73,350 | 153,152 | -79,802 | -52.11% | skill 1/1; base 1/1 |
| claude-code | neg-find-recipe | 186,900 | 3,756,483 | -3,569,583 | -95.02% | skill 1/1; base 1/1 |
| claude-code | neg-interconnect-check | 161,403 | 159,917 | +1,486 | +0.93% | skill 1/1; base 1/1 |
| claude-code | pending-pod-taint-triage | 73,294 | 59,675 | +13,619 | +22.82% | skill 1/1; base 1/1 |
| claude-code | standalone-dgd-deploy-plan | 368,552 | 186,959 | +181,593 | +97.13% | skill 1/1; base 1/1 |
| codex | All cases | 583,210 | 424,301 | +158,909 | +37.45% | skill 6/6; base 6/6 |
| codex | config-engagement-evidence | 47,689 | 69,589 | -21,900 | -31.47% | skill 1/1; base 1/1 |
| codex | gaie-direct-routing-400 | 80,375 | 57,156 | +23,219 | +40.62% | skill 1/1; base 1/1 |
| codex | neg-find-recipe | 41,920 | 37,537 | +4,383 | +11.68% | skill 1/1; base 1/1 |
| codex | neg-interconnect-check | 74,625 | 104,756 | -30,131 | -28.76% | skill 1/1; base 1/1 |
| codex | pending-pod-taint-triage | 70,726 | 32,922 | +37,804 | +114.83% | skill 1/1; base 1/1 |
| codex | standalone-dgd-deploy-plan | 267,875 | 122,341 | +145,534 | +118.96% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,607,704 | 4,892,975 | -3,285,271 | -67.14% | skill 12/12; base 12/12 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 5 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/kubernetes-recipe-workflow.md:
  "### 2. Validate The Assigned DGD" in SKILL.md (lines 122-129)
  vs "## Read-Only Preflight" in references/kubernetes-recipe-workflow.md (lines 17-30) (`SKILL.md:122`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/run-artifacts.md:
  "## Required Output" in SKILL.md (lines 356-384)
  vs "## Required Files" in references/run-artifacts.md (lines 32-51) (`SKILL.md:356`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/kubernetes-recipe-workflow.md:
  "# Optimization-loop mode:" in SKILL.md (lines 93-116)
  vs "## Artifact Setup" in references/kubernetes-recipe-workflow.md (lines 10-16) (`SKILL.md:93`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found within SKILL.md:
  "### 7. Smoke Test" in SKILL.md (lines 316-318)
  vs "### 7. Smoke Test" in SKILL.md (lines 319-319) (`SKILL.md:316`)
- **MEDIUM** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/kubernetes-recipe-workflow.md:
  "### 3. Retire The Previous Iteration" in SKILL.md (lines 173-203)
  vs "## Apply Sequence" in references/kubernetes-recipe-workflow.md (lines 31-51) (`SKILL.md:173`)
- 7 additional finding(s) are available in the full evaluation artifacts.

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
