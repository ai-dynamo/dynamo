# Skill Benchmark: dynamo-deploy-recipe

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-deploy-recipe`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (4 positive, 2 negative)
- Dataset digest: `sha256:b56bf71c2cdcb0fcb17dfe3ac88cb957140924538fad66901b4d9bf15aaccee9` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_013351_351_71006c26d98b`
- Source digest: `sha256:0dcb50a0a42a0008a9dc7352afa7a12a01cfddf55d12434916fc650e5472c1a3` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dynamo-deploy-recipe | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-deploy-recipe | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-deploy-recipe | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-deploy-recipe | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-deploy-recipe | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dynamo-deploy-recipe`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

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

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 549,211 | 439,363 | +109,848 | +25.00% | skill 6/6; base 6/6 |
| codex | config-engagement-evidence | 47,731 | 69,528 | -21,797 | -31.35% | skill 1/1; base 1/1 |
| codex | gaie-direct-routing-400 | 38,746 | 57,033 | -18,287 | -32.06% | skill 1/1; base 1/1 |
| codex | neg-find-recipe | 31,991 | 110,420 | -78,429 | -71.03% | skill 1/1; base 1/1 |
| codex | neg-interconnect-check | 83,272 | 89,167 | -5,895 | -6.61% | skill 1/1; base 1/1 |
| codex | pending-pod-taint-triage | 70,665 | 17,723 | +52,942 | +298.72% | skill 1/1; base 1/1 |
| codex | standalone-dgd-deploy-plan | 276,806 | 95,492 | +181,314 | +189.87% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 549,211 | 439,363 | +109,848 | +25.00% | skill 6/6; base 6/6 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 12 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 3 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/kubernetes-recipe-workflow.md:
  "# Optimization-loop mode:" in SKILL.md (lines 93-116)
  vs "## Artifact Setup" in references/kubernetes-recipe-workflow.md (lines 10-16) (`SKILL.md:93`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/kubernetes-recipe-workflow.md:
  "### 2. Validate The Assigned DGD" in SKILL.md (lines 122-129)
  vs "## Read-Only Preflight" in references/kubernetes-recipe-workflow.md (lines 17-30) (`SKILL.md:122`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found within SKILL.md:
  "### 7. Smoke Test" in SKILL.md (lines 316-318)
  vs "### 7. Smoke Test" in SKILL.md (lines 319-319) (`SKILL.md:316`)
- **MEDIUM** QUALITY/quality_efficiency: Large skill (7051 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/dynamo-deploy-recipe/SKILL.md`)
- **MEDIUM** SECURITY/Skill instructs destructive Kubernetes deletion (retiring a previous DGD) and other cluster mutations, but does not include a clear up-front user-facing warning in the Purpose/Execution Modes section that it will apply and may delete Kubernetes resources; warnings appear later and may be missed. (SQP-2): Output Handling: Skill instructs destructive Kubernetes deletion (retiring a previous DGD) and other cluster mutations, but does not include a clear up-front user-facing warning in the Purpose/Execution Modes section that it will apply and may delete Kubernetes resources; warnings appear later and may be missed. (`SKILL.md:21`)
- 10 additional finding(s) are available in the full evaluation artifacts.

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
