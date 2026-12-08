# Skill Benchmark: dynamo-interconnect-check

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-interconnect-check`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (3 positive, 3 negative)
- Dataset digest: `sha256:424b91efd53e43f1370fa3fdef9d7fa8ce42695294189bfd6156cf5ab22d41bb` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_205819_1665_edbd62df7621`
- Source digest: `sha256:ac001ccd503a926d0ea288eb71f72644690122db3869f9c0b8e607633bde9dd2` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dynamo-interconnect-check | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-interconnect-check | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-interconnect-check | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-interconnect-check | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-interconnect-check | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dynamo-interconnect-check`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.0% — baseline ran, but no comparable score was available; uplift unavailable | 84.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 100.0% (+8.3 points) | 58.3% → 83.3% (+25.0 points) |
| Correctness | 43.3% → 96.7% (+53.4 points) | 46.7% → 83.3% (+36.6 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.7% → 77.8% (+51.1 points) | 32.8% → 73.3% (+40.5 points) |
| Efficiency | 97.3% — baseline ran, but no comparable score was available; uplift unavailable | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 95.4% → 94.7% (-0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.3% → 90.0% (+6.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 821,523 | 759,418 | +62,105 | +8.18% | skill 6/6; base 6/6 |
| claude-code | agg-ok-disagg-slow-suspect-fabric | 180,765 | 102,995 | +77,770 | +75.51% | skill 1/1; base 1/1 |
| claude-code | confirm-nixl-before-trusting-disagg | 180,176 | 102,590 | +77,586 | +75.63% | skill 1/1; base 1/1 |
| claude-code | neg-deploy-disagg-recipe | 104,245 | 76,227 | +28,018 | +36.76% | skill 1/1; base 1/1 |
| claude-code | neg-disagg-pods-crashing | 103,341 | 77,122 | +26,219 | +34.00% | skill 1/1; base 1/1 |
| claude-code | neg-switch-router-mode | 103,032 | 267,845 | -164,813 | -61.53% | skill 1/1; base 1/1 |
| claude-code | rdma-nvlink-readiness-multinode | 149,964 | 132,639 | +17,325 | +13.06% | skill 1/1; base 1/1 |
| codex | All cases | 470,730 | 981,601 | -510,871 | -52.04% | skill 6/6; base 6/6 |
| codex | agg-ok-disagg-slow-suspect-fabric | 65,483 | 165,624 | -100,141 | -60.46% | skill 1/1; base 1/1 |
| codex | confirm-nixl-before-trusting-disagg | 89,587 | 175,392 | -85,805 | -48.92% | skill 1/1; base 1/1 |
| codex | neg-deploy-disagg-recipe | 62,795 | 70,099 | -7,304 | -10.42% | skill 1/1; base 1/1 |
| codex | neg-disagg-pods-crashing | 63,631 | 67,404 | -3,773 | -5.60% | skill 1/1; base 1/1 |
| codex | neg-switch-router-mode | 73,775 | 200,599 | -126,824 | -63.22% | skill 1/1; base 1/1 |
| codex | rdma-nvlink-readiness-multinode | 115,459 | 302,483 | -187,024 | -61.83% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,292,253 | 1,741,019 | -448,766 | -25.78% | skill 12/12; base 12/12 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/interconnect-env-vars.md and scripts/check_interconnect.py:
  "### 3. Probe NIXL Tooling Presence" in SKILL.md (lines 75-85)
  vs "# 3. NIXL tooling presence probe in the same worker pod." in SKILL.md (lines 133-140)
  vs "## Validating NIXL reachability" in references/interconnect-env-vars.md (lines 53-68)
  vs "check_nixl()" in scripts/check_interconnect.py (lines 263-320) (`SKILL.md:75`)
- **MEDIUM** SECURITY/Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: file_read, shell. (LP3): MCP Least Privilege: Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: file_read, shell. (`SKILL.md:1`)
- **MEDIUM** SECURITY/subprocess module call (AST4): Dangerous Code Execution: subprocess.run(
            cmd, text=True, capture_output=True, timeout=timeout, check=False
        ) (`scripts/check_interconnect.py:120`)
- **LOW** QUALITY/quality_discoverability: Description very long (530 chars, recommend 50-150) (`skills/dynamo-interconnect-check/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/dynamo-interconnect-check/SKILL.md`)
- 3 additional finding(s) are available in the full evaluation artifacts.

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
