# Skill Benchmark: dynamo-interconnect-check

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-interconnect-check`
- Validation status: `passed`
- Evaluation date: 2026-12-05
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (3 positive, 3 negative)
- Dataset digest: `sha256:c7341569d9cc33496e59de476250f527403a4a830be295b703d1e74d193dd0e4` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261205_001236_731_d381a32bf5e4`
- Source digest: `sha256:510dd1fd393e8130997e9eea90a3855bb83aa1cb0f5089885edca4887799f75d` (skill-evaluator-source-tree/2)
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
| Overall | 96.6% — baseline ran, but no comparable score was available; uplift unavailable | 81.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 75.0% → 91.7% (+16.7 points) |
| Correctness | 46.7% → 100.0% (+53.3 points) | 56.7% → 76.7% (+20.0 points) |
| Discoverability | 96.7% — baseline ran, but no comparable score was available; uplift unavailable | 86.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 23.3% → 91.7% (+68.4 points) | 34.4% → 59.4% (+25.0 points) |
| Efficiency | 94.5% — baseline ran, but no comparable score was available; uplift unavailable | 94.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.5% → 92.2% (-1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.0% → 89.6% (+7.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,275,939 | 1,320,332 | -44,393 | -3.36% | skill 6/6; base 6/6 |
| claude-code | agg-ok-disagg-slow-suspect-fabric | 216,711 | 225,121 | -8,410 | -3.74% | skill 1/1; base 1/1 |
| claude-code | confirm-nixl-before-trusting-disagg | 264,734 | 166,205 | +98,529 | +59.28% | skill 1/1; base 1/1 |
| claude-code | neg-deploy-disagg-recipe | 130,526 | 188,229 | -57,703 | -30.66% | skill 1/1; base 1/1 |
| claude-code | neg-disagg-pods-crashing | 165,947 | 163,515 | +2,432 | +1.49% | skill 1/1; base 1/1 |
| claude-code | neg-switch-router-mode | 172,374 | 337,581 | -165,207 | -48.94% | skill 1/1; base 1/1 |
| claude-code | rdma-nvlink-readiness-multinode | 325,647 | 239,681 | +85,966 | +35.87% | skill 1/1; base 1/1 |
| codex | All cases | 530,652 | 907,872 | -377,220 | -41.55% | skill 6/6; base 6/6 |
| codex | agg-ok-disagg-slow-suspect-fabric | 87,015 | 166,957 | -79,942 | -47.88% | skill 1/1; base 1/1 |
| codex | confirm-nixl-before-trusting-disagg | 91,187 | 129,204 | -38,017 | -29.42% | skill 1/1; base 1/1 |
| codex | neg-deploy-disagg-recipe | 63,603 | 95,103 | -31,500 | -33.12% | skill 1/1; base 1/1 |
| codex | neg-disagg-pods-crashing | 62,059 | 84,834 | -22,775 | -26.85% | skill 1/1; base 1/1 |
| codex | neg-switch-router-mode | 117,463 | 147,443 | -29,980 | -20.33% | skill 1/1; base 1/1 |
| codex | rdma-nvlink-readiness-multinode | 109,325 | 284,331 | -175,006 | -61.55% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,806,591 | 2,228,204 | -421,613 | -18.92% | skill 12/12; base 12/12 |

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
