# Skill Benchmark: dynamo-troubleshoot

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dynamo-troubleshoot`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 6 evaluation tasks (3 positive, 3 negative)
- Dataset digest: `sha256:cff50e702c5b6878cee802b4dd62a42e0c631fad9d3a0c25a36bdfa3979d989d` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_014324_1029_07d40b30be04`
- Source digest: `sha256:db6f1730db2cdfea1dddaf8f1142d5d37fdd290d2aa644df7fcbb3f315b9ca21` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dynamo-troubleshoot | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-troubleshoot | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-troubleshoot | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-troubleshoot | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dynamo-troubleshoot | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dynamo-troubleshoot`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 494,931 | 566,328 | -71,397 | -12.61% | skill 6/6; base 6/6 |
| codex | dgd-not-reconciling | 88,113 | 57,824 | +30,289 | +52.38% | skill 1/1; base 1/1 |
| codex | frontend-crashloop | 88,957 | 73,946 | +15,011 | +20.30% | skill 1/1; base 1/1 |
| codex | model-download-job-stuck | 109,542 | 112,573 | -3,031 | -2.69% | skill 1/1; base 1/1 |
| codex | neg-check-interconnect-ready | 99,783 | 175,994 | -76,211 | -43.30% | skill 1/1; base 1/1 |
| codex | neg-deploy-recipe | 57,086 | 78,607 | -21,521 | -27.38% | skill 1/1; base 1/1 |
| codex | neg-enable-kv-routing | 51,450 | 67,384 | -15,934 | -23.65% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 494,931 | 566,328 | -71,397 | -12.61% | skill 6/6; base 6/6 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 12 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 6 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: file_write, shell. (LP3): MCP Least Privilege: Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: file_write, shell. (`SKILL.md:1`)
- **MEDIUM** SECURITY/Docstring claims the bundle is collected "without secrets," but the implementation only performs best-effort regex redaction and may still write sensitive values to disk. (SDI-4): Excessive Agency: Docstring claims the bundle is collected "without secrets," but the implementation only performs best-effort regex redaction and may still write sensitive values to disk. (`scripts/collect_dynamo_debug_bundle.py:5`)
- **MEDIUM** SECURITY/Script executes multiple kubectl subprocess commands and writes collected outputs to disk, but lacks an explicit user-facing warning/confirmation that it will collect cluster information and persist it locally (potentially sensitive even after redaction). (SQP-2): Output Handling: Script executes multiple kubectl subprocess commands and writes collected outputs to disk, but lacks an explicit user-facing warning/confirmation that it will collect cluster information and persist it locally (potentially sensitive even after redaction). (`scripts/collect_dynamo_debug_bundle.py:5`)
- **MEDIUM** SECURITY/subprocess module call (AST4): Dangerous Code Execution: subprocess.run(
            cmd, text=True, capture_output=True, timeout=timeout, check=False
        ) (`scripts/collect_dynamo_debug_bundle.py:48`)
- **MEDIUM** SECURITY/Manifest claims "read-only evidence collection" for Dynamo deployments, but the script also collects cluster-wide information (nodes, storageclasses, current kubectl context) beyond a specific Dynamo deployment/namespace. (SDI-1): Excessive Agency: Manifest claims "read-only evidence collection" for Dynamo deployments, but the script also collects cluster-wide information (nodes, storageclasses, current kubectl context) beyond a specific Dynamo deployment/namespace. (`scripts/collect_dynamo_debug_bundle.py:158`)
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
