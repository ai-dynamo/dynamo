## Description: <br>
Provides operator guidance for configuring or patching Dynamo frontend router modes (round-robin, KV-aware, least-loaded, device-aware-weighted) via CLI flags or Kubernetes manifests, and bundles the read-only HTTP smoke-check script scripts/check_router_health.py for checking a running endpoint, optionally over kubectl port-forward and defaulting to loopback hosts. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
MIT <br>
## Use Case: <br>
Developers and operators use this skill to configure Dynamo frontend routing through CLI flags or Kubernetes manifest patches, perform read-only endpoint smoke checks, and prepare controlled comparisons of routing modes. Recipe deployment, failing endpoints or missing workers, and NIXL/RDMA transport validation are handed off to the appropriate sibling skills. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Router modes and environment map](references/router-modes.md) <br>
- [Read-only endpoint smoke-check helper](scripts/check_router_health.py) <br>
- [NVCARPS-EVAL benchmark report](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Manifest patches, Analysis, Smoke-test reports] <br>
**Output Format:** [Structured Markdown report with CLI commands or YAML configuration patches; the smoke-check helper produces JSON check results.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The report identifies Selected Mode, Config Or Env Patch, Endpoint Checked, Smoke-Test Verdict, Goal Status, Limitations, and Next Command. Verdicts distinguish pass, failed, and blocked-no-live-endpoint. Offline deliverables may be complete while live checks remain unexecuted. Smoke checks do not establish throughput or latency improvements; remote checks, port-forward tunnels, and live cluster mutations require explicit user confirmation.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (3 positive, 3 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison definitions

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic evidence and does not override this gate. The benchmark lists an Overall result but does not specify a separate aggregation formula for that percentage.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values; uplift is derived from displayed scores and expressed in percentage points.
- Shared-source comparisons use the same signals and weights in both conditions. They do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline because there is no installed skill to discover. Only Token Efficiency is comparable in the Efficiency comparison; full dimension scores use different evaluator sources.
- A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. A partial dimension uses only available configured signals.
- Token Usage reports actual Tier 3 execution usage for observed agent/case pairs in both conditions. Prompt tokens include cached reads, so total tokens are `prompt + completion`, without adding cached tokens twice. Efficiency uses `(prompt - cached) + completion`.
- Token Delta is with-skill usage minus without-skill usage. Token Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed attempts and is never estimated; N/A comparisons include their reason in the coverage column. <br>


## Evaluation Results: <br>
> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 73.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 41.7% → 66.7% (+25.0 points) |
| Correctness | 70.0% → 80.0% (+10.0 points) |
| Discoverability | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 21.7% → 40.0% (+18.3 points) |
| Efficiency | 95.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.8% → 90.5% (+4.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.9.0 (source: pyproject.toml) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
