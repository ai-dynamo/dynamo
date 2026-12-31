---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Agent Skills
subtitle: Repository-native skills that AI coding agents use to develop, deploy, operate, and optimize Dynamo.
slug: agent-skills/overview
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

NVIDIA Dynamo includes 34 repository skills for development, documentation, deployment, operations, and
performance optimization. Compatible coding agents discover the skills from the repository and
select them based on your request. Describe the outcome you want; you do not normally need to name
a skill explicitly.

The canonical sources live in
[`skills/`](https://github.com/ai-dynamo/dynamo/tree/main/skills). The `.agents/skills/` and
`.claude/skills/` directories are compatibility symlinks to the same content.
Agents only find skills through them in a checkout that keeps symlinks. If `core.symlinks` is
false, which is common on Windows, set it to true and check out again, or point your agent at
`skills/` directly. To install these skills into another project, use `npx skills add` with
`--copy`, which writes regular directories.

<CardGroup cols={3}>
  <Card title="Deployment and Operations" icon="screwdriver-wrench" href="deployment.mdx">
    Deploy a recipe, start a router, validate interconnects, and diagnose unhealthy deployments.
  </Card>
  <Card title="Performance Optimization" icon="gauge-high" href="optimization.mdx">
    Run the evidence-driven loop that benchmarks a baseline and challenges it with candidates.
  </Card>
  <Card title="Development and Documentation" icon="code" href="development.mdx">
    Investigate bugs, file enhancement proposals, review Rust changes, audit CI, and author docs.
  </Card>
</CardGroup>

## NVIDIA Verified Skills

The [NVIDIA Verified Skills catalog](https://github.com/NVIDIA/skills) publishes eight of the
34 repository skills. Its [Dynamo manifest](https://github.com/NVIDIA/skills/blob/main/components.d/dynamo.yml)
lists `dynamo-agent-harness`, `dynamo-deploy-recipe`, `dynamo-find-serving-recipe`,
`dynamo-frontend-benchmark`, `dynamo-interconnect-check`, `dynamo-profile-with-nsight-operator`,
`dynamo-router-starter`, and `dynamo-troubleshoot`.

To install the verified deployment skill for Codex without cloning Dynamo, run:

```bash
npx skills@latest add nvidia/skills --skill dynamo-deploy-recipe --agent codex
```

## Example Prompts

Clone the repository, point your agent at it, and type a sentence like one of these. The agent
picks the skill; you state the outcome, the constraints, and the budget.

- Deploy the Qwen3 32B FP8 recipe on my cluster and smoke-test the endpoint.
- Optimize this deployment for output tokens per second per user under a 200 ms time-to-first-token
  Service Level Objective (SLO). Budget 8 GPU-hours and stop after three failed deployments.
- My prefill pods are restarting after a rolling update. Find out why.
- CI failed on my pull request. Tell me whether it is a real regression or a flake.
- Draft a Dynamo Enhancement Proposal for the change I just described, then show it to me before
  filing.

## Usage Notes

- **Invoke by intent.** Ask for the result you need, such as deploying a model, investigating a
  regression, reviewing a pull request, or optimizing against a Service Level Objective (SLO).
- **Set budgets for optimization.** State GPU-hour, wall-clock, and failed-deployment limits before
  starting a long-running optimization loop.
- **Use goal mode for unattended runs.** Answer the agent's workload questions before enabling the
  harness's goal or budget mode.
- **Protect credentials.** Do not provide secrets in prompts or allow credentials into generated run
  artifacts.
