---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Performance Optimization Skills
subtitle: The evidence-driven loop that benchmarks a confirmed baseline and challenges it with candidates.
slug: agent-skills/optimization
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

These skills form the optimization workflow: capture a workload contract, benchmark a confirmed
baseline, then challenge it with one candidate at a time until the Service Level Objectives (SLOs)
are met or the budget runs out. For baseline selection, use `dynamo-find-serving-recipe`. Once you confirm a baseline, use
`dynamo-deploy-recipe` to deploy it and each approved candidate. Both skills are listed on
[Deployment and Operations](deployment.mdx).

A prompt that reaches them: "Optimize this deployment for output tokens per second per user under a
200 ms time-to-first-token SLO. Budget 8 GPU-hours and stop after three failed deployments."

<SearchableTable placeholder="Search optimization skills...">

| Phase | Skill | Use for |
| --- | --- | --- |
| Workload contract | [`synthesize-user-workload`](https://github.com/ai-dynamo/dynamo/tree/main/skills/synthesize-user-workload) | Capture the workload requirements and immutable user-provided or confirmed baseline deployment. |
| Baseline authoring | [`author-baseline-dgd`](https://github.com/ai-dynamo/dynamo/tree/main/skills/author-baseline-dgd) | Draft a baseline when no catalog recipe matches, then present it for explicit user confirmation. |
| Benchmark configuration | [`configure-aiperf-benchmark`](https://github.com/ai-dynamo/dynamo/tree/main/skills/configure-aiperf-benchmark) | Freeze the AIPerf workload, objective, load policy, and Kubernetes execution manifest. |
| Benchmark execution | [`run-aiperf-benchmark`](https://github.com/ai-dynamo/dynamo/tree/main/skills/run-aiperf-benchmark) | Launch, monitor, debug, and collect one run-scoped AIPerf benchmark. |
| Results analysis | [`analyze-aiperf-results`](https://github.com/ai-dynamo/dynamo/tree/main/skills/analyze-aiperf-results) | Validate and normalize results, evaluate SLOs, and compare compatible candidates. |
| Proposal selection | [`consult-perf-knowledge`](https://github.com/ai-dynamo/dynamo/tree/main/skills/consult-perf-knowledge) | Select one evidence-backed optimization proposal from the performance rules and engine guidance. |
| Candidate creation | [`create-optimization-hypothesis`](https://github.com/ai-dynamo/dynamo/tree/main/skills/create-optimization-hypothesis) | Apply only the selected change to create a challenger-ready deployment draft. |
| Adversarial review | [`perform-adversarial-review`](https://github.com/ai-dynamo/dynamo/tree/main/skills/perform-adversarial-review) | Review a candidate for correctness, comparability, feasibility, attribution, and worthwhile GPU spend. |

</SearchableTable>

Use [`report-skillpack-issue`](https://github.com/ai-dynamo/dynamo/tree/main/skills/report-skillpack-issue)
to report a defect in the optimization skills or their instructions after the operator approves
the report. Do not use it for Dynamo runtime bugs.

See the
[optimization loop](https://github.com/ai-dynamo/dynamo/blob/main/agent-docs/guides/optimization/optimize-loop.md)
for the full sequence and the
[evidence rules](https://github.com/ai-dynamo/dynamo/tree/main/agent-docs/rules) for benchmark
validity requirements.
