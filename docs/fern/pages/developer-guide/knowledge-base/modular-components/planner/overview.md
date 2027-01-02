---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner
subtitle: Match serving capacity to changing demand and use GPUs efficiently.
---

Planner adjusts the number of inference workers as demand changes.
It adds capacity when workers are overloaded and removes capacity when demand
falls. This helps you balance GPU use against response latency without manually
resizing the deployment for every traffic change.

## Quick Start

<a id="prerequisites"></a>
<a id="default-target-zero-config"></a>
<a id="sla-based-scaling-advanced"></a>
<a id="documentation"></a>

Deploy one model on Kubernetes with built-in autoscaling using
[Get Started with Planner](../../../../kubernetes/auto-deployment/planner-get-started.mdx).
The table under [Start with the capability you need](#start-with-the-capability-you-need)
lists where to go next.

## What Planner changes

<a id="why-llm-inference-needs-a-different-autoscaler"></a>

A request with a long prompt needs more prompt-processing work than a short
request. Generating a long answer also occupies a worker longer. Request count
alone does not describe how much capacity a workload needs.

For example, a document assistant starts receiving longer prompts while its
request rate stays the same. In a disaggregated deployment, the prefill workers
that process prompts can become overloaded while the decode workers that
generate tokens still have spare capacity. Planner can add prefill replicas
without adding the same number of decode replicas. As demand falls, it can
remove replicas within the configured limits.

Planner supports both deployment shapes:

- **Aggregated serving:** adjust the replica count of workers that process
  prompts and generate tokens together.
- **Disaggregated serving:** adjust prefill and decode replica counts
  independently to match their different capacity needs.

## How it works

Planner observes traffic or engine load, calculates desired replica counts, and
passes those counts to the deployment system. On Kubernetes, the Dynamo operator
applies the changes. The router selects workers for individual requests.
A scaling decision does not mean the new capacity is ready immediately: workers
still need to schedule and load their model.

Start with the default autoscaling policy, which reacts to queue depth and KV
cache utilization. When you have specific latency requirements, use the `sla`
optimization target to size capacity using performance-model estimates. It
accepts Time To First Token (TTFT), how long the response takes to start, and
Inter-Token Latency (ITL), the time between generated tokens.

These are scaling targets, not guarantees that every request or a particular
latency percentile will meet them. Check observed request latency and errors on
your workload before relying on a policy.

## Use It With Dynamo or On Its Own

The Planner works only with Dynamo: it reads metrics that the Dynamo frontend and workers emit. It consumes frontend metrics from Prometheus, forward pass metrics from the event plane, and your TTFT and ITL targets, and produces replica targets for each worker pool. On Kubernetes the Dynamo Operator applies them; outside Kubernetes, the virtual connector hands them to your own tooling. For how the Planner fits with the other components, see [How Components Connect](../../concepts/system-architecture/how-components-connect.md) and [Control Loops](../../concepts/system-architecture/control-loops.md).

## Start with the capability you need

<a id="feature-matrix"></a>
<a id="optimization-targets-and-scaling-methods"></a>
<a id="optimization-targets"></a>
<a id="scaling-methods"></a>
<a id="target-and-scaling-method-compatibility"></a>
<a id="choose-an-optimization-target"></a>

| Your goal | Planner capability | Where to start |
|---|---|---|
| Add and remove workers as demand changes | Built-in replica autoscaling for a configured worker topology | [Get started](../../../../kubernetes/auto-deployment/planner-get-started.mdx) |
| Scale toward specific response-latency targets | Model-based sizing with the `sla` target | [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx) |
| Revisit router and scaling settings as traffic changes | **Experimental** periodic retune; live retune is restricted to development clusters | [Periodic Retune](planner-guide.md#periodic-retune-experimental) |
| Coordinate scaling across deployments | GlobalPlanner receives local scaling requests and applies shared policy to explicitly configured pools | [Global Planner Guide](global-planner-guide.md) |
| Scale from a custom deployment system | The VirtualConnector reports scaling decisions to your own orchestrator | [Virtual Connector examples](planner-examples.md#virtual-connector) |

## Current Limitations

<a id="load-based-scaling"></a>
<a id="general"></a>

Load-based autoscaling needs ForwardPassMetrics (FPM), the per-iteration load
records emitted by supported inference workers. It does not require KV-aware
routing. Backend-specific emission and capacity-metadata requirements are in
[Load-based scaling requirements](planner-operations.md#load-based-scaling).

Scale-down can interrupt in-flight requests that do not finish within the
removed worker's shutdown grace period. Replica floors limit how far the fleet
shrinks. Review
[scale-down limitations](planner-operations.md#general) before enabling autoscaling
on traffic that must not be interrupted.

The Planner scales workers that run in process (`dynamo.vllm`, `dynamo.sglang`,
`dynamo.trtllm`). [Sidecar engines](../../concepts/system-architecture/sidecar-backends.mdx)
do not support the Planner yet. The vLLM sidecar can publish the forward-pass metrics that
load-based scaling reads; see
[vLLM sidecar](../../../../reference/observability/forward-pass-metrics-traces.mdx#vllm-sidecar).

## Monitoring

<a id="prometheus-metrics"></a>
<a id="html-diagnostics-reports"></a>
<a id="grafana-dashboard"></a>
<a id="advisory-mode"></a>
<a id="diagnostics-metrics"></a>
<a id="configuration-reference"></a>
<a id="key-plannerconfig-fields"></a>
<a id="environment-variables"></a>

Compare recommended replica counts with actual ready capacity, request latency,
and errors. Model-estimated latency and observed request latency are different
signals; evaluate both. Advisory mode reports recommendations without applying
them, so you can inspect a policy before it changes replicas.
[Planner Operations](planner-operations.md) covers the metrics, the Grafana
dashboard, and diagnostics reports that show traffic, replicas,
recommendations, and decision reasons over time.

## Next Steps

| Task | Guide |
|---|---|
| Choose settings after trying the default | [Choose a Planner Mode](choose-planner-mode.md) |
| Find a setting, or configure the performance model or periodic retune | [Configure Planner](planner-guide.md) |
| Investigate replica decisions, metrics, or missing inputs | [Planner Operations](planner-operations.md) |
| Check that the Planner sees your workers and scales them | [Verify and Monitor the Planner](verify-and-monitor-the-planner.mdx) |
| Fix a Planner that does not scale, or scales at the wrong load | [Troubleshoot the Planner](troubleshoot-the-planner.mdx) |
| Check a policy against recorded traffic | [Simulate Planner Decisions](aisimulate-planner-replay.mdx) |
| Explore configuration and integration examples | [Planner Examples](planner-examples.md) |
| Extend policy or actuation | [Planner Design](planner-design.md) |
| Add your own forecast, proposal or limit as a gRPC plugin | [Write a Planner Plugin](write-a-planner-plugin.mdx) |
| Look up fields and defaults | [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx) |
