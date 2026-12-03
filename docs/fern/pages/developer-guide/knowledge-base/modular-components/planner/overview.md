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

Choose the guide that matches your task. The Kubernetes Guide owns deployment
commands and manifests.

| Your task | Start here |
|---|---|
| Deploy one model on Kubernetes with built-in autoscaling | [Get Started with Planner](../../../../kubernetes/auto-deployment/planner-get-started.mdx) |
| Adjust a Kubernetes deployment for latency targets or scaling behavior | [Tune the Planner](../../../../kubernetes/auto-deployment/dynamo-planner.mdx) |
| Integrate with a custom deployment system | [Virtual Connector examples](planner-examples.md#virtual-connector) |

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
| Coordinate scaling across deployments | GlobalPlanner receives local scaling requests and applies shared policy | [Global Planner Guide](global-planner-guide.md) |

The current GlobalPlanner workflow composes explicitly configured pools. Do not
assume it automatically discovers worker types, creates the best pool mix, or
searches every engine configuration. The global guide describes the supported
composition and its limitations.

## Current Limitations

<a id="load-based-scaling"></a>
<a id="general"></a>

Load-based autoscaling needs ForwardPassMetrics (FPM), the per-iteration load
records emitted by supported inference workers. It does not require KV-aware
routing. Backend-specific emission and capacity-metadata requirements are in
[Load-based scaling requirements](planner-operations.md#load-based-scaling).

Scale-down can interrupt in-flight requests. Replica floors limit how far the
fleet shrinks, but do not provide request draining. Review
[scale-down limitations](planner-operations.md#general) before enabling autoscaling
on traffic that must not be interrupted.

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
| Check a policy against recorded traffic | [Simulate Planner Decisions](aisimulate-planner-replay.mdx) |
| Explore configuration and integration examples | [Planner Examples](planner-examples.md) |
| Extend policy or actuation | [Planner Design](planner-design.md) |
| Look up fields and defaults | [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx) |
