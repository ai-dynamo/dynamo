---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Operations
subtitle: Observe, harden, tune, secure, and build a Dynamo deployment
---

This tab is for a deployment that already serves traffic: watch it, keep it serving through failures, tune it, and lock it down. Build and Test covers building Dynamo from source and testing your changes. To install Dynamo or turn on a feature, use the Deployment tab. To learn how a part works, use the Architecture tab.

## Observability

| Page | Use it to |
| --- | --- |
| [Observability on Kubernetes](../kubernetes/operations/observability.mdx) | View metrics, configure logs and traces, and check health on a Kubernetes deployment. |
| [Observability on a Local Deployment](../cli/operations/observability.mdx) | Inspect metrics, traces, logs, and process health on one machine. |
| [Set Up a Local Observability Stack](../cli/installation/observability.mdx) | Run Prometheus, Grafana, Tempo, and Loki locally with Docker Compose. |
| [Local Stack](../reference/observability/local-stack.mdx) | Look up the services, ports, and configuration files of the local stack. |
| [Health Checks](../reference/observability/health-checks.mdx) | Look up health endpoints, status codes, and active checks. |
| [Logging](../reference/observability/logging.mdx) | Look up log formats, levels, and correlation fields. |
| [Request Traces](../reference/observability/request-traces.mdx) | Record per-request traces and export them. |
| [NVTX Profiling](../reference/observability/nvtx-profiling.md) | Separate Dynamo time from engine time on an Nsight Systems timeline. |
| [Nsight Operator Profiling](../kubernetes/operations/nsight-operator-profiling.mdx) | Profile chosen components on Kubernetes with Nsight Systems. |
| [Monitor Substrate](../kubernetes/agent-sandboxes/monitor-substrate.mdx) | Collect agent sandbox metrics. |

To install the Kubernetes monitoring stack, see [Install the Observability Stack](../kubernetes/installation/observability.md) in the Deployment tab. To set up alerts, find the metric for a symptom, or follow one request through the logs, see [Set Up Alerts](../developer-guide/knowledge-base/concepts/observability/set-up-alerts.mdx), [Find the Metric for a Symptom](../developer-guide/knowledge-base/concepts/observability/find-the-metric-for-a-symptom.mdx), and [Follow a Request Through the Logs](../developer-guide/knowledge-base/concepts/observability/follow-a-request-through-the-logs.mdx) in the Architecture tab.

## Fault Tolerance

[Fault Tolerance](../kubernetes/fault-tolerance/introduction.md) covers request migration, request rejection, admission control, and graceful shutdown on a running deployment. To check that recovery works, see [Test Fault Handling on Kubernetes](../developer-guide/knowledge-base/concepts/fault-tolerance/test-fault-handling-on-kubernetes.mdx).

## Lifecycle

| Page | Use it to |
| --- | --- |
| [Restart a DGD](../kubernetes/operations/restart-a-dgd.md) | Restart every component of an existing DGD and monitor the restart to completion. |

## Performance

| Page | Use it to |
| --- | --- |
| [Performance Tuning](../kubernetes/operations/performance-tuning.md) | Measure a deployed configuration and tune what is left for your workload. |
| [Benchmark on Kubernetes with AIPerf](../kubernetes/operations/benchmarking-with-aiperf.mdx) | Measure latency and throughput through a DynamoGraphDeployment frontend. |
| [Benchmark a Local Deployment with AIPerf](../cli/operations/benchmarking-with-aiperf.mdx) | Measure latency and throughput through a local frontend. |
| [NUMA Binding](../cli/operations/numa-binding.md) | Bind frontend and worker threads to local CPUs and choose nearby memory and network devices. |
| [Planner Live Retune](../kubernetes/auto-deployment/planner-live-retune.md) | Let the Planner retune the router and its own scaling from recorded traffic. |

## Security

[Secure Deployment Guidelines](../developer-guide/security/secure-deployment-guidelines.md) gives the trust model and the hardening steps for a production deployment.

## Build and Test

| Page | Use it to |
| --- | --- |
| [Building from Source](../developer-guide/advanced-customizations/building-from-source.md) | Build Dynamo from source for development and contributions. |
| [Developing with Tilt](../developer-guide/advanced-customizations/developing-with-tilt.md) | Run a live-reload development loop for the Kubernetes operator. |
| [Metrics Developer Guide](../developer-guide/advanced-customizations/metrics-developer-guide.md) | Add counters, gauges, and histograms with Dynamo's metrics API. |
| [Router Testing](../developer-guide/knowledge-base/modular-components/router/router-testing.md) | Pick the test layers to run for a router change. |
