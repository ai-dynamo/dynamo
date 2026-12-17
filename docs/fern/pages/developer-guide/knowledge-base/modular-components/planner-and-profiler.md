---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner and Profiler
subtitle: Size a deployment for your latency targets, then keep it sized as traffic changes
---

The Profiler and the Planner work as a pair. The Profiler measures how your model performs on your hardware and picks prefill and decode parallelism that meets your Time To First Token (TTFT) and Inter-Token Latency (ITL) targets. The Planner uses those measurements while the deployment runs, adding and removing prefill and decode workers as traffic changes.

On Kubernetes, a DynamoGraphDeploymentRequest (DGDR) runs the Profiler for you and generates the deployment, and can enable the Planner in it. See [Auto-Deploy with a DGDR](../../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md).

| Section | Read it to learn |
|---|---|
| [Planner](planner/overview.md) | How the Planner scales prefill and decode workers to meet TTFT and ITL targets, how to choose a mode, configure it, verify it, and extend it with a plugin. |
| [Profiler](profiler/overview.md) | How the Profiler measures your model and generates a deployment configuration that meets your latency targets. |
