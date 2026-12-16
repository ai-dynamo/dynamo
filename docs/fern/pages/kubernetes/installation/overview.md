---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Installation
subtitle: Install the Dynamo Platform and the add-ons a deployment needs on a Kubernetes cluster
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

This section installs the Dynamo Platform on a Kubernetes cluster that already has GPU nodes, plus the optional add-ons some features need. Choose one install path before you start: Install Dynamo, or Install with AICR on a cluster that does not yet have the components its bundle manages. Add the other pages when a feature you deploy calls for them.

| Page | Use it to |
| --- | --- |
| [Install Dynamo](install-dynamo.md) | Install accelerator support and the Dynamo Platform with Helm. Start here. |
| [Install with AICR](install-with-aicr.md) | Install the Dynamo Platform and its dependencies as one NVIDIA AI Cluster Runtime bundle, instead of Install Dynamo. |
| [Multinode Orchestration](multinode-orchestration.md) | Install Grove or LeaderWorkerSet so one worker can span several nodes. |
| [Install KubeRay](install-kuberay.mdx) | Install the KubeRay operator to run reinforcement learning trainers, such as Slime's, on Ray next to Dynamo. |
| [Gateway API Inference Extension](gateway-api-routing.mdx) | Install Gateway API and the Inference Extension to route through Dynamo's endpoint picker. |
| [Operator TLS](tls.md) | Configure TLS once at the platform level and inject it into every deployment. |
| [Install the Observability Stack](observability.md) | Install Prometheus, Grafana, and the log and trace backends that collect Dynamo's signals. |

To create the cluster itself, or to set up RDMA and model storage on a cloud provider, see the Cloud Platforms pages: [Managed Kubernetes](managed-kubernetes/overview.md), [RDMA Setup](rdma-setup/overview.md), and [Model Storage](model-storage/overview.md).
