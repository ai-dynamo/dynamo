---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Managed Kubernetes
subtitle: Create a GPU cluster on a cloud provider and install Dynamo on it
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

These pages create a Kubernetes cluster with GPU nodes on a managed cloud service and prepare it for the Dynamo Platform. After the cluster is ready, continue with [Install Dynamo](../install-dynamo.md).

| Provider | Page | Covers |
| --- | --- | --- |
| Amazon Web Services | [EKS Setup](eks/eks-setup.mdx) | Cluster creation, GPU node groups, and add-ons on Amazon EKS. |
| Amazon Web Services | [ECS](eks/ecs.mdx) | Running Dynamo on Amazon ECS without Kubernetes. |
| Microsoft Azure | [AKS Setup](azure/aks-setup.mdx) | Cluster creation and GPU node pools on Azure Kubernetes Service. |
| Microsoft Azure | [Spot VMs](azure/spot-vms.mdx) | Running workers on AKS Spot VMs. |
| Google Cloud | [GKE Setup](gcp/gke-setup.mdx) | Cluster creation and GPU node pools on Google Kubernetes Engine. |

For high-speed networking between nodes, see [RDMA Setup](../rdma-setup/overview.md). For storage for model weights and caches, see [Model Storage](../model-storage/overview.md).
