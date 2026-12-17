---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Installation
subtitle: Install Dynamo on one machine, or set up a local Kubernetes cluster
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

This section installs Dynamo for local use. Start with Install Dynamo to run Dynamo directly on a machine with GPUs. Use Minikube Setup when you want to try the Kubernetes platform on one machine.

| Page | Use it to |
| --- | --- |
| [Install Dynamo](install-dynamo.mdx) | Install Dynamo from a container or with pip and check the system requirements. Start here. |
| [Minikube Setup](minikube-setup.mdx) | Create a local Minikube cluster with GPU support for the Dynamo Kubernetes Platform. |

To collect metrics, logs, and traces from a local deployment, see [Set Up a Local Observability Stack](observability.mdx).
