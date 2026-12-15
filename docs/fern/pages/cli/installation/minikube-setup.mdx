---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Minikube Setup
subtitle: Sets up a local Minikube cluster with GPU support and Istio for running the Dynamo Kubernetes Platform.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

Don't have a Kubernetes cluster? No problem! You can set up a local development environment using Minikube. This guide walks through the set up of everything you need to run Dynamo Kubernetes Platform locally.

<Steps toc={true}>
<Step title="Install Minikube" id="1-install-minikube">
First things first! Start by installing Minikube. Follow the official [Minikube installation guide](https://minikube.sigs.k8s.io/docs/start/) for your operating system.

</Step>
<Step title="Configure GPU Support (Optional)" id="2-configure-gpu-support-optional">
Planning to use GPU-accelerated workloads? You'll need to configure GPU support in Minikube. Follow the [Minikube GPU guide](https://minikube.sigs.k8s.io/docs/tutorials/nvidia/) to set up NVIDIA GPU support before proceeding.

<Tip>Make sure to configure GPU support before starting Minikube if you plan to use GPU workloads!</Tip>

</Step>
<Step title="Start Minikube" id="3-start-minikube">
Time to launch your local cluster!

```bash
# Start Minikube with GPU support (if configured)
minikube start --driver docker --container-runtime docker --gpus all --memory=16000mb --cpus=8

# Enable required addons
minikube addons enable istio-provisioner
minikube addons enable istio
minikube addons enable storage-provisioner-rancher
```

</Step>
<Step title="Verify Installation" id="4-verify-installation">
Let's make sure everything is working correctly!

```bash
# Check Minikube status
minikube status

# Verify Istio installation
kubectl get pods -n istio-system

# Verify storage class
kubectl get storageclass
```

</Step>
</Steps>

## Next Steps

Once your local environment is set up, you can proceed with the [Dynamo Kubernetes Platform installation guide](../../kubernetes/installation/install-dynamo.md) to deploy the platform to your local cluster.

