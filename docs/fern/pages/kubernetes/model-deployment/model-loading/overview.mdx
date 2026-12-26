---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Loading
subtitle: Get model weights into your workers faster on Kubernetes
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

By default, every frontend and worker downloads the model from Hugging Face on its own, then the engine loads the weights into GPU memory. On a large model this can take most of a cold start. Each page below removes a different part of that time.

| Page | What it does | Use it when |
| --- | --- | --- |
| [Deploy Model Express](../../../developer-guide/knowledge-base/modular-components/model-express/deploy-model-express-kubernetes.mdx) | Runs a Model Express server that downloads the model once and serves it to every pod. New replicas can also copy weights from a running replica's GPU memory. | Many pods start the same model |
| [Load Weights Fast from Shared Storage](fast-model-loading.mdx) | Reads weights from a shared PVC with a concurrent loader and the right file layout. | The weights are already on a shared file system, such as Lustre |
| [Dynamo Snapshot](snapshot.mdx) | Restores a worker that already finished initializing, so a new replica skips model loading. **Experimental.** | New replicas must start in seconds |
| [MatrixHub](matrixhub.md) | Serves model files from a registry inside your cluster instead of the public Hugging Face hub. | Pods cannot reach Hugging Face, or downloads are slow |

To provision the storage itself, see [Model Storage](../../installation/model-storage/overview.md). To compare the options for your cluster's storage, network, and scale, see [Choose a Model Loading Path](../../../developer-guide/knowledge-base/modular-components/model-express/choose-a-model-loading-path.md).
