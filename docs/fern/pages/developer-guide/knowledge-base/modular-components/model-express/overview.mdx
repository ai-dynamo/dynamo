---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Express Overview
subtitle: Download a model once for the whole deployment, and start new workers from weights that are already in GPU memory
---

A Dynamo deployment spends much of its startup time getting model weights into GPU memory. Every frontend and worker needs the model files, and without coordination each one downloads them from Hugging Face on its own. Model Express (MX) removes that repeated work: a Model Express server downloads each model once and serves it to every Dynamo component, and new workers can copy weights directly from a running worker's GPU memory instead of reading them from storage. The result is faster cold starts, faster scale-out, and far fewer requests to the model hub.

Model Express is a separate open-source project, [ai-dynamo/modelexpress](https://github.com/ai-dynamo/modelexpress). These pages cover using it in a Dynamo deployment. They describe Dynamo's `main` branch, which pins Model Express 0.8.0. Dynamo `release/1.8.0` pins Model Express 0.9.0.

## What It Does for a Deployment

Model Express does two jobs. You can use the first without the second.

| Job | What happens | What it needs | You turn it on with |
|---|---|---|---|
| **Model files** | The frontend and workers ask the Model Express server for the model. The server downloads it once from Hugging Face or NGC into its cache, and the components read it from there. | A Model Express server | `MODEL_EXPRESS_URL` on every component (on Kubernetes, the platform chart's `dynamo-operator.modelExpressURL`) |
| **Weight loading** | The worker's engine loads weights through the Model Express loader. A new replica receives post-processed weights from a running replica over NIXL RDMA; the first replica loads from storage, object storage, or the engine's own loader. | A Model Express server, the Model Express client in the worker image, and an RDMA fabric for peer-to-peer transfer | `--load-format modelexpress` (vLLM) or `--load-format remote_instance --remote-instance-weight-loader-backend modelexpress` (SGLang) |

Model Express also moves updated policy weights from a trainer to inference workers during reinforcement learning. That workflow has its own interface; see [Weight Updates](../../../../use-cases/reinforcement-learning/weight-updates.md).

## What Runs Where

- **Model Express server.** One Kubernetes Deployment, or one container locally. It serves gRPC on port `8001` and Prometheus metrics on port `9401`. It keeps download state and peer-to-peer source metadata in a metadata backend, Redis or Kubernetes custom resources, and it never carries weight bytes for peer-to-peer transfers.
- **Model Express client in the frontend and workers.** Dynamo's model download path is built on the Model Express Rust client, so every Dynamo component can talk to the server with no extra install.
- **Model Express loader in the worker.** The Dynamo vLLM and SGLang runtime images include the `modelexpress` Python package. The TensorRT-LLM runtime image does not.

Dynamo does not need Model Express. When no server is configured, or the server cannot be reached, each component downloads the model directly from the model hub.

## When to Use It

- Many replicas start at once, or restart often, and each download costs minutes or hits Hugging Face rate limits.
- Workers have no shared storage, and you want one download per cluster instead of one per pod.
- Large models scale out frequently on GPUs connected by InfiniBand, RoCE, or another RDMA fabric, and you want new replicas to skip storage entirely.
- Weights live in S3, Google Cloud Storage, or Azure Blob Storage, and you want workers to stream them straight into GPU memory.

## In This Section

<CardGroup cols={2}>
  <Card title="Deploy Model Express" href="deploy-model-express-kubernetes.mdx">
    Install the server with Helm and point every Dynamo pod at it.
  </Card>
  <Card title="Run Model Express" href="run-model-express-locally.mdx">
    Run the server in Docker next to a local frontend and worker.
  </Card>
  <Card title="How Model Express Works" href="how-model-express-works.md">
    The model-file path, the loader's strategy chain, and what happens when each part fails.
  </Card>
  <Card title="Choose a Model Loading Path" href="choose-a-model-loading-path.md">
    Pick shared storage, server streaming, peer-to-peer, or object storage for your cluster.
  </Card>
  <Card title="Load Weights with Model Express" href="load-weights-with-model-express.mdx">
    Turn on peer-to-peer weight transfer or object-storage streaming for vLLM and SGLang workers.
  </Card>
  <Card title="Verify and Monitor Model Express" href="verify-and-monitor-model-express.mdx">
    Confirm which path loaded the model, and watch the server's metrics.
  </Card>
  <Card title="Model Express Configuration Reference" href="model-express-reference.md">
    Every Dynamo-side setting, the Model Express settings you are most likely to need, and removed options.
  </Card>
  <Card title="Troubleshoot Model Express" href="troubleshoot-model-express.mdx">
    Fixes for repeated downloads, skipped peer-to-peer transfer, and startup failures.
  </Card>
</CardGroup>

## Advanced: Use It Without the Rest of Dynamo

The Model Express server, CLI, and engine loaders work without Dynamo. Run the server with a Redis or Kubernetes metadata backend and start plain vLLM with `--load-format modelexpress`, SGLang with the `modelexpress` remote-instance loader, or TensorRT-LLM with `checkpoint_format="MX"` (beta). The [Model Express documentation hub](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/README.md) and [Choose a Model Express path](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/guides/choose-a-path.md) cover that use.

## Related Topics

- [How Components Connect](../../concepts/system-architecture/how-components-connect.md): Model Express next to the other Dynamo components
- [Model Storage Overview](../../../../kubernetes/installation/model-storage/overview.md): choose Kubernetes storage for model weights
- [Fast Model Weight Loading](../../../../kubernetes/model-deployment/model-loading/fast-model-loading.mdx): faster reads from a shared PVC with `runai_streamer`, without Model Express
- [Deprecations](../../../../reference/general/releases/deprecations.mdx): the removed `mx-source` and `mx-target` load formats
