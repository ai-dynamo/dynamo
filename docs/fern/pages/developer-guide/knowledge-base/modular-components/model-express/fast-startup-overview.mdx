---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Loading and Fast Startup
subtitle: What a new worker does before it can serve, and which part of Dynamo shortens each step
---

A Dynamo worker cannot serve a request until it has the model files, the weights in GPU memory, and an initialized engine. For a large model that takes minutes, and every scale-out, restart, and reschedule pays it again. Dynamo has three ways to shorten it: Model Express for model files and weights, GPU Memory Service for weights that are already on the GPU, and Dynamo Snapshot for restoring a worker that has already started.

These pages describe Dynamo's `main` branch.

## What a Worker Does Before It Serves

![The four stages of a worker's startup: get the model files, load the weights into GPU memory, initialize the engine, then register with Dynamo and serve. Model Express shortens the first two stages. Fast loaders and storage layout shorten the weight load. GPU Memory Service lets a worker on the same GPU import weights that are already in GPU memory. Dynamo Snapshot covers the first three stages by restoring an already initialized worker.](../../../../../assets/img/startup-stages.svg)

1. **Get the model files.** The frontend and the worker each need the tokenizer, configuration, and weight files. Without coordination, every pod downloads them from Hugging Face or NGC.
2. **Load the weights.** The engine reads the weight files from storage and copies them into GPU memory. Storage throughput and the loader decide how long this takes.
3. **Initialize the engine.** The engine sets up CUDA, allocates the KV cache, and warms up kernels and CUDA graphs. This cost does not depend on where the weights came from.
4. **Register and serve.** The worker registers with Dynamo, and the router starts sending it requests.

## Which Tool Shortens Which Step

| Tool | Shortens | How | Status |
|---|---|---|---|
| [Model Express](overview.mdx) | Steps 1 and 2 | One download per cluster, served to every pod; new replicas copy weights from a running replica's GPU over NIXL, or stream them from object storage | Supported for vLLM and SGLang weight loading |
| [Fast Model Loading](../../../../kubernetes/model-deployment/model-loading/fast-model-loading.mdx) | Step 2 | Choose a concurrent loader and lay out the filesystem so reads are parallel | Guidance, no extra component |
| [GPU Memory Service](gpu-memory-service.md) | Step 2 on the same GPU | Keeps weights in GPU memory outside the engine process, so a restarted, standby, or restored engine imports them instead of reading storage | **Experimental** Kubernetes API |
| [Dynamo Snapshot](dynamo-snapshot.md) | Steps 1 to 3 | Checkpoints an initialized worker once and restores new pods from it, so they skip model loading and warm-up | **Experimental** |

The tools combine. Model Express makes the first start and any cold start cheaper. Dynamo Snapshot removes the cold start for pods created after a snapshot exists. GPU Memory Service is required for shadow engine failover and optional for Snapshot: when a worker uses it, Snapshot saves and restores its weights too.

## Choose a Starting Point

- **Many pods download the same model, or Hugging Face rate-limits you.** Run a [Model Express server](overview.mdx). It is the simplest change and works for every engine.
- **Weight loading from storage is slow.** Read [Fast Model Loading](../../../../kubernetes/model-deployment/model-loading/fast-model-loading.mdx) first; the loader and filesystem layout are often the bottleneck. Then consider [peer-to-peer weight transfer](choose-a-model-loading-path.md) with Model Express on an RDMA fabric.
- **Scale-out has to finish in seconds, or you scale to zero.** Use [Dynamo Snapshot](dynamo-snapshot.md). It needs a Kubernetes cluster that permits a privileged node agent and has shared storage for the artifacts.
- **An engine on the same GPU restarts or fails over.** Use [GPU Memory Service](gpu-memory-service.md), on its own or as part of shadow engine failover.

## Where to Run It

The how-to pages live in the Deployment tab:

- [Model Storage](../../../../kubernetes/installation/model-storage/overview.md): provision shared storage for model weights.
- [Fast Model Loading](../../../../kubernetes/model-deployment/model-loading/fast-model-loading.mdx): measure and fix slow weight loads.
- [Restore Workers with Dynamo Snapshot](../../../../kubernetes/model-deployment/model-loading/snapshot.mdx): capture an initialized worker and restore it.
- [Deploy Model Express](deploy-model-express-kubernetes.mdx): install the server and point every pod at it.

## Model Express Pages

- [Model Express](overview.mdx): what it is and when to use it.
- [Deploy Model Express](deploy-model-express-kubernetes.mdx) and [Run Model Express](run-model-express-locally.mdx): run the server.
- [How Model Express Works](how-model-express-works.md): the download path, the loader strategies, and where files land.
- [Choose a Model Loading Path](choose-a-model-loading-path.md): pick shared storage, server streaming, peer-to-peer, or object storage for your cluster.
- [Load Weights with Model Express](load-weights-with-model-express.mdx): copy weights between workers over NIXL or stream them from object storage.
- [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx), [Configuration Reference](model-express-reference.md), and [Troubleshoot Model Express](troubleshoot-model-express.mdx).
