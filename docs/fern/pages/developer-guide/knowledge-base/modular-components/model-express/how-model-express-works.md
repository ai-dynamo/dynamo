---
# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: How Model Express Works
subtitle: The model-file path, the weight loader's strategy chain, and the fallback at each step
---

Model Express touches a Dynamo deployment in two places. Dynamo's model download path asks the Model Express server for model files, and the engine's weight loader can hand weight loading to the Model Express loader. This page explains both paths, how they fall back, and how they combine. To set them up, see [Deploy Model Express](deploy-model-express-kubernetes.mdx) and [Load Weights with Model Express](load-weights-with-model-express.mdx).

Behavior described here matches Dynamo `main`, which pins Model Express 0.7.0.

## Model Files

Every Dynamo component resolves the model before it starts serving. The frontend needs the configuration and tokenizer files to preprocess requests. A worker needs the full model, unless its engine loads weights through Model Express (see [Weight Loading](#weight-loading)), in which case it fetches only the configuration and tokenizer files and leaves the weights to the loader.

![The Dynamo frontend and workers first look for the model in their local Hugging Face cache. On a miss they send a model request to the Model Express server at MODEL_EXPRESS_URL (step 1). The server downloads the model once from the model hub, Hugging Face or NGC (step 2), and writes the snapshot to its model cache (step 3). The frontend and workers read the files from that cache, either from a shared volume or streamed by the server (step 4). If the server cannot be reached or the request fails, they download directly from the model hub instead (fallback).](../../../../../assets/img/model-express-model-files.svg)

The order of operations in each component:

1. **Check the local cache.** If the model is already in the component's Hugging Face cache with its configuration, a tokenizer, and (for a full fetch) every weight shard the index lists, the component uses it, logs `Found cached model ... skipping download`, and downloads nothing. With `MODEL_EXPRESS_URL` set, shared storage, and `HF_HUB_OFFLINE` unset, it still sends the server the step 2 request, waiting at most 5 seconds, so that the server counts the use and does not evict a model that is in service. The request is best effort: on an error or timeout the component logs a warning and still uses the cached model, and the server may not record the use. Otherwise it makes no network call. The cache check runs even with `HF_HUB_OFFLINE` unset. It reads the cache's `refs/main` pointer, which a direct hub download writes; the Model Express 0.7.0 server records the snapshot under its commit hash instead, so a model the server delivered does not match and the component goes on to step 2 on every start.
2. **Ask the Model Express server.** The component sends a download request to the server at `MODEL_EXPRESS_URL` (step 1). The server downloads the model from the hub once (step 2) and records it in its registry, so concurrent and later requests for the same model wait on, or reuse, that one download. A request for a model already in the server's cache returns without a hub download. It writes the snapshot to its cache directory (step 3).
3. **Read the files.** How the component gets the files depends on the storage mode (step 4):
   - **Shared storage** (the default): the server and the component see the same volume, and the component reads the snapshot from it.
   - **No shared storage** (`MODEL_EXPRESS_NO_SHARED_STORAGE=1` on the component): the server streams the files over gRPC into the component's local cache.
4. **Fall back.** If the component cannot connect to the server, the server reports a failed download, or the component cannot find the snapshot after the server download, it logs a warning and downloads the model directly from the hub.

Dynamo always uses the Model Express client for downloads, even without a server: with `MODEL_EXPRESS_URL` unset, the client tries `localhost:8001`, fails to connect, logs `Cannot connect to ModelExpress server ... Using direct download`, and downloads directly. That warning is expected when you do not run a server.

### Where the Files Land

Dynamo reads and writes the Hugging Face cache at the first of these that is set: `HF_HUB_CACHE`, `$HF_HOME/hub`, `MODEL_EXPRESS_CACHE_PATH`, then `~/.cache/huggingface/hub`. The engines resolve Hugging Face model names against the same cache, so they find what Dynamo fetched.

The Model Express client inside Dynamo looks for server-delivered snapshots, and writes streamed ones, under `$HOME/.model-express/cache`. In the Dynamo runtime images `$HOME` is `/home/dynamo`. When that directory and `HF_HUB_CACHE` differ, a shared-storage fetch falls back to a direct download that reuses the files already on the volume but still calls the hub, and a no-shared-storage fetch is streamed again on every start. Point `HF_HUB_CACHE` at `$HOME/.model-express/cache` so the two agree; the setup pages do this.

### Models from NGC

Names that start with `ngc://` are fetched from NGC through the same path. The engines cannot resolve `ngc://` names, so Dynamo hands them the local directory instead of the name.

## Weight Loading

When a worker starts with the Model Express load format, the engine hands weight loading to the Model Express loader inside the worker process. The loader builds a fixed list of strategies, keeps the eligible ones, and tries them in order. You choose which strategies are eligible; you cannot reorder them.

![Inside the worker, the Model Express loader builds a fixed list of strategies and keeps the ones that are eligible: 1 RDMA from a ready peer, 2 server cache, 3 InstantTensor, 4 ModelStreamer, 5 GPUDirect Storage, 6 the engine's native loader. It tries them in that order; when one fails it moves to the next. The first strategy that succeeds loads the weights, and the worker then publishes itself as a peer-to-peer source when P2P is available.](../../../../../assets/img/model-express-loader-chain.svg)

| # | Strategy (log name) | Loads weights from | Eligible when |
|---|---|---|---|
| 1 | RDMA (`rdma`) | GPU memory of a ready worker with compatible weights, over NIXL | The model is not a speculative-decoding draft model, NIXL is installed, the accelerator supports RDMA peer-to-peer, and a server address is set (`MODEL_EXPRESS_URL` or `MX_SERVER_ADDRESS`) or the metadata backend serves peer metadata itself, such as the Kubernetes backend |
| 2 | Server cache (`server-cache`) | Files streamed by the Model Express server | `MODEL_EXPRESS_NO_SHARED_STORAGE=1`, a server address, and a Hugging Face model name |
| 3 | InstantTensor (`instant_tensor`) | Local safetensors files, with direct I/O | The `instanttensor` package is installed, the device is CUDA, and the engine adapter supports it (vLLM only in 0.7.0). `MX_INSTANT_TENSOR=0` disables it |
| 4 | ModelStreamer (`model_streamer`) | S3, Google Cloud Storage, Azure Blob Storage, or a local path, streamed through a bounded CPU buffer | `MX_MODEL_URI` is set and the `runai-model-streamer` package is installed |
| 5 | GPUDirect Storage (`gds`) | Local NVMe straight into GPU memory | The platform and engine adapter support GPUDirect Storage |
| 6 | Native (`default`) | The engine's own loader | Always |

If a strategy fails before it changes the model, the loader moves to the next one. If it fails after weights may have landed, the loader reinitializes the model first, so a partly loaded model is never served. The worker log names the eligible strategies and each attempt:

```text
Eligible loaders: ['rdma', 'instant_tensor', 'default']
[Worker 0] Trying strategy: rdma
```

### Peer-to-Peer Transfer

Peer-to-peer (P2P) transfer is what makes scale-out fast. Weights that are already serving inference act as the cache, so a new replica needs no storage read for its weights.

![Worker 1, the first replica, loads its weights from storage (step 1), registers them with NIXL and publishes its source metadata to the Model Express server (step 2). When its health endpoint reports ready, it marks itself ready (step 3). Worker 2, a new replica, asks the server for ready sources (step 4) and receives worker 1's NIXL metadata (step 5). Worker 2 reads the weights directly from worker 1's GPU memory over NIXL RDMA (step 6); the server never carries weight bytes. Worker 2 then publishes itself as another source (step 7).](../../../../../assets/img/model-express-p2p-scale-out.svg)

1. The first replica finds no ready source, so the RDMA strategy fails and a later strategy loads the weights from storage.
2. After loading, the worker registers its weight tensors with NIXL and publishes their metadata to the server.
3. The worker marks itself ready. With `MX_ARTIFACT_READY_URL` set, it waits until that health endpoint answers; in Dynamo, point it at the worker's system health endpoint, such as `http://127.0.0.1:9090/health`. Without it, a source is published as soon as its weights load, before the engine has finished warming up.
4. A new replica asks the server for ready sources with a matching identity and gets their NIXL metadata (steps 4 and 5).
5. It reads the post-processed weights straight from the source's GPU memory over NIXL RDMA (step 6), then publishes itself, so the pool of sources grows as you scale (step 7).

A source matches only when the model, revision, and parallelism layout match and the dtype, quantization, and accelerator are compatible. Prefill and decode workers of the same model publish under the same identity, so either can serve as a source for the other.

With `MX_ARTIFACT_TRANSFER=1`, a new replica also copies compatible JIT compilation caches (TorchInductor, Triton, DeepGEMM, FlashInfer and others) from the source, so it skips most of its warm-up compilation. This requires `MX_P2P_METADATA=1` (the default), a Redis or Kubernetes metadata backend, and writable cache directories in the worker.

### What the Server Stores

The server stores metadata only: the model registry (which models it has downloaded) and P2P source records (which workers hold which weights, and their NIXL descriptors). It keeps both in its metadata backend:

- **Kubernetes:** `ModelCacheEntry` and `ModelMetadata` custom resources. When a worker pod passes its `POD_NAME`, `POD_UID`, and `POD_NAMESPACE`, its source records are owned by the pod and deleted with it.
- **Redis:** keys in a Redis instance you provide.

The server also expires sources that stop sending heartbeats.

## Fallback Summary

| What fails | What happens |
|---|---|
| Server unreachable during model fetch | The component downloads directly from the hub. With an unreachable address, each attempt can wait for the connection timeout first |
| Server download fails | The component downloads directly from the hub |
| No ready P2P source | The loader tries the next eligible strategy; the first replica always takes this path |
| P2P transfer fails or times out | The loader may retry another source, then falls through to the next strategy |
| Every strategy fails | The worker fails to start with `No loading strategy succeeded` |
| `HF_HUB_OFFLINE=1` and nothing cached | The direct download cannot reach the hub, so the component fails to start |

## Related Topics

- [Choose a Model Loading Path](choose-a-model-loading-path.md)
- [Model Express Configuration Reference](model-express-reference.md)
- [Model Express architecture](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/ARCHITECTURE.md): library internals, gRPC services, NIXL registration
- [NIXL Overview](../nixl/overview.mdx)
