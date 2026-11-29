---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Choose a Model Loading Path
subtitle: Match model storage and Model Express settings to your cluster's storage, network, and scale
---

How a Dynamo deployment gets its model depends on where the weights start, what storage the pods can share, and whether the GPUs are connected by an RDMA fabric. This page maps common situations to a loading path and the settings that turn it on. The paths combine: for example, a server cache for model files plus peer-to-peer transfer for weights is a common production setup. For how each path works, see [How Model Express Works](how-model-express-works.md).

## Paths at a Glance

| Your situation | Path | Settings | Where the weights come from on a new worker |
|---|---|---|---|
| A few replicas, a `ReadWriteMany` volume, no Model Express | Shared PVC | Mount the volume as the Hugging Face cache; pre-download with a Job or let the first pod download | The volume |
| Many replicas or restarts, a `ReadWriteMany` volume | Model Express server, shared storage | `MODEL_EXPRESS_URL`; the server and every Dynamo pod mount the same volume | The volume, downloaded once by the server |
| No shared storage | Model Express server, no shared storage | `MODEL_EXPRESS_URL`, `MODEL_EXPRESS_NO_SHARED_STORAGE=1`; optionally `HF_HUB_OFFLINE=1` | Streamed from the server into the pod |
| Large model, frequent scale-out, RDMA fabric | Peer-to-peer weight transfer | The Model Express load format; `MODEL_EXPRESS_URL`; RDMA resources on the workers | GPU memory of a running replica |
| Weights in S3, Google Cloud Storage, or Azure Blob Storage | ModelStreamer | The Model Express load format; `MX_MODEL_URI` | Object storage, streamed into GPU memory |
| Slow reads from a parallel filesystem | Concurrent loader, no Model Express | `--load-format runai_streamer` (vLLM); filesystem striping | The volume, read with many concurrent streams |

## Shared Volume with a Model Express Server

Use this when your cluster has `ReadWriteMany` storage, such as Amazon EFS, Azure Files, Azure Managed Lustre, or Filestore. The server downloads each model once into the volume, and every frontend and worker reads it from there. Without a server, the first pods to start each download the model at the same time and can hit Hugging Face rate limits; the server serializes that into one download.

Set up: [Deploy Model Express on Kubernetes](deploy-model-express-kubernetes.mdx).

## Server Streaming Without Shared Storage

Use this when pods cannot share a volume, for example with `ReadWriteOnce` storage only, or when the server runs in a different namespace from the workers. Each Dynamo pod sets `MODEL_EXPRESS_NO_SHARED_STORAGE=1`, and the server streams the files into the pod's own cache.

- One download from the hub per model, but one stream per pod: N replicas starting together cost N times the model size in server egress. Size the server's network for it, or stagger large rollouts.
- With only this setting, the engines still make Hugging Face API calls for each replica. Add `HF_HUB_OFFLINE=1` to stop them. The tradeoff: if the server is down, pods fail to start instead of falling back to a direct download.
- Give each pod a volume at the cache path, such as an `emptyDir` sized for the model. Without one, the files land in the container's writable layer and are lost on restart.

For weights loaded through the Model Express loader, the server-cache strategy streams the weight files the same way.

## Peer-to-Peer Weight Transfer

Use this when a large model scales out often and the GPU nodes share an RDMA fabric such as InfiniBand, RoCE, NVLink, or AWS EFA. The first replica loads from storage; every later replica copies the weights from a running replica's GPU memory over NIXL. The transfer does not need target pods to mount the source's filesystem, but each target still needs the configuration and tokenizer files, so combine it with one of the paths above for those.

Requirements: the vLLM or SGLang runtime image (both include the Model Express client), RDMA device resources on the worker pods, the Model Express server with a Redis or Kubernetes metadata backend, and replicas with the same model, revision, and parallelism layout.

Set up: [Load Weights with Model Express](load-weights-with-model-express.mdx).

## Object Storage with ModelStreamer

Use this when the checkpoint lives in object storage and you do not want to copy it to a volume first. Set `MX_MODEL_URI` to an `s3://`, `gs://`, or `az://` URI, or an absolute local path, and use the Model Express load format. ModelStreamer reads safetensors ranges concurrently and places them in GPU memory as they arrive. Direct streaming does not need a Model Express server; add `MODEL_EXPRESS_URL` and RDMA resources when later replicas should copy from the first one instead.

Credentials come from the storage SDK's usual sources: environment variables, workload identity, or a mounted secret.

## Without Model Express

Dynamo works without a Model Express server. Each component downloads the model from the hub on its own, into its Hugging Face cache. This is fine for one or a few replicas. Beyond that, mount a shared cache volume, set `HF_TOKEN` (anonymous requests have a lower rate limit), or add a Model Express server.

For faster reads from a shared PVC without Model Express, see [Fast Model Weight Loading](../../../../kubernetes/model-deployment/model-loading/fast-model-loading.mdx).

## Related Topics

- [How Model Express Works](how-model-express-works.md)
- [Model Storage Overview](../../../../kubernetes/installation/model-storage/overview.md)
- [Choose a Model Express path](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/guides/choose-a-path.md): the Model Express project's guide, including paths without Dynamo
