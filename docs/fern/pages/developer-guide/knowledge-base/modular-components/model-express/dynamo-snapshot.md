---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Dynamo Snapshot
subtitle: Restore initialized workers from a checkpoint so new replicas skip model loading and warm-up
---

**Experimental.** Dynamo Snapshot checkpoints a worker once it has loaded its weights and initialized its engine, then starts new worker pods from that checkpoint. A restored worker resumes where the checkpoint was taken, so it skips downloading the model, loading weights, and warming up kernels and graphs. Use it when scale-out, scale-to-zero, or restarts have to finish in seconds rather than minutes.

Snapshot is a separate open-source project, [ai-dynamo/snapshot](https://github.com/ai-dynamo/snapshot), that provides the checkpoint and restore primitives for GPU pods. Dynamo's operator decides which workers to capture and when to restore them. This page describes Dynamo's `main` branch, whose platform chart bundles Snapshot 0.2.0. To run it, follow [Restore Workers with Dynamo Snapshot](../../../../kubernetes/model-deployment/model-loading/snapshot.mdx).

## How It Works in a Deployment

![Step 1, a DGD component sets experimental.checkpoint.enabled and the Dynamo operator creates a SnapshotJob. Step 2, the capture pod starts the worker normally and waits until it is ready. Step 3, the Snapshot node agent checkpoints the running process, CPU and GPU memory, with CRIU and cuda-checkpoint, and writes the artifact to the snapshot store, an RWX volume or S3, recorded as a PodSnapshot. Step 4, the operator creates worker pods with the nvidia.com/restore-from annotation; each starts in restore standby. Step 5, the node agent restores the process, and the worker resumes and registers with Dynamo.](../../../../../assets/img/startup-snapshot-flow.svg)

1. **Opt in.** A worker component in the DynamoGraphDeployment (DGD) sets `experimental.checkpoint.enabled: true`. The Dynamo operator creates a Snapshot `SnapshotJob` for it.
2. **Capture once.** The capture pod starts the worker normally: download, load, initialize. When the worker is ready, the engine releases or retains its KV cache as the backend requires and pauses.
3. **Checkpoint.** The Snapshot node agent on that GPU node checkpoints the running process, its CPU memory with CRIU and its GPU memory with `cuda-checkpoint`, and writes the artifact to the snapshot store. Snapshot records it as a `PodSnapshot`.
4. **Create restore pods.** For new worker pods, the operator adds the `nvidia.com/restore-from` annotation and sets `SNAPSHOT_RESTORE_STANDBY=1` on the worker container. The Dynamo worker module sees the variable and waits in standby instead of initializing.
5. **Restore.** The node agent restores the checkpointed process into the pod. The worker resumes, registers with Dynamo, and the router starts sending it requests. The pod gets the `nvidia.com/Restored` condition.

The snapshot store is shared storage that every GPU node can read: a `ReadWriteMany` volume or an S3 bucket.

## Settings on the DGD

The settings live under `experimental.checkpoint` on a worker component. The API shape may change between releases.

| Field | Values | What it does |
|---|---|---|
| `enabled` | `true` / `false` | Turns checkpointing on for this component. |
| `startupPolicy` | `Immediate` (default), `WaitForCheckpoint` | `Immediate` starts workers cold while capture runs; only pods created after the snapshot is ready restore from it, and running workers are not restarted. `WaitForCheckpoint` keeps the component at zero replicas until the snapshot is ready, then starts every worker from it. |
| `deletionPolicy` | `Delete` (default), `Retain` | Whether the DGD-managed `PodSnapshot` and its artifact are deleted with the DGD. |
| `checkpointRef` | name of a `PodSnapshot` | Restores from an existing snapshot in the same namespace instead of capturing a new one. A referenced snapshot is never deleted by the DGD. |
| `targetContainerName` | container name, default `main` | The container to checkpoint and restore. |
| `job` | `podTemplate`, `gmsClientContainers` | Customizes the capture pod, for example to add helper containers. |

The DGD reports progress in `status.checkpoints.<component>`, with `ready` and `checkpointName`. The full field list is in the [API reference](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx#experimentalspec).

## What a Restore Needs

- **The same hardware and driver.** A checkpoint restores on a node with matching GPU hardware and driver versions.
- **One node per worker.** Single-GPU and multi-GPU workers are supported when the worker runs on one node. Multinode workers are not supported yet.
- **A privileged node agent.** Snapshot runs a privileged DaemonSet on GPU nodes. The cluster must allow it.
- **Snapshot's platform prerequisites.** Linux kernel 5.13 or newer, containerd or CRI-O, NVIDIA GPU Operator 26.3 or newer with MIG disabled, and kernel-mode driver 580 or newer. See [Snapshot prerequisites](https://github.com/ai-dynamo/snapshot/blob/main/docs/get-started/prerequisites.md).
- **A worker that implements the restore standby contract.** `dynamo.vllm`, `dynamo.sglang`, and `dynamo.trtllm` do. A custom worker must call `maybe_run_restore_standby_mode()` before it imports any engine code; see [Use a Custom Worker Entrypoint](../../../../kubernetes/model-deployment/model-loading/snapshot.mdx#use-a-custom-worker-entrypoint). The frontend does not implement it.

## Engine Support

| Engine | Support |
|---|---|
| vLLM | Supported with a caveat: single-node, single- and multi-GPU |
| SGLang | Supported with a caveat: single-node, single- and multi-GPU |
| TensorRT-LLM | **Experimental**: aggregated text workers only; the worker turns metrics publishing off (`--publish-metrics`, `--publish-per-request-metrics` and forward-pass metrics) |

The [compatibility page](../../../../reference/general/compatibility.mdx) has the current status per engine.

## Snapshot and GPU Memory Service

A worker that uses [GPU Memory Service](gpu-memory-service.md) keeps its weights in a separate service rather than in the engine process. The capture pod can save those weights with a GPU Memory Service saver container (`job.gmsClientContainers` and `job.podTemplate`), and the restore pod loads them back into the service while Snapshot restores the engine process. The [Snapshot blog post](../../../../blog/2026/dynamo-snapshot.mdx) describes how this, together with releasing the KV cache before capture, shortens restores.

## Install Snapshot

The Dynamo platform chart can install Snapshot with `global.snapshot.install=true` and enable the operator integration with `dynamo-operator.checkpoint.enabled=true`. For production, Snapshot recommends a separate installation; enable only the operator integration in that case, and never run two cluster-wide Snapshot operators. The [Snapshot walkthrough](../../../../kubernetes/model-deployment/model-loading/snapshot.mdx) has the commands.

## Related Topics

- [Model Loading and Fast Startup](fast-startup-overview.mdx): how Snapshot fits with Model Express and GPU Memory Service.
- [Restore Workers with Dynamo Snapshot](../../../../kubernetes/model-deployment/model-loading/snapshot.mdx): capture and restore a TensorRT-LLM worker.
- [Snapshot documentation](https://github.com/ai-dynamo/snapshot/tree/main/docs): architecture, storage tuning, and troubleshooting checkpoint and restore failures.
