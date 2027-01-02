---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: GPU Memory Service
subtitle: Keep model weights in GPU memory outside the engine process, so the next engine on that GPU imports them instead of loading them
---

GPU Memory Service (GMS) holds a worker's GPU memory in a separate process from the inference engine. The first engine on a GPU loads the weights from storage and hands them to the service; any later engine on the same GPU, such as a restarted engine, a standby engine taking over after a failure, or a pod restored by [Dynamo Snapshot](dynamo-snapshot.md), imports those weights directly from GPU memory. The weights stay allocated when an engine process exits.

GMS is part of Dynamo, in `lib/gpu_memory_service`. Its Kubernetes API is **Experimental**. This page describes Dynamo's `main` branch. For the protocol, the lock state machine, and the client API, see the [GPU Memory Service README](https://github.com/ai-dynamo/dynamo/blob/main/lib/gpu_memory_service/README.md).

## How It Works

![The GPU Memory Service runs next to the engine on each GPU and owns the GPU memory allocations. Step 1, the first worker on the GPU gets the write lock, reads the weights from storage once, and commits them to the service. Step 2, a later worker on the same GPU gets a read lock and imports the committed weights from GPU memory without reading storage.](../../../../../assets/img/startup-gms.svg)

- **The service owns the memory.** A GMS server runs for each GPU. It allocates GPU memory with CUDA virtual memory management and passes handles to engines over a Unix socket. It never maps the memory itself, so it is not affected when an engine crashes.
- **One writer, then many readers.** The first engine to connect gets the write lock, loads the weights from storage, and commits them. Engines that connect later get a read lock and map the committed weights into their own address space. No copy and no storage read happens.
- **The connection is the lock.** When an engine process exits, its socket closes and its lock is released. The committed weights remain.
- **Weights and KV cache are kept apart.** Weights use the publish-and-import flow. The KV cache uses its own pool that only one engine writes at a time, so a standby engine can release its KV cache and take it back when it becomes active.

GMS shares weights between engines on one GPU. It does not move weights between GPUs or nodes; [Model Express](overview.mdx) does that.

## Where Dynamo Uses It

| Use | What GMS adds |
|---|---|
| Faster engine restart | A restarted engine on the same GPU imports the weights instead of reading them from storage. |
| Shadow engine failover | A standby engine maps the same weights from GMS but does not hold the full KV cache. When the active engine fails, the standby takes over the GPU without loading weights. Failover does not preserve in-flight requests or KV cache contents. See [Fault Tolerance](../../../../kubernetes/fault-tolerance/introduction.md). |
| Dynamo Snapshot | Weights live in the service, not in the checkpointed engine process. The capture pod can save them separately and the restore pod loads them back into the service. See [Snapshot and GPU Memory Service](dynamo-snapshot.md#snapshot-and-gpu-memory-service). |

## Turn It On

**With the Dynamo operator.** Add `experimental.gpuMemoryService` to a worker component and pass `--load-format gms` to the engine. The operator adds the GMS server as a sidecar and replaces the worker's GPU request with a Dynamic Resource Allocation (DRA) `ResourceClaim`, so the server and the engine share the GPUs. This needs Kubernetes 1.34 or newer with DRA enabled and the NVIDIA GPU DRA driver. See [GPU Device Plugin Compatibility](#gpu-device-plugin-compatibility) before selecting nodes.


```yaml
spec:
  components:
    - name: worker
      type: worker
      experimental:
        gpuMemoryService: {}
      podTemplate:
        spec:
          containers:
            - name: main
              command: ["python3", "-m", "dynamo.vllm"]
              args: ["--model", "Qwen/Qwen3-0.6B", "--load-format", "gms"]
```

Complete manifests are in the repository: [vLLM](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/agg_gms.yaml), [SGLang](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/sglang/deploy/agg_gms.yaml), and [vLLM with shadow failover](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/gms-failover.yaml).

| `gpuMemoryService` field | Values | What it does |
|---|---|---|
| `mode` | `IntraPod` (default), `InterPod` | `IntraPod` runs the GMS server as a sidecar in the worker pod. `InterPod` runs it in its own pod per rank, sharing the GPUs through DRA; the [shadow failover example](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/gms-failover.yaml) uses this mode. |
| `deviceClassName` | default `gpu.nvidia.com` | The DRA `DeviceClass` the claim requests GPUs from. |
| `extraClientContainers` | container names | Other containers in the pod that should also connect to GMS. `IntraPod` only. |

Shadow failover is configured with `experimental.failover`, which requires `gpuMemoryService` with the same `mode` and the `nvidia.com/dynamo-kube-discovery-mode: container` annotation on the DGD.

**Without Kubernetes.** Start the GMS server before the engine with `python3 -m gpu_memory_service.cli.server`; it starts one server process per GPU. Then launch the worker with `--load-format gms`. The Dynamo vLLM and SGLang workers select the GMS loader and the settings it needs on their own, so the `--worker-cls` and `--enable-memory-saver` flags in the [GMS README](https://github.com/ai-dynamo/dynamo/blob/main/lib/gpu_memory_service/README.md) are not needed. The README also lists the `--model-loader-extra-config` options, such as `gms_read_only`.

### GPU Device Plugin Compatibility

GMS operator deployments use the NVIDIA GPU DRA driver. They do not support nodes where the NVIDIA GPU device plugin also advertises the same GPUs to workloads. Running both allocators can assign one GPU to a DRA claim and a device-plugin pod at the same time.

If the device plugin is installed cluster-wide, dedicate separate GPU nodes to GMS. Label those nodes for DRA workloads, and prevent device-plugin pods from running there with node affinity that excludes the DRA label. If you use a taint to exclude the device plugin, the GMS worker pods and the DRA driver's kubelet plugin both need a matching toleration. On those nodes, install the NVIDIA GPU DRA driver with `gpuResourcesEnabledOverride=true`. Do not enable GMS on mixed-allocation nodes.

This limitation applies to both `IntraPod` and `InterPod` GMS modes. The operator does not share a device-plugin GPU between the engine and GMS containers without a DRA claim.

Label each node that you dedicate to GMS. `nvidia.com/gms-dra` is an example label; you can use any label key.

```bash
kubectl label nodes <dra-node> nvidia.com/gms-dra=true
```

Then select those nodes in the worker's pod template.

```yaml
spec:
  components:
    - name: worker
      type: worker
      experimental:
        gpuMemoryService: {}
      podTemplate:
        spec:
          nodeSelector:
            nvidia.com/gms-dra: "true"
```

The exact device-plugin exclusion and DRA driver installation steps depend on the Kubernetes distribution. Verify that only the DRA driver advertises GPUs on selected nodes before starting a GMS workload.

## Engine Support

| Engine | Support |
|---|---|
| vLLM | Supported: weights and KV cache |
| SGLang | Supported: weights and KV cache |
| TensorRT-LLM | **Experimental**: weights only |

Upstream integration into the engines is still in progress. The [compatibility page](../../../../reference/general/compatibility.mdx) has the current status. A [sidecar backend](../../concepts/system-architecture/sidecar-backends.mdx) needs its own GMS integration.

## Related Topics

- [Model Loading and Fast Startup](fast-startup-overview.mdx): how GMS fits with Model Express and Dynamo Snapshot.
- [Dynamo Snapshot](dynamo-snapshot.md): restore initialized workers from a checkpoint.
- [Fault Tolerance](../../../../kubernetes/fault-tolerance/introduction.md): shadow engine failover and the other recovery mechanisms.
