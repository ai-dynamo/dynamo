---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NIXL Overview
subtitle: The transfer library that moves KV cache, embeddings, and other tensors between Dynamo workers
---

NIXL (NVIDIA Inference Xfer Library) moves KV cache, embeddings, and other tensors between Dynamo workers. This page explains what it moves in a deployment, how to turn it on, and where to go to configure, check, and tune it.

Several Dynamo features depend on moving large blocks of GPU memory from one process to another fast enough that the user never notices. In disaggregated serving, the decode worker cannot produce a token until the prompt's KV cache arrives from the prefill worker. With KVCR, a worker reuses a prefix only if fetching it from a peer is faster than recomputing it. NIXL does those transfers. It moves data between GPU memory, host memory, and storage, uses the fastest path the two processes can reach (NVLink, RDMA, or TCP), and hides the network and storage details behind one API.

NIXL is a separate open-source library, [ai-dynamo/nixl](https://github.com/ai-dynamo/nixl), with its own [NIXL documentation](https://docs.nvidia.com/nixl/getting-started/overview/): its API, every backend, its environment variables, telemetry, benchmarks, and how to build it. These pages cover only how Dynamo uses NIXL, for NIXL 1.5, the series Dynamo's `main` branch ships; [Compatibility](../../../../reference/general/compatibility.mdx) lists the NIXL version in each engine image per release.

## What It Does for a Deployment

![Inside Dynamo, every arrow is a NIXL transfer. The frontend sends decoded image pixels to an aggregated worker. The encode worker sends image embeddings to an aggregated or prefill worker. A prefill worker sends the prompt's KV blocks to a decode worker. KVCR delivers KV blocks fetched from a peer worker's host memory or from local disk to the workers. Requests and transfer metadata travel on Dynamo's request plane, not over NIXL.](../../../../../assets/img/nixl-in-a-deployment.svg)

| Transfer | What moves | Who drives NIXL | Turned on by |
|---|---|---|---|
| **Disaggregated serving** | The prompt's KV cache, from the prefill worker's GPU to the decode worker's GPU | The engine's own KV transfer layer: vLLM `NixlConnector`, the SGLang NIXL transfer backend, or the TensorRT-LLM cache transceiver | Running separate prefill and decode workers; see [Configure NIXL for Your Engine](configure-nixl.mdx) |
| **KVCR fetches** | KV blocks another worker already computed, from its host memory pool to this worker | KVCR, inside each worker, when the router attaches a KV hint | [KV Cache Runner (KVCR)](../../kv-offload/kvcr.md) |
| **KVCR disk tier** | KV blocks between memory and local disk, through the `GDS_MT` or `POSIX` plugin | KVCR | [KVCR developer guide](https://github.com/ai-dynamo/kvcr/blob/main/docs/dev-guide.md) (experimental) |
| **Multimodal embeddings** | Image embeddings from an encode worker to the prefill or aggregated worker | `dynamo.nixl_connect` in the worker | `--embedding-transfer-mode nixl-write` (the default) or `nixl-read`; see [Encoder Disaggregation](../../../../use-cases/image-understanding/vlm-performance-optimization/encoder-disaggregation.md) |
| **Frontend media decoding** | Decoded image and video pixels from the frontend to an aggregated worker | The frontend's media loader | [Frontend Media Decoding](../../../../use-cases/image-understanding/vlm-performance-optimization/frontend-media-decoding.md) |
| **Model weights** | Weights from a running replica's GPU to a new replica | Model Express | [Model Express](../model-express/overview.mdx) |

NIXL carries only the bytes. The request, the decision of what to move and where, and the small piece of metadata that tells one worker where the other worker's memory is all travel on Dynamo's request plane or the engine's own side channel. [How NIXL Works in Dynamo](how-nixl-works.md) follows one transfer end to end.

## What You Set Up

The Dynamo runtime images include NIXL, so there is nothing to install. What you control is what the two processes can reach, because that decides the transport:

- **Workers on different nodes** need an RDMA fabric (InfiniBand, RoCE, or AWS EFA) and pods that request the RDMA device. Without it, KV moves over TCP. See [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md).
- **Workers in separate pods on one node** use RDMA or TCP by default; NVLink between pods needs an opt-in. See [Use NVLink between pods on one node](../../../../kubernetes/disaggregated-serving/overview.md#use-nvlink-between-pods-on-one-node).
- **Every worker pod** needs `/dev/shm` for NIXL. The operator mounts 8Gi by default (`sharedMemorySize` on the component); the Kubernetes guides raise it to 16Gi. Do not set `sharedMemorySize: "0"` on a worker, which removes the volume.

NIXL logs no error when it falls back to a slower transport. [Check Which Transport NIXL Uses](check-the-transport.mdx) shows how to confirm what a deployment actually got.

## In This Section

<CardGroup cols={2}>
  <Card title="Configure NIXL for Your Engine" href="configure-nixl.mdx">
    Select the NIXL backend, the network devices, and the side channel for vLLM, SGLang, and TensorRT-LLM.
  </Card>
  <Card title="How NIXL Works in Dynamo" href="how-nixl-works.md">
    Agents, memory registration, metadata exchange, and which worker starts each transfer.
  </Card>
  <Card title="Transports and Backends" href="transports-and-backends.md">
    How NIXL and UCX choose between NVLink, RDMA, and TCP, and when to use LIBFABRIC or a storage plugin.
  </Card>
  <Card title="Check Which Transport NIXL Uses" href="check-the-transport.mdx">
    Confirm the backend, the UCX transport, and that bytes actually move.
  </Card>
  <Card title="Monitor NIXL Transfers" href="monitor-nixl-transfers.mdx">
    NIXL's Prometheus metrics, the engines' own transfer metrics, and Nsight Systems traces.
  </Card>
  <Card title="Tune KV Transfer Performance" href="tune-kv-transfer-performance.md">
    Baseline the fabric, pin NICs to GPUs, and set the engine timeouts that matter for long prompts.
  </Card>
  <Card title="NIXL Configuration Reference" href="nixl-configuration-reference.md">
    Every NIXL, UCX, engine, and Dynamo setting that changes how transfers run.
  </Card>
  <Card title="Troubleshoot NIXL Transfers" href="troubleshoot-nixl.mdx">
    Fixes for failed agent creation, silent TCP fallback, slow transfers, and failed requests.
  </Card>
</CardGroup>

## Advanced: Use It Without the Rest of Dynamo

NIXL is a standalone library with C++, Python, and Rust APIs, and it needs no Dynamo component. vLLM's `NixlConnector`, SGLang, and TensorRT-LLM use it for disaggregated serving on their own, and RL frameworks use it for weight transfer. Start with the [NIXL Quick Start](https://docs.nvidia.com/nixl/getting-started/quick-start/). To move tensors between your own Dynamo workers, use the [NIXL Connect API](../../../../reference/nixl-connect/overview.mdx) instead of raw NIXL.

## Related Topics

- [NIXL documentation](https://docs.nvidia.com/nixl/getting-started/overview/): the library itself
- [How Components Connect](../../concepts/system-architecture/how-components-connect.md): NIXL next to the other Dynamo components
- [Disaggregated Serving](../../concepts/system-architecture/disaggregated-serving.md): the architecture that depends on KV transfer
- [Disaggregated Serving on Kubernetes](../../../../kubernetes/disaggregated-serving/overview.md): write a prefill/decode DynamoGraphDeployment
- [NIXL Backend Guide](https://github.com/ai-dynamo/nixl/blob/main/docs/BackendGuide.md): write a NIXL plugin
