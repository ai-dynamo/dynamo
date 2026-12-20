---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Transports and Backends
subtitle: How NIXL and UCX decide whether a transfer runs over NVLink, RDMA, or TCP
---

The same KV transfer can take a few milliseconds or tens of seconds depending on the path it takes. Two choices decide the path. The engine picks a NIXL **backend**, the plugin that does the work (UCX unless you say otherwise). Inside UCX, a **transport** is picked per connection from what both processes can reach. You set the first; you influence the second through how you deploy the workers. This page explains both so you can predict the path before you check it with [Check Which Transport NIXL Uses](check-the-transport.mdx).

## Backends

A NIXL backend is a plugin loaded by the agent. Dynamo uses four of them:

| Backend | Used in Dynamo for |
|---|---|
| `UCX` | The default for every engine, for KVCR peer fetches, for `dynamo.nixl_connect`, and for frontend media decoding |
| `LIBFABRIC` | KV transfer on AWS EFA with vLLM and SGLang; see [EFA on AWS](../../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx) |
| `GDS_MT`, `POSIX` | KVCR's local disk tier (`GDS_MT` by default, `POSIX` for reads into host memory) |

NIXL has other backends for storage and object stores that Dynamo does not use directly. [NIXL Backend Selection](https://docs.nvidia.com/nixl/user-guide/backend-selection/) lists them all with what each moves. To see which plugins a Dynamo image includes, see [Check Which Transport NIXL Uses](check-the-transport.mdx#list-the-plugins-in-an-image).

Two agents can transfer only over a backend both of them loaded. If the prefill worker loads LIBFABRIC and the decode worker loads UCX, the transfer has no common backend and fails, so set the backend identically on every worker that exchanges data.

## How UCX Picks a Transport

UCX looks at the two endpoints of each connection and uses the fastest transport they share. For a GPU-to-GPU KV transfer, the decision looks like this:

![Start: a KV transfer between two worker processes. First question: are both workers on the same node? If yes, second question: do they share a PID namespace and can each see the other's GPU? If yes, UCX uses CUDA IPC, which runs over NVLink when the GPUs are NVLink-connected and over PCIe otherwise. If the workers are on different nodes, or on one node without that sharing, third question: do both workers have an RDMA device? If yes, UCX uses RDMA: rc_mlx5 on InfiniBand or RoCE, srd on AWS EFA. If no, UCX falls back to TCP, which works but is slow enough for long prompts to hit the engine's transfer timeout.](../../../../../assets/img/nixl-transport-choice.svg)

- **CUDA IPC** (`cuda_ipc`) maps the peer GPU's memory directly. It is the fastest path on one node, over NVLink when `nvidia-smi topo -m` shows `NV#` between the two GPUs and over PCIe otherwise. Since UCX 1.23, UCX treats CUDA IPC as unreachable between processes in different PID namespaces unless both GPUs support fabric handles (IMEX), and the importing process must be able to see the peer GPU. Two Kubernetes pods meet neither condition by default, even on the same node. [Use NVLink between pods on one node](../../../../kubernetes/disaggregated-serving/overview.md#use-nvlink-between-pods-on-one-node) describes the opt-in and its security cost. Two ranks inside one worker process or one pod are not affected.
- **RDMA** moves data NIC to NIC. With GPUDirect RDMA, the NIC reads and writes GPU memory directly; without it, data is staged through host memory. InfiniBand and RoCE show up as `rc_mlx5` or `dc_mlx5`, and AWS EFA through UCX as `srd`. Each pod must request the RDMA device; see [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md).
- **TCP** (`tcp`) works everywhere and is the fallback. It is slow enough that transfers of long prompts can exceed the engine's KV transfer timeout, and NIXL logs no error when UCX chooses it.

For host memory on one node, such as a KVCR fetch between two workers on the same machine, UCX uses shared-memory transports such as `cma` instead of TCP when the processes can see each other.

### Multi-Node NVLink

On systems with NVLink across nodes, such as GB200 and GB300 NVL72 racks with IMEX, CUDA IPC can reach GPUs on other nodes in the same NVLink domain. For vLLM, the KV cache must be allocated through the CUDA virtual memory API (`--enable-cumem-allocator`) and UCX told to use the fabric (`UCX_CUDA_IPC_ENABLE_MNNVL=y`); see the [vLLM NixlConnector guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/nixl_connector_usage.md#for-nvidia-gb-series-gpus). Do not exclude `cuda_ipc` from `UCX_TLS` at the same time: with `UCX_TLS=^cuda_ipc`, the MNNVL setting has no transport to apply to and KV moves over RDMA.

### Restricting UCX Yourself

Setting `UCX_TLS` limits which transports UCX may use. With GPUs present, NIXL 1.5 refuses a `UCX_TLS` that enables no CUDA transport and fails agent creation with `NIXL_ERR_BACKEND`; include `cuda_copy` (staged through host memory) or `cuda` (which adds CUDA IPC). Keep a network transport (`tcp`, or your RDMA transport) in the list as well: NIXL's UCX backend needs one that supports peer failure handling, and with only `cuda_ipc,cuda_copy,sm,self` agent creation fails with `no active messages transport` followed by `NIXL_ERR_BACKEND`. Setting `UCX_TLS` does not make CUDA IPC reachable between pods that fail the conditions above. `UCX_NET_DEVICES` limits which NICs UCX uses; [Tune KV Transfer Performance](tune-kv-transfer-performance.md#pin-each-gpu-to-its-nearest-nic) explains when to set it.

## Which Backend to Use

| Deployment | Backend | Transport you should see |
|---|---|---|
| Prefill and decode ranks in one process or one pod | UCX | `cuda_ipc` |
| Prefill and decode pods on one node, default pods | UCX | RDMA if the pods request it, otherwise `tcp` |
| Prefill and decode pods on one node, NVLink opt-in | UCX | `cuda_ipc` |
| Nodes with InfiniBand or RoCE | UCX | `rc_mlx5` or `dc_mlx5` |
| AWS EFA, vLLM or SGLang | LIBFABRIC | EFA through libfabric |
| AWS EFA, TensorRT-LLM | UCX, which the [TensorRT-LLM KV transfer guide](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md#aws-efa) recommends | `srd` |
| GB200 or GB300 NVL72 with IMEX | UCX | `cuda_ipc`, with the multi-node NVLink settings above |
| Development without RDMA | UCX | `tcp`; acceptable for short prompts only |

On AWS EFA, Dynamo's own EFA deployment tests run vLLM and SGLang with the LIBFABRIC backend. The [SGLang GLM-5 EFA recipe](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/recipes/glm-5-nvfp4/sglang/disagg/efa/README.md) reports that the benefit of LIBFABRIC over UCX grows with the KV cache size per request. [Configure NIXL for Your Engine](configure-nixl.mdx) shows how to select the backend in each engine.

## Related Topics

- [Configure NIXL for Your Engine](configure-nixl.mdx)
- [Check Which Transport NIXL Uses](check-the-transport.mdx)
- [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md)
- [UCX documentation](https://openucx.readthedocs.io/): transports and environment variables
