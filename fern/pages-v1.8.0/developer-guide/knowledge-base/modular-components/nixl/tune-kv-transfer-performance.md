---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tune KV Transfer Performance
subtitle: Find where transfer time goes, then fix the path, the NIC placement, and the engine settings
---

In disaggregated serving, the KV transfer sits between prefill and the first decoded token, so every millisecond it takes adds to Time To First Token (TTFT). Most slow transfers come from the path, not from NIXL: the wrong transport, a NIC far from the GPU, or data staged through host memory. Work through this page in order, and measure after each change.

## Measure the Transfer

Start from numbers, on the worker that posts the transfer (decode for vLLM, prefill for SGLang); see [Monitor NIXL Transfers](monitor-nixl-transfers.mdx).

- **Transfer time per request**: `agent_xfer_time_us` from NIXL telemetry, or `vllm:nixl_xfer_time_seconds` on vLLM.
- **Effective bandwidth**: bytes over time for the same window, for example `rate(agent_rx_bytes_total[5m]) / (rate(agent_xfer_time_us_sum[5m]) / 1e6)`. vLLM's `KV Transfer metrics` log line prints it directly as `Throughput (MB/s)`.
- **Share of TTFT**: compare transfer time with TTFT. If the transfer is a small fraction, tune prefill or the router instead.

Compare the effective bandwidth with what the link should deliver. A rate in the range of a few hundred MB/s to a few GB/s on an RDMA fabric usually means TCP or host staging.

## Baseline the Fabric with NIXLBench

To know what the link can do without Dynamo or an engine in the way, run [NIXLBench](https://docs.nvidia.com/nixl/user-guide/benchmarking-nixl/nixl-bench/) between the same two nodes or GPUs. The NIXLBench page covers building it and its other options. A GPU-to-GPU run over UCX between two nodes looks like this:

```bash
nixlbench --etcd_endpoints http://etcd-server:2379 --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM
```

Run the same command with `--backend LIBFABRIC` on AWS EFA. Use the block sizes your KV transfers actually have: one KV block, or one page in SGLang, is one descriptor. [KVBench](https://docs.nvidia.com/nixl/user-guide/benchmarking-nixl/kv-bench/) generates NIXLBench runs with the KV cache layout of common models. If NIXLBench is fast and Dynamo transfers are slow, the problem is in the deployment; if NIXLBench is slow too, fix the fabric first.

## Use the Fastest Transport

Confirm the transport with [Check Which Transport NIXL Uses](check-the-transport.mdx), then:

- **One node**: CUDA IPC over NVLink is the fastest path. Default pods use RDMA or TCP instead; the [NVLink opt-in](../../../../kubernetes/disaggregated-serving/overview.md#use-nvlink-between-pods-on-one-node) changes that, at a security cost.
- **Across nodes**: RDMA with GPUDirect, never TCP for production traffic.
- **NVL72 racks**: CUDA IPC across nodes needs the [multi-node NVLink settings](transports-and-backends.md#multi-node-nvlink).
- **AWS EFA with vLLM or SGLang**: the LIBFABRIC backend. The [SGLang GLM-5 EFA recipe](https://github.com/ai-dynamo/dynamo/blob/v1.8.0/recipes/glm-5-nvfp4/sglang/disagg/efa/README.md) measured that LIBFABRIC's advantage over UCX grows with the KV size per request.

## Pin Each GPU to Its Nearest NIC

On nodes with several NICs, a transfer that leaves through a NIC on another PCIe switch or CPU socket crosses the host interconnect and loses bandwidth. Run `nvidia-smi topo -m` on the node and, for each GPU, note the NICs marked `PIX` (same PCIe switch). Then restrict UCX to those NICs:

- Set `UCX_NET_DEVICES` on the worker, for example `mlx5_0:1,mlx5_1:1`. When every rank of a worker shares one value, list the NICs of all its GPUs.
- With SGLang, pass `--disaggregation-ib-device` with a per-GPU mapping instead, such as `'{0: "mlx5_0", 1: "mlx5_1"}'`, so each rank uses only its own NICs.

Restricting NICs also avoids a known stall: with every NIC visible, workers can hang while exchanging transfer metadata. Leave out NICs that are not on the compute fabric. See [Configure NIXL for Your Engine](configure-nixl.mdx#configure-the-workers).

## Avoid Staging Through Host Memory

With GPUDirect RDMA, the NIC reads and writes GPU memory directly. Without it, UCX copies each block to host memory first, which caps bandwidth well below the link speed.

- Enable GPUDirect RDMA on the nodes; on Kubernetes, through the GPU Operator. See [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md).
- On AWS EFA, UCX stages through host memory on kernel 6.8 and later; use LIBFABRIC with vLLM and SGLang. See [EFA on AWS](../../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx).
- GDRCopy speeds up small copies between host and GPU memory; NIXL works without it but recommends it for maximum performance.
- In vLLM, keep `kv_buffer_device` at its default (`cuda`). Setting it to `cpu` buffers KV in host memory.

## Reduce Descriptor Count

NIXL moves a list of memory descriptors per transfer, and the list grows with the number of KV blocks and with how the KV cache is laid out. Many small descriptors cost more than a few large ones.

- Watch `vllm:nixl_num_descriptors` on vLLM. A high count means fragmented KV.
- A larger KV block size (`--block-size` in vLLM, `--page-size` in SGLang) makes fewer, larger descriptors, at the cost of coarser prefix-cache matching.
- Prefill and decode with different tensor parallelism split attention heads differently, which produces many small descriptors. TensorRT-LLM can gather them into one buffer before sending: set `cache_transceiver_config.kv_cache_bounce_size_mb` (for example `512`) on both workers. It requires the Python transceiver with TensorRT-LLM's C++ NIXL agent.

## Set the Engine Timeouts for Long Prompts

A transfer that is correct but slow can still fail a request when it outlasts the engine's timeout. Raise the timeout only after the path is right:

| Engine | Setting | Default | Raise when |
|---|---|---|---|
| vLLM | `kv_connector_extra_config.kv_lease_duration` on the prefill worker | 30 s | `vllm:nixl_num_kv_expired_reqs` grows: decode reads blocks after the prefill worker freed them |
| SGLang | `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` on decode, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` on prefill | 300 s each | The log warns that requests timed out waiting for the transfer or for page indices |
| TensorRT-LLM | `cache_transceiver_config.kv_transfer_timeout_ms` | 60,000 ms | Transfers time out on long prompts |
| KVCR | `operation_timeout_ms`, with `abandon_timeout_ms` at least twice as large | 1,000 ms | `remote_deliver` partial or failed counts rise under load |

## Other Settings

- **TensorRT-LLM pipelined transfer**: `cache_transceiver_config.enable_pipelined_transfer: true` sends each completed chunk of a chunked prefill while later chunks compute. It has strict requirements, including chunked prefill and no pipeline or context parallelism; see TensorRT-LLM's `CacheTransceiverConfig`.
- **TensorRT-LLM UCX workers**: `TRTLLM_NIXL_NUM_WORKERS` sets the number of UCX workers in TensorRT-LLM's C++ NIXL agent.
- **Frontend media decoding over TCP**: `DYN_MM_NIXL_PROGRESS_DELAY_US=0` on the frontend removes up to 1 ms of wait per image read, at the cost of one busy CPU core per NIXL agent. See [Frontend Media Decoding](../../../../use-cases/image-understanding/vlm-performance-optimization/frontend-media-decoding.md#nixl-progress-thread).

## Related Topics

- [Transports and Backends](transports-and-backends.md)
- [Troubleshoot NIXL Transfers](troubleshoot-nixl.mdx)
- [Performance Tuning on Kubernetes](../../../../kubernetes/operations/performance-tuning.md): sizing prefill and decode pools
