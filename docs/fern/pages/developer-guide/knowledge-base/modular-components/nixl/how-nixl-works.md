---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: How NIXL Works in Dynamo
subtitle: Agents, registered memory, metadata exchange, and which worker starts each transfer
---

This page follows a KV transfer from setup to completion: what NIXL creates in each worker, how two workers learn enough about each other to move data, and which side starts the transfer in each engine. Knowing which side starts it tells you where to look for transfer metrics and errors. For the transport NIXL picks, see [Transports and Backends](transports-and-backends.md); for the library's own design, see the [NIXL architecture overview](https://docs.nvidia.com/nixl/getting-started/architecture/).

## One Agent per Process

A process that moves data through NIXL creates a **NIXL agent**. The agent loads one or more **backends**, NIXL's name for a transfer plugin such as UCX, LIBFABRIC, GDS, or POSIX, and keeps track of the memory the process has registered and of the peers it has talked to. Each agent has a name that is unique across the deployment.

In Dynamo, agents live where the data lives:

| Process | Agents |
|---|---|
| vLLM worker | One per worker rank, created by `NixlConnector` |
| SGLang worker | One per scheduler process, that is one per node-local rank |
| TensorRT-LLM worker | One per rank, created by the cache transceiver |
| Worker with KVCR | One owned by KVCR, plus one in each Guard when Guard is used |
| Worker that sends or receives embeddings | One or more per `dynamo.nixl_connect` connector |
| Frontend with media decoding | Up to two per worker set: one for chat requests, one for completions |

Because each rank has its own agent, a worker with eight GPUs runs eight agents. That matters for telemetry: each agent with a Prometheus exporter binds its own port. See [Monitor NIXL Transfers](monitor-nixl-transfers.mdx).

## Register Memory Once, Then Exchange Metadata

Before NIXL can move a buffer, the owning agent registers it with each backend that will touch it. Registration pins the memory and, for RDMA, produces the keys a remote NIC needs to read or write it. The engines register the whole KV cache once at startup, so per-request transfers only name block offsets inside memory that is already registered. KVCR registers its host memory pool once for the same reason; see [KVCR Memory Options](../../kv-offload/kvcr.md#memory-options).

A transfer also needs the peer's **metadata**: its connection information for each backend and the keys for its registered memory. Agents exchange metadata out of band, then cache it, so the exchange happens once per pair of agents rather than once per request. Each engine has its own side channel for this:

| Engine or component | How metadata reaches the peer |
|---|---|
| vLLM | A ZeroMQ handshake on the prefill worker's side-channel address. The prefill response carries that address (`remote_host`, `remote_port`) and the block IDs in `kv_transfer_params`; Dynamo forwards them to the decode worker. The port is `VLLM_NIXL_SIDE_CHANNEL_PORT` (vLLM default `5600`) plus the data-parallel rank. Dynamo sets `VLLM_NIXL_SIDE_CHANNEL_HOST` to a routable address of the host when you leave it unset. |
| SGLang | The prefill worker's bootstrap server (`--disaggregation-bootstrap-port`). The prefill worker publishes the bootstrap address in Dynamo discovery, and decode workers register their KV memory with it. See [SGLang Disaggregation](../backends/disaggregation.mdx). |
| TensorRT-LLM | The cache transceiver's own connection setup. See [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md). |
| KVCR | KVCR's peer control channel, on the `control_ports` and `control_advertise_host` each worker advertises. The router's KV hint names the source's control endpoint. |
| `dynamo.nixl_connect` | The serialized operation metadata travels inside the Dynamo request to the peer worker. See [NIXL Connect](../../../../reference/nixl-connect/overview.mdx). |

The address in the metadata must be reachable from the peer. A loopback or wrong-interface address is the most common reason a transfer fails between nodes while it works on one host.

## Who Starts the Transfer

The KV cache always flows from prefill to decode, but the engines differ in which worker posts the NIXL operation.

![Top, vLLM: step 1, the prefill worker returns its block IDs and NIXL address with the prefill response, and the frontend passes them to the decode worker. Step 2, the decode worker posts a NIXL READ and the KV blocks move from the prefill worker's GPU memory to the decode worker's. Step 3, the decode worker notifies the prefill worker, which frees the blocks. Bottom, SGLang: step 1, the decode worker allocates KV pages and sends their indices to the prefill worker's bootstrap server. Step 2, after its forward pass the prefill worker posts a NIXL WRITE and the KV blocks move into the decode worker's GPU memory. Step 3, the decode worker polls until the transfer completes.](../../../../../assets/img/nixl-pull-push.svg)

- **vLLM pulls.** The prefill worker computes the KV cache and holds the blocks. Its response carries `kv_transfer_params` with the block IDs and its side-channel address (step 1). The decode worker posts a NIXL READ for those blocks (step 2) and sends a completion notification when the read finishes, and the prefill worker frees them (step 3). The prefill worker holds the blocks under a lease, `kv_lease_duration` (30 seconds by default), which heartbeats from the decode worker extend while the request waits in its queue. If the lease runs out first, the blocks are freed and the transfer fails.
- **SGLang pushes.** The decode worker allocates KV pages first and sends their indices to the prefill worker's bootstrap server (step 1). After its forward pass, the prefill worker posts a NIXL WRITE into those pages (step 2), and the decode worker polls until the transfer completes (step 3).
- **TensorRT-LLM** runs a cache transceiver with a sender on the prefill (context) side and a receiver on the decode (generation) side. Its timeouts and buffering are set in `cache_transceiver_config`; see [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md).

Two consequences follow. NIXL counts transfer bytes on the agent that posts the operation, so NIXL's own transfer metrics grow on the decode worker for vLLM and on the prefill worker for SGLang and TensorRT-LLM (TensorRT-LLM 1.4's cache transceiver with the NIXL backend posts from the prefill side); the other side shows registered memory but zero bytes. And a prefill worker must not free its GPU memory while a decode worker may still be reading it, so stop prefill workers gracefully; Dynamo's TensorRT-LLM prefill worker, for example, drains in-flight requests before it releases GPU memory.

## Backends and Transports

When the engine creates its agent it names the backends to load. All three engines use UCX by default, and you can select LIBFABRIC instead, which matters on AWS EFA. Inside UCX, a second choice happens per connection: UCX picks a **transport** (CUDA IPC over NVLink or PCIe, RDMA, shared memory, or TCP) from what both processes can reach. A connection that cannot reach anything faster uses TCP, without an error. [Transports and Backends](transports-and-backends.md) explains both choices.

## When a Transfer Fails

A failed or late transfer surfaces in the engine, not in Dynamo's router:

- **vLLM** fails the request by default (`kv_load_failure_policy: fail`). Setting `recompute` makes the decode worker recompute the missing blocks instead, at the cost of running prefill work on a worker tuned for decode.
- **SGLang** aborts the request when the prefill worker does not receive the decode worker's page indices within `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`, or the decode worker does not see the transfer complete within `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` (300 seconds each by default in SGLang 0.5.23).
- **TensorRT-LLM** fails the transfer after `cache_transceiver_config.kv_transfer_timeout_ms` (60,000 ms by default in TensorRT-LLM 1.4).
- **KVCR** uses what arrived and computes the rest of the prefix; a fetch never fails the request. Its deadline is `operation_timeout_ms`.

NIXL's UCX backend detects a peer that disappears (`ucx_error_handling_mode: peer`, the default) and fails its pending transfers with `NIXL_ERR_REMOTE_DISCONNECT`, so a crashed prefill worker does not leave decode workers waiting forever. [Troubleshoot NIXL Transfers](troubleshoot-nixl.mdx) lists the common failures and their fixes.

## Related Topics

- [Transports and Backends](transports-and-backends.md)
- [Disaggregated Serving](../../concepts/system-architecture/disaggregated-serving.md)
- [How KV Hints Work](../../kv-offload/kv-hints.md): how KVCR fetches are planned
- [vLLM NixlConnector usage guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/nixl_connector_usage.md): vLLM's side-channel, lease, and failure settings
