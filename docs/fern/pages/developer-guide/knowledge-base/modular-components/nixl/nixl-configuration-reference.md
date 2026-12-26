---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NIXL Configuration Reference
subtitle: NIXL, UCX, engine, and Dynamo settings that change how transfers run
---

This page lists every setting that affects NIXL transfers in a Dynamo deployment, grouped by where it is read. Defaults were checked against NIXL 1.5, vLLM 0.34.0, SGLang 0.5.23, and TensorRT-LLM 1.4.0rc4. For the versions each Dynamo release pins, see [Compatibility](../../../../reference/general/compatibility.mdx). Settings that belong to the engine are documented by the engine; the links point to the authoritative source. For the telemetry variables and their operator presets, the canonical entries are in [Environment Variables](../../../../reference/observability/environment-variables.mdx#system-and-metrics).

## NIXL

The NIXL variables that Dynamo sets or that you are likely to change in a Dynamo deployment. [NIXL Environment Variables](https://docs.nvidia.com/nixl/resources/environment-variables/) lists every variable.

| Variable | Default | Meaning in Dynamo |
|---|---|---|
| `NIXL_LOG_LEVEL` | `WARN` | Set `DEBUG` on both workers when you [troubleshoot a transfer](troubleshoot-nixl.mdx#collect-logs-first). |
| `NIXL_PLUGIN_DIR` | The plugin directory of the installed NIXL | Change it only when two NIXL builds share an image; see [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md#nixl-plugin-abi-mismatch-on-decode-multinode). |
| `NIXL_TELEMETRY_ENABLE` | Unset | For workloads created by operator 1.9.0 or later, the operator leaves this unset so the engine can request transfer statistics. Earlier or unknown origins default to `n` where the engine and runtime share a container. |
| `NIXL_TELEMETRY_EXPORTER` | Unset | Set to `prometheus` to expose metrics. |
| `NIXL_TELEMETRY_PROMETHEUS_PORT` | `9090` | Set to `19090` to avoid the Dynamo system port. SGLang uses this as the base of a per-rank range. See [Monitor NIXL Transfers](monitor-nixl-transfers.mdx#turn-on-nixl-telemetry). |

## UCX

Read by UCX inside NIXL's UCX backend. The [UCX documentation](https://openucx.readthedocs.io/) describes every variable.

| Variable | Use in Dynamo |
|---|---|
| `UCX_NET_DEVICES` | NICs UCX may use, such as `mlx5_0:1,mlx5_1:1`. Set it on multi-NIC nodes. |
| `UCX_TLS` | Transports UCX may use. With GPUs present, NIXL rejects a value that enables no CUDA transport; include `cuda_copy` or `cuda`. Also keep `tcp` or an RDMA transport: without one, agent creation fails with `no active messages transport`. |
| `UCX_PROTO_INFO` | `y` prints the protocol and transport for each new connection. Use it to [check the transport](check-the-transport.mdx). |
| `UCX_CUDA_IPC_ENABLE_MNNVL` | `y` lets CUDA IPC reach GPUs on other nodes in an NVLink domain. See [Multi-Node NVLink](transports-and-backends.md#multi-node-nvlink). |
| `UCX_LOG_LEVEL` | UCX's own log level, for example `info` or `debug`. |

A UCX variable you set overrides NIXL's own UCX defaults, except that a `device_list` backend parameter always overrides `UCX_NET_DEVICES`. See [NIXL's UCX backend](https://docs.nvidia.com/nixl/user-guide/backend-selection/ucx/).

### UCX Backend Parameters

Parameters passed when an engine creates the UCX backend, through vLLM's `ucx_backend_params` or SGLang's `SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS`. Values are strings.

| Parameter | Default | Meaning |
|---|---|---|
| `ucx_error_handling_mode` | `peer` | `peer` reports a failed peer as `NIXL_ERR_REMOTE_DISCONNECT`. `none` makes transports without peer-failure support eligible, but a remote failure can then go unreported. |
| `num_workers` | `1` | Number of UCX workers. |
| `device_list` | Unset | NICs for this backend, separated by a comma and a space, as `mlx5_0, mlx5_1`. Overrides `UCX_NET_DEVICES`. SGLang sets it from `--disaggregation-ib-device`. |
| `engine_config` | Unset | Comma-separated UCX options without the `UCX_` prefix, such as `RNDV_THRESH=8192`. Applied only where the environment does not already set the option. |

## vLLM

Set in `--kv-transfer-config` on the worker, or in the environment. See the [vLLM NixlConnector usage guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/nixl_connector_usage.md).

| Setting | Default | Meaning |
|---|---|---|
| `kv_connector` | Unset | `NixlConnector` for NIXL KV transfer. Dynamo also detects it inside `MultiConnector` and `PdConnector`. |
| `kv_role` | Unset | `kv_producer` on prefill workers, `kv_consumer` on decode workers. `kv_both` is deprecated for `NixlConnector`. |
| `kv_buffer_device` | `cuda` | Where the connector buffers KV. `cpu` stages through host memory. |
| `kv_load_failure_policy` | `fail` | `fail` fails the request when the KV load fails; `recompute` recomputes the blocks on the decode worker. |
| `kv_connector_extra_config.backends` | `["UCX"]` | NIXL backends to load, such as `["LIBFABRIC"]`. |
| `kv_connector_extra_config.ucx_backend_params` | `{}` | [UCX backend parameters](#ucx-backend-parameters). |
| `kv_connector_extra_config.kv_lease_duration` | `30` | Seconds the prefill worker holds KV blocks for the decode worker to read, extended by heartbeats while the request waits. |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | Set by Dynamo when unset | Address the decode worker uses for the NIXL handshake. Dynamo picks a routable host address; the operator sets the pod IP for multi-node workers that use the multiprocessing executor. |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `5600` | Base handshake port; each data-parallel rank adds its rank. Unique per worker on a host. |

Dynamo requires `--kv-transfer-config` on vLLM prefill workers and rejects the removed `--connector` flag and `DYN_CONNECTOR` variable.

## SGLang

| Setting | Default | Meaning |
|---|---|---|
| `--disaggregation-transfer-backend` | SGLang's default | `nixl` selects NIXL for KV transfer. |
| `--disaggregation-bootstrap-port` | SGLang's default | Port of the prefill worker's bootstrap server, where decode workers send page indices. |
| `--disaggregation-ib-device` | Unset | RDMA devices for KV transfer, as a list for every GPU or a per-GPU mapping. Ignored for NIXL when `UCX_NET_DEVICES` is set. |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND` | `UCX` | NIXL backend, such as `LIBFABRIC`. |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS` | `{}` | JSON object of string parameters for the backend. |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` | `300` | Seconds a prefill worker waits for a decode worker's page indices before it aborts the request. |
| `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` | `300` | Seconds a decode worker waits for the transfer to complete before it aborts the request. |
| `SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT` | `60` | Seconds to wait for the NIXL backend to start, so a wedged RDMA stack fails at startup. |

See [SGLang Disaggregation](../backends/disaggregation.mdx) for the request flow.

## TensorRT-LLM

Set in the engine configuration under `cache_transceiver_config`, or in the environment. See [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md) and TensorRT-LLM's `CacheTransceiverConfig`.

| Setting | Default | Meaning |
|---|---|---|
| `backend` | Unset (no transceiver) | `NIXL`, `UCX`, `MOONCAKE`, `MPI`, or `DEFAULT`, which resolves from the `TRTLLM_USE_*_KVCACHE` variables and falls back to `NIXL`. |
| `transceiver_runtime` | `PYTHON` | `PYTHON` supports only NIXL and pairs with KV cache manager v2; `CPP` pairs with v1. Set it identically on prefill and decode. |
| `kv_transfer_timeout_ms` | `60000` | KV transfer timeout. |
| `kv_cache_bounce_size_mb` | `0` (off) | Size of the bounce buffer that gathers many small descriptors before sending. Set on both workers. |
| `enable_pipelined_transfer` | `false` | Send each completed prefill chunk while later chunks compute. |
| `TRTLLM_NIXL_KVCACHE_BACKEND` | `UCX` | NIXL backend of the C++ NIXL agent, such as `LIBFABRIC`. |
| `TRTLLM_NIXL_NUM_WORKERS` | Backend default (`1`) | UCX workers in the C++ NIXL agent. |

## Dynamo

| Setting | Default | Meaning |
|---|---|---|
| `--embedding-transfer-mode` (`DYN_VLLM_EMBEDDING_TRANSFER_MODE`, `DYN_SGL_EMBEDDING_TRANSFER_MODE`) | `nixl-write` | How multimodal embeddings reach the worker: `nixl-write`, `nixl-read`, or `local`. |
| `DYN_MM_NIXL_PROGRESS_DELAY_US` | `1000` | Progress-thread delay of the frontend media loader's NIXL agents, `0` to `1000000`. `0` busy-polls one core per agent. |
| Worker container port `nixl` | Unset since operator origin 1.9.0 | Declare `nixl` at the exporter port and `nixl-1`, `nixl-2`, and so on for additional SGLang ranks. Earlier or unknown origins retain `n`, `prometheus`, and `19090` where the engine and runtime share a container. |
| `dynamo-operator.dynamo.metrics.podMonitors.nixlTelemetry` | `false` | Platform chart value that adds the `nixl` ports to the `dynamo-worker` PodMonitor. |

### KVCR

Fields of the KVCR entry in vLLM's `secondary_tiers`. See [Configure KVCR for vLLM](../../kv-offload/configure-kvcr-vllm.md#configuration-reference) for the full list.

| Field | Default | Meaning |
|---|---|---|
| `control_ports`, `control_advertise_host` | Required, hostname | KVCR's control channel, which carries transfer metadata between peers. |
| `remote_fw_dram_backend` | `UCX` | NIXL backend for peer transfers. |
| `local_dram_backend` | KVCR default | NIXL backend for local host-memory transfers. |
| `g3.backend` | `GDS_MT` | NIXL backend of the experimental disk tier; `POSIX` for reads into host memory. |

## Related Topics

- [Configure NIXL for Your Engine](configure-nixl.mdx)
- [Environment Variables](../../../../reference/observability/environment-variables.mdx#system-and-metrics)
- [NIXL Environment Variables](https://docs.nvidia.com/nixl/resources/environment-variables/)
