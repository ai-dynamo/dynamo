---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Monitor NIXL Transfers
subtitle: Turn on NIXL's Prometheus exporter, read the engines' transfer metrics, and trace transfers in Nsight Systems
---

Three sources report on KV transfers, and they answer different questions:

| Source | Where | Answers |
|---|---|---|
| NIXL telemetry (`agent_*`) | NIXL's own Prometheus exporter, on a separate port per agent | Bytes, request counts, transfer time, and errors of every NIXL transfer, for any engine or component |
| Engine metrics (`vllm:nixl_*`, `trtllm_kv_transfer_*`) | The worker's system port (`DYN_SYSTEM_PORT`), with the other engine metrics | KV transfers as the engine sees them, including lease expiry and failed loads |
| KVCR metrics (`vllm:kvcr_*`) | The worker's system port | KVCR fetches; see [Verify and Monitor KVCR](../../kv-offload/kvcr-testing-monitoring-vllm.md) |

Read them on the worker that posts the transfer: the decode worker for vLLM and the prefill worker for SGLang. On the other worker, NIXL reports registered memory but zero transfer bytes. See [Who Starts the Transfer](how-nixl-works.md#who-starts-the-transfer).

## Turn On NIXL Telemetry

NIXL telemetry is off by default. On operator-managed pods, the operator sets `NIXL_TELEMETRY_ENABLE=n`, `NIXL_TELEMETRY_EXPORTER=prometheus`, and `NIXL_TELEMETRY_PROMETHEUS_PORT=19090` on every worker, so enabling it takes one variable plus a PodMonitor setting. Follow [Enable NIXL Telemetry](../../../../kubernetes/operations/observability.mdx#enable-nixl-telemetry) for the Kubernetes steps.

Outside Kubernetes, set all three variables on each worker:

```bash
export NIXL_TELEMETRY_ENABLE=y
export NIXL_TELEMETRY_EXPORTER=prometheus
export NIXL_TELEMETRY_PROMETHEUS_PORT=19090
```

Set the port explicitly. Without it, NIXL's exporter binds `9090`, which collides with the operator's `DYN_SYSTEM_PORT` preset, and SGLang workers, and vLLM workers with `--embedding-worker-processes` above 1, refuse to start when the NIXL port overlaps their other listeners. Other workers start, and the two exporters conflict on the port.

Each NIXL agent binds its own exporter, so ranks that share a container need separate ports:

- **SGLang** gives node-local rank *i* the port `base + i`. The operator declares the range as container ports `nixl`, `nixl-1`, and so on, up to eight ranks per pod.
- **vLLM** reserves one port per worker. When several ranks share a worker, the first one to bind serves the endpoint and NIXL lets the others run without an exporter. Use vLLM's own `vllm:nixl_*` metrics, which vLLM collects from every rank.
- **Two workers in one network namespace**, such as two local processes, need bases at least eight ports apart.

If you set `VLLM_PLUGINS` on a vLLM worker, include `dynamo_nixl_telemetry`. vLLM reads NIXL's per-transfer statistics after every transfer, and the plugin keeps them available when `NIXL_TELEMETRY_ENABLE=n`, the operator preset. Without it, vLLM model actors that run on Ray keep the false value, and KV transfers fail with `NIXL_ERR_NO_TELEMETRY`. See [`NIXL_TELEMETRY_ENABLE`](../../../../reference/observability/environment-variables.mdx#system-and-metrics).

## Read the NIXL Metrics

The exporter serves NIXL's agent metrics, labeled with `agent_name` and `hostname`: bytes and transfer counts (`agent_tx_*` for writes, `agent_rx_*` for reads), transfer-time histograms (`agent_xfer_time_us`, `agent_xfer_post_time_us`), registered memory, and errors by status (`agent_errors_total`). The [NIXL Telemetry Guide](https://docs.nvidia.com/nixl/user-guide/telemetry-guide/) lists every metric and the other exporters.

Only the agent that posts a transfer counts its bytes: the decode worker for vLLM, the prefill worker for SGLang and TensorRT-LLM.

Useful queries, written for a vLLM decode worker; use `agent_tx_bytes_total` on an SGLang prefill worker:

```text
# KV transfer throughput, bytes per second
rate(agent_rx_bytes_total[5m])

# Mean transfer time, microseconds
rate(agent_xfer_time_us_sum[5m]) / rate(agent_xfer_time_us_count[5m])

# 99th percentile transfer time, microseconds
histogram_quantile(0.99, sum by (le) (rate(agent_xfer_time_us_bucket[5m])))

# Any NIXL error, by status
sum by (status) (increase(agent_errors_total[5m])) > 0
```

## Read the Engine Metrics

vLLM reports `NixlConnector` transfers on the worker's system port:

| Metric | Use |
|---|---|
| `vllm:nixl_xfer_time_seconds` | Transfer time per request |
| `vllm:nixl_bytes_transferred` | Bytes per transfer |
| `vllm:nixl_num_descriptors` | Memory descriptors per transfer; a high count means fragmented KV |
| `vllm:nixl_num_failed_transfers` | Failed transfers, handshakes, and notifications |
| `vllm:nixl_num_kv_expired_reqs` | Requests whose KV lease expired on the prefill worker before decode read it |

```text
# Requests failing because the lease ran out (count on the prefill worker)
increase(vllm:nixl_num_kv_expired_reqs_total[5m]) > 0
```

vLLM also logs a `KV Transfer metrics` line with the same data at each stats interval. The [vLLM NixlConnector guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/nixl_connector_usage.md#metrics-reference) defines every field.

TensorRT-LLM workers report `trtllm_kv_transfer_*` metrics when started with `--publish-metrics` and `--publish-per-request-metrics`; see the [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx). SGLang has no NIXL-specific engine metrics; use NIXL telemetry.

The [disaggregated serving Grafana dashboard](https://github.com/ai-dynamo/dynamo/blob/main/deploy/observability/grafana-disagg-dashboard-configmap.yaml) puts TTFT, prefill time, and GPU copy bandwidth next to each other, which helps tell a slow transfer from a slow prefill.

## Trace Transfers in Nsight Systems

NIXL 1.5 records NVTX ranges for its operations, such as `nixl::registerMem`, `nixl::postXferReq.read`, and `nixl::postXferReq.write`. It turns them on by itself when the process runs under `nsys`, so profiling a worker with Nsight Systems shows NIXL ranges next to the engine's own. Set `NIXL_TRACE_BACKENDS=nvtx` to request them explicitly, or `NIXL_TRACE_BACKENDS=` (empty) to turn them off. Ranges are named after the agent, as `<agent_name>:nixl::postXferReq.read`. See the [NIXL tracing documentation](https://github.com/ai-dynamo/nixl/blob/main/docs/tracing.md) and [NVTX Profiling](../../../../reference/observability/nvtx-profiling.md) for profiling Dynamo processes.

## Related Topics

- [Check Which Transport NIXL Uses](check-the-transport.mdx)
- [Observability on Kubernetes](../../../../kubernetes/operations/observability.mdx)
- [Environment Variables](../../../../reference/observability/environment-variables.mdx#system-and-metrics): the NIXL telemetry variables and their operator presets
