---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Check Which Transport NIXL Uses
subtitle: Confirm the NIXL backend, the UCX transport, and that KV bytes actually move
---

A disaggregated deployment that falls back to TCP still serves requests, and NIXL logs no error when it happens. The symptoms are indirect: high Time To First Token (TTFT) while prefill workers have capacity, idle decode workers, or disaggregated throughput below an aggregated baseline. These checks tell you what the deployment actually uses. Run them after any change to the pods, the fabric, or the NIXL settings.

Each check reads the worker that **posts** the transfer: the decode worker for vLLM and the prefill worker for SGLang. See [Who Starts the Transfer](how-nixl-works.md#who-starts-the-transfer).

## List the Plugins in an Image

To see which NIXL plugins an image contains, create an agent and ask it. Run this inside the worker container:

```bash
python3 -c "from nixl._api import nixl_agent; print(nixl_agent('probe').get_plugin_list())"
```

With the NIXL 1.5.2 wheel in Dynamo's vLLM images, the output is:

```text
NIXL INFO    _api.py:405 Backend UCX was instantiated
NIXL INFO    _api.py:281 Initialized NIXL agent: probe
['AZURE_BLOB', 'GDS', 'GDS_MT', 'GPUNETIO', 'GUSLI', 'INFINIA', 'LIBFABRIC', 'OBJ', 'POSIX', 'UCX']
```

A plugin missing from the list cannot be selected as a backend. The TensorRT-LLM image uses the NIXL build that ships with TensorRT-LLM, so its list can differ.

## Check the Worker

<Steps>
<Step title="Confirm the backend">

Every engine logs the backend when its NIXL agent starts. Read the worker's startup log:

<Tabs>
<Tab title="vLLM">

```bash
kubectl logs <decode-worker-pod> | grep -E "Backend .* was instantiated"
```

```text
NIXL INFO    _api.py:405 Backend UCX was instantiated
```

With `"backends":["LIBFABRIC"]`, the line names `LIBFABRIC`.

</Tab>
<Tab title="SGLang">

```bash
kubectl logs <prefill-worker-pod> | grep -E "NIXL KVManager initialized with backend"
```

```text
NIXL KVManager initialized with backend: UCX
```

</Tab>
<Tab title="TensorRT-LLM">

```bash
kubectl logs <prefill-worker-pod> | grep -E "NixlTransferAgent|UcxConnectionManager"
```

NIXL with UCX logs `NixlTransferAgent ... using NIXL backend: UCX`. A worker that uses UCX directly, without NIXL, logs `UcxConnectionManager` instead. See [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md).

</Tab>
</Tabs>

If there is no line at all, the worker never created a NIXL agent: check that the worker runs in disaggregated mode with NIXL as its transfer backend. If agent creation failed, see [Troubleshoot NIXL Transfers](troubleshoot-nixl.mdx).

</Step>
<Step title="Turn on UCX protocol logging">

Set `UCX_PROTO_INFO=y` on the prefill and decode workers and restart them. On Kubernetes, add it to the `env` of both worker services:

```yaml
          env:
            - name: UCX_PROTO_INFO
              value: "y"
```

UCX then prints a table each time it sets up a protocol for a new connection. Remove the variable after the check; it adds log output for every new connection.

</Step>
<Step title="Send a request that needs a KV transfer">

Send a request with a prompt of at least a few hundred tokens through the frontend. Every disaggregated request transfers KV, but a long prompt makes the transfer large enough to show in the metrics in the last step.

</Step>
<Step title="Read the transport">

Look for a table for CUDA memory in the log of the worker that posts the transfer: `remote memory read ... into cuda` on the vLLM decode worker, `remote memory write ... from cuda` on the SGLang or TensorRT-LLM prefill worker.

```bash
kubectl logs <decode-worker-pod> | grep -A7 -E "remote memory (read|write).*cuda"
```

Engine workers do not always print this table. With vLLM 0.33, SGLang 0.5.23 and TensorRT-LLM 1.4.0rc2 on H200 nodes, the worker logs held tables for control messages (`active message`, `from host memory`) but none for the KV transfer itself, although KV moved. When the table is missing, work out the transport from where the workers run ([Which Backend to Use](transports-and-backends.md#which-backend-to-use)) and check the transfer time in the last step against your fabric.

The `Config` column names the transport. These tables come from a NIXL read of GPU memory (NIXL 1.5, UCX 1.23) on H200 nodes with NVLink and InfiniBand. Between two GPUs in one pod, the read uses CUDA IPC:

```text
| initiator intra-node cfg#2                                            |
| remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda/dev[2] |
+--------+-------------+------------------------------------------------+
| Range  | Description |                     Config                     |
+--------+-------------+------------------------------------------------+
|      0 | copy-out    | rc_mlx5/mlx5_3:1/path0                         |
| 1..inf | zero-copy   | cuda_ipc/cuda                                  |
```

The same read between two pods on that node does not use CUDA IPC, because the pods are in separate PID namespaces (see [Transports and Backends](transports-and-backends.md#how-ucx-picks-a-transport)). On a node with InfiniBand NICs it goes through the NIC instead:

```text
| initiator intra-node cfg#2                                                    |
| remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda/dev[2]         |
+---------+--------------------+------------------------------------------------+
|  Range  |    Description     |                     Config                     |
+---------+--------------------+------------------------------------------------+
|       0 | copy-out           | rc_mlx5/mlx5_3:1/path0                         |
|   1..64 | software emulation | rc_mlx5/mlx5_0:1/path0                         |
| 65..inf | zero-copy          | rc_mlx5/mlx5_3:1 50% on path0 and 50% on path1 |
```

Between two nodes, the header says `inter-node` and the read is GPUDirect RDMA over InfiniBand:

```text
| initiator inter-node cfg#2                                                    |
| remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda/dev[1]         |
+---------+--------------------+------------------------------------------------+
| 65..inf | zero-copy          | rc_mlx5/mlx5_5:1 50% on path0 and 50% on path1 |
```

The `Config` column shows the transport:

| `Config` shows | Transport | What it means |
|---|---|---|
| `cuda_ipc/cuda` | CUDA IPC | Direct GPU-to-GPU on one node, over NVLink or PCIe (next step) |
| `rc_mlx5/...`, `dc_mlx5/...` | RDMA over InfiniBand or RoCE | Expected between nodes on an InfiniBand or RoCE fabric |
| `srd/...` | RDMA over AWS EFA through UCX | Expected for TensorRT-LLM on EFA |
| `tcp/...` | TCP | Fallback: the workers share no faster transport. Between GPUs this is much slower than the rows above; find out why before tuning anything else |

`intra-node` or `inter-node` in the header is UCX's view of the two endpoints.

The LIBFABRIC backend does not go through UCX, so this table does not apply to it. On AWS EFA with LIBFABRIC, follow the checks in [EFA on AWS](../../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx).

</Step>
<Step title="Check whether CUDA IPC uses NVLink">

CUDA IPC uses NVLink only when the two GPUs are connected by it. On the node, run:

```bash
nvidia-smi topo -m
```

`NV#` between the two GPUs means NVLink; `PIX`, `PXB`, `PHB`, or `SYS` means the copy goes over PCIe.

</Step>
<Step title="Confirm that bytes move">

The transfer metrics grow on the worker that posts the transfer. With NIXL telemetry on, read the NIXL exporter port of that worker (`19090` on operator-managed pods):

<Tabs>
<Tab title="vLLM">

```bash
kubectl exec <decode-worker-pod> -- curl -s localhost:19090/metrics | grep -E "^agent_rx_bytes_total|^agent_errors_total"
```

Without NIXL telemetry, vLLM's own metrics on the worker's system port show the same transfers:

```bash
kubectl exec <decode-worker-pod> -- curl -s localhost:9090/metrics | grep -E "^vllm:nixl_(bytes_transferred_count|num_failed_transfers)"
```

</Tab>
<Tab title="SGLang">

```bash
kubectl exec <prefill-worker-pod> -- curl -s localhost:19090/metrics | grep -E "^agent_tx_bytes_total|^agent_errors_total"
```

</Tab>
<Tab title="TensorRT-LLM">

```bash
kubectl exec <prefill-worker-pod> -- curl -s localhost:19090/metrics | grep -E "^agent_tx_bytes_total|^agent_errors_total"
```

The prefill worker posts the transfers, so its `agent_tx_bytes_total` grows. TensorRT-LLM also reports `trtllm_kv_transfer_*` metrics when the worker runs with `--publish-metrics` and `--publish-per-request-metrics`.

</Tab>
</Tabs>

The byte counter should grow with each request and `agent_errors_total` should stay at `0` for every `status`. After three disaggregated requests of about 600 prompt tokens each to Qwen3-0.6B on an H200 node, the vLLM decode worker showed:

```text
agent_rx_bytes_total{agent_name="bd14e1ba-...",hostname="docs-nixl-a"} 214695936
agent_rx_requests_num_total{agent_name="bd14e1ba-...",hostname="docs-nixl-a"} 3
agent_errors_total{agent_name="bd14e1ba-...",hostname="docs-nixl-a",status="backend"} 0
```

The prefill worker's own counters stay at `0`, because only the agent that posts a transfer counts it. To turn telemetry on, see [Monitor NIXL Transfers](monitor-nixl-transfers.mdx).

</Step>
</Steps>

## If the Transport Is Wrong

| You see | Likely cause | Fix |
|---|---|---|
| `tcp` between pods on one node | Default pods cannot use CUDA IPC and request no RDMA device | Request RDMA, or use the [NVLink opt-in](../../../../kubernetes/disaggregated-serving/overview.md#use-nvlink-between-pods-on-one-node) |
| `tcp` between nodes | The pods do not request the RDMA device, or the host has no working RDMA | Follow [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md) for your platform |
| RDMA on a NIC far from the GPU | UCX can use every NIC | Set `UCX_NET_DEVICES`; see [Configure NIXL for Your Engine](configure-nixl.mdx) |
| `UCX` on AWS EFA where you set LIBFABRIC | The backend setting did not reach the worker | Check the running pod's `--kv-transfer-config` or `SGLANG_DISAGGREGATION_NIXL_BACKEND` |

## Related Topics

- [Transports and Backends](transports-and-backends.md)
- [Monitor NIXL Transfers](monitor-nixl-transfers.mdx)
- [Troubleshoot NIXL Transfers](troubleshoot-nixl.mdx)
