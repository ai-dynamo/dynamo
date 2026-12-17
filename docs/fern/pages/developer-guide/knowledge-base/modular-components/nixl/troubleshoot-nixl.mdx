---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot NIXL Transfers
subtitle: Fixes for workers that fail to start, requests that fail after prefill, and transfers that are slow
---

Start with the symptom. Most NIXL problems show up in one of three ways: a worker does not start, requests fail after prefill, or requests succeed but Time To First Token (TTFT) is high. For the last case, check the transport first with [Check Which Transport NIXL Uses](check-the-transport.mdx).

## Collect Logs First

Read both workers: the one that posts the transfer (decode for vLLM, prefill for SGLang) often logs the error, and the other one logs the cause. For more detail, set these on both workers and reproduce:

```bash
export NIXL_LOG_LEVEL=DEBUG
export UCX_LOG_LEVEL=info
export UCX_PROTO_INFO=y
```

Remove them afterwards; they log for every connection.

## Worker Does Not Start

<AccordionGroup>
<Accordion title="NIXL_ERR_BACKEND: Invalid UCX_TLS ... NVIDIA GPU(s) are present">

```text
Invalid UCX_TLS=tcp,self for NIXL UCX backend: NVIDIA GPU(s) are present, but this setting does not enable CUDA memory support. Add cuda_copy for basic GPU support, or cuda to also include NVLink support.
createBackend: backend creation failed for 'UCX'
nixl_cu13._bindings.nixlBackendError: NIXL_ERR_BACKEND
```

NIXL 1.5 refuses a `UCX_TLS` that enables no CUDA transport on a GPU host. Add `cuda_copy` (staged through host memory) or `cuda` (adds CUDA IPC) to the list, for example `UCX_TLS=tcp,self,cuda_copy`, or remove `UCX_TLS` and let UCX choose.

</Accordion>
<Accordion title="The selected backend cannot be created or is not found">

A backend in the plugin list can still fail to load when its system library is missing. NIXL logs `Plugin LIBFABRIC is not available`, the agent cannot create the backend, and SGLang reports `NIXL backend 'LIBFABRIC' not found. Available: [...]`.

- For LIBFABRIC on AWS EFA, use an image with the EFA installer's libfabric, such as Dynamo's `-efa` images, and put `/opt/amazon/efa/lib` first on `LD_LIBRARY_PATH`. See [EFA on AWS](../../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx).
- For `GDS` and `GDS_MT`, the host needs GPUDirect Storage (cuFile).
- To see what an image contains, [list its plugins](check-the-transport.mdx#list-the-plugins-in-an-image).

</Accordion>
<Accordion title="NIXL fails to initialize in a Kubernetes pod">

NIXL stages transfer metadata in `/dev/shm`. The operator mounts 8Gi by default, so this usually means the volume was removed with `sharedMemorySize: "0"`, or the pod was not created by the operator and has the container runtime's 64 MB default. Set `sharedMemorySize` on every worker component, for example `16Gi`. See [Disaggregated Serving on Kubernetes](../../../../kubernetes/disaggregated-serving/overview.md).

</Accordion>
<Accordion title="vLLM: Unable to determine a routable host IP for NIXL side-channel">

Dynamo could not find a non-loopback address for the vLLM handshake from the hostname or the default route. Set `VLLM_NIXL_SIDE_CHANNEL_HOST` to the address that other workers reach this host on. On hosts with several networks, set it even when detection succeeds, because the detected address can be on the wrong network.

</Accordion>
<Accordion title="vLLM: ZMQError Cannot assign requested address, or Address already in use">

The vLLM NIXL handshake listens on `VLLM_NIXL_SIDE_CHANNEL_HOST` and `VLLM_NIXL_SIDE_CHANNEL_PORT` plus the data-parallel rank. `Cannot assign requested address` means the host is not an address of this machine. `Address already in use` means two workers on one host use overlapping ports: give each worker its own base port, at least its data-parallel size apart.

</Accordion>
<Accordion title="vLLM: --connector is deprecated and the default is no longer nixl">

Dynamo no longer configures `NixlConnector` for you. Pass `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'` on the prefill worker and `kv_consumer` on the decode worker, and remove `--connector` and `DYN_CONNECTOR`.

</Accordion>
<Accordion title="Overlapping ports with NIXL_TELEMETRY_PROMETHEUS_PORT">

SGLang workers reject a NIXL exporter port range that overlaps `DYN_SYSTEM_PORT` or `DYN_FORWARDPASS_METRIC_PORT`, and vLLM workers do the same when `--embedding-worker-processes` is above 1. Other workers start anyway, and the listeners conflict. NIXL's own default is `9090`, the operator's `DYN_SYSTEM_PORT` preset. Set `NIXL_TELEMETRY_PROMETHEUS_PORT` explicitly, for example `19090`.

</Accordion>
<Accordion title="TensorRT-LLM: plugin errors on multi-node decode, or fi_mr_reg failed: Bad address on AWS EFA">

Multi-node TensorRT-LLM decode workers load TensorRT-LLM's bundled NIXL, which needs its own plugin directory, and mounting the host's EFA SDK can break CUDA memory registration with LIBFABRIC. [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md#nixl-plugin-abi-mismatch-on-decode-multinode) has the fix for each.

</Accordion>
</AccordionGroup>

## Requests Fail After Prefill

<AccordionGroup>
<Accordion title="vLLM: NIXL_ERR_NO_TELEMETRY and KV load failure">

```text
NIXL telemetry is disabled; ignoring telemetry requested through agent config
getXferTelemetry: cannot return values when telemetry is not enabled.
nixl_cu13._bindings.nixlNoTelemetryError: NIXL_ERR_NO_TELEMETRY
Failing 1 request(s) due to KV load failure
```

vLLM reads NIXL's statistics after every transfer, and since NIXL 1.4 a false `NIXL_TELEMETRY_ENABLE` turns them off. For workloads created by operator 1.9.0 or later, the operator leaves this variable unset so vLLM can request statistics. Earlier or unknown origins default to `n` where the engine and runtime share a container. Dynamo's `dynamo_nixl_telemetry` vLLM plugin fixes this before the engine starts. If you set `VLLM_PLUGINS`, include `dynamo_nixl_telemetry`, or set `NIXL_TELEMETRY_ENABLE=y`.

</Accordion>
<Accordion title="Works on one host, fails between hosts">

The address that one worker advertises is not reachable from the other:

- vLLM: `VLLM_NIXL_SIDE_CHANNEL_HOST` resolves to a loopback or a non-routable interface.
- SGLang: the bootstrap port is blocked, or the worker binds a local address; start it with `--host 0.0.0.0`.
- KVCR: `control_advertise_host` is `127.0.0.1`.
- AWS: the security group does not allow all traffic between the worker nodes; EFA needs a self-referencing rule.

</Accordion>
<Accordion title="Workers hang while connecting, or transfers stall on multi-NIC nodes">

With every NIC visible, UCX can try interfaces that do not reach the peer, and workers can stall while exchanging transfer metadata. Set `UCX_NET_DEVICES` to the NICs attached to each GPU (`PIX` in `nvidia-smi topo -m`), or use `--disaggregation-ib-device` with SGLang. See [Configure NIXL for Your Engine](configure-nixl.mdx).

</Accordion>
<Accordion title="vLLM: requests fail on long prompts, nixl_num_kv_expired_reqs grows">

The prefill worker freed the KV blocks before the decode worker read them. The prefill worker holds them for `kv_lease_duration` (30 seconds by default), extended while the request waits in the decode queue. Find out why the read is late first: a TCP fallback or an overloaded decode pool. Then raise the lease on the prefill worker:

```bash
--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":60}}'
```

A `Potentially invalid KV blocks` error on the prefill worker means a read finished after the lease expired, so the output may be wrong.

</Accordion>
<Accordion title="SGLang: Some requests timed out when bootstrapping, or fail to receive KV Cache transfer done signal">

The prefill worker did not get the decode worker's page indices within `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`, or the decode worker did not see the transfer finish within `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` (300 seconds each by default). Check that the workers reach each other and that the transport is not TCP, then raise the timeout if long prompts need it.

</Accordion>
<Accordion title="NIXL_ERR_REMOTE_DISCONNECT">

The peer worker went away during a transfer, usually because it crashed or restarted. NIXL fails the transfer instead of waiting forever. Read the other worker's log for the cause.

</Accordion>
<Accordion title="Transfer errors or wrong output with no NIXL error">

Prefill and decode workers must agree on the model, dtype, KV block size, and KV layout; otherwise decode cannot use the KV cache it receives. Start both from the same model and engine settings. With TensorRT-LLM, also set `cache_transceiver_config.transceiver_runtime` identically on both; a mismatched pair starts but fails every disaggregated request.

</Accordion>
</AccordionGroup>

## Requests Succeed but Are Slow

<AccordionGroup>
<Accordion title="High TTFT with idle decode workers, and no errors">

The transfer most likely runs over TCP. Default pods on one node cannot use CUDA IPC, and pods that do not request an RDMA device cannot use RDMA. [Check Which Transport NIXL Uses](check-the-transport.mdx), then fix the pods as [Transports and Backends](transports-and-backends.md) describes.

</Accordion>
<Accordion title="RDMA is in use but bandwidth is low">

The transfer probably leaves through a NIC far from the GPU, or stages through host memory without GPUDirect RDMA. On AWS EFA with UCX, staging is expected on recent kernels; use LIBFABRIC with vLLM and SGLang. See [Tune KV Transfer Performance](tune-kv-transfer-performance.md).

</Accordion>
<Accordion title="NVLink is configured but KV still moves over RDMA">

Check `UCX_TLS`: excluding `cuda_ipc` (`UCX_TLS=^cuda_ipc`) turns off the only transport that uses NVLink, and `UCX_CUDA_IPC_ENABLE_MNNVL=y` then has no effect. For NVLink between pods on one node, the pods also need the [NVLink opt-in](../../../../kubernetes/disaggregated-serving/overview.md#use-nvlink-between-pods-on-one-node).

</Accordion>
</AccordionGroup>

## Still Stuck

For NIXL error codes, build problems, and backend-specific errors, see [NIXL Troubleshooting](https://docs.nvidia.com/nixl/resources/troubleshooting/). Search [Dynamo issues](https://github.com/ai-dynamo/dynamo/issues?q=is%3Aissue+nixl) and [NIXL issues](https://github.com/ai-dynamo/nixl/issues) for the error text. When you open one, include the engine and version, the NIXL version (`pip show nixl`), both workers' logs with `NIXL_LOG_LEVEL=DEBUG` and `UCX_PROTO_INFO=y`, and the output of `nvidia-smi topo -m`.

## Related Topics

- [Check Which Transport NIXL Uses](check-the-transport.mdx)
- [NIXL Configuration Reference](nixl-configuration-reference.md)
- [Troubleshoot KVCR](../../kv-offload/troubleshoot-kvcr.mdx): KVCR-specific failures
