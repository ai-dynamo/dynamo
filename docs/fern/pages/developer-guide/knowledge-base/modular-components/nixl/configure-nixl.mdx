---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configure NIXL for Your Engine
subtitle: Select the NIXL backend, the network devices, and a reachable side channel for vLLM, SGLang, and TensorRT-LLM workers
---

A disaggregated deployment works with the defaults: every engine loads NIXL's UCX backend and UCX picks a transport. Change the defaults when the cluster needs it: on AWS EFA, on nodes with several NICs, or when workers run on different hosts. Apply each setting to **both** the prefill and the decode workers; two agents can transfer only over a backend and a network that both of them use.

## Before You Begin

- A Dynamo runtime image for your engine. NIXL and its plugins are already in it.
- A prefill and a decode worker that start with the defaults. See [Disaggregated Serving on Kubernetes](../../../../kubernetes/disaggregated-serving/overview.md) or [Disaggregated Serving for the CLI](../../../../cli/disaggregated-serving/overview.mdx).
- For workers on different nodes, an RDMA fabric set up for your platform. See [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md).
- To decide which backend you need, read [Transports and Backends](transports-and-backends.md).

## Configure the Workers

<Steps>
<Step title="Select the NIXL backend">

Skip this step to keep UCX. On AWS EFA, select LIBFABRIC for vLLM and SGLang workers.

<Tabs>
<Tab title="vLLM">

List the backends in `kv_connector_extra_config.backends` of the `NixlConnector` configuration. On the prefill worker:

```bash
python3 -m dynamo.vllm \
  --model Qwen/Qwen3-0.6B \
  --disaggregation-mode prefill \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
```

On the decode worker, use `"kv_role":"kv_consumer"` and the same `backends` list. Dynamo requires `--kv-transfer-config` on a prefill worker; the old `--connector nixl` flag is rejected.

</Tab>
<Tab title="SGLang">

Set `SGLANG_DISAGGREGATION_NIXL_BACKEND` on both workers, and keep NIXL as the transfer backend:

```bash
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC
python3 -m dynamo.sglang \
  --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend nixl
```

The default is `UCX`. Extra backend parameters go in `SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS` as a JSON object of strings.

</Tab>
<Tab title="TensorRT-LLM">

Set the cache transceiver to NIXL in the engine configuration of both workers:

```yaml
cache_transceiver_config:
  backend: NIXL
```

TensorRT-LLM's C++ NIXL agent reads the NIXL backend from `TRTLLM_NIXL_KVCACHE_BACKEND` (default `UCX`). On AWS EFA, the [TensorRT-LLM KV transfer guide](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md#aws-efa) recommends keeping UCX, which reaches EFA through its `srd` transport. The same guide covers `transceiver_runtime` and the KV cache manager pairing that each runtime requires.

</Tab>
</Tabs>

</Step>
<Step title="Choose the network devices">

On nodes with several NICs, tell UCX which ones carry KV traffic, so it does not try every interface and does not pick one far from the GPU. List the RDMA devices attached to each GPU's PCIe switch (`PIX` in `nvidia-smi topo -m`).

<Tabs>
<Tab title="vLLM">

```bash
export UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1
```

</Tab>
<Tab title="SGLang">

Pass the HCA names, without port suffixes, with `--disaggregation-ib-device`. SGLang resolves the devices for each GPU and passes them to NIXL's UCX backend as `device_list`:

```bash
python3 -m dynamo.sglang \
  --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend nixl \
  --disaggregation-ib-device mlx5_0,mlx5_1
```

A comma-separated list applies to every GPU. To give each GPU its own NICs, pass a mapping such as `'{0: "mlx5_0", 1: "mlx5_1"}'` or the path to a JSON file with that mapping. If `UCX_NET_DEVICES` is set, SGLang ignores `--disaggregation-ib-device` for NIXL and logs a warning, so use one or the other.

</Tab>
<Tab title="TensorRT-LLM">

```bash
export UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1
```

</Tab>
</Tabs>

On Kubernetes, set the variable in the worker's `env`. Leave out side-fabric or management NICs; the [Qwen3-32B InfiniBand recipe](https://github.com/ai-dynamo/dynamo/blob/main/recipes/qwen3-32b/vllm/cloud-providers/deploy-nscale-ib.yaml) is an example that lists only the compute-fabric NICs.

</Step>
<Step title="Make the side channel reachable">

The decode worker connects to an address that the prefill worker advertises. When workers run on different hosts, that address must not be a loopback address.

<Tabs>
<Tab title="vLLM">

Dynamo sets `VLLM_NIXL_SIDE_CHANNEL_HOST` to a routable address of the host when you leave it unset, from the hostname or the default outbound interface. On hosts with several networks, the detected address can be on the wrong one; set it to the address that other workers can reach:

```bash
export VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.12
```

Workers that share a host also need distinct ports. Each worker uses `VLLM_NIXL_SIDE_CHANNEL_PORT` (vLLM default `5600`) plus its data-parallel rank, so leave a gap at least as large as the data-parallel size between workers. The Dynamo launch scripts give the prefill worker `20097`. On Kubernetes, each pod has its own network namespace, so the default port is fine; for multi-node vLLM workers that use the multiprocessing executor, the operator sets `VLLM_NIXL_SIDE_CHANNEL_HOST` to the pod IP.

</Tab>
<Tab title="SGLang">

The prefill worker serves its bootstrap server on `--disaggregation-bootstrap-port` and publishes the address in Dynamo discovery. Start workers that share a host with different bootstrap ports, and bind the worker to a reachable address with `--host 0.0.0.0`.

</Tab>
<Tab title="TensorRT-LLM">

No Dynamo setting is needed. The cache transceiver sets up its own connections; see [KV Cache Transfer](../../../additional-resources/tensorrt-llm-details/kv-cache-transfer.md).

</Tab>
</Tabs>

</Step>
<Step title="Give the pods shared memory and the RDMA device">

On Kubernetes, NIXL needs `/dev/shm` in each worker pod. The operator mounts an 8Gi `/dev/shm` by default; the Kubernetes guides raise it to 16Gi with `sharedMemorySize` on the component:

```yaml
spec:
  components:
    - name: decode
      type: decode
      sharedMemorySize: 16Gi
```

Setting `sharedMemorySize: "0"` removes the volume and leaves the container runtime's 64 MB `/dev/shm`, which is too small for NIXL.

For RDMA, request the device that your cluster's device plugin advertises, such as `rdma/ib` or `vpc.amazonaws.com/efa`, and add the `IPC_LOCK` capability so the worker can pin memory. The resource name and security settings depend on the platform; follow [RDMA Setup](../../../../kubernetes/installation/rdma-setup/overview.md) for yours.

</Step>
<Step title="Check the result">

Start the workers, send a request long enough to need a KV transfer, and confirm the backend and transport. See [Check Which Transport NIXL Uses](check-the-transport.mdx).

</Step>
</Steps>

## Related Topics

- [NIXL Configuration Reference](nixl-configuration-reference.md): every setting on this page, with defaults
- [Tune KV Transfer Performance](tune-kv-transfer-performance.md)
- [EFA on AWS](../../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx)
- [vLLM NixlConnector usage guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/nixl_connector_usage.md)
