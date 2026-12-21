<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3-0.6B with Portable Networking

This experimental NVIDIA Dynamo recipe runs one vLLM prefill worker and one decode
worker on separate nodes. Each worker uses four GPUs. Dynamo resolves the network
devices and configures NIXL to transfer the key-value (KV) cache between workers.

## Prerequisites

Use the platform chart, operator image, and CRDs from this change. A stock
operator cannot resolve the worker image alias in this recipe.
Provide two eligible nodes with four free GPUs each. The frontend and worker
images must be available to those nodes, and the workers need access to the
Qwen3-0.6B weights. If the nodes cannot reach Hugging Face, provide a populated
model cache and point both workers at it in your cluster configuration.

The chart leaves automatic networking off by default. To use this manifest
unchanged, set `dynamo-operator.autoNetworking: true` in the platform chart
before creating the graph. To request high-speed networking for this graph
without enabling automatic enrollment, set
`spec.experimental.networking.className` to `high-speed` in a copy of the
manifest. Installing the operator or enabling automatic enrollment leaves
existing graphs unchanged.

The worker image `runtime.dynamo.invalid/vllm:1.8.0` is a reserved alias. The
operator replaces it with the selected profile's `workerImage` when set.
The built-in image tag is `1.8.0-efa` for AWS Elastic Fabric Adapter (EFA).
The operator uses `1.8.0` for other pools, including shared InfiniBand when
discovery confirms an H200 pool on amd64. Other shared InfiniBand pools need
a compatible `workerImage` to resolve the alias. If you supply a literal
image, choose one that supports the pool's architecture and transport. The
operator preserves that reference.

## Deploy and Test

From the repository root, set the target namespace and apply the manifest.

```bash
NAMESPACE=default
kubectl -n "$NAMESPACE" apply -f recipes/qwen3-0.6b/vllm/disagg/dgd-high-speed.yaml
kubectl -n "$NAMESPACE" get dynamographdeployment portable-kv \
  -o 'jsonpath={.status.conditions[?(@.type=="NetworkingResolved")]}'
```

A true `NetworkingResolved` condition reports the selected pool, transport,
and worker device counts. For an unresolved condition, read its message.
Resolve missing device advertisements, permissions, or ambiguous placement
before retrying. The operator waits for resolution and leaves existing workers
in place during an unresolved update. When automatic discovery finds eligible
GPU nodes with no supported fabric, a new graph can use ordinary networking.

Wait for the graph to become ready, then forward the frontend port.

```bash
kubectl -n "$NAMESPACE" wait dynamographdeployment/portable-kv --for=condition=Ready --timeout=15m
kubectl -n "$NAMESPACE" port-forward service/portable-kv-frontend 8000:8000
```

Send a completion request from another terminal.

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"What is the purpose of a KV cache?"}],"max_tokens":32}'
```

The networking condition describes the generated configuration. Use runtime
metrics to establish which path carried the KV traffic. See
[Check Which Transport NIXL Uses](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/nixl/check-the-transport.mdx).

## Select a Pool and Device Count

The operator selects a single compatible pool for both workers. If the chart
sets no profiles, it uses built-in detection. When multiple pools match, narrow
worker placement with required node affinity or a node selector, or configure
one matching administrator profile.

When a host advertises both `rdma/shared_ib` and `rdma/ib`, the built-in
selection uses `rdma/shared_ib` for InfiniBand. Compatible
explicit worker allocations and administrator profiles take precedence.
If EFA also matches, built-in selection remains ambiguous.

On Google Kubernetes Engine (GKE), use a profile like the following when
automatic discovery cannot select one pool. Replace the pool and network names
with the values from your cluster. The pool must advertise both the device and
IP resources for each named network.

```yaml
dynamo-operator:
  autoNetworking: true
  networkProfiles:
    - name: gke-roce
      className: high-speed
      nodeSelector:
        cloud.google.com/gke-nodepool: your-gpu-pool
      transport: ucx-roce
      networks: [rdma-0, rdma-1, rdma-2, rdma-3]
```

For an arm64 pool, use images published for arm64. If the pool taints its
nodes, add the matching tolerations to the workers in your cluster
configuration. Make sure that namespace admission policies permit the
required GPU and network resources. If admission requires a GPU request
alongside the limit, set both to four on each worker. For pools that use
Dynamic Resource Allocation (DRA), install the device driver and allow the
operator to read its DeviceClasses and ResourceSlices and create claim
templates in the workload namespace.

The operator keeps compatible worker allocations or an explicit
`spec.components[].experimental.networking.devicesPerPod` value. Conflicting
overrides fail resolution. With no worker override, the operator uses the
profile's `devicesPerPod` if set. Otherwise it applies these sizing rules.

| Allocation | Default |
| --- | --- |
| RDMA resources for bulk KV transfer | Round down `GPUs requested per pod × eligible allocatable units of the selected resource per node ÷ GPU capacity per node`. Units include dedicated devices and shared InfiniBand slots. If the result is less than one, set an explicit count or request more GPUs. |
| GKE named networks | Request all named networks on a full-node worker. For a partial-node worker, set an explicit count. The operator adds the corresponding IP resource and interface attachment for each selected network. |
| Verified multi-node NVLink KV transfer | On supported pools, keep one unit of the selected network resource per pod for control traffic. |

A four-GPU worker on an eight-GPU host gets 31 slots when the selected
shared InfiniBand resource advertises 63 slots. It gets four devices when
the selected dedicated resource advertises eight. The operator rounds down
each result without distributing the remainder among replicas.

On Nscale, the administrator must list the approved interfaces in the
`rdma.nscale.com` profile. On hosts that use `gpu-legacy.nvidia.com` to
map scalar GPU requests to DRA, the operator can pair a GPU and a NIC
under the same PCIe root. Both drivers must advertise a complete one-to-one
match for `resource.kubernetes.io/pcieRoot` on every eligible host.
For a worker that requests one NIC per GPU and has no existing claims,
the operator replaces the scalar GPU request in the generated pod with
one joint claim. Each pair has its own matching constraint.

Without that topology information, the operator keeps the scalar GPU
request and requests the NICs separately. Device counts alone give no
locality guarantee. For a manually paired claim, use `className: disabled`,
supply the image and transport settings, and omit the scalar GPU request
to avoid allocating GPUs twice.

With DRA enabled, the built-in AWS GB300 and GKE GB200 profiles prefer NVLink
when one GPU clique can fit all workers and the NVIDIA driver exposes a
ComputeDomain channel class. Otherwise, the workers use RoCE. On GKE, Dynamo
adds worker tolerations for the standard GPU and ARM64 taints when present.

The NVIDIA DRA driver must support elastic ComputeDomains and use
`IMEXDaemonsWithDNSNames=true`. If you configure your own `ucx-roce` profile,
set `createComputeDomain: true` and pin its `nodeSelector` to one
`nvidia.com/gpu.clique`. Leave `computeDomainName` and `verifiedIMEX` unset.

Dynamo creates one elastic domain per graph. When the driver generates its
channel template, Dynamo attaches the channel to both workers. Each worker
waits for its local IMEX daemon, then discovers its peers before transferring
KV data. The same domain serves the graph as replicas scale. Kubernetes
cleans up the domain when you delete its owning graph.

To use a domain you manage, set `computeDomainName`. With a static domain,
Dynamo can replace the initial RDMA workers to enable NVLink after the
domain reports Ready. Reserve enough free GPUs and devices for the rollout
or use a rollout strategy that releases the old workers first.

For a benchmark with a fixed count, set the graph class to `high-speed`.
Pin both workers to one eligible pool. Add this fragment to each worker
under `spec.components[]` to request two dedicated devices per pod.

```yaml
experimental:
  networking:
    devicesPerPod: 2
```

Keep any explicit device requests and transport settings consistent with the
selected allocation. To keep bulk KV transfer on RDMA, set
`UCX_CUDA_IPC_ENABLE_MNNVL=n` on both workers. To use
ordinary networking, set the graph class to `disabled` and remove worker
count overrides.
