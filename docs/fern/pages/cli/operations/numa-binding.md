---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NUMA Binding
subtitle: Place frontend threads, GPU workers, host memory, and KV-transfer NICs near each other
---

Non-uniform memory access (NUMA) binding keeps CPU work and host memory close to the GPUs and
NICs that use them. Locality matters for the NVIDIA Dynamo frontend's HTTP handling and
tokenization, and for each inference engine's scheduler, kernel launches, and pinned host
buffers. Pay particular attention to placement on **GB200 and GB300 systems**. In
NVL72 compute trays, each Grace CPU connects to two GPUs over cache-coherent NVLink-C2C.
Threads and host buffers on the other Grace's NUMA node are remote to those GPUs. When GPU
high-bandwidth memory (HBM) is exposed to the operating system, a process without explicit NUMA
placement can also have host pages allocated in HBM. Binding is also useful on multi-socket
H100, H200, B200, and B300 servers. The right NUMA node depends on the server's CPU, memory,
GPU, and NIC topology.

At high concurrency, expect roughly 10% higher throughput when NUMA locality is a bottleneck.

Add these settings to a working deployment, keeping its model, discovery, and KV-transfer options.

## Check the Tools in Your Image

Check `command -v numactl` in the Linux environment that will run each component. The vLLM,
SGLang CUDA, and TensorRT-LLM runtime images include it; the dedicated frontend image lacks
it. If it is missing, install the binding and diagnostic packages during an Ubuntu image build:

```bash
apt-get update
apt-get install -y --no-install-recommends numactl libnuma1 iproute2 util-linux procps
rm -rf /var/lib/apt/lists/*
```

These packages provide `numactl`, `numastat`, `ip`, `taskset`, and `ps`. UCX libraries
alone do not provide the optional `ucx_info` diagnostic.

## Choose CPU and Memory Placement

Inside the worker's container or scheduler allocation, show the CPUs and NUMA node closest to
each GPU:

```bash
nvidia-smi topo -m
```

For each GPU row, `CPU Affinity` lists the GPU's local CPU cores and `NUMA Affinity` gives its
local NUMA node; bind that GPU's worker there. On GB200 and GB300, GPU HBM can also appear as a
memory-only NUMA node; bind to the `NUMA Affinity` node, not the HBM node. The listed CPUs can
include CPUs outside a container's or job's allocation; `numactl --show` lists the CPUs and nodes
the current process may use.

`topo -m` numbers GPUs as `nvidia-smi` does, while engines' per-GPU options follow the order of
`CUDA_VISIBLE_DEVICES`. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so numeric entries use the same
numbering; with `CUDA_VISIBLE_DEVICES=2,3`, the engine's first GPU is row `GPU2`. GPU numbers
need not follow socket order, and a socket can have several NUMA nodes.

Apply the selected placement with `numactl` before starting the process:

| Option | Effect |
|---|---|
| `--cpunodebind=N` | Restrict CPU execution to cores belonging to NUMA node `N`. |
| `--physcpubind=CPU_LIST` | Restrict execution to specific Linux CPU IDs. |
| `--membind=N` | Allocate host memory only on node `N`; exhaustion can cause allocation failure or an out-of-memory (OOM) kill. |
| `--preferred=N` | Prefer host memory on node `N`, with fallback to other permitted nodes. |

Children inherit the policy, although engines can rebind during startup. Existing pages and
shared buffers can retain their previous placement. See the
[numactl manual](https://man7.org/linux/man-pages/man8/numactl.8.html),
[nvidia-smi Topology section](https://docs.nvidia.com/deploy/nvidia-smi/index.html), and
[hardware-coherent memory guide](https://developer.nvidia.com/blog/understanding-memory-management-on-hardware-coherent-platforms/).

> [!IMPORTANT]
> Apply binding to the process or rank that owns each GPU. Wrapping a whole tensor parallel (TP)
> group in a single-node `numactl` policy can put every rank on the same socket, even when its GPUs
> span several domains. Use the engine's per-worker binding or a rank-aware launcher for those groups.

## Bind the Frontend

Start with the NIC carrying client or load-balancer traffic. Run `ip -br address` in the
frontend's network namespace, identify that NIC, and set `FRONTEND_NIC` to its name. Read its
NUMA node:

```bash
cat "/sys/class/net/${FRONTEND_NIC:?Set FRONTEND_NIC}/device/numa_node"
```

For a bond, VLAN, or virtual interface, trace its physical NIC. A missing file or `-1` means
locality is unknown; inspect the host topology before choosing a node. Set `FRONTEND_NUMA_NODE`
to the known CPU-bearing node, then bind the frontend's CPU and memory there:

```bash
numactl --cpunodebind="${FRONTEND_NUMA_NODE}" --preferred="${FRONTEND_NUMA_NODE}" \
  python3 -m dynamo.frontend
```

Keep the default `--http-host 0.0.0.0`, which accepts all local IPv4 addresses. Use `--membind`
instead of `--preferred` for strict host-memory placement, or `--physcpubind=CPU_LIST` to select
part of the node's CPUs. `taskset -c CPU_LIST` provides CPU-only placement without `numactl`.
Dynamo's [startup affinity check](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/frontend/cpu_affinity.py)
warns about multiple CPU nodes; it does not apply binding.

### Optionally Select a NUMA-Local Listen Address

If clients can reach NICs on several NUMA nodes, select the address on the node chosen above
with `--http-host IP_ADDRESS` or `DYN_HTTP_HOST`. A specific listen IP disables `localhost`
access unless it is the loopback address; point clients and health checks at the selected IP.
Address selection does not bind a physical NIC or change routing and interrupt placement. See
[Frontend HTTP and Networking](../../reference/components/frontend-configuration.mdx#http-and-networking).

### Run One Frontend per NUMA Node

For larger deployments with several frontends, run one frontend per CPU-bearing NUMA node on each
host, typically two. Bind each to its node, give each its own `--http-port`, and add both to the
load balancer:

```bash
numactl --cpunodebind=0 --preferred=0 python3 -m dynamo.frontend --http-port 8000 &
numactl --cpunodebind=1 --preferred=1 python3 -m dynamo.frontend --http-port 8001
```

Replace `0` and `1` with the host's CPU-bearing nodes. If the client NIC is on one node only, the
other frontend reaches it across nodes; that costs some locality, but the second frontend still
adds capacity. If both nodes have client NICs, give each frontend the address on its own node, as
described above. With KV routing, see
[Serving Multiple Router Replicas](../../developer-guide/knowledge-base/modular-components/router/router-operations.md#serving-multiple-router-replicas)
for sharing active load between frontends.

## Bind vLLM Workers

Dynamo accepts vLLM's native engine arguments. In vLLM `0.34.0`, binding is automatic: vLLM
binds EngineCore and multiprocessing GPU workers when the host supports it. Otherwise it starts
unbound and logs "Automatic NUMA binding unavailable on this host; starting unbound" at INFO.
`--no-numa-bind` disables binding. To make startup fail instead of running unbound, add
`--numa-bind`:

```bash
python3 -m dynamo.vllm \
  --model Qwen/Qwen3-8B \
  --tensor-parallel-size 4 \
  --numa-bind
```

**CPU:** Automatic binding requires at least two NUMA nodes, `numactl`, unrestricted CPU affinity,
a default memory policy and permission to change it, the `spawn` start method (which `dynamo.vllm`
sets), and the `mp` or `uni` executor. Ray, external launchers, and `--device-ids` are excluded.
For Slurm tasks or Docker `--cpuset-cpus`, automatic binding is skipped, so add an explicit
mapping: `--numa-bind-nodes 0 0 1 1` assigns GPUs `0,1` to node `0` and GPUs `2,3` to node `1`,
and implies `--numa-bind`. With `--numa-bind` and no nodes, failed discovery aborts startup.

Workers normally use `--cpunodebind`; to select CPUs within each domain, add one list per visible
GPU, such as `--numa-bind-cpus 0-3 4-7 48-51 52-55`, which also implies `--numa-bind`. Use CPUs
allowed by your allocation. EngineCore binds to its GPU shard's domains and ignores these
per-worker lists. With the default single-GPU `uni` executor, the model runs inside EngineCore,
so the lists do not narrow its affinity.

On detected Priority Core Turbo (PCT) Xeons, such as the 6776P in DGX B300, vLLM selects priority
cores with `--physcpubind` for workers and EngineCore when no CPU lists are supplied. Those cores
must fit the allowed CPU set; rejected binding can leave the process without NUMA binding.
The `dynamo.vllm` parent hosting AsyncLLM, data-parallel coordinator, and Dynamo frontend remain unbound.
Binding the parent with `numactl` or `taskset` makes automatic binding skip; pass `--numa-bind-nodes`
and allow every rank's target CPUs and memory nodes.

**Memory:** Automatic binding uses soft `--preferred` on each worker's node, and `--preferred` or
`--preferred-many` on EngineCore's nodes, so allocations can fall back to other nodes. Explicit
`--numa-bind`, `--numa-bind-nodes`, or `--numa-bind-cpus` request strict `--membind` instead; soft
preference cannot be combined with an explicit mapping. Policy probes can fall back to CPU-only
binding or no binding; check logs and effective placement.

**Multi-node:** In vLLM `0.34.0`, automatic binding can crash headless workers of multi-node
tensor- or pipeline-parallel deployments with `Executable was changed during NUMA binding context`.
Add `--no-numa-bind` to those workers until a vLLM release includes the fix for
[vLLM issue 67851](https://github.com/vllm-project/vllm/issues/67851).

**NIC:** Follow [Select Local NICs for RDMA KV Transfer](#select-local-nics-for-rdma-kv-transfer)
for vLLM's per-rank GPU-to-NIC mapping. CPU binding does not select the KV-transfer NIC.

See the
[upstream NUMA guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/configuration/optimization.md#numa-binding-for-multi-socket-gpu-nodes)
and [binding implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/utils/numa_utils.py).

## Bind SGLang Workers

Dynamo accepts SGLang's native `ServerArgs`. SGLang `1.0.0` enables automatic discovery and V2
binding by default, and the SGLang CUDA runtime image includes the `numactl` binary that V2
binding runs. On a host with more than one NUMA node, the default launch binds each worker:

```bash
python3 -m dynamo.sglang \
  --model-path Qwen/Qwen3-8B \
  --tp-size 4
```

In a custom image without `numactl`, automatic V2 binding skips with only a DEBUG-level message;
check `command -v numactl`.

**CPU:** V2 binds each scheduler before its Python interpreter starts. It uses `--cpunodebind`,
or `--physcpubind` for the allowed subset of CPUs on that node. To override discovery for the
four-GPU mapping above, add `--numa-node 0 0 1 1`, or `numa_node: [0, 0, 1, 1]` in a native config
file. The index is the scheduler's local GPU ID; account for device visibility and `--base-gpu-id`.
Leave `SGLANG_SET_CPU_AFFINITY` off, its default; its separate CPU partitioning can conflict with
NUMA binding.

**Memory:** V2 tries strict `--membind`, then `--preferred`, then CPU-only binding, and logs a
warning when it falls back. If the container cannot set a memory policy, V2 binds CPUs only and
logs that `SYS_NICE` would also bind host memory.
Set `SGLANG_NUMA_BIND_V2=0` for legacy in-process CPU affinity and preferred memory through
`libnuma`, without the binary. To disable automatic binding, set `SGLANG_AUTO_NUMA_BIND=0` and
omit the explicit node mapping.

If binding fails entirely, SGLang warns and skips it by default. `SGLANG_CRASH_ON_NUMA_BIND_FAILURE=1`
raises on binding failures, but accepts a successful weaker policy and does not catch discovery skips.
An explicit V2 node mapping forces an attempt. After startup, check `numa_maps` and `numastat -p`
as described in [Verify Effective Placement](#verify-effective-placement); the flag does not
guarantee strict memory placement.

**NIC:** Follow [Select Local NICs for RDMA KV Transfer](#select-local-nics-for-rdma-kv-transfer)
for per-GPU Mooncake device mapping or NIXL/UCX selection, according to the transfer backend.

See SGLang's [environment defaults](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/environ.py#L2060-L2065),
[binding implementation](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/utils/numa_utils.py),
and [legacy scheduler path](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler.py#L7106-L7112).

## Bind TensorRT-LLM Workers

### CPU Affinity

With an unrestricted inherited CPU mask, TensorRT-LLM selects GPU-local CPUs by default. To select
native affinity when the inherited mask is restricted, set `TLLM_NUMA_AWARE_WORKER_AFFINITY=1`;
it replaces that mask with the GPU's NVML CPU mask. Use `0` to preserve a chosen launch mask.
Leaving the variable unset with a restricted mask can instead reset affinity to all allowed CPUs.
To keep native affinity off CPUs reserved for co-located services, list them in
`TLLM_WORKER_AFFINITY_EXCLUDE_CPUS`, such as `132-175,308-351`; TensorRT-LLM ignores the list if
fewer than eight CPUs would remain. These semantics apply to TensorRT-LLM `1.4.0rc5`; see
[`configure_cpu_affinity`](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc5/tensorrt_llm/llmapi/utils.py#L794-L865).

Native affinity converts each rank's CUDA device to an `nvidia-smi` GPU index by reading its
numeric `CUDA_VISIBLE_DEVICES` entry; without one, it uses the CUDA device number as is. Keep the
entries numeric and set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA numbers GPUs as `nvidia-smi` does;
with UUIDs, `TLLM_NUMA_AWARE_WORKER_AFFINITY=1` can pin a rank to another GPU's CPUs.

### Host-Memory Placement

Native CPU affinity does not set a memory policy. The normal `python3 -m dynamo.trtllm` launch
spawns MPI workers internally with one inherited memory policy. When all of a worker's GPUs share
one NUMA node, such as TP1 or TP2 on one Grace CPU, or up to TP4 on one x86 socket of an
eight-GPU server, prefix that launch with `numactl`; no `mpirun` or wrapper is needed:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TLLM_NUMA_AWARE_WORKER_AFFINITY=1
numactl --preferred=0 \
  python3 -m dynamo.trtllm \
  --model Qwen/Qwen3-8B \
  --tensor-parallel-size 2
```

Replace `0` with the GPUs' NUMA node from `nvidia-smi topo -m`. Setting
`TLLM_NUMA_AWARE_WORKER_AFFINITY=1` gives each worker its GPU's CPUs whatever CPU mask MPI starts
it with.

When a worker's GPUs span NUMA nodes, the normal launch has no per-rank `numactl` hook. Use an
external launcher with a rank wrapper **before**
[`trtllm-llmapi-launch`](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc5/tensorrt_llm/llmapi/trtllm-llmapi-launch).
Calling `mpirun` directly on `python3 -m dynamo.trtllm` does not select that launch mode.
Save this wrapper as `trtllm-numa-rank.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

NODES=(0 0 1 1)
node="${NODES[${OMPI_COMM_WORLD_LOCAL_RANK:?Run this wrapper under mpirun}]}"
export TLLM_NUMA_AWARE_WORKER_AFFINITY=1
exec numactl --preferred="${node}" "$@"
```

`NODES` lists the NUMA node of each GPU in `CUDA_VISIBLE_DEVICES` order, from `nvidia-smi topo -m`.
Indexing it by local rank matches TensorRT-LLM's
[global-rank device mapping](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc5/tensorrt_llm/executor/base_worker.py#L173-L184)
when ranks fill each host in order. To look up the node instead of listing it,
`nvidia-smi topo -C -i <gpu>` reports the NUMA node of the CPU closest to that GPU.
Launch with Open MPI rebinding disabled:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMPI_MCA_hwloc_base_binding_policy=none
export OMPI_MCA_rmaps_base_inherit=1

mpirun -n 4 --bind-to none \
  -x CUDA_DEVICE_ORDER \
  -x CUDA_VISIBLE_DEVICES \
  -x OMPI_MCA_hwloc_base_binding_policy \
  -x OMPI_MCA_rmaps_base_inherit \
  bash ./trtllm-numa-rank.sh \
  trtllm-llmapi-launch \
  python3 -m dynamo.trtllm \
  --model Qwen/Qwen3-8B \
  --tensor-parallel-size 4
```

Replace `0,1,2,3` with the allocated GPU indices, and `NODES` with their NUMA nodes. Replace
`--preferred` with `--membind` for strict local memory. Check that the allocation permits the
selected nodes and verify every rank's placement after startup. For multiple hosts, check that
`NODES` and the visible-device order hold on each host.

### Optional Early CPU Binding

To also place CPU work before Python starts, replace the wrapper's final two lines with:

```bash
export TLLM_NUMA_AWARE_WORKER_AFFINITY=0
exec numactl --cpunodebind="${node}" --preferred="${node}" "$@"
```

Keep the Open MPI settings above so MPI does not replace the launch mask. Native affinity in
`1.4.0rc5` covers existing threads on a best-effort basis during initialization; early binding
also covers startup work. Compare performance and thread masks rather than assuming the two
paths are equivalent. For CPU-only placement when libnuma calls are blocked, use `taskset -c`
with allowed CPU IDs instead. See the [Open MPI affinity settings](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc5/docs/source/deployment-guide/configuring-cpu-affinity.md#openmpi).

### NIC Locality

Select the KV-transfer NIC separately using [Local NICs for RDMA KV Transfer](#select-local-nics-for-rdma-kv-transfer).

## Select Local NICs for RDMA KV Transfer

For KV transfer over remote direct memory access (RDMA), choose network interface cards (NICs)
close to each worker's GPU and NUMA domain. Check the GPU-to-NIC PCIe path too; see the
[UCX GPU RDMA guidance](https://github.com/openucx/ucx/blob/v1.21.0/docs/source/faq.md#does-ucx-support-zero-copy-for-gpu-memory-over-rdma).

Inspect locality and map RDMA devices to Linux interfaces through sysfs. Replace `mlx5_0` with
an RDMA device available to the worker:

```bash
nvidia-smi topo -m
for hca in /sys/class/infiniband/*; do
    [[ -d "${hca}" ]] || continue
    printf '%s: ' "${hca##*/}"
    ls "${hca}/device/net/"
done
cat /sys/class/infiniband/mlx5_0/device/numa_node
cat /sys/class/infiniband/mlx5_0/device/local_cpulist
```

Confirm which host channel adapters (HCAs) serve the compute fabric; proximity alone does not
distinguish compute, storage, and management networks. Unified Communication X (UCX) already
selects devices using performance and NUMA locality. Keep a recipe's automatic or injected
selection unless logs or measurements justify restricting `UCX_NET_DEVICES`. If installed,
`ucx_info -d` lists available devices; `UCX_LOG_LEVEL=info` shows the selected path.

For a worker confined to one domain, set `UCX_NET_DEVICES` before startup to the corresponding
RDMA device/port list. This illustrative split applies only if the inspected topology and
fabric roles match; replace every name and exclude storage and management HCAs:

| Worker NUMA node | Example `UCX_NET_DEVICES` |
| --- | --- |
| `0` | `mlx5_0:1,mlx5_3:1,mlx5_4:1,mlx5_5:1` |
| `1` | `mlx5_6:1,mlx5_9:1,mlx5_10:1,mlx5_11:1` |

Set NIC selection on both prefill and decode workers. Every rank inherits a container-wide
list. For groups spanning domains, set it per rank or leave the appropriate devices eligible
for UCX to select. A shared list does not guarantee a local NIC for every rank. Preserve
deployment-specific allocation rules such as the
[Solar Open2 networking notes](../../recipes/model-recipes/solar-open2-250b.mdx#configuration-notes) and
[DeepSeek-V4.1 Flash device allocation](../../recipes/model-recipes/deepseek-v4-1-flash.mdx).

vLLM `0.34.0` supports per-worker NIC selection. Set `VLLM_GPU_NIC_PCIE_MAPPING` to comma-separated
`GPU_BDF=NIC_BDF` pairs and `VLLM_NIC_SELECTION_VARS=UCX_NET_DEVICES:1` alongside it. For two GPUs
whose inspected PCI addresses match this example:

```bash
unset UCX_NET_DEVICES
export VLLM_GPU_NIC_PCIE_MAPPING="0000:18:00.0=0000:19:00.0,0000:3b:00.0=0000:3c:00.0"
export VLLM_NIC_SELECTION_VARS=UCX_NET_DEVICES:1
```

Replace the addresses, cover every assigned GPU, and set both variables on prefill and decode;
setting only one fails initialization. See the
[DeepSeek-V4 per-rank mapping procedure](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4/README.md#per-rank-nic-mapping-b200--h200-disaggregated).

Keep `UCX_NET_DEVICES` unset for one-HCA-per-rank selection. vLLM prepends the selected NIC to any
existing list, and UCX ignores list order, so combining this mapping with the whole-domain list
leaves its other HCAs eligible. See the
[vLLM mapping implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/executor/vllm_net_devices.py#L174-L181)
and [UCX device-list semantics](https://github.com/openucx/ucx/blob/v1.21.0/src/ucp/core/ucp_context.c#L621).

SGLang `1.0.0` defaults to Mooncake. Select its NICs with `--disaggregation-ib-device mlx5_0`,
a shared comma-separated list, or a per-GPU map such as
`--disaggregation-ib-device '{"0":"mlx5_0","1":"mlx5_6"}'`. Replace the mapping and cover every
worker GPU; the keys are process-visible GPU IDs (after `CUDA_VISIBLE_DEVICES`), not NUMA nodes.
The same option works with NIXL over UCX (`--disaggregation-transfer-backend nixl`); use HCA
names without port suffixes there. UCX settings apply only with NIXL, and a non-empty
`UCX_NET_DEVICES` takes precedence over the option, including a per-GPU map. See the
[SGLang transfer options](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/disagg.py#L65-L87).

For NIXL with UCX, a backend `device_list` can override `UCX_NET_DEVICES`; inspect the connector's
config. `NCCL_IB_HCA` and `NCCL_SOCKET_IFNAME` configure NCCL only. See the
[NIXL device override](https://github.com/ai-dynamo/nixl/blob/v1.5.2/src/plugins/ucx/ucx_utils.cpp#L480).

## Verify Effective Placement

First test the policy in the container or scheduler task that launches the worker. For node `0`:

```bash
numactl --cpunodebind=0 --membind=0 true
```

The selected domain must be in the allocation's allowed CPU and memory sets. If the probe fails,
check its error: container security policies may block NUMA memory-policy calls. Some runtimes
need `SYS_NICE` or a seccomp profile allowing those calls. Adjust the permissions allowed by your
deployment policy and rerun the probe before relying on strict binding.

With libnuma `2.0.19` or later, a denied `get_mempolicy` call can appear as "No NUMA available on
this system" or "This system does not support NUMA policy", even on a NUMA host. Node-based
CPU-only binding with `--cpunodebind` can fail too. For CPU affinity without memory-policy calls,
use `taskset -c CPU_LIST` with explicit allowed CPU IDs.

After startup, use `ps` to find the frontend and each GPU worker or scheduler. Set `WORKER_PID`
to a PID from the listing, then run the remaining checks for that process:

```bash
ps -eo pid,ppid,comm,args
taskset -apc "${WORKER_PID}"
grep -E 'Cpus_allowed_list|Mems_allowed_list' "/proc/${WORKER_PID}/status"
cat "/proc/${WORKER_PID}/numa_maps"
numastat -p "${WORKER_PID}"
```

`taskset -a` checks every thread; engines can give threads different CPU masks during startup.
The status file above describes the main thread. `Mems_allowed_list` shows permitted memory
nodes, not a binding policy. Inspect the full `numa_maps` for policy and page placement, including
high-address host buffers, and use `numastat -p` for totals by node. Check under load after engine
initialization. For UCX, temporarily set `UCX_LOG_LEVEL=info` and check the HCA, TCP interface,
and KV-payload transport.

Compare Time To First Token (TTFT), Inter-Token Latency (ITL), throughput, memory placement, and
KV-transfer performance with the same workload before and after binding. If the workload
offloads KV cache, also measure offload and onboard latency and bandwidth so you can tell
whether host-memory placement improved that path.
