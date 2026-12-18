---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NUMA Binding
subtitle: Place frontend threads, GPU workers, host memory, and KV-transfer NICs near each other
---

Non-uniform memory access (NUMA) binding keeps a process's threads and host memory on the NUMA
node nearest the GPUs and NICs it uses. The NVIDIA Dynamo frontend benefits, since it handles HTTP
and tokenization on the CPU. So do the inference engines, whose schedulers, kernel launches, and
pinned host buffers are all CPU-side work.

Pay particular attention to placement on **GB200 and GB300 systems**. In NVL72 compute trays,
each Grace CPU connects to two GPUs over cache-coherent NVLink-C2C. Threads and host buffers on
the other Grace's NUMA node are remote to those GPUs. When GPU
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

Run this inside the worker's container or job allocation:

```bash
nvidia-smi topo -m
```

Each GPU row ends with `CPU Affinity`, the CPU cores closest to that GPU, and `NUMA Affinity`, the
node to bind that GPU's worker to. On GB200 and GB300, the GPU's HBM can also show up as a NUMA
node of its own, with memory but no CPUs. Don't bind to that node.

The CPU list can include cores that your container or Slurm job isn't allowed to use.
`numactl --show` lists the CPUs and nodes your process can actually use.

`topo -m` numbers GPUs the way `nvidia-smi` does, but the engines' per-GPU options follow the order
of `CUDA_VISIBLE_DEVICES`. With `CUDA_VISIBLE_DEVICES=2,3`, the engine's first GPU is the `GPU2`
row. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA reads those numbers the same way `nvidia-smi` does.
Don't assume GPU numbers follow socket order, or that each socket is one NUMA node.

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
The frontend logs a warning at startup if its CPUs span more than one NUMA node, but it doesn't
bind itself.

### Optionally Select a NUMA-Local Listen Address

If clients can reach NICs on several NUMA nodes, select the address on the node chosen above
with `--http-host IP_ADDRESS` or `DYN_HTTP_HOST`. A specific listen IP disables `localhost`
access unless it is the loopback address; point clients and health checks at the selected IP.
Address selection does not bind a physical NIC or change routing and interrupt placement. See
[Frontend HTTP and Networking](../../reference/components/frontend-configuration.mdx#http-and-networking).

### Run One Frontend per NUMA Node

If you run several frontends, run one per NUMA node on each host, which is two on most servers.
Bind each to its own node, give each its own `--http-port`, and put both behind the load balancer:

```bash
numactl --cpunodebind=0 --preferred=0 python3 -m dynamo.frontend --http-port 8000 &
numactl --cpunodebind=1 --preferred=1 python3 -m dynamo.frontend --http-port 8001
```

This is worth doing even if the client NIC is on only one of the nodes. The frontend on the other
node has to reach across to that NIC, but you still get the capacity of a second frontend. If each
node has its own client NIC, have each frontend listen on its own node's address, as described
above.

With KV routing, each frontend only knows about the requests it routed itself. To share that load
information between frontends, see
[Serving Multiple Router Replicas](../../developer-guide/knowledge-base/modular-components/router/router-operations.md#serving-multiple-router-replicas).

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

See vLLM's
[NUMA binding guide](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/configuration/optimization.md#numa-binding-for-multi-socket-gpu-nodes).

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
An explicit V2 node mapping forces an attempt. The flag doesn't guarantee strict memory placement,
so check `numa_maps` and `numastat -p` after startup, as shown in
[Verify Effective Placement](#verify-effective-placement).

**NIC:** Follow [Select Local NICs for RDMA KV Transfer](#select-local-nics-for-rdma-kv-transfer)
for per-GPU Mooncake device mapping or NIXL/UCX selection, according to the transfer backend.

## Bind TensorRT-LLM Workers

### CPU Affinity

With an unrestricted inherited CPU mask, TensorRT-LLM selects GPU-local CPUs by default. To select
native affinity when the inherited mask is restricted, set `TLLM_NUMA_AWARE_WORKER_AFFINITY=1`;
it replaces that mask with the GPU's NVML CPU mask. Use `0` to preserve a chosen launch mask.
Leaving the variable unset with a restricted mask can instead reset affinity to all allowed CPUs.
To keep native affinity off CPUs reserved for co-located services, list them in
`TLLM_WORKER_AFFINITY_EXCLUDE_CPUS`, such as `132-175,308-351`; TensorRT-LLM ignores the list if
fewer than eight CPUs would remain. This describes TensorRT-LLM `1.4.0rc7`; see its
[CPU affinity guide](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc7/docs/source/deployment-guide/configuring-cpu-affinity.md).

TensorRT-LLM finds each rank's GPU through its entry in `CUDA_VISIBLE_DEVICES`, and only
understands numeric entries there. Use `nvidia-smi` GPU numbers, not UUIDs, and set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA numbers the GPUs the same way. With UUIDs, a rank can end up
pinned to another GPU's CPUs.

### Host-Memory Placement

Native CPU affinity doesn't set a memory policy, so use `numactl` for host memory.

If all of a worker's GPUs are on one NUMA node, you don't need `mpirun` or a wrapper. Examples are
TP1 or TP2 on one Grace CPU, or up to TP4 on one socket of an eight-GPU x86 server.
`python3 -m dynamo.trtllm` starts its MPI workers itself, and they inherit the memory policy you
launch it with:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TLLM_NUMA_AWARE_WORKER_AFFINITY=1
numactl --preferred=0 \
  python3 -m dynamo.trtllm \
  --model Qwen/Qwen3-8B \
  --tensor-parallel-size 2
```

Replace `0` with the GPUs' NUMA node from `nvidia-smi topo -m`. With
`TLLM_NUMA_AWARE_WORKER_AFFINITY=1`, each worker moves to its own GPU's CPUs, no matter which CPUs
MPI started it on.

If a worker's GPUs span NUMA nodes, each rank needs its own node, and the normal launch can't do
that. Start the ranks with `mpirun` instead, and put a wrapper in front of `trtllm-llmapi-launch`.
Keep `trtllm-llmapi-launch` in the command: running `python3 -m dynamo.trtllm` directly under
`mpirun` doesn't use this launch mode. Save the wrapper as `trtllm-numa-rank.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

NODES=(0 0 1 1)
node="${NODES[${OMPI_COMM_WORLD_LOCAL_RANK:?Run this wrapper under mpirun}]}"
export TLLM_NUMA_AWARE_WORKER_AFFINITY=1
exec numactl --preferred="${node}" "$@"
```

Fill in `NODES` with each GPU's NUMA node from `nvidia-smi topo -m`, in `CUDA_VISIBLE_DEVICES`
order. Local rank 0 gets the first entry, rank 1 the second, and so on. That matches the GPU
TensorRT-LLM gives each rank, as long as ranks fill each host in order. If you'd rather not
hardcode the list, `nvidia-smi topo -C -i <gpu>` prints the NUMA node of the CPU nearest a GPU.

Then launch with Open MPI's own binding turned off:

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

Replace `0,1,2,3` with your GPU numbers. For strict local memory, use `--membind` instead of
`--preferred`. Make sure your allocation allows those nodes, and check each rank's placement after
startup. On multiple hosts, check that `NODES` and the GPU order are the same on every host.

### Optional Early CPU Binding

To also place CPU work before Python starts, replace the wrapper's final two lines with:

```bash
export TLLM_NUMA_AWARE_WORKER_AFFINITY=0
exec numactl --cpunodebind="${node}" --preferred="${node}" "$@"
```

Keep the Open MPI settings above so MPI does not replace the launch mask. Native affinity in
`1.4.0rc7` covers existing threads on a best-effort basis during initialization; early binding
also covers startup work. Compare performance and thread masks rather than assuming the two
paths are equivalent. For CPU-only placement when libnuma calls are blocked, use `taskset -c`
with allowed CPU IDs instead. See the [Open MPI affinity settings](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc7/docs/source/deployment-guide/configuring-cpu-affinity.md#openmpi).

In `1.4.0rc7`, NIXL transfer-agent threads inherit the native worker mask when native affinity is
active. With `TLLM_NUMA_AWARE_WORKER_AFFINITY=0`, set `cache_transceiver_config.enable_nixl_numa_affinity`
to `true` in the Python v2 transceiver configuration to pin its C++ NIXL/UCX initialization threads
to GPU-local CPUs within the calling thread's mask.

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
leaves its other HCAs eligible.

SGLang `1.0.0` defaults to Mooncake. Select its NICs with `--disaggregation-ib-device mlx5_0`,
a shared comma-separated list, or a per-GPU map such as
`--disaggregation-ib-device '{"0":"mlx5_0","1":"mlx5_6"}'`. Replace the mapping and cover every
worker GPU; the keys are process-visible GPU IDs (after `CUDA_VISIBLE_DEVICES`), not NUMA nodes.
The same option works with NIXL over UCX (`--disaggregation-transfer-backend nixl`); use HCA
names without port suffixes there. UCX settings apply only with NIXL, and a non-empty
`UCX_NET_DEVICES` takes precedence over the option, including a per-GPU map.

For NIXL with UCX, a backend `device_list` can override `UCX_NET_DEVICES`; inspect the connector's
config. `NCCL_IB_HCA` and `NCCL_SOCKET_IFNAME` configure NCCL only.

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
