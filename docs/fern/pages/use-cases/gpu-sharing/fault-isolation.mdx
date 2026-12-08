---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Fault Isolation
subtitle: Which GPU faults reach the other models on a shared GPU, how to place models around them, and how static SM partitions contain memory faults
---

A GPU fault is an error a kernel can't recover from, such as a write to an address the process doesn't own. On a dedicated GPU, a fault stops one model. On a shared GPU it can stop its neighbors too, depending on how the GPU is shared and what kind of fault it is. This page shows what spreads under each MPS configuration, how to place models with that in mind, and how to set up static SM partitions, the one MPS option that keeps memory faults inside one model.

## What a Fault Reaches

Time-slicing and HAMi give each process its own CUDA context, so a fault stops only the model that caused it. MIG gives each instance its own fault domain. Under MPS, the clients on a GPU share one MPS server, and what a fault reaches depends on how the server separates the models:

![What a fault in model B reaches. Namespace per model, the GPU fractions layout: concurrent; a memory fault, trap, or breakpoint reaches every model; a device-side assert stays with B. SM partition per model: concurrent; a memory fault stays with B's partition; a trap or breakpoint reaches every model; an assert stays with B. MPS server per model: the models take turns; every fault stays with B. MIG, for comparison: concurrent; every fault stays with B.](../../../assets/img/gpu-sharing-mps-faults.svg)

The figure comes from a test on one GPU: two models kept the GPU busy, and a third client, sharing model B's namespace, partition, or server, triggered a fault on purpose. Read it one row at a time:

- **One namespace per model.** This is the GPU fractions layout. A namespace gives a model its own limits, but not its own fault domain. When model B hit an illegal address, model A received the same error at the same moment, and every client on the GPU had to exit.
- **One SM partition per model.** A static SM partition gives a model its own set of SMs. When model B hit an illegal address, the MPS server stopped only the clients in B's partition, and model A kept serving without an error. The models still ran at the same time. This held with MPS v2 and v3, and whether A and B were in the same namespace or different ones.
- **One server per model.** Two MPS servers on the same GPU kept every fault inside one server, including traps and breakpoints. But the GPU took turns between the servers, as it does without MPS, which gives up the reason to use MPS.

Under GPU fractions, each GPU has its own MPS server, so a fault never reaches models on other GPUs.

### Traps, Breakpoints, and Asserts

Two kinds of fault behave differently from the rest:

- **Traps and breakpoints reach every model on the server.** A kernel that executes a trap instruction, such as `__trap()`, or a breakpoint makes the MPS server reset the GPU, with or without partitions. Traps are rare in serving, and usually come from a library rather than your own code. For example, the DeepEP kernels that exchange tokens between GPUs in an expert-parallel MoE model call `trap()` when a peer GPU doesn't respond in time, and the engine reports `unspecified launch failure`. With partitions, new clients also failed until the MPS control daemon was restarted.
- **Device-side asserts stay with the model.** A failed `assert` in a kernel, such as the index check behind PyTorch's `device-side assert triggered` error, stopped only the model that asserted, in every configuration. That model still has to restart.

<Note>
These results were measured on an RTX PRO 6000 Blackwell GPU with driver 615.71.09, in single-user MPS mode. Fault handling can differ between GPUs and drivers, so repeat the test on your hardware before you depend on it.
</Note>

## Plan for Faults

Under GPU fractions, the models on a GPU share one fault domain:

| Fault in one model | Typical cause | What it stops |
|---|---|---|
| Memory fault, such as `an illegal memory access was encountered` | A kernel bug, such as an out-of-bounds access on an input shape the kernel didn't expect | Every model on the GPU |
| Trap or breakpoint, such as `unspecified launch failure` | A library that stops on a fatal condition, such as a DeepEP communication timeout | Every model on the GPU |
| Device-side assert, such as `device-side assert triggered` | An index check, such as a token ID outside the vocabulary | Only the model that asserted |

Every model that a fault stops must restart. Models on other GPUs keep serving. Place models with that in mind:

- **Spread the replicas of a critical model across GPUs or nodes.** Two replicas on one GPU can fail together.
- **Keep the most critical models on dedicated GPUs.** A neighbor can't take them down there.
- **Use MIG or dedicated GPUs for tenants that must not affect each other.** Each MIG instance has its own fault domain, and its own memory bandwidth and L2 cache, so a neighbor can't stop it or slow it.

## Contain Memory Faults with Static SM Partitions

A static SM partition gives a model an exact set of SMs instead of a percentage ceiling. It is the only MPS configuration that keeps memory faults inside one model while the models keep running at the same time. GPU fractions on Kubernetes doesn't use partitions, so this setup is by hand, on one machine.

Partitions cost flexibility:

- **SMs come in fixed chunks.** A partition is a whole number of chunks: 8 SMs on Hopper and newer GPUs, and on earlier GPUs 4 SMs with the MPS v2 interface or 2 SMs with v3. Sizes are rounded, and SMs left over after the last chunk can go unused. A partition can't lend idle SMs to a busy neighbor, unlike an active thread percentage, which is only a ceiling.
- **Traps and breakpoints still reach every model.** A trap resets the GPU, partitions or not.
- **The rest stays shared.** Memory bandwidth, the L2 cache, and power are still shared, and models in the same partition share its faults.

For isolation from every kind of fault, use MIG or dedicated GPUs.

<Steps toc={true}>
<Step title="Start MPS with one namespace per model" id="start-mps-with-one-namespace-per-model">

Start an MPS v3 daemon with one server for the GPU and one namespace per model, as [Size Model's Share of a GPU](size-model-share.mdx#start-mps-on-one-gpu) shows, with one change: the partitions, not the namespaces, set the compute, so give each namespace an active thread percentage of 100. The namespaces keep their memory limits:

```toml
schema_version = "1.0"

[servers.gpu0]
allowed_devices          = "GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d"
pinned_memory_limit      = "8G"
active_thread_percentage = "10"

[servers.gpu0.namespaces.model_a]
pinned_memory_limit      = "16G"
active_thread_percentage = "100"

[servers.gpu0.namespaces.model_b]
pinned_memory_limit      = "8G"
active_thread_percentage = "100"
```

</Step>
<Step title="Create one partition per model" id="create-one-partition-per-model">

A partition belongs to the server and the GPU, not to a namespace, and its size is a number of chunks. Check how many chunks the GPU has free before you choose the sizes. Before any partition exists, the `unallocated` row lists every chunk:

```bash
nvidia-cuda-mps-control -p 3 sm-partition list --all
```

```text
SERVER  DEVICE                                    NAME  CHUNKS  SM COUNT  INCLUDE REMAINDER  STATUS       VISIBLE UUID
gpu0    GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d  -     22      188       -                  unallocated  -
```

This 188-SM GPU has 22 chunks, so the sizes below, 12 and 6 chunks, fit with 4 to spare. On a smaller GPU, such as an H100 PCIe with 114 SMs, choose sizes whose sum fits its `unallocated` count:

```bash
GPU=GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d
nvidia-cuda-mps-control -p 3 sm-partition create model_a --server=gpu0 --device=$GPU --chunks=12 | tee model_a.part
nvidia-cuda-mps-control -p 3 sm-partition create model_b --server=gpu0 --device=$GPU --chunks=6 | tee model_b.part
nvidia-cuda-mps-control -p 3 sm-partition list --all
```

```text
SM partition 'model_a' created on device GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d (sm-count=96)
CUDA_MPS_SM_PARTITION=GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d/00C80000007lHthS3UnmkXHMG3HxA1Ka
SM partition 'model_b' created on device GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d (sm-count=48)
CUDA_MPS_SM_PARTITION=GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d/00C800000001lgVgSakOSmAd6O7Z1qKG
SERVER  DEVICE                                    NAME     CHUNKS  SM COUNT  INCLUDE REMAINDER  STATUS       VISIBLE UUID
gpu0    GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d  model_a  12      96        false              created      00C80000007lHthS3UnmkXHMG3HxA1Ka
gpu0    GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d  model_b  6       48        false              created      00C800000001lgVgSakOSmAd6O7Z1qKG
gpu0    GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d  -        4       44        -                  unallocated  -
```

Each `create` prints a `CUDA_MPS_SM_PARTITION` setting for the clients of that partition, and the `unallocated` row shows the chunks left. A request for more chunks than are free fails with `Not enough free chunks`.

</Step>
<Step title="Run each client on its partition" id="run-each-client-on-its-partition">

Give each client its namespace's pipe directory and its partition's setting. With the `check_limits.py` script from [Size Model's Share of a GPU](size-model-share.mdx#check-the-limits):

```bash
env CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe/gpu0/model_a \
  $(grep -o 'CUDA_MPS_SM_PARTITION=.*' model_a.part) python3 check_limits.py
env CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe/gpu0/model_b \
  $(grep -o 'CUDA_MPS_SM_PARTITION=.*' model_b.part) python3 check_limits.py
```

Expect each client's SM count to be its partition's size, 96 and 48 here, and its memory to stop at its namespace's limit. Once a server has partitions, a client started without `CUDA_MPS_SM_PARTITION` doesn't fall back to the whole GPU: it fails to start with `CUDA-capable device(s) is/are busy or unavailable`.

</Step>
</Steps>

The MPS v2 interface supports partitions too: start the daemon with `-S`, then send it `sm_partition add <GPU UUID> <chunks>`. It prints only the partition's identifier, `<GPU UUID>/<partition ID>`, so start each client with `CUDA_MPS_SM_PARTITION=<GPU UUID>/<partition ID>`.

## Next Steps

- [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx): deploy models on GPU fractions, and check for the silent failures that leave a model without limits.
- [Overview](overview.mdx): how MPS, MIG, HAMi, and time-slicing compare.
