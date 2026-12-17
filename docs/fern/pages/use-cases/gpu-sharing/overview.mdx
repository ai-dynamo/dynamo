---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: GPU Sharing
subtitle: Run several models on one GPU, and choose between time-slicing, HAMi, MPS, and MIG
---

import { SharingMethodPicker, SharingMethod } from "@/components/SharingMethodPicker";

Many deployments serve models that each use only a small part of a GPU: per-customer fine-tunes, embedding and guardrail models next to a main model, or a family of task-specific models behind one product. Giving each model a dedicated GPU leaves most of that GPU idle. GPU sharing puts several models on one GPU, so the same models need fewer GPUs. There are four ways to do it, and they differ in whether the models run at the same time, and in how much of the GPU each model gets to itself.

**GPU fractions** is how Dynamo shares a GPU with MPS on Kubernetes: KAI-Scheduler places each worker on a share of a GPU, and CUDA Multi-Process Service (MPS) v3 enforces that share, so the models run at the same time, each within its own compute and memory limit.

<Warning>
GPU fractions is experimental. It depends on KAI-Scheduler and node agents built from pull requests that are not yet merged upstream, and on NVIDIA driver r615 or newer.
</Warning>

## Four Ways to Share a GPU

From left to right, the models get more of the GPU at the same time. Each row of the figure is a GPU resource, and shows whether the models take turns on it, share it, or each get their own part of it.

<SharingMethodPicker
  size={[1096, 396]}
  regions={[[24, 62, 250, 318], [290, 62, 250, 318], [556, 62, 250, 318], [822, 62, 250, 318]]}
  initial={2}
  hint="Select a method in the figure to read how it works."
>
<img src="../../../assets/img/gpu-sharing-isolation.svg" alt="Time-slicing: A and B take turns on the SMs, memory is not capped, bandwidth and L2 are shared, faults are separate. HAMi: the same turn-taking with memory caps. MPS: A and B run at the same time under SM and memory caps; bandwidth, L2, and faults are shared. MIG: hardware walls around SMs, memory, bandwidth, L2, and faults." />
<SharingMethod title="Time-slicing">

Time-slicing is what a GPU does by default when several processes use it. Each process keeps its own CUDA context, and the GPU runs one context at a time, so one model's kernels wait while the other's run, even when the running model leaves most of the streaming multiprocessors (SMs) idle. Nothing caps a model's memory or compute.

Because each process has its own context, a fault stops only the model that caused it. On Kubernetes, the NVIDIA device plugin can advertise one GPU as several equal replicas.

</SharingMethod>
<SharingMethod title="HAMi">

[HAMi](https://project-hami.io/) loads a library, HAMi-core, into each container that intercepts CUDA calls. It enforces a memory cap per container, and a compute share as a limit on SM utilization over time. The containers still have separate contexts, so the GPU still time-slices between them, and a fault stays with the model that caused it. HAMi can also manage MIG instances.

HAMi also caps each model's memory, but doesn't let the models run at the same time. That difference shows up as throughput: in the A100 benchmark, both configurations used KAI-Scheduler and gave each model half the memory, and only the compute sharing differed.

</SharingMethod>
<SharingMethod title="MPS (GPU fractions)">

![Without MPS, process A and process B each have their own context and take turns on the GPU. With MPS, both connect to one MPS server, and their kernels run on the GPU at the same time.](../../../assets/img/gpu-sharing-mps-server.svg)

With MPS, every model connects as a client to an MPS server, which schedules the clients' work together, so kernels from different models run on the GPU at the same time. On Volta and newer GPUs, each client submits its work to the GPU directly, and the server only arbitrates the resources the clients share. Each model gets two limits:

- **Active thread percentage:** a ceiling on its share of the SMs, such as 30%. It is a ceiling, not a reservation: when the percentages add up to more than 100, the models compete for the same SMs.
- **Pinned memory limit:** a cap on the memory it can allocate. An allocation past the cap fails with an out-of-memory error.

Each model keeps its own address space and cannot read another model's memory.

Under GPU fractions, each model gets its own MPS v3 namespace, capped at its share. Each model can have a different share, and the pod can't raise its own limits, apart from one known issue with per-GPU memory entries that [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx#check-for-silent-limit-failures) describes.

What MPS doesn't divide is where the models still affect each other:

- **Memory bandwidth.** Decoding reads a model's full weights on every step, so decode is usually limited by memory bandwidth, not SMs. Two models on one GPU each read their own weights, and MPS doesn't divide the bandwidth between them.
- **The L2 cache.** One model's working set can evict another's.
- **Power.** When every model on a GPU is busy, the GPU can reach its power limit and lower its clocks.
- **The fault domain.** A memory fault or trap in one model stops every model on its GPU. See [Fault Isolation](fault-isolation.mdx) for what spreads and how to place models around it.

</SharingMethod>
<SharingMethod title="MIG">

Multi-Instance GPU (MIG) splits a GPU in hardware into up to seven instances. Each has its own SMs, memory, memory controllers, L2 cache, and fault domain, so it is the only approach where one model's memory traffic can't slow another and a crash can't spread.

The cost is flexibility. Instances come in fixed profiles, so each model's share is rounded up to the next profile and the difference is unused. On an H100 80GB, a model that needs 30% of the SMs and 24 GB gets a `3g.40gb` instance, with 43% of the SMs and 40 GB. Repartitioning needs the instance to be empty, so on Kubernetes the MIG manager drains the GPU first. [Size Model's Share of a GPU](size-model-share.mdx#compare-with-mig-profiles) works through what that rounding costs.

</SharingMethod>
</SharingMethodPicker>

<table style={{ tableLayout: "fixed", width: "100%", fontSize: "0.85em" }}>
<colgroup>
<col style={{ width: "20%" }} />
<col style={{ width: "20%" }} />
<col style={{ width: "20%" }} />
<col style={{ width: "20%" }} />
<col style={{ width: "20%" }} />
</colgroup>
<thead>
<tr><th></th><th>Time-slicing</th><th>HAMi</th><th>MPS (GPU fractions)</th><th>MIG</th></tr>
</thead>
<tbody>
<tr><td><strong>Models run at the same time</strong></td><td>No, they take turns</td><td>No, they take turns</td><td>Yes</td><td>Yes</td></tr>
<tr><td><strong>Compute limit per model</strong></td><td>None</td><td>A limit on SM utilization over time</td><td>A ceiling on the share of SMs, any size</td><td>Fixed slices, 1/7 to 7/7 of the SMs</td></tr>
<tr><td><strong>Memory limit per model</strong></td><td>None</td><td>Yes, any size</td><td>Yes, any size</td><td>Fixed slices, by profile</td></tr>
<tr><td><strong>Memory bandwidth and L2 cache</strong></td><td>Shared</td><td>Shared</td><td>Shared</td><td>Partitioned per instance</td></tr>
<tr><td><strong>A fault in one model affects</strong></td><td>Only that model</td><td>Only that model</td><td>Every model on the GPU, for memory faults and traps</td><td>Only its own instance</td></tr>
<tr><td><strong>Maximum number of models per GPU</strong></td><td>Any</td><td>Any</td><td>Up to 60 MPS clients</td><td>Up to 7</td></tr>
<tr><td><strong>How a model's share of the GPU is changed</strong></td><td>Not applicable</td><td>Restart its pod</td><td>Restart its pod; neighbors keep running</td><td>Empty the instance; on Kubernetes, drain and repartition the GPU</td></tr>
<tr><td><strong>Throughput per GPU, two models per GPU</strong> ¹</td><td>Not measured</td><td>44.5% to 72.8% of a dedicated GPU</td><td>60.4% to 87.9% of a dedicated GPU, with lower ITL than HAMi at every load</td><td>Not measured</td></tr>
<tr><td><strong>Kubernetes deployment</strong></td><td>NVIDIA device plugin, equal replicas</td><td>HAMi, alone or with KAI-Scheduler</td><td>KAI-Scheduler GPU fractions (experimental, driver r615+)</td><td>GPU Operator MIG manager</td></tr>
<tr><td><strong>Best for</strong></td><td>Dev clusters with bursty, latency-tolerant traffic</td><td>Memory and compute caps when the models don't need to run at the same time</td><td>Distinct, lightly loaded models that trust each other, packed tightly</td><td>Tenants that must not affect each other, or strict tail-latency targets</td></tr>
</tbody>
</table>

¹ 16 Qwen3-4B models on one 8× A100 40GB node, from 2 to 32 requests resident per GPU. In this run, HAMi capped memory only. See [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx).

## How to Enable GPU Sharing

1. **Check that your models should share a GPU.** Sharing pays off only for distinct models that each leave a GPU mostly idle. [When to Share a GPU](when-to-share-a-gpu.mdx) tells you what to use instead if they don't.
2. **Choose a method** from the table above. Most distinct, lightly loaded models that trust each other fit GPU fractions; tenants that must not affect each other need MIG.
3. **Size each model's share on one GPU.** Measure the compute and memory each model needs to meet its latency targets, and work out how many models fit on a GPU, before you set up a cluster. See [Size Model's Share of a GPU](size-model-share.mdx).
4. **Set up the method on Kubernetes,** and give each Dynamo worker its share. See [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx).
5. **Benchmark against dedicated GPUs** with every model loaded at once, and adjust the shares. See [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx).
6. **Plan for faults** before you go to production, so a crash in one model can't take down the ones that matter most. See [Fault Isolation](fault-isolation.mdx).

## One Frontend for Many Models

[Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx) deploys one `DynamoGraphDeployment` and one frontend per model, so each model has its own endpoint. The same workers can also run in a single deployment behind one frontend, which lists every model and routes each request to the worker serving the model it names. [Serve Many Models Behind One Frontend](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/deploy-one-frontend-many-models.md) walks through it and includes a script that verifies the routing; its [What Was Tested](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/deploy-one-frontend-many-models.md#what-was-tested) section lists the Dynamo versions it was run with.
