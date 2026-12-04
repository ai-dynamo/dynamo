---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: When to Share a GPU
subtitle: Check whether your models should share a GPU, and what to use instead when they shouldn't
---

GPU fractions pays off for one kind of fleet: several **distinct** models that each leave a GPU mostly idle. For other fleets, a dedicated GPU, or a single engine serving many requests is the better choice. This page walks through three checks, in order. Each check either rules GPU fractions out, with the alternative to use, or moves you to the next.

![Three checks in order. Copies or LoRA adapters of one model: one engine per base model. One tenant must not affect another: MIG or dedicated GPUs. Keeps a whole GPU busy: dedicated GPUs. Otherwise: MPS v3 GPU fractions.](../../../assets/img/gpu-sharing-decision.svg)

<Steps toc={true}>
<Step title="Check that the models are distinct" id="check-that-the-models-are-distinct">

![Two replicas of model X on one GPU: avoid. One engine holding one copy of model X and batching both requests: use this for replicas. Two distinct models, A and B, on one GPU: a good fit for MPS.](../../../assets/img/gpu-sharing-replicas-vs-distinct.svg)

On every decode step, an engine reads its model's full weights from GPU memory, so at low and moderate load decode time is set mostly by memory bandwidth. Whether sharing helps depends on whether the models on the GPU have the same weights:

- **Replicas of one model.** Two replicas on one GPU store the same weights twice and read them twice on every step. Serve one replica with batching instead: it reads the weights once per step for every request.
- **Distinct models.** Two models with different weights can't share a batch, so no single engine can serve both. If each model alone uses a small part of a GPU, this is an ideal use of GPU fractions.

Fine-tuned variants trained as LoRA adapters of one base model count as replicas here: they share the base weights.

**If the models are replicas or LoRA adapters,** serve them from one engine per base model, with batching or [LoRA adapters](../../kubernetes/operations/lora-adapters.md).

</Step>
<Step title="Check how much isolation you need" id="check-how-much-isolation-you-need">

GPU fractions caps each model's compute and memory, but the models on a GPU still share four things:

- **Memory bandwidth.** Each model reads its own weights on every step, and MPS does not divide the bandwidth between them.
- **The L2 cache.** One model's working set can evict another's.
- **Power.** When multiple models are executing simultaneously, the device can reach its power cap and limit the compute.
- **The fault domain.** A fatal fault in one model, such as an illegal memory access, can force every model on its GPU to restart. [Fault Isolation](fault-isolation.mdx) shows which faults spread.

**If one tenant must not affect another,** because the tenants don't trust each other or a neighbor's crash or latency spike is unacceptable, use MIG or dedicated GPUs. Static SM partitions contain memory faults, but not traps, and not interference through memory bandwidth or the L2 cache; see [Fault Isolation](fault-isolation.mdx).

</Step>
<Step title="Check that the models are lightly loaded" id="check-that-the-models-are-lightly-loaded">

A model that keeps a whole GPU busy on its own gains nothing from sharing, so give it a dedicated GPU.

The models that are left are distinct, lightly loaded, and can tolerate a shared GPU. These workloads fit that description:

- **Models with lenient latencies**: Lightly used models which are not latency sensitive are able to use a fraction of the compute.
- **Offline inference**: Batch processing which can happen when the GPU is idle and not tied to an SLA.


These workloads are better served another way:

![Four workloads that don't fit, each with a better choice. Keeps a whole GPU busy: dedicated GPUs. Replicas or LoRA adapters of one model: one engine per base model. Needs most of the GPU's memory: dedicated GPUs. Strict tail-latency targets: dedicated GPUs or MIG.](../../../assets/img/gpu-sharing-workloads-no-fit.svg)

</Step>
</Steps>

If your models pass all three checks, GPU fractions fits them. If they don't need to run at the same time, such as on a development cluster with bursty, latency-tolerant traffic, HAMi or time-slicing is enough. The [overview](overview.mdx#four-ways-to-share-a-gpu) compares the four approaches side by side.

## Next Steps

- [Size Model's Share of a GPU](size-model-share.mdx): turn your latency targets and traffic into a compute share and a memory request for each model.
- [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx): measure what sharing a GPU costs in throughput and latency.
- [Overview](overview.mdx): how MPS, MIG, HAMi, and time-slicing differ.
