---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Gang Scheduling and Startup Ordering
subtitle: Which pods Grove schedules together, what happens when one fails, and which pod starts first
---

A multinode worker is useful only when every one of its pods runs. If the scheduler binds the leader and leaves the workers Pending, the leader holds GPUs and serves nothing; two half-placed workers can each wait for capacity the other holds. Gang scheduling prevents this: a group of pods is bound all at once or not at all. This page explains how Grove forms those groups for a DGD, how it handles a failed pod, and how the operator orders startup inside a worker. It describes Dynamo 1.8 with Grove v0.2.0-beta1 and KAI Scheduler v0.17.0, the bundled versions.

## Who Does What

- **The Dynamo Operator** sets each component's minimum (`minAvailable`) and startup dependencies in the `PodCliqueSet`, and points the pods at KAI Scheduler.
- **Grove** creates the pods and groups them into `PodGang` resources. It holds each new pod with the scheduling gate `grove.io/podgang-pending-creation` until the pod's PodGang exists.
- **A gang-aware scheduler** enforces the gang. With KAI Scheduler, Grove turns each PodGang into a KAI `PodGroup`, and KAI binds the group only when every pod's minimum fits. Grove's `default-scheduler` backend only sets the scheduler name: pods are scheduled one at a time, with no gang guarantee. Grove also has an experimental Volcano backend, which Dynamo enables with `global.volcano-scheduler.enabled`.

## Anchor and Tail Gangs

Grove does not put a whole DGD into one gang. It splits each `PodCliqueSet` replica into:

- **One anchor PodGang**, which holds every standalone PodClique (every single-node component) and the first `minAvailable` replicas of every scaling group (multinode component).
- **One tail PodGang per further scaling-group replica**, scheduled on its own.

![A PodCliqueSet has a frontend PodClique with 1 pod and a multinode prefill scaling group with 3 replicas and minAvailable 1. Each prefill replica has a leader pod and a worker pod. The anchor PodGang holds the frontend pod and prefill replica 0. Prefill replicas 1 and 2 are each a separate tail PodGang. Each PodGang goes to KAI Scheduler, which binds a gang only if all of its pods fit.](../../../../../assets/img/orchestration-podgangs.svg)

Inside a gang, each PodClique has its own minimum. For a single-node component it is the component's `minAvailable`, 1 unless you override it. For the leader and worker PodCliques of a multinode component, the operator sets it to the clique's full size, because a worker with a missing rank cannot run.

In practice, with the default `minAvailable: 1`:

- A new DGD starts once one pod of every single-node component and one complete replica of every multinode component fit together. Nothing starts before that.
- Each further multinode replica starts when it fits, independently of the others. A cluster with room for three of four requested workers runs three.
- Extra single-node replicas sit in the anchor gang above its minimum, so they schedule as capacity allows.

To make a larger unit start together, raise the component's minimum through `providerOverride`; see [Configure native minimum availability](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#configure-native-minimum-availability). The minimum is fixed when the DGD is created.

## When a Pod Fails

Grove watches each PodClique and scaling group against its minimum. When one stays below its minimum for longer than the **termination delay**, Grove replaces the whole unit instead of leaving a partial worker running:

- A multinode replica that loses a pod is deleted and recreated as a whole.
- If a single-node component, or a multinode component as a whole, falls below its `minAvailable`, Grove recreates the entire `PodCliqueSet` replica, which on the Grove path is every component of the DGD.

The platform chart sets the delay to 4 hours (`dynamo-operator.dynamo.groveTerminationDelay`); the operator's built-in default without the chart is 15 minutes. The delay gives Kubernetes time to restart or reschedule the missing pod first.

KAI Scheduler has its own clock. It evicts the remaining pods of a gang that has been short of its minimum for longer than its staleness grace period, 60 seconds by default, which is well before Grove's delay. Grove v0.2.0-beta1 does not set a per-gang grace period, so the cluster-wide setting applies. The managed install in [Multinode Orchestration](../../../../kubernetes/installation/multinode-orchestration.md) sets `kai-scheduler.scheduler.args.default-staleness-grace-period=-1s`, which turns stale-gang eviction off and leaves recovery to Grove. Set the same value on a separately installed KAI Scheduler if you want Grove's delay to decide.

## Startup Ordering

Gang scheduling decides where pods go; startup ordering decides which containers start first once they are placed. The operator sets it per backend:

| Backend | Order | How |
| --- | --- | --- |
| TensorRT-LLM, multinode | The leader starts after all of its workers | Grove `startsAfter`: the leader pod gets a `grove-initc` init container that waits for the worker PodClique. The leader runs `mpirun` over SSH, so the workers' `sshd` must be up first |
| vLLM, multinode, multiprocessing backend (the default) | Workers wait for the leader | Each worker pod gets a `wait-for-leader-mp` init container that waits until the leader's port 29500 accepts connections |
| SGLang, multinode | Any order | The engine handles its own rendezvous through `--dist-init-addr` |
| Inter-pod GPU Memory Service | Each engine pod starts after the GPU Memory Service pod of the same rank | Grove `startsAfter` |
| All other components | Any order | The PCS uses Grove's `AnyOrder` startup type |

The vLLM wait is part of the pod spec, so it works the same on LeaderWorkerSet. On LeaderWorkerSet, a TensorRT-LLM leader instead waits in its command for every worker's DNS name to resolve, for up to 300 seconds.

Startup ordering acts inside a gang. It does not order components against each other: the frontend, prefill and decode workers start in any order, and the frontend routes to workers as they register.

## Gang Scheduling on LeaderWorkerSet

On the `component` path, each multinode component is a LeaderWorkerSet. LWS gang scheduling comes from Volcano, configured in the LWS Helm chart with `gangSchedulingManagement.schedulerProvider=volcano`. The Dynamo Operator does not configure it, and LWS's native gang scheduling is not supported for Dynamo workloads. Without Volcano or another group admission system, multinode workers can be partially scheduled. LWS recreates the whole group when any of its containers restarts. See [Choose Grove or LWS](choose-grove-or-lws.mdx).

## Related Topics

- [How a DGD Becomes Pods](how-a-dgd-becomes-pods.mdx)
- [Troubleshoot Orchestration](troubleshoot-orchestration.mdx)
- [Grove PodGang API](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/api-reference/scheduler-api.md)
- [KAI Scheduler staleness grace period](https://github.com/kai-scheduler/KAI-Scheduler/tree/main/docs/staleness-grace-period)
